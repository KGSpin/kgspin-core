"""spaCy models: named by the flow, pinned, and loaded in ONE place.

The flow names the models (``dependencies.syntax_model`` for the parser a run shares, ``models.spacy`` on a detection
step) and carries, for each, the address and sha256 of its archive (``dependencies.model_archives``). The bundle says
what their labels mean for its own types, whichever model runs::

    ner_models:
      label_map: {PERSON: PERSON, CARDINAL: drop, ...}   # a label of any model -> a parent, or drop
      merge: vote | priority                             # needed once a step names two or more models
      dependency_roles: {...}                            # the parser's labels, read by ``surface.parser_facts``

Models run IN PROCESS, as methods, the same way for every model. This module is the only place in ``src/`` that calls
``spacy.load(``, and it names no model: a lint test holds both.

A model plays one of two ROLES. ``syntax`` owns tokenization, sentences and the dependency parse (one per run);
``ner`` emits labels (those the running step names). Swapping an ``ner`` model never swaps the tokenizer the relation
model and the dependency walks read.

REFUSALS (loud). :class:`NerModelRefusal` is deliberately NOT an ``OSError``: the guards around parse call sites catch
``OSError`` to record a missing parse and go on, and a model that is not the one named must not be one of those.

LOADING. One load per (name, version, archive, overrides) per process, version and archive checked before it.
"""
from __future__ import annotations

import contextlib
import contextvars
import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import re
import resource
import shlex
import sys
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.capabilities.model_ref import ModelRef, parse_archives, parse_model_ref, step_models
from kgspin_core.capabilities.vocabularies import (NER_MERGE_MODES, OTHER_PARENT,
                                                   SPACY_PARENT_VOCABULARY)
from kgspin_core.surface.parser_facts import as_read

logger = logging.getLogger(__name__)

__all__ = [
    "DROP",
    "declared_model_parents",
    "MERGE_MODES",
    "LabelReading",
    "NerModelEntry",
    "NerModelRefusal",
    "NerModelSet",
    "OTHER_PARENT",
    "REASON_CODES",
    "ROLE_NER",
    "ROLE_SYNTAX",
    "active_model_set",
    "archive_path",
    "bind_model_set",
    "canonical_overrides_sha256",
    "fetch_archive",
    "load_events",
    "model_set_for",
    "model_sets",
    "needs_archive",
    "ner_pipeline",
    "note_parser",
    "preload_model_set",
    "syntax_pipeline",
]

ROLE_SYNTAX = "syntax"
ROLE_NER = "ner"
ROLES: Tuple[str, ...] = (ROLE_SYNTAX, ROLE_NER)
#: `merge` (§1): the SEMANTIC precedence when two models' hits overlap on a span.
MERGE_MODES: Tuple[str, ...] = NER_MERGE_MODES
#: a `label_map` target that drops the label, explicitly
DROP = "drop"

#: `ner_model_load` refusal / failure reason codes (§4, fixed in T5)
UNDECLARED = "undeclared"
VERSION_MISMATCH = "version_mismatch"
ARTIFACT_HASH_MISMATCH = "artifact_hash_mismatch"
MISSING_BLOCK = "missing_block"
LOAD_ERROR = "load_error"
#: a malformed declaration (core re-checks what compile must already have refused)
MALFORMED_BLOCK = "malformed_block"
REASON_CODES: Tuple[str, ...] = (
    UNDECLARED, VERSION_MISMATCH, ARTIFACT_HASH_MISMATCH, MISSING_BLOCK, LOAD_ERROR, MALFORMED_BLOCK,
)

#: the views a pinned load serves. `tokenizer` is the lightweight view
#: (GLiNER/GLiREL token alignment) over the SAME load, not a second load by name.
VIEW_FULL = "full"
VIEW_TOKENIZER = "tokenizer"
_TOKENIZER_VIEW_SKIPS: Tuple[str, ...] = ("tagger", "parser", "lemmatizer", "ner")


class NerModelRefusal(RuntimeError):
    """A declared-model contract was not met. Never an ``OSError`` (see module doc)."""

    def __init__(self, reason_code: str, message: str, *, name: str = "", version: str = ""):
        super().__init__(f"[ner_models:{reason_code}] {message}")
        self.reason_code = reason_code
        self.name = name
        self.version = version


# ---------------------------------------------------------------------------
# Hashes
# ---------------------------------------------------------------------------

def canonical_overrides_sha256(overrides: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON of a ``load_overrides`` mapping ({} included)."""
    blob = json.dumps(dict(overrides or {}), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# The named models, and the bundle's reading of their labels
# ---------------------------------------------------------------------------

def declared_model_parents(block: Any) -> Tuple[str, ...]:
    """The parents a bundle's ``ner_models.label_map`` adds to the static vocabulary: a label it maps to itself or to
    another label it names. Read WITHOUT validating the block: the ontology needs the key domain before any model is
    used. ``OTHER`` is excluded: no model label may target it. An absent block adds none."""
    label_map = block.get("label_map") if isinstance(block, Mapping) else None
    if not isinstance(label_map, Mapping):
        return ()
    return tuple(sorted({str(v) for v in label_map.values()
                         if v not in (DROP, OTHER_PARENT) and v not in SPACY_PARENT_VOCABULARY and v in label_map}))


def _malformed(msg: str, name: str = "") -> NerModelRefusal:
    return NerModelRefusal(MALFORMED_BLOCK, msg, name=name)


#: A sha256 as the pins write it. `artifact_sha256` names a folder under the data root (`archive_path`), so nothing
#: else may pass.
SHA256_HEX = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class LabelReading:
    """What a bundle says about the labels of the models that run: ``label_map`` and ``merge``."""

    #: model label -> top-level parent, or ``DROP``
    label_map: Mapping[str, str] = field(default_factory=dict)
    #: ``""`` where the bundle writes none; a step that names two or more models is then refused
    merge: str = ""

    @classmethod
    def from_block(cls, block: Any) -> "LabelReading":
        if block is None:
            return cls()
        if not isinstance(block, Mapping):
            raise _malformed(f"`ner_models` must be a mapping, got {type(block).__name__}")
        unknown = sorted(set(block) - set(BLOCK_KEYS))
        if unknown:
            raise _malformed(f"`ner_models` holds {unknown}; it says what labels mean ({list(BLOCK_KEYS)}), and the "
                             f"flow names the models")
        merge = str(block.get("merge") or "")
        if merge and merge not in MERGE_MODES:
            raise _malformed(f"`ner_models.merge` is {merge!r}, not one of {list(MERGE_MODES)}")
        label_map = {str(k): str(v) for k, v in dict(block.get("label_map") or {}).items()}
        outside = sorted(v for v in set(label_map.values())
                         if v != DROP and v not in SPACY_PARENT_VOCABULARY and v not in label_map)
        if outside:
            raise _malformed(f"`ner_models.label_map` target(s) {outside} are neither in the closed parent vocabulary "
                             f"nor labels the map names")
        to_other = sorted(k for k, v in label_map.items() if v == OTHER_PARENT)
        if to_other:
            raise _malformed(f"`ner_models.label_map`: label(s) {to_other} target {OTHER_PARENT!r}, the reserved "
                             f"parent no NER model can produce")
        return cls(label_map=label_map, merge=merge)


#: The keys of a bundle's ``ner_models``.
BLOCK_KEYS: Tuple[str, ...] = ("label_map", "merge", "dependency_roles")


@dataclass(frozen=True)
class NerModelEntry:
    """One named, pinned model: the flow's name and version, its archive, and the bundle's label map."""

    name: str
    version: str
    artifact_sha256: str
    #: the pinned archive (wheel / sdist) URL; ``artifact_sha256`` is ITS hash
    artifact_url: str
    roles: Tuple[str, ...]
    load_overrides: Mapping[str, Any] = field(default_factory=dict)
    #: model label -> top-level parent, or ``DROP``
    label_map: Mapping[str, str] = field(default_factory=dict)

    @property
    def key(self) -> Tuple[str, str, str, str]:
        """One load per key per process."""
        return (self.name, self.version, self.artifact_sha256, canonical_overrides_sha256(self.load_overrides))

    @property
    def ref(self) -> ModelRef:
        return ModelRef(self.name, self.version)

    @property
    def is_syntax(self) -> bool:
        return ROLE_SYNTAX in self.roles

    @property
    def is_ner(self) -> bool:
        return ROLE_NER in self.roles

    def parent_of(self, label: str) -> Optional[str]:
        """The parent a model label maps to, or None (dropped)."""
        target = self.label_map.get(label)
        return None if target in (None, DROP) else target

    def facts(self) -> Dict[str, Any]:
        """What the run's model record says of a package: its version is its revision, checked at load."""
        return {"revision": self.version, "artifact_sha256": self.artifact_sha256}


@dataclass(frozen=True)
class NerModelSet:
    """The models the running step may use: the run's parser and the step's own ``ner`` models."""

    models: Tuple[NerModelEntry, ...]
    merge: str = ""
    #: who names it, for messages
    source: str = "the flow"

    @property
    def detector_identity(self) -> List[Any]:
        """What a recorded detector answer is keyed on: the step's models, their label map and ``merge``."""
        return [self.merge, [[*m.key, dict(sorted(m.label_map.items()))] for m in self.ner_models]]

    @property
    def ner_models(self) -> Tuple[NerModelEntry, ...]:
        return tuple(m for m in self.models if m.is_ner)

    def syntax(self) -> NerModelEntry:
        for m in self.models:
            if m.is_syntax:
                return m
        raise NerModelRefusal(UNDECLARED, f"{self.source}: no parser is named (dependencies.syntax_model: "
                              f"name@version), and the parse was asked for")

    def get(self, name: str) -> NerModelEntry:
        for m in self.models:
            if m.name == name:
                return m
        raise NerModelRefusal(UNDECLARED, f"model {name!r} is not named for {self.source} "
                              f"({[m.name for m in self.models]})", name=name)


def model_set_for(flow: Any, step: Any, reading: LabelReading) -> NerModelSet:
    """The set ``step`` of ``flow`` runs with (``step`` None: the parser alone). The flow was checked when it was
    compiled; what needs both files is checked here: two or more models on one step need the bundle's ``merge``."""
    dependencies = getattr(flow, "dependencies", None) or {}
    parser = parse_model_ref(dependencies["syntax_model"]) if "syntax_model" in dependencies else None
    detectors = step_models(step).get("spacy", ()) if step is not None else ()
    source = getattr(step, "label", None) or "the flow"
    if detectors and not reading.label_map:
        raise NerModelRefusal(MISSING_BLOCK, f"{source} names {', '.join(m.ref for m in detectors)} and the bundle's "
                              f"`ner_models.label_map` is not written: no label of it could be read")
    if len(detectors) >= 2 and reading.merge not in MERGE_MODES:
        raise _malformed(f"{source} names {len(detectors)} models ({', '.join(m.ref for m in detectors)}) and the "
                         f"bundle's `ner_models.merge` is not written: it must be one of {list(MERGE_MODES)}")
    archives = parse_archives(dependencies.get("model_archives"))
    models = []
    for ref in dict.fromkeys(((parser,) if parser else ()) + tuple(detectors)):
        archive = archives.get(ref.ref)
        if archive is None:
            raise _malformed(f"{ref}: dependencies.model_archives has no entry for it", ref.name)
        roles = (((ROLE_SYNTAX,) if ref == parser else ()) + ((ROLE_NER,) if ref in detectors else ()))
        models.append(NerModelEntry(
            name=ref.name, version=ref.revision, artifact_sha256=archive.sha256, artifact_url=archive.url,
            roles=roles, load_overrides=archive.load_overrides, label_map=reading.label_map))
    return NerModelSet(models=tuple(models), merge=reading.merge, source=source)


def model_sets(flow: Any, bundle: Any) -> List[NerModelSet]:
    """The set of every step of ``flow``, for a check before the first document: a refusal names the step."""
    reading = LabelReading.from_block(bundle.ner_models)
    return [model_set_for(flow, None, reading)] + [model_set_for(flow, s, reading) for s in flow.steps
                                                   if step_models(s).get("spacy")]


# ---------------------------------------------------------------------------
# The active set (bound by the executor for each step)
# ---------------------------------------------------------------------------

_ACTIVE: contextvars.ContextVar[Optional[NerModelSet]] = contextvars.ContextVar(
    "kgspin_ner_model_set", default=None)


@contextlib.contextmanager
def bind_model_set(model_set: NerModelSet) -> Iterator[NerModelSet]:
    """Make ``model_set`` the effective set for everything under this block."""
    token = _ACTIVE.set(model_set)
    try:
        yield model_set
    finally:
        _ACTIVE.reset(token)


def active_model_set() -> NerModelSet:
    """The bound effective set, or a ``missing_block`` refusal (no in-code default)."""
    s = _ACTIVE.get()
    if s is None:
        _record_event(None, "refused", MISSING_BLOCK, role=ROLE_SYNTAX)
        raise NerModelRefusal(
            MISSING_BLOCK, "no model set is bound: spaCy is reached only through the models a flow names (bind "
            "them with kgspin_core.execution.ner_models.bind_model_set)")
    return s


def preload_model_set(model_set: NerModelSet) -> List[Dict[str, Any]]:
    """Load (verify) every model of ``model_set`` now; the load events, one per
    model. Raises the first :class:`NerModelRefusal` (the runner's preflight)."""
    out: List[Dict[str, Any]] = []
    for m in model_set.models:
        n_before = len(_EVENTS)
        _REGISTRY.load(m)
        with _EVENTS_LOCK:
            new = [dict(e) for e in _EVENTS[n_before:]]
        out.append(new[-1] if new else {**_cached_event(m)})
    return out


def _cached_event(m: NerModelEntry) -> Dict[str, Any]:
    return {"event": "ner_model_load", "name": m.name, "version": m.version,
            "role": ",".join(m.roles), "outcome": "cached", "duration_ms": 0.0}


def syntax_pipeline(view: str = VIEW_FULL):
    """The run's parser, as ``view``. Asking for it is using it: the run records the model here."""
    pipeline = _REGISTRY.view(active_model_set().syntax(), view)
    note_parser()
    return pipeline


def note_parser() -> None:
    """Record, on the run bound now (if any), that the run's parser was used."""
    from kgspin_core.provenance import models_ran

    entry = active_model_set().syntax()
    models_ran.note(models_ran.PARSER, entry.ref, library="spacy", device="cpu", facts=entry.facts())


def ner_pipeline(entry: NerModelEntry):
    """An ``ner`` entry of the bound set, loaded (full view)."""
    from kgspin_core.provenance import models_ran

    s = active_model_set()
    try:
        named = s.get(entry.name)
    except NerModelRefusal:
        _record_event(entry, "refused", UNDECLARED, role=ROLE_NER)
        raise
    if named.key != entry.key:
        _record_event(entry, "refused", UNDECLARED, role=ROLE_NER)
        raise NerModelRefusal(UNDECLARED, f"{entry.name}@{entry.version} differs from the "
                              f"bound set's pin", name=entry.name, version=entry.version)
    pipeline = _REGISTRY.view(named, VIEW_FULL)
    models_ran.note(models_ran.DETECTOR, named.ref, library="spacy", device="cpu", facts=named.facts())
    return pipeline


# ---------------------------------------------------------------------------
# The registry: one in-process load per (name, version, artifact, overrides)
# ---------------------------------------------------------------------------

class _PipelineView:
    """Calls a shared, loaded pipeline on the text as models read it (``parser_facts.as_read``: a ``Doc`` holds
    that text, at the original's offsets), with ``skip``'s components skipped — what
    ``spacy.load(..., disable=[...])`` did with a SECOND load
    (``Language.__call__`` skips the same components). Read-only: never mutates the shared pipeline."""

    def __init__(self, nlp: Any, skip: Sequence[str] = ()):
        self._nlp = nlp
        self._skip = frozenset(skip)
        self.pipe_names = [n for n in getattr(nlp, "pipe_names", ()) if n not in self._skip]

    def __getattr__(self, item: str) -> Any:
        return getattr(self._nlp, item)

    def __call__(self, text: str):
        return self._nlp(as_read(text), **self._disabled())

    def pipe(self, texts, **kwargs):
        return self._nlp.pipe([as_read(t) for t in texts], **self._disabled(), **kwargs)

    def _disabled(self) -> Dict[str, Any]:
        return {"disable": list(self._skip & set(self._nlp.pipe_names))} if self._skip else {}


def _spacy_version() -> str:
    try:
        return importlib.metadata.version("spacy")
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def _rss_bytes() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


_EVENTS: List[Dict[str, Any]] = []
_EVENTS_LOCK = threading.Lock()


def load_events() -> List[Dict[str, Any]]:
    """Every ``ner_model_load`` event of this process, oldest first (a copy)."""
    with _EVENTS_LOCK:
        return [dict(e) for e in _EVENTS]


def _record_event(entry: Optional[NerModelEntry], outcome: str, reason_code: Optional[str] = None,
                  *, role: str = "", rss_delta: int = 0, duration_ms: float = 0.0,
                  message: str = "", warnings_seen: Sequence[str] = ()) -> Dict[str, Any]:
    ev: Dict[str, Any] = {
        "event": "ner_model_load",
        "name": entry.name if entry else None,
        "version": entry.version if entry else None,
        "artifact_sha256": entry.artifact_sha256 if entry else None,
        "overrides_sha256": canonical_overrides_sha256(entry.load_overrides) if entry else None,
        "role": role or (",".join(entry.roles) if entry else ""),
        "outcome": outcome,
        "spacy_version": _spacy_version(),
        "rss_delta_bytes": int(rss_delta),
        "duration_ms": round(float(duration_ms), 1),
    }
    if reason_code:
        ev["reason_code"] = reason_code
    if message:
        ev["message"] = message
    if warnings_seen:
        ev["warnings"] = list(warnings_seen)
    with _EVENTS_LOCK:
        _EVENTS.append(ev)
    from kgspin_core.execution._diagnostic_logger import emit as _diag_emit
    _diag_emit(surface="ner_model_load", event=outcome, reason_code=reason_code,
               reason_message=message or None, extra=ev)
    log = logger.info if outcome == "loaded" else logger.error
    log("[NER_MODELS] %s", json.dumps(ev, sort_keys=True), extra={"ner_model_load": ev})
    return ev


def _model_data_dir(entry: NerModelEntry) -> Path:
    """Locate the installed model's data directory, verifying its version."""
    spec = importlib.util.find_spec(entry.name)
    if spec is None or not spec.submodule_search_locations:
        raise NerModelRefusal(LOAD_ERROR, f"{entry.name}@{entry.version} is declared but not "
                              f"installed (no package {entry.name!r} on this interpreter)",
                              name=entry.name, version=entry.version)
    pkg = Path(list(spec.submodule_search_locations)[0])
    try:
        installed = importlib.metadata.version(entry.name)
    except importlib.metadata.PackageNotFoundError:
        installed = None
    meta_path = pkg / "meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    meta_version = str(meta.get("version") or "")
    if installed != entry.version or meta_version != entry.version:
        raise NerModelRefusal(
            VERSION_MISMATCH, f"{entry.name}: declared {entry.version}, installed distribution "
            f"{installed}, model meta {meta_version or None}",
            name=entry.name, version=entry.version)
    data_dir = pkg / f"{meta.get('lang')}_{meta.get('name')}-{meta_version}"
    if not data_dir.is_dir():
        raise NerModelRefusal(LOAD_ERROR, f"{entry.name}@{entry.version}: model data directory "
                              f"{data_dir} is missing", name=entry.name, version=entry.version)
    return data_dir


def _engine_lock() -> Optional[Path]:
    """The ``uv.lock`` the engine was installed from (the repo root of this package)."""
    root = Path(__file__).resolve().parents[3]
    lock = root / "uv.lock"
    return lock if lock.is_file() else None


def _recorded_sha256(archive_info: Mapping[str, Any]) -> Optional[str]:
    """The sha256 an installer recorded in ``direct_url.json``'s ``archive_info``, or None: ``hashes["sha256"]``
    (PEP 610 as amended; pip >= 23.0), else the older ``hash`` of the form ``sha256=<hex>`` (every pip). When both
    are present and disagree, the record is contradictory and the newer key's value is returned for the refusal."""
    hashes = archive_info.get("hashes")
    if isinstance(hashes, Mapping) and isinstance(hashes.get("sha256"), str):
        return hashes["sha256"]
    legacy = archive_info.get("hash")
    if isinstance(legacy, str) and "=" in legacy:
        name, value = legacy.split("=", 1)
        if name.strip().lower() == "sha256" and value:
            return value
    return None


def _verify_archive(entry: NerModelEntry) -> None:
    """``artifact_sha256`` is the ARCHIVE's hash, which an installed model no longer carries. The installed
    distribution must come from the pinned ``artifact_url`` (its ``direct_url.json``), and then one of three proofs
    ties it to ``artifact_sha256``, tried in this order:

    1. the installer recorded the hash it checked (pip; :func:`_recorded_sha256`);
    2. the engine runs from a checkout whose ``uv.lock`` pins that URL at that hash;
    3. a copy of the archive is kept in the data folder (:func:`archive_path`, written by :func:`fetch_archive`):
       it is hashed against the pin at every load, and every file the model installed is compared, byte for byte
       by sha256, with the archive's copy of it (:func:`_installed_differs_from_archive`). This is the proof for an
       engine installed from a wheel by an installer that records no hash (uv writes ``archive_info: {}``)."""
    def refuse(msg: str) -> NerModelRefusal:
        return NerModelRefusal(ARTIFACT_HASH_MISMATCH, f"{entry.name}@{entry.version}: {msg}",
                               name=entry.name, version=entry.version)

    try:
        raw = importlib.metadata.distribution(entry.name).read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        raw = None
    direct = (json.loads(raw) or {}) if raw else {}
    installed_url = direct.get("url")
    if installed_url != entry.artifact_url:
        raise refuse(f"installed from {installed_url!r}, the pin names {entry.artifact_url!r}")
    # An installer that checked the archive against a hash records it when the URL carries #sha256=: pip 23.0 and
    # later write PEP 610 archive_info.hashes (and the older key too), pip before 23.0 writes only the older
    # archive_info.hash = "sha256=<hex>". Both keys are read. A recorded hash that differs from the pin is refused,
    # never passed to the other proofs.
    recorded = _recorded_sha256(direct.get("archive_info") or {})
    if recorded is not None:
        if recorded == entry.artifact_sha256:
            return
        raise refuse(f"the installer recorded sha256 {recorded}, the pin names {entry.artifact_sha256}")
    lock = _engine_lock()
    if lock is not None:
        _verify_against_lock(entry, lock, refuse)
        return
    archive = archive_path(entry)
    if not archive.is_file():
        raise refuse(no_proof_message(entry, archive))
    actual = _file_sha256(archive)
    if actual != entry.artifact_sha256:
        raise refuse(f"the kept archive {archive} hashes to {actual}, the pin names {entry.artifact_sha256}; "
                     f"delete it and fetch it again: {fetch_command(entry, archive)}")
    differs = _installed_differs_from_archive(entry, archive)
    if differs:
        raise refuse(f"the installed model is not the pinned archive's content ({differs}); reinstall it: "
                     f"uv pip install --reinstall --no-deps "
                     f"{shlex.quote(f'{entry.artifact_url}#sha256={entry.artifact_sha256}')}")


def _verify_against_lock(entry: NerModelEntry, lock: Path, refuse: Any) -> None:
    import tomllib

    want = f"sha256:{entry.artifact_sha256}"
    for pkg in tomllib.loads(lock.read_text(encoding="utf-8")).get("package", []):
        if (pkg.get("source") or {}).get("url") != entry.artifact_url:
            continue
        hashes = {w.get("hash") for w in pkg.get("wheels") or ()}
        hashes.add((pkg.get("sdist") or {}).get("hash"))
        if want in hashes:
            return
        raise refuse(f"{lock} pins {entry.artifact_url} at {sorted(h for h in hashes if h)}, "
                     f"the artifact says {want}")
    raise refuse(f"{lock} does not lock {entry.artifact_url} (a declared model must be a "
                 f"pinned engine dependency)")


# ---------------------------------------------------------------------------
# The kept archive: the proof for installers that record no hash
# ---------------------------------------------------------------------------

def archive_path(entry: NerModelEntry, res: Any = None) -> Path:
    """Where the verified copy of a model's archive is kept: ``<data root>/shared/models/archives/<sha256>/<file>``.
    ``<file>`` is the last segment of the artifact URL and must be a plain file name. Creates nothing."""
    from kgspin_core import data_root

    name = entry.artifact_url.rsplit("/", 1)[-1].split("#", 1)[0].split("?", 1)[0]
    if name in ("", ".", "..") or "/" in name or "\\" in name:
        raise _malformed(f"ner_models entry {entry.name!r}: `artifact_url` {entry.artifact_url!r} does not end in a "
                         f"file name", entry.name)
    return data_root.shared_dir("models", res) / "archives" / entry.artifact_sha256 / name


def fetch_command(entry: NerModelEntry, archive: Path) -> str:
    """A shell command that puts the archive where :func:`archive_path` expects it (checked at the next load)."""
    return f"(umask 077; curl -fL --create-dirs -o {shlex.quote(str(archive))} {shlex.quote(entry.artifact_url)})"


def no_proof_message(entry: NerModelEntry, archive: Path) -> str:
    return (f"the installer recorded no hash for the installed archive (uv records none), so the engine checks the "
            f"model against a kept copy of the pinned archive, and there is none at {archive}. Any one of these "
            f"fixes it: run with --allow-model-download (the runner and kgspin-quickstart fetch and check the "
            f"archive); or fetch it yourself: {fetch_command(entry, archive)}; or, in an environment that has pip, "
            f"install the model with pip, which records the hash: python -m pip install --force-reinstall --no-deps "
            f"{shlex.quote(f'{entry.artifact_url}#sha256={entry.artifact_sha256}')}")


def needs_archive(entry: NerModelEntry) -> bool:
    """True when the load will rely on the kept archive (no installer-recorded hash, no ``uv.lock``) and it is not
    there yet. A model that is not installed from the pinned URL is left to the load's own refusal."""
    try:
        raw = importlib.metadata.distribution(entry.name).read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return False
    direct = (json.loads(raw) or {}) if raw else {}
    if direct.get("url") != entry.artifact_url or _recorded_sha256(direct.get("archive_info") or {}) is not None:
        return False
    return _engine_lock() is None and not archive_path(entry).is_file()


def fetch_archive(entry: NerModelEntry, res: Any = None, *, timeout: float = 120.0) -> Path:
    """Download the pinned archive into :func:`archive_path`, check its sha256 against the pin, and keep it.
    A download that does not match is deleted and refused; nothing unchecked is left at the kept path."""
    import os
    import tempfile

    import requests

    from kgspin_core import data_root

    dest = archive_path(entry, res)
    if dest.is_file() and _file_sha256(dest) == entry.artifact_sha256:
        return dest
    if not entry.artifact_url.startswith("https://"):
        raise NerModelRefusal(ARTIFACT_HASH_MISMATCH, f"{entry.name}@{entry.version}: the pinned archive URL "
                              f"{entry.artifact_url!r} is not https; fetch it yourself to {dest}",
                              name=entry.name, version=entry.version)
    data_root.make_dir(dest.parent, res)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, prefix=".part-")
    h = hashlib.sha256()
    try:
        with os.fdopen(fd, "wb") as out, requests.get(entry.artifact_url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            for chunk in r.iter_content(1 << 20):
                h.update(chunk)
                out.write(chunk)
        if h.hexdigest() != entry.artifact_sha256:
            raise NerModelRefusal(ARTIFACT_HASH_MISMATCH, f"{entry.name}@{entry.version}: the download from "
                                  f"{entry.artifact_url} hashes to {h.hexdigest()}, the pin names "
                                  f"{entry.artifact_sha256}; nothing was kept",
                                  name=entry.name, version=entry.version)
        os.replace(tmp, dest)
    except requests.RequestException as exc:
        Path(tmp).unlink(missing_ok=True)
        raise NerModelRefusal(LOAD_ERROR, f"{entry.name}@{entry.version}: downloading the pinned archive failed "
                              f"({type(exc).__name__}: {exc}); fetch it yourself: {fetch_command(entry, dest)}",
                              name=entry.name, version=entry.version) from exc
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return dest


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _installed_differs_from_archive(entry: NerModelEntry, archive: Path) -> Optional[str]:
    """None when every file the archive installs as package content (its ``*.dist-info`` and ``*.data`` excluded)
    is installed with the same sha256, and the installed package folders hold no other file (``__pycache__``
    excluded); else the first difference, in words."""
    import zipfile

    spec = importlib.util.find_spec(entry.name)
    if spec is None or not spec.submodule_search_locations:
        return f"package {entry.name!r} is not importable"
    site = Path(list(spec.submodule_search_locations)[0]).parent
    want: Dict[str, str] = {}
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            top = info.filename.split("/", 1)[0]
            if info.is_dir() or top.endswith((".dist-info", ".data")):
                continue
            h = hashlib.sha256()
            with zf.open(info) as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            want[info.filename] = h.hexdigest()
    if not want:
        return "the archive installs no package files"
    for rel, digest in sorted(want.items()):
        f = site / rel
        if not f.is_file():
            return f"{rel} is missing"
        if _file_sha256(f) != digest:
            return f"{rel} differs"
    for top in sorted({rel.split("/", 1)[0] for rel in want}):
        base = site / top
        if not base.is_dir():
            continue
        for f in base.rglob("*"):
            rel = f.relative_to(site).as_posix()
            if f.is_file() and "__pycache__" not in rel.split("/") and rel not in want:
                return f"{rel} is not in the archive"
    return None


class _Registry:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loaded: Dict[Tuple[str, str, str, str], Any] = {}
        self._failed: Dict[Tuple[str, str, str, str], NerModelRefusal] = {}

    def load(self, entry: NerModelEntry) -> Any:
        key = entry.key
        with self._lock:
            if key in self._loaded:
                return self._loaded[key]
            if key in self._failed:  # remembered per process
                raise self._failed[key]
            rss0, t0 = _rss_bytes(), time.monotonic()
            try:
                data_dir = _model_data_dir(entry)
                _verify_archive(entry)
                import spacy
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        nlp = spacy.load(data_dir, config=dict(entry.load_overrides))
                    except Exception as exc:  # noqa: BLE001 - raised as a named refusal
                        raise NerModelRefusal(
                            LOAD_ERROR, f"{entry.name}@{entry.version} failed to load: "
                            f"{type(exc).__name__}: {str(exc)[:400]}",
                            name=entry.name, version=entry.version) from exc
                # spaCy's model-version warning (W095) is recorded, not hidden and not a
                # refusal: the declared model's compatibility is the CI test's to prove
                seen = sorted({str(w.message).split("]")[0].lstrip("[")
                               for w in caught if str(w.message).startswith("[W")})
            except NerModelRefusal as exc:
                self._failed[key] = exc
                _record_event(entry, "failed" if exc.reason_code == LOAD_ERROR else "refused",
                              exc.reason_code, rss_delta=_rss_bytes() - rss0,
                              duration_ms=(time.monotonic() - t0) * 1000, message=str(exc))
                raise
            self._loaded[key] = nlp
            _record_event(entry, "loaded", rss_delta=_rss_bytes() - rss0,
                          duration_ms=(time.monotonic() - t0) * 1000, warnings_seen=seen)
            return nlp

    def view(self, entry: NerModelEntry, view: str) -> Any:
        nlp = self.load(entry)
        if view == VIEW_FULL:
            return _PipelineView(nlp)
        if view == VIEW_TOKENIZER:
            return _PipelineView(nlp, _TOKENIZER_VIEW_SKIPS)
        raise ValueError(f"unknown pipeline view {view!r}")

    def reset_for_tests(self) -> None:
        with self._lock:
            self._loaded.clear()
            self._failed.clear()
        with _EVENTS_LOCK:
            _EVENTS.clear()


_REGISTRY = _Registry()


def reset_for_tests() -> None:
    """Drop every cached load, failure and event (tests only)."""
    _REGISTRY.reset_for_tests()
