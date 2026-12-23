"""Declared, pinned NER models: the ONE loader.

The rule: the domain declares which NER models it uses, a genre
may override the declaration (mainly to change language), and NER is called IN
PROCESS, as methods, the same way for every model. This module is the only place in
``src/`` that calls ``spacy.load(`` or names a model — the lint
``tests/execution/test_ner_models_loader_20261021.py::test_no_spacy_load_outside_the_loader``
holds that.

THE DECLARATION. The compiled artifact carries a self-contained ``ner_models`` block
(core opens no registry file at extract time)::

    ner_models:
      merge: vote | priority          # required once two or more entries carry `ner`
      models:
        - name: en_core_web_sm
          version: 3.8.0
          artifact_sha256: <sha256 of the pinned archive (wheel / sdist)>
          artifact_url: <the archive URL uv.lock pins at that hash>
          language: en
          roles: [syntax, ner]
          load_overrides: {}           # {dotted spaCy config path: value}
          overrides_sha256: <canonical_overrides_sha256(load_overrides)>
          license: MIT
          attribution_notice: "..."
          labels: [CARDINAL, ...]      # the model's own ner.labels, from the registry
          label_map: {PERSON: PERSON, CARDINAL: drop, ...}
      by_genre:                        # genre `ner_models_override`, resolved at compile
        <genre name>: {merge: ..., models: [...], genre_version, genre_sha256}
      digest: <blueprint's canonical digest of merge/models/by_genre>

A model plays one of two ROLES. ``syntax`` owns tokenization, sentences and the dep
parse (exactly one per language); ``ner`` emits labels (zero or more). Swapping an
``ner`` model never swaps the tokenizer GLiREL and the dep-walks read.

REFUSALS (Tenet 1, loud). :class:`NerModelRefusal` is deliberately NOT an
``OSError``: the guards around parse call sites catch ``OSError`` to record a
missing parser and carry on, and a refusal must not be absorbed by them. Every load
attempt — loaded, refused or failed — is one structured ``ner_model_load`` event
(:func:`load_events`, the diagnostic logger, and the ``logging`` record).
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

from kgspin_core.capabilities.vocabularies import (NER_MERGE_MODES, OTHER_PARENT,
                                                   SPACY_PARENT_VOCABULARY)
from kgspin_core.surface.parser_facts import as_read

logger = logging.getLogger(__name__)

__all__ = [
    "DROP",
    "declared_model_parents",
    "MERGE_MODES",
    "NerModelEntry",
    "NerModelRefusal",
    "NerModelSet",
    "NerModelsDeclaration",
    "OTHER_PARENT",
    "REASON_CODES",
    "ROLE_NER",
    "ROLE_SYNTAX",
    "active_model_set",
    "archive_path",
    "bind_model_set",
    "canonical_overrides_sha256",
    "declaration_of",
    "fetch_archive",
    "load_events",
    "model_tree_sha256",
    "needs_archive",
    "ner_pipeline",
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
OVERRIDES_HASH_MISMATCH = "overrides_hash_mismatch"
MISSING_BLOCK = "missing_block"
LOAD_ERROR = "load_error"
#: a malformed declaration (core re-checks what compile must already have refused)
MALFORMED_BLOCK = "malformed_block"
REASON_CODES: Tuple[str, ...] = (
    UNDECLARED, VERSION_MISMATCH, ARTIFACT_HASH_MISMATCH, OVERRIDES_HASH_MISMATCH,
    MISSING_BLOCK, LOAD_ERROR, MALFORMED_BLOCK,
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
# Hashes — ONE implementation, which blueprint's registry validator imports
# ---------------------------------------------------------------------------

def canonical_overrides_sha256(overrides: Mapping[str, Any]) -> str:
    """sha256 of the canonical JSON of a ``load_overrides`` mapping ({} included)."""
    blob = json.dumps(dict(overrides or {}), sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def model_tree_sha256(path: Path) -> str:
    """sha256 over a model data directory: every file (``__pycache__`` excluded), as
    ``<posix relpath>\\0<file sha256>\\n`` lines in sorted order.

    This is the hash the loader can VERIFY — it is computed over exactly what
    ``spacy.load`` reads. The wheel/sdist hash is the install-integrity pin, and it
    lives in ``uv.lock``."""
    root = Path(path)
    lines: List[str] = []
    for f in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = f.relative_to(root).as_posix()
        if "__pycache__" in rel.split("/"):
            continue
        h = hashlib.sha256()
        with open(f, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        lines.append(f"{rel}\0{h.hexdigest()}\n")
    return hashlib.sha256("".join(lines).encode("utf-8")).hexdigest()


def _canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, default=str).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# The declaration
# ---------------------------------------------------------------------------

def _model_parents(label_set: Sequence[str], label_map: Mapping[str, str]) -> Tuple[str, ...]:
    """A parent outside the static vocabulary is admitted only as a label the model
    itself registers and its ``label_map`` targets — derived from the declaration, never a
    literal in core. ``OTHER`` is excluded: no model label may target it."""
    own = set(label_set)
    return tuple(sorted({str(v) for v in label_map.values()
                         if v != DROP and v != OTHER_PARENT and v not in SPACY_PARENT_VOCABULARY
                         and v in own}))


def declared_model_parents(block: Any) -> Tuple[str, ...]:
    """The parents a bundle's ``ner_models`` block derives (domain set and every genre
    override), read WITHOUT validating it: the ontology needs the key domain before any
    model is used, and a malformed block is still refused, at its first model use, by
    :class:`NerModelSet`. An absent block derives none."""
    if not isinstance(block, Mapping):
        return ()
    sets = [block] + [s for s in dict(block.get("by_genre") or {}).values() if isinstance(s, Mapping)]
    out: set = set()
    for s in sets:
        for m in s.get("models") or ():
            if isinstance(m, Mapping) and ROLE_NER in (m.get("roles") or ()):
                out.update(_model_parents([str(x) for x in (m.get("labels") or ())],
                                          {str(k): str(v) for k, v in dict(m.get("label_map") or {}).items()}))
    return tuple(sorted(out))


def _malformed(msg: str, name: str = "") -> NerModelRefusal:
    return NerModelRefusal(MALFORMED_BLOCK, msg, name=name)


#: A sha256 as the pins write it. `artifact_sha256` names a folder under the data root (`archive_path`), so nothing
#: else may pass.
SHA256_HEX = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class NerModelEntry:
    """One declared, pinned model (the artifact's copy of its registry entry)."""

    name: str
    version: str
    artifact_sha256: str
    language: str
    roles: Tuple[str, ...]
    load_overrides: Mapping[str, Any]
    overrides_sha256: str
    license: str
    attribution_notice: str
    #: the model's own ``ner.labels`` (the registry's ``labels``, copied by compile)
    label_set: Tuple[str, ...]
    #: model label -> top-level parent, or ``DROP``
    label_map: Mapping[str, str]
    #: the pinned archive (wheel / sdist) URL; ``artifact_sha256`` is ITS hash
    artifact_url: str = ""
    #: OPTIONAL: sha256 over the installed model data directory (``model_tree_sha256``)
    model_tree_sha256: str = ""

    @property
    def key(self) -> Tuple[str, str, str, str]:
        """The registry key (§4): one load per key per process."""
        return (self.name, self.version, self.artifact_sha256, self.overrides_sha256)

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

    @property
    def derived_parents(self) -> Tuple[str, ...]:
        """The parents this model brings beyond the static vocabulary: its own
        registered labels its ``label_map`` targets."""
        return _model_parents(self.label_set, self.label_map)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "NerModelEntry":
        if not isinstance(raw, Mapping):
            raise _malformed(f"a ner_models entry must be a mapping, got {type(raw).__name__}")
        name = str(raw.get("name") or "").strip()
        if not name:
            raise _malformed("a ner_models entry declares no `name`")
        for key in ("version", "artifact_sha256", "artifact_url", "language",
                    "overrides_sha256", "license", "attribution_notice"):
            if not str(raw.get(key) or "").strip():
                raise _malformed(f"ner_models entry {name!r} declares no `{key}`", name)
        if not SHA256_HEX.fullmatch(str(raw["artifact_sha256"])):
            raise _malformed(f"ner_models entry {name!r}: `artifact_sha256` must be 64 lowercase hex digits, got "
                             f"{raw['artifact_sha256']!r}", name)
        roles = tuple(str(r) for r in (raw.get("roles") or ()))
        if not roles or any(r not in ROLES for r in roles) or len(set(roles)) != len(roles):
            raise _malformed(f"ner_models entry {name!r}: `roles` must be a non-empty "
                             f"subset of {list(ROLES)}, got {list(roles)}", name)
        overrides = dict(raw.get("load_overrides") or {})
        label_set = tuple(str(x) for x in (raw.get("labels") or ()))
        label_map = {str(k): str(v) for k, v in dict(raw.get("label_map") or {}).items()}
        entry = cls(
            name=name, version=str(raw["version"]), artifact_sha256=str(raw["artifact_sha256"]),
            language=str(raw["language"]), roles=roles, load_overrides=overrides,
            overrides_sha256=str(raw["overrides_sha256"]), license=str(raw["license"]),
            attribution_notice=str(raw["attribution_notice"]), label_set=label_set,
            label_map=label_map, artifact_url=str(raw["artifact_url"]),
            model_tree_sha256=str(raw.get("model_tree_sha256") or ""),
        )
        if canonical_overrides_sha256(overrides) != entry.overrides_sha256:
            raise NerModelRefusal(
                OVERRIDES_HASH_MISMATCH,
                f"{name}@{entry.version}: declared load_overrides hash to "
                f"{canonical_overrides_sha256(overrides)}, the pin says {entry.overrides_sha256}",
                name=name, version=entry.version)
        if not entry.is_ner and label_map:
            raise _malformed(f"ner_models entry {name!r} carries no `ner` role but declares "
                             f"a label_map", name)
        if entry.is_ner:
            missing = sorted(set(label_set) - set(label_map))
            unknown = sorted(set(label_map) - set(label_set))
            if not label_set or missing or unknown:
                raise _malformed(
                    f"ner_models entry {name!r}: label_map must name every label of the "
                    f"model's registered labels exactly (missing {missing}, unknown {unknown})",
                    name)
            outside = sorted(v for v in set(label_map.values())
                             if v != DROP and v not in SPACY_PARENT_VOCABULARY
                             and v not in label_set)
            if outside:
                raise _malformed(
                    f"ner_models entry {name!r}: label_map target(s) {outside} are neither in "
                    f"the closed parent vocabulary nor labels the model registers", name)
            to_other = sorted(k for k, v in label_map.items() if v == OTHER_PARENT)
            if to_other:
                raise _malformed(
                    f"ner_models entry {name!r}: label(s) {to_other} target {OTHER_PARENT!r}, "
                    f"the reserved parent no NER model can produce", name)
        return entry

    def provenance(self, spacy_version: str) -> Dict[str, Any]:
        return {
            "name": self.name, "version": self.version,
            "ref": f"{self.name}@{self.version}",
            "artifact_sha256": self.artifact_sha256,
            "artifact_url": self.artifact_url,
            "overrides_sha256": self.overrides_sha256,
            "roles": list(self.roles), "language": self.language,
            "license": self.license, "spacy_version": spacy_version,
        }


@dataclass(frozen=True)
class NerModelSet:
    """The EFFECTIVE model set for one document (domain set, or its genre's override)."""

    models: Tuple[NerModelEntry, ...]
    merge: str
    #: where it came from: "domain" or "genre:<name>"
    source: str = "domain"
    digest: str = ""

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any], source: str = "domain") -> "NerModelSet":
        if not isinstance(raw, Mapping):
            raise _malformed(f"ner_models ({source}) must be a mapping")
        models = tuple(NerModelEntry.from_mapping(m) for m in (raw.get("models") or ()))
        if not models:
            raise _malformed(f"ner_models ({source}) declares no models")
        names = [m.name for m in models]
        if len(set(names)) != len(names):
            raise _malformed(f"ner_models ({source}) declares a model twice: {names}")
        langs = sorted({m.language for m in models})
        for lang in langs:
            syn = [m.name for m in models if m.language == lang and m.is_syntax]
            if len(syn) != 1:
                raise _malformed(f"ner_models ({source}): language {lang!r} needs exactly one "
                                 f"`syntax` model, declares {syn}")
        merge = str(raw.get("merge") or "")
        n_ner = sum(1 for m in models if m.is_ner)
        if n_ner >= 2 and merge not in MERGE_MODES:
            raise _malformed(f"ner_models ({source}): {n_ner} `ner` models need a declared "
                             f"`merge` in {list(MERGE_MODES)}, got {merge!r}")
        if merge and merge not in MERGE_MODES:
            raise _malformed(f"ner_models ({source}): unknown merge {merge!r}")
        body = {"merge": merge, "models": [_entry_body(m) for m in models]}
        return cls(models=models, merge=merge or "vote", source=source,
                   digest=_canonical_sha256(body))

    @property
    def ner_models(self) -> Tuple[NerModelEntry, ...]:
        return tuple(m for m in self.models if m.is_ner)

    def syntax(self, language: Optional[str] = None) -> NerModelEntry:
        for m in self.models:
            if m.is_syntax and (language is None or m.language == language):
                return m
        raise _malformed(f"ner_models ({self.source}) has no syntax model for {language!r}")

    def get(self, name: str) -> NerModelEntry:
        for m in self.models:
            if m.name == name:
                return m
        raise NerModelRefusal(UNDECLARED, f"model {name!r} is not declared in the effective "
                              f"set ({self.source}: {[m.name for m in self.models]})", name=name)

    def provenance(self) -> Dict[str, Any]:
        """The extract JSON's ``provenance.ner_models`` record (§4)."""
        return {
            "source": self.source, "merge": self.merge, "digest": self.digest,
            "models": [m.provenance(_spacy_version()) for m in self.models],
        }


def _entry_body(m: NerModelEntry) -> Dict[str, Any]:
    return {"name": m.name, "version": m.version, "artifact_sha256": m.artifact_sha256,
            "artifact_url": m.artifact_url, "language": m.language, "roles": list(m.roles),
            "load_overrides": dict(m.load_overrides), "overrides_sha256": m.overrides_sha256,
            "label_map": dict(sorted(m.label_map.items()))}


@dataclass(frozen=True)
class NerModelsDeclaration:
    """The artifact's whole block: the domain set plus each genre override."""

    domain: NerModelSet
    by_genre: Mapping[str, NerModelSet] = field(default_factory=dict)
    digest: str = ""

    @classmethod
    def from_block(cls, block: Any) -> "NerModelsDeclaration":
        if not block:
            raise NerModelRefusal(
                MISSING_BLOCK, "the artifact declares no `ner_models` block. There is no in-code "
                "default model: declare the model(s) in the bundle "
                "(schema v6.3.29 `ner_models`) and recompile")
        if not isinstance(block, Mapping):
            raise _malformed(f"`ner_models` must be a mapping, got {type(block).__name__}")
        domain = NerModelSet.from_mapping(block, "domain")
        by_genre = {str(g): NerModelSet.from_mapping(s, f"genre:{g}")
                    for g, s in sorted(dict(block.get("by_genre") or {}).items())}
        digest = _canonical_sha256({"domain": domain.digest,
                                    "by_genre": {g: s.digest for g, s in by_genre.items()}})
        return cls(domain=domain, by_genre=by_genre, digest=digest)

    def effective(self, genre: Optional[str]) -> NerModelSet:
        """The document's set: its bound genre's override (wholesale), else the domain's."""
        if genre and genre in self.by_genre:
            return self.by_genre[genre]
        return self.domain


def declaration_of(bundle: Any) -> NerModelsDeclaration:
    """The bundle's parsed declaration, or a refusal. A direct read: an object that is
    not a v6.3 artifact raises ``AttributeError``. Parsed per call (once per run): a
    cache keyed on the bundle object is how an id()-keyed scorer once went stale."""
    return NerModelsDeclaration.from_block(bundle.ner_models)


# ---------------------------------------------------------------------------
# The active set (bound by the flow runner once per document)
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
            MISSING_BLOCK, "no declared NER model set is bound: spaCy is reached only through "
            "the artifact's `ner_models` declaration (bind it with "
            "kgspin_core.execution.ner_models.bind_model_set)")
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


def syntax_pipeline(view: str = VIEW_FULL, language: Optional[str] = None):
    """The bound set's ``syntax`` model, as ``view``."""
    s = active_model_set()
    return _REGISTRY.view(s.syntax(language), view)


def ner_pipeline(entry: NerModelEntry):
    """A declared ``ner`` entry of the bound set, loaded (full view)."""
    s = active_model_set()
    try:
        declared = s.get(entry.name)
    except NerModelRefusal:
        _record_event(entry, "refused", UNDECLARED, role=ROLE_NER)
        raise
    if declared.key != entry.key:
        _record_event(entry, "refused", UNDECLARED, role=ROLE_NER)
        raise NerModelRefusal(UNDECLARED, f"{entry.name}@{entry.version} differs from the "
                              f"effective set's pin", name=entry.name, version=entry.version)
    return _REGISTRY.view(declared, VIEW_FULL)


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
        "overrides_sha256": entry.overrides_sha256 if entry else None,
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
                if entry.model_tree_sha256:
                    actual = model_tree_sha256(data_dir)
                    if actual != entry.model_tree_sha256:
                        raise NerModelRefusal(
                            ARTIFACT_HASH_MISMATCH, f"{entry.name}@{entry.version}: the installed "
                            f"model directory hashes to {actual}, the pin says "
                            f"model_tree_sha256 {entry.model_tree_sha256}",
                            name=entry.name, version=entry.version)
                if canonical_overrides_sha256(entry.load_overrides) != entry.overrides_sha256:
                    raise NerModelRefusal(OVERRIDES_HASH_MISMATCH,
                                          f"{entry.name}@{entry.version}: load_overrides hash",
                                          name=entry.name, version=entry.version)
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
