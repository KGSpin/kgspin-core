"""The STATE EXPORT and ``resume_from_state``.

Why: a first-order ledger replay predicts typing at 99.9% and
0 of 1,140 edge changes: edges cascade through seating and edge formation,
which a replay of the typing WINNER cannot reach. So the engine exports, per
document, the exact state those stages consume, and re-enters there.

THE BOUNDARIES are declared by the registry, not by a step name
(``capabilities.registry.STATE_EXPORT_BOUNDARIES``); the export records which
one it stands at (``boundary.name``):

* ``pretyping`` (D7'; the
  DEFAULT) — the first step whose capability MUTATES ``type_verdict``
  (``observe_type``). The export holds detection, clustering and evidence: every
  detector marker with its ``cast_span``, candidate spans, clusters, variants —
  no settled verdict. ``resume_from_state`` re-executes typing (``observe_type``
  → quorum → identity → seat priors → ``re_observe``) and everything after it,
  so a TYPING lever (evidence-weight cells, type floors) reaches the edges. The
  edge-predicting replay failed its calibration at D7 because every lever it
  tunes acts at or before typing (measured: 877 of 879 missed adds at
  ``typing``).
* ``post_typing`` (D7) — the first step whose capability EMITS
  ``relationship_candidate`` (discovery: ``extract_relationships_trigger`` /
  ``_hmodule``; fan-out: ``bind_relationships``). Typing is settled; a resume
  re-executes seating, edge formation, the sieve, re-observation, admission.

Either way the steps from the boundary on run under the bundle the resume is
handed (the same one, or a candidate). A lever acting BEFORE the boundary
(detection labels, keyword / anchor evidence, aliases' detection effect) is
not re-executed: it is in the export as the base bundle produced it.

WHAT IS EXPORTED (schema ``kgspin.state_export`` ``STATE_EXPORT_VERSION``):

* ``identity`` — the run's doc / bundle / flow / engine identity; the ENGINE
  identity is a digest of ``src/kgspin_core`` and a resume under any other
  engine is REFUSED (no silent cross-version resume). ``identity.normalizer``
  (1.2.0) names the processed text the run extracted: the
  normalizer record's stamp, or ``{"status": "unrecorded"}``. A resume carries
  it forward unchanged and refuses a different record;
* ``boundary`` — the boundary's name (1.1.0), the step index and capability
  the state stands before;
* ``objects`` — every typed object: id, attributes (surface, spans, section,
  aliases …), its marker array (each marker with ``cast_span``), its settled
  verdict at the boundary;
* ``wire`` — every data kind on the wire, item by item, as the seating stage
  receives it (chunks, layout, entity windows; on fan-out the anchor fires
  ``rel_signal`` / ``anchor_window`` and the seat candidates ``span_claim``).
  On discovery flows the trigger step derives its anchor fires INSIDE the step
  from ``layout_document`` + the bundle's anchors, so the export carries those
  inputs and a replay under a candidate bundle re-derives the fires that bundle
  would fire;
* ``signals`` — the mechanism events and run trace so far (later steps read
  earlier events);
* ``mention_lists`` (1.3.0) — the MENTION-level list index: each claimed list's
  ``list_id`` (sentence index, list span, kind) and the member mentions carrying
  it. A co-member edge rides on the WIRE as
  an ordinary ``relationship_candidate`` carrying its ``co_member`` tag
  (``{list_id, decided}``; 1.4.0). A 1.3.0 export carried
  the held instances in a side list, ``co_member_provisional``: it resumes with
  each one put on the wire, tagged undecided. An export OLDER than 1.3.0 carries
  no ``list_id``: it resumes with ``list_id`` ABSENT
  (``mention_lists.status = absent_in_export``) and the collapse decides every
  co-member pair as ``refuse`` — today's behaviour — saying so per instance;
* ``services`` — the run's plain service values (protagonist, doc id) and the
  digests of the ones the caller must hand back (genre, master data).

THE CODEC is a closed, typed JSON encoding: plain JSON for plain values;
``$tuple`` / ``$set`` / ``$fset`` / ``$map`` (non-string keys) / ``$f``
(non-finite floats); ``$dc`` for a kgspin_core dataclass, ``$enum`` for a
kgspin_core enum, ``$obj`` for a reference to a registered object, ``$markers``
for a marker array, ``$id`` / ``$ref`` for a container reached twice (shared
references stay shared). Sets are ordered by their encoded form, so the bytes
are deterministic. Decoding instantiates ONLY ``kgspin_core.*`` classes. A value
of any other type REFUSES the export, naming the type.
"""

from __future__ import annotations

import dataclasses
import enum
import gzip
import hashlib
import importlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from kgspin_core.algebra.markers import MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.capabilities._types import KnobType
from kgspin_core.flow.state import FlowState
from kgspin_core.provenance.models_ran import ModelsRan, carried

__all__ = [
    "STATE_EXPORT_VERSION", "STATE_EXPORT_SCHEMA", "STATE_EXPORT_ENV", "StateExportError",
    "POST_ENTITY_MODEL", "POST_RELATION_MODEL", "checkpoint_writers", "boundary_names",
    "STATE_EXPORT_BOUNDARY_ENV", "PRETYPING", "POST_TYPING", "DEFAULT_BOUNDARY", "boundaries",
    "boundary_index", "export_state", "write_state", "read_state", "rehydrate",
    "resume_from_state", "engine_identity", "checkpoint_writer", "graph_of",
]

STATE_EXPORT_SCHEMA = "kgspin.state_export"
#: 1.1.0 (minor, additive): ``boundary.name`` and the ``pretyping`` boundary
#: 1.2.0 (minor, additive): ``identity.normalizer``
#: 1.3.0 (minor, additive): ``mention_lists`` (the mention-level ``list_id``
#: index) and ``co_member_provisional``
#: 1.4.0 (minor): the ``co_member`` tag rides on the ``relationship_candidate``
#: (additive), and the ``co_member_provisional`` side list is REMOVED. A 1.3.0
#: export resumes
#: with its held records on the wire, tagged undecided.
#: 1.5.0 (minor, additive): the ``post_entity_model`` and
#: ``post_relation_model`` boundaries; ``identity.cut_key`` (engine, document and the
#: digest of the bundle fields read BEFORE the cut — kgspin_core.replay.cache); and
#: ``relation_model_outputs`` (the relation-model memo recorded so far, when the run
#: bound one), which a replay resuming before the relation-model step is served from.
#: 1.6.0 (minor, additive; cut 0): ``entity_model_outputs`` (the
#: chunk-level entity-model memo recorded so far, when the run bound one), which a
#: ``text_delta`` replay is served from (kgspin_core.replay.entity_memo).
#: 1.7.0 (minor, additive): ``models_ran``, the models the steps before the cut used.
STATE_EXPORT_VERSION = "1.7.0"
#: the first version that carries ``list_id`` (``mention_lists``)
LIST_ID_SINCE = (1, 3)
#: the first version whose co-member edges ride on the wire (no side list)
CO_MEMBER_ON_WIRE_SINCE = (1, 4)
#: set to a directory (or ``1`` = beside the ledger) to write the export
STATE_EXPORT_ENV = "KGSPIN_STATE_EXPORT"
#: names the boundary an exporting run writes (``pretyping`` | ``post_typing``)
STATE_EXPORT_BOUNDARY_ENV = "KGSPIN_STATE_EXPORT_BOUNDARY"
PRETYPING = "pretyping"
POST_TYPING = "post_typing"
#: After the last entity-model / relation-model step
POST_ENTITY_MODEL = "post_entity_model"
POST_RELATION_MODEL = "post_relation_model"
#: the boundary written when none is named: the one a typing lever can reach
DEFAULT_BOUNDARY = PRETYPING
#: the data kind whose first producer marks the D7 (post-typing) boundary
BOUNDARY_KIND = "relationship_candidate"
#: The RUN MEMORY: once-per-run sets steps keep as
#: attributes on the FlowState ("this cell was already ledgered"). Not on the
#: wire and not in the signals, so before 1.5.0 a resume after a step that filled
#: one re-emitted its once-per-run events: the graph was the same, the ledger
#: longer (the parity proof's event_index caught it). Carried and restored by
#: name; tests/replay pins that no other FlowState attribute is set by a step.
RUN_MEMORY_ATTRS = ("_family_normalization_said", "_evidence_weight_said",
                    "_seat_prior_said", "_cue_seam_said", "_window_width_said")
#: plain service values carried in the export (others are digested)
_PLAIN_SERVICES = ("main_entity", "main_entity_aliases", "main_entity_identity", "doc_id",
                   "llm_provider", "llm_model", "llm_upstream", "llm_model_slots")
_DIGESTED_SERVICES = ("master_data",)


#: Dataclass fields added AFTER exports of record were written, by qualified class name.
#: An export lacking one decodes it as its declared default (always a ``default_factory``);
#: any OTHER missing field is still a refused, partial export. The suppression record adds the
#: ledger's part 5 (``SignalLedger.suppressions``): an export written before it carried no
#: suppression records, which is exactly what an empty list states.
_ADDITIVE_FIELDS: Dict[str, Tuple[str, ...]] = {
    "kgspin_core.algebra.ledger:SignalLedger": ("suppressions",),
}


class StateExportError(RuntimeError):
    """An export that cannot be written faithfully, or a resume that is refused."""


# ------------------------------------------------------------------ identity

def engine_identity() -> Dict[str, str]:
    """The engine's identity: a sha256 over every ``.py`` under the running
    ``src/kgspin_core`` (path-independent), plus the git sha when there is one."""
    pkg = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    for path in sorted(pkg.rglob("*.py"), key=lambda p: p.relative_to(pkg).as_posix()):
        if "__pycache__" in path.parts:
            continue
        h.update(path.relative_to(pkg).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    try:
        from kgspin_core.provenance.envelope import code_sha
        sha = code_sha()
    except Exception as exc:  # noqa: BLE001 - identity is the digest; the sha is a label
        from kgspin_core.surface.refusal import record_swallow
        record_swallow("flow.state_export.engine_identity.code_sha", exc)
        sha = "unknown"
    return {"engine_src_digest": h.hexdigest(), "engine_sha": sha}


def _flow_identity(flow: Any) -> Dict[str, Any]:
    ident = dict(getattr(flow, "identity", None) or {})
    return {"name": ident.get("name") or getattr(flow, "name", ""),
            "version": ident.get("version", "(unversioned)"),
            "steps": [s.capability.name for s in flow.steps]}


def _bundle_identity(bundle: Any) -> Dict[str, Any]:
    """The bundle's identity AS ITS CALLER STATES IT (``bundle_identity=``):
    the export never reads bundle fields of its own — every bundle read stays
    on the pipeline, where the read-site registry sees it."""
    return dict(bundle) if isinstance(bundle, Mapping) else {"stated": None}


def _digest_json(value: Any) -> Optional[str]:
    if value is None:
        return None
    try:
        blob = json.dumps(value, sort_keys=True, default=repr).encode()
    except Exception as exc:  # noqa: BLE001
        from kgspin_core.surface.refusal import record_swallow
        record_swallow("flow.state_export._digest_json", exc)
        blob = repr(value).encode()
    return hashlib.sha256(blob).hexdigest()


def _genre_digest(genre: Any) -> Optional[str]:
    if genre is None:
        return None
    try:
        from kgspin_core.flow.native_genre import genre_digest
        return genre_digest(genre)
    except Exception as exc:  # noqa: BLE001
        from kgspin_core.surface.refusal import record_swallow
        record_swallow("flow.state_export._genre_digest", exc)
        return None


def boundaries() -> Mapping[str, Tuple[str, str, str]]:
    """The declared boundaries: ``name -> (relation, value, meaning)``."""
    from kgspin_core.capabilities.registry import STATE_EXPORT_BOUNDARIES
    return STATE_EXPORT_BOUNDARIES


def _boundary_name(boundary: Optional[str]) -> str:
    name = (boundary or os.environ.get(STATE_EXPORT_BOUNDARY_ENV, "").strip()
            or DEFAULT_BOUNDARY)
    if name not in boundaries():
        raise StateExportError(
            f"unknown state-export boundary {name!r}; the registry declares "
            f"{sorted(boundaries())}")
    return name


def boundary_index(flow: Any, boundary: str = POST_TYPING) -> int:
    """The index of the first step at the named boundary: the first whose
    capability ``emits`` / ``mutates`` the value the registry declares for it
    (``post_typing``: emits ``relationship_candidate``; ``pretyping``: mutates
    ``type_verdict``)."""
    name = _boundary_name(boundary)
    relation, value, meaning = boundaries()[name]
    if relation == "follows_last":
        # The step AFTER the last one that runs a model of that kind
        from kgspin_core.capabilities.registry import MODEL_CAPABILITIES
        last = [i for i, s in enumerate(flow.steps)
                if s.capability.name in MODEL_CAPABILITIES[value]]
        if last and last[-1] + 1 < len(flow.steps):
            return last[-1] + 1
        raise StateExportError(
            f"flow {getattr(flow, 'name', '?')!r} has no step after a {value} step: "
            f"there is no {name!r} boundary ({meaning}) to re-enter")
    from kgspin_core.capabilities.registry import PRETYPING_VOTE_CAPABILITIES
    for i, step in enumerate(flow.steps):
        cap = step.capability
        if value in (cap.emitted_kinds() if relation == "emits" else cap.mutates):
            return i
        if name == PRETYPING and cap.name in PRETYPING_VOTE_CAPABILITIES:
            return i                   # before the pre-collapse typing votes
    raise StateExportError(
        f"flow {getattr(flow, 'name', '?')!r} has no step that {relation} {value!r}: "
        f"there is no {name!r} boundary ({meaning}) to re-enter")


# ------------------------------------------------------------------ the codec

def _qual(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


#: What each kind of record may name: an object record a TypedObject, `$enum` an enum, `$dc` a dataclass.
_KINDS = {
    "a TypedObject": lambda cls: issubclass(cls, TypedObject),
    "an enum": lambda cls: issubclass(cls, enum.Enum),
    "a dataclass": dataclasses.is_dataclass,
}


def _resolve(qual: str, kind: str) -> type:
    """The class `qual` (`module:qualname`, as `_qual` writes it) names: a class of `kind` (a key of `_KINDS`) defined
    in a kgspin_core module at exactly that name. Anything else, such as a function reached through a module's imports
    or a class of another kind, is refused."""
    mod, _, name = qual.partition(":")
    if not (mod == "kgspin_core" or mod.startswith("kgspin_core.")):
        raise StateExportError(f"refusing to instantiate {qual!r}: not a kgspin_core type")
    if not (all(p.isidentifier() for p in mod.split(".")) and all(p.isidentifier() for p in name.split("."))):
        raise StateExportError(f"refusing to instantiate {qual!r}: not a dotted name of identifiers")
    try:
        obj: Any = importlib.import_module(mod)
    except ImportError as exc:
        raise StateExportError(f"refusing to instantiate {qual!r}: no kgspin_core module {mod!r}") from exc
    for part in name.split("."):
        obj = getattr(obj, part, None)
    if not (isinstance(obj, type) and _qual(obj) == qual):
        raise StateExportError(f"refusing to instantiate {qual!r}: not a class defined in kgspin_core at that name")
    if not _KINDS[kind](obj):
        raise StateExportError(f"refusing to instantiate {qual!r}: not {kind}")
    return obj


class _Encoder:
    def __init__(self, objects: Mapping[str, TypedObject]) -> None:
        self.objects = objects
        self.obj_ids = {id(o): oid for oid, o in objects.items()}
        self.counts: Dict[int, int] = {}
        self.ids: Dict[int, int] = {}
        self.keep: List[Any] = []

    # pass 1: count how often each container is reached
    def count(self, x: Any) -> None:
        stack = [x]
        while stack:
            v = stack.pop()
            if isinstance(v, (str, int, float, bool)) or v is None or isinstance(v, enum.Enum):
                continue
            if id(v) in self.obj_ids or isinstance(v, (TypedObject, MarkerArray)):
                if isinstance(v, MarkerArray):
                    stack.extend(v.all())
                continue
            n = self.counts.get(id(v), 0)
            self.counts[id(v)] = n + 1
            self.keep.append(v)
            if n:
                continue
            if isinstance(v, dict):
                stack.extend(v.keys()); stack.extend(v.values())
            elif isinstance(v, (list, tuple, set, frozenset)):
                stack.extend(v)
            elif dataclasses.is_dataclass(v) and not isinstance(v, type):
                stack.extend(getattr(v, f.name) for f in dataclasses.fields(v))

    def enc(self, v: Any, top_object: Any = None) -> Any:
        if v is None or isinstance(v, (bool, str)):
            return v
        if isinstance(v, int) and not isinstance(v, bool):
            if isinstance(v, enum.Enum):
                return {"$enum": _qual(type(v)), "name": v.name}
            return int(v)
        if isinstance(v, float):
            if math.isfinite(v):
                return v
            return {"$f": "nan" if math.isnan(v) else ("inf" if v > 0 else "-inf")}
        if isinstance(v, enum.Enum):
            return {"$enum": _qual(type(v)), "name": v.name}
        if isinstance(v, TypedObject) and v is not top_object:
            oid = self.obj_ids.get(id(v))
            if oid is not None:
                return {"$obj": oid}
        if isinstance(v, MarkerArray):
            return {"$markers": [self.enc(m) for m in v.all()], **({"refused": v.refused} if v.refused else {})}
        shared = self.counts.get(id(v), 0) > 1
        if shared:
            if id(v) in self.ids:
                return {"$ref": self.ids[id(v)]}
            self.ids[id(v)] = len(self.ids) + 1
        body = self._enc_container(v)
        if shared:
            return {"$id": self.ids[id(v)], "v": body}
        return body

    def _enc_container(self, v: Any) -> Any:
        if isinstance(v, list):
            return [self.enc(x) for x in v]
        if type(v) is tuple:
            return {"$tuple": [self.enc(x) for x in v]}
        if isinstance(v, (set, frozenset)):
            items = sorted((self.enc(x) for x in v), key=lambda e: json.dumps(e, sort_keys=True))
            return {"$fset" if isinstance(v, frozenset) else "$set": items}
        if isinstance(v, dict):
            if all(isinstance(k, str) and not k.startswith("$") for k in v):
                return {k: self.enc(x) for k, x in v.items()}
            return {"$map": [[self.enc(k), self.enc(x)] for k, x in v.items()]}
        if dataclasses.is_dataclass(v) and not isinstance(v, type):
            return {"$dc": _qual(type(v)),
                    "f": {f.name: self.enc(getattr(v, f.name)) for f in dataclasses.fields(v)}}
        raise StateExportError(
            f"the state holds a {type(v).__module__}.{type(v).__qualname__}, which the "
            f"state-export codec cannot encode faithfully; refusing to write a partial export")


class _Decoder:
    def __init__(self, objects: Dict[str, TypedObject]) -> None:
        self.objects = objects
        self.shared: Dict[int, Any] = {}

    def dec(self, e: Any) -> Any:
        if e is None or isinstance(e, (bool, int, float, str)):
            return e
        if isinstance(e, list):
            return [self.dec(x) for x in e]
        if "$ref" in e and len(e) == 1:
            return self.shared[e["$ref"]]
        if "$id" in e and "v" in e and len(e) == 2:
            return self._dec_shared(e["$id"], e["v"])
        return self._dec_body(e)

    def _dec_shared(self, sid: int, body: Any) -> Any:
        # containers are registered BEFORE their contents decode, so a cycle
        # or a later reference resolves to the same object
        if isinstance(body, list):
            out: Any = []
            self.shared[sid] = out
            out.extend(self.dec(x) for x in body)
            return out
        if isinstance(body, dict) and not any(k.startswith("$") for k in body):
            out = {}
            self.shared[sid] = out
            for k, x in body.items():
                out[k] = self.dec(x)
            return out
        if isinstance(body, dict) and "$map" in body:
            out = {}
            self.shared[sid] = out
            for k, x in body["$map"]:
                out[self.dec(k)] = self.dec(x)
            return out
        val = self._dec_body(body)
        self.shared[sid] = val
        return val

    def _dec_body(self, e: Mapping[str, Any]) -> Any:
        if "$f" in e:
            return float(e["$f"])
        if "$enum" in e:
            return getattr(_resolve(e["$enum"], "an enum"), e["name"])
        if "$obj" in e:
            return self.objects[e["$obj"]]
        if "$markers" in e:
            arr = MarkerArray()
            arr._markers = [self.dec(m) for m in e["$markers"]]  # ids kept as exported
            for type_name, reason in (e.get("refused") or {}).items():
                arr.refuse(type_name, reason)
            return arr
        if "$tuple" in e:
            return tuple(self.dec(x) for x in e["$tuple"])
        if "$set" in e:
            return {self.dec(x) for x in e["$set"]}
        if "$fset" in e:
            return frozenset(self.dec(x) for x in e["$fset"])
        if "$map" in e:
            return {self.dec(k): self.dec(x) for k, x in e["$map"]}
        if "$dc" in e:
            cls = _resolve(e["$dc"], "a dataclass")
            fields = {k: self.dec(x) for k, x in e["f"].items()}
            init = {f.name for f in dataclasses.fields(cls) if f.init}
            obj = cls.__new__(cls)
            for name, val in fields.items():
                object.__setattr__(obj, name, val)
            missing = init - set(fields)
            for name in _ADDITIVE_FIELDS.get(e["$dc"], ()):
                if name in missing:           # an export written before the field existed
                    fld = next(f for f in dataclasses.fields(cls) if f.name == name)
                    object.__setattr__(obj, name, fld.default_factory())  # type: ignore[misc]
                    missing.discard(name)
            if missing:
                raise StateExportError(f"{e['$dc']} export lacks field(s) {sorted(missing)}")
            return obj
        return {k: self.dec(x) for k, x in e.items()}


# ------------------------------------------------------------------ export

def export_state(state: FlowState, flow: Any, step_index: int, *,
                 bundle_identity: Optional[Mapping[str, Any]] = None,
                 services: Optional[Mapping[str, Any]] = None,
                 doc: Optional[Mapping[str, Any]] = None,
                 boundary: str = POST_TYPING,
                 cut_key: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The state as it stands BEFORE ``flow.steps[step_index]`` runs, encoded.
    ``boundary`` names the declared boundary ``step_index`` stands at."""
    name = _boundary_name(boundary)
    relation, value, _meaning = boundaries()[name]
    services = dict(services or {})
    enc = _Encoder(state.objects)
    enc.count(state.wire)
    enc.count(state.signals)
    for o in state.objects.values():
        enc.count(o.attributes)
        enc.count(o.markers)
        enc.count(o.verdict)
    objects = {}
    for oid, o in state.objects.items():
        objects[oid] = {"attributes": enc.enc(o.attributes), "markers": enc.enc(o.markers),
                        "verdict": enc.enc(o.verdict),
                        "type": _qual(type(o))}
    wire = {kind: enc.enc(items) for kind, items in state.wire.items()}
    signals = enc.enc(state.signals)
    step = flow.steps[step_index]
    from kgspin_core.replay.entity_memo import ENTITY_MODEL_MEMO
    from kgspin_core.replay.relation_memo import RELATION_MODEL_MEMO
    memo = services.get(RELATION_MODEL_MEMO)
    ememo = services.get(ENTITY_MODEL_MEMO)
    out = {
        "schema": STATE_EXPORT_SCHEMA,
        "version": STATE_EXPORT_VERSION,
        "identity": {
            "doc": dict(doc or {}),
            "bundle": _bundle_identity(bundle_identity) if bundle_identity is not None else None,
            "flow": _flow_identity(flow),
            "engine": engine_identity(),
            "normalizer": _normalizer_of(state),
        },
        "boundary": {"name": name, "step_index": step_index, "capability": step.capability.name,
                     "rule": (f"step after the last running a {value}" if relation == "follows_last"
                              else f"first step {'emitting' if relation == 'emits' else 'mutating'} "
                                   f"{value!r}")},
        "services": {
            "plain": {k: services.get(k) for k in _PLAIN_SERVICES if k in services},
            "digests": {"genre": _genre_digest(services.get("genre")),
                        **{k: _digest_json(services.get(k)) for k in _DIGESTED_SERVICES}},
            # The master this state was computed under — the snapshot
            # id and the stoplist sha256 (None = none). An export WITHOUT this block was
            # written before the master axis existed: its master is UNRECORDED, and a
            # replay may resume from it only before the first master read.
            "master": _cache_master_identity(services),
        },
        "objects": objects,
        "wire": wire,
        "signals": signals,
        "mention_lists": json.loads(json.dumps(state.mention_lists or {})),
        # dropped-label vote: carried only when collected, so every export without label votes is unchanged
        **({"model_label_spans": json.loads(json.dumps(state.model_label_spans))}
           if state.model_label_spans else {}),
        # the votes on parts of compound names, which the readings are chosen on: carried only when there are any
        **({"part_votes": json.loads(json.dumps(state.part_votes))} if state.part_votes else {}),
        "models_ran": json.loads(json.dumps(state.models_ran.records)),
    }
    memory = {name: getattr(state, name) for name in RUN_MEMORY_ATTRS
              if getattr(state, name, None) is not None}
    if memory:
        out["run_memory"] = _Encoder(state.objects).enc(memory)
    if cut_key is not None:
        out["identity"]["cut_key"] = dict(cut_key)
    if memo is not None:
        out["relation_model_outputs"] = memo.to_json()
    if ememo is not None:
        out["entity_model_outputs"] = ememo.to_json()
    return out


def _cache_master_identity(services: Mapping[str, Any]) -> Dict[str, Optional[str]]:
    from kgspin_core.replay.cache import master_identity
    return master_identity(services)


def _normalizer_of(state: FlowState) -> Dict[str, Any]:
    from kgspin_core.provenance.normalizer_record import unrecorded
    return dict(getattr(state, "normalizer_stamp", None) or unrecorded())


def write_state(doc: Mapping[str, Any], path: Path) -> Path:
    """Deterministic bytes: sorted keys off (order is meaningful), gzip mtime 0."""
    path = Path(path)
    blob = json.dumps(doc, allow_nan=False, separators=(",", ":")).encode()
    with open(path, "wb") as fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
            gz.write(blob)
    return path


def read_state(path: Path) -> Dict[str, Any]:
    with gzip.open(path, "rb") as fh:
        return json.loads(fh.read())


def boundary_names(spec: Optional[str] = None) -> List[str]:
    """The boundaries an exporting run writes: ``spec`` (or
    ``KGSPIN_STATE_EXPORT_BOUNDARY``) is one name or a comma-separated list
    (several cuts from one run); absent = :data:`DEFAULT_BOUNDARY`."""
    raw = spec if spec is not None else os.environ.get(STATE_EXPORT_BOUNDARY_ENV, "")
    names = [n.strip() for n in str(raw or "").split(",") if n.strip()] or [DEFAULT_BOUNDARY]
    return [_boundary_name(n) for n in names]


def _cut_key(flow: Any, at: int, bundle_data: Optional[Mapping[str, Any]],
             field_map: Optional[Mapping[str, Any]], doc: Mapping[str, Any],
             master: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """``identity.cut_key`` when the caller handed the compiled bundle (and the
    field -> step map, else the repository's); ``{"status": ...}`` when the map
    cannot be read — a cut with no key is still a resumable state, never a
    silently keyed one."""
    if bundle_data is None:
        return None
    from kgspin_core.replay import cache as _cache, fields as _fields
    try:
        fmap = field_map if field_map is not None else _fields.load_field_step_map()
    except _fields.FieldMapUnavailable as exc:
        return {"status": "unkeyed", "reason": str(exc)}
    key = _cache.cut_key(engine_src_digest=engine_identity()["engine_src_digest"],
                         doc_digest=(doc or {}).get("doc_digest"), compiled=bundle_data,
                         flow_steps=[s.capability.name for s in flow.steps], cut_index=at,
                         fmap=fmap, master=master)
    # The surface layer runs before every boundary and reads the whole linguistic pack (list_introducers and
    # corporate_legal_forms included), so every cut is keyed by it. The per-predicate cue folds
    # are bundle fields: the field-step map places `relationships.<REL>.cue_fold` at the anchor-scan step, so they key
    # exactly the cuts after it.
    from kgspin_core.flow.list_fields import surface_pack_source
    vocab = surface_pack_source(bundle_data)
    # Every cut is keyed by the parser too, and by the models of the steps before it.
    key.update(syntax_model=(getattr(flow, "dependencies", None) or {}).get("syntax_model"),
               models=[[s.capability.name, name, s.knobs[name]] for s in flow.steps[:at]
                       for name, spec in s.capability.knobs.items()
                       if name in s.knobs and spec.type in (KnobType.MODEL, KnobType.MODELS_BY_FAMILY)])
    key.update(surface_pack_digest=hashlib.sha256(json.dumps(
                   vocab, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest())
    return key


def checkpoint_writer(path: Path, flow: Any, *, bundle_identity: Mapping[str, Any],
                      services: Mapping[str, Any], doc: Mapping[str, Any],
                      boundary: Optional[str] = None,
                      bundle_data: Optional[Mapping[str, Any]] = None,
                      field_map: Optional[Mapping[str, Any]] = None):
    """An ``Executor.run(checkpoint=...)`` callable that writes the export at the
    boundary and does nothing at any other step. ``boundary`` names it; absent,
    ``KGSPIN_STATE_EXPORT_BOUNDARY`` does, else :data:`DEFAULT_BOUNDARY`.
    ``bundle_data`` (the compiled bundle) keys the export by the
    values of the fields read before the boundary (``identity.cut_key``)."""
    return checkpoint_writers({boundary_names(boundary)[0]: Path(path)}, flow,
                              bundle_identity=bundle_identity, services=services, doc=doc,
                              bundle_data=bundle_data, field_map=field_map)


def checkpoint_writers(paths: Mapping[str, Path], flow: Any, *, bundle_identity: Mapping[str, Any],
                       services: Mapping[str, Any], doc: Mapping[str, Any],
                       bundle_data: Optional[Mapping[str, Any]] = None,
                       field_map: Optional[Mapping[str, Any]] = None):
    """One checkpoint writing an export at EACH named boundary (the
    cuts of one run). ``paths`` maps boundary name -> file."""
    at = {name: boundary_index(flow, _boundary_name(name)) for name in paths}
    done: List[Path] = []

    def checkpoint(state: FlowState, step: Any, ctx: Any) -> None:  # noqa: ARG001 — Executor.run calls checkpoint(state, step, ctx)
        for name, i in at.items():
            target = Path(paths[name])
            if step.index == flow.steps[i].index and target not in done:
                # services: the run's own (the relation-model memo recorded so far)
                svc = dict(services)
                live = getattr(ctx, "services", None) or {}
                from kgspin_core.replay.entity_memo import ENTITY_MODEL_MEMO
                from kgspin_core.replay.relation_memo import RELATION_MODEL_MEMO
                for _memo_name in (RELATION_MODEL_MEMO, ENTITY_MODEL_MEMO):
                    if _memo_name in live:
                        svc[_memo_name] = live[_memo_name]
                done.append(write_state(export_state(
                    state, flow, i, bundle_identity=bundle_identity, services=svc, doc=doc,
                    boundary=name, cut_key=_cut_key(flow, i, bundle_data, field_map, doc,
                                                    master=_cache_master_identity(svc))), target))
    checkpoint.written = done  # type: ignore[attr-defined]
    checkpoint.boundary = ",".join(paths)  # type: ignore[attr-defined]
    checkpoint.boundaries = dict(at)  # type: ignore[attr-defined]
    return checkpoint


# ------------------------------------------------------------------ resume

def _version_tuple(version: Any) -> Tuple[int, int]:
    parts = str(version or "").split(".")
    try:
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except ValueError:
        return (0, 0)


def rehydrate(doc: Mapping[str, Any]) -> FlowState:
    """A FlowState equal to the exported one (objects shared by reference)."""
    if doc.get("schema") != STATE_EXPORT_SCHEMA:
        raise StateExportError(f"not a state export: schema {doc.get('schema')!r}")
    if str(doc.get("version", "")).split(".")[0] != STATE_EXPORT_VERSION.split(".")[0]:
        raise StateExportError(
            f"state export version {doc.get('version')!r} is not readable by "
            f"{STATE_EXPORT_VERSION!r} (major version differs)")
    objects: Dict[str, TypedObject] = {}
    for oid, rec in doc["objects"].items():
        cls = _resolve(rec.get("type") or _qual(TypedObject), "a TypedObject")
        objects[oid] = cls(object_id=oid)
    dec = _Decoder(objects)
    for oid, rec in doc["objects"].items():
        o = objects[oid]
        o.attributes = dec.dec(rec["attributes"])
        o.markers = dec.dec(rec["markers"])
        o.verdict = dec.dec(rec["verdict"])
    state = FlowState()
    state.objects = objects
    state.wire = {kind: dec.dec(items) for kind, items in doc["wire"].items()}
    state.signals = dec.dec(doc["signals"])
    # 1.3.0 (additive): the mention-level list_id index. An older export carries
    # no list_id: it resumes with the index marked ABSENT, and the collapse
    # decides every co-member pair as `refuse`.
    if doc.get("model_label_spans"):
        state.model_label_spans = [dict(r) for r in doc["model_label_spans"]]
    state.part_votes = [dict(r) for r in doc.get("part_votes") or ()]
    state.models_ran = ModelsRan(carried(doc.get("models_ran") or ()))
    if _version_tuple(doc.get("version")) >= LIST_ID_SINCE and "mention_lists" in doc:
        state.mention_lists = dict(doc.get("mention_lists") or {})
    else:
        from kgspin_core.execution._co_member import LIST_ID_ABSENT_IN_EXPORT, new_index
        state.mention_lists = new_index(LIST_ID_ABSENT_IN_EXPORT)
    # 1.3.0 ONLY: the co-member instances a proposer HELD off the wire. The resume
    # puts them where they always belonged — on the wire, tagged
    # undecided — so the resumed steps judge them as edges and the collapse (or
    # admit) decides them exactly as a 1.4.0 run would.
    if _version_tuple(doc.get("version")) < CO_MEMBER_ON_WIRE_SINCE:
        held = list(dec.dec(doc.get("co_member_provisional") or []))
        if held:
            from kgspin_core.execution._co_member import candidate_from_held
            state.wire.setdefault(BOUNDARY_KIND, []).extend(
                candidate_from_held(rec) for rec in held)
    # 1.5.0: the once-per-run sets the steps before the cut filled
    for name, value in (dec.dec(doc.get("run_memory")) or {}).items():
        if name in RUN_MEMORY_ATTRS:
            setattr(state, name, value)
    # The resumed run's counter continues past the export's highest seq
    # (``SignalLedger.sequencing``, entered by the executor) — never a rebind of a
    # process-global counter.
    return state


def _calibrator_for(bundle: Any) -> Any:
    from kgspin_core.algebra import Calibrator
    weights = {name: spec.evidence_weights for name, spec in bundle.ontology.items()
               if spec.evidence_weights}
    type_paths = {name: spec.key_path for name, spec in bundle.ontology.items()}
    return Calibrator(weights, type_paths=type_paths)


def resume_from_state(state: Any, bundle: Any, flow: Any, *,
                      services: Optional[Mapping[str, Any]] = None,
                      bundle_identity: Optional[Mapping[str, Any]] = None,
                      bindings: Any = None, log_level: Any = None,
                      allow_engine_change: bool = False,
                      boundary: Optional[str] = None,
                      oracle_typing: Any = None,
                      unit_context: Any = None,
                      normalizer_record: Any = None) -> FlowState:
    """Re-execute every step from the export's boundary on: at ``pretyping``
    typing → seating → edge formation → admission; at ``post_typing`` seating
    → edge formation → admission.

    ``state`` is an export (mapping) or a path to one. ``bundle`` may differ
    from the exported run's (the replay's point); the ENGINE may not — a state
    exported by another engine is REFUSED unless ``allow_engine_change`` (a
    named, deliberate cross-version experiment). The flow must be the exported
    flow (same name, version and steps). ``services`` supplies the run's
    non-plain services (``genre``, ``master_data``); their digests are checked
    against the export's. ``boundary``, when given, must be the boundary the
    export stands at (a state cannot be re-entered EARLIER than it was taken).
    ``oracle_typing``
    is an oracle file (path or mapping, :mod:`kgspin_core.flow.oracle_typing`):
    the entity verdicts it names are SUPPLIED instead of re-executed — typing
    skips every oracle-held candidate — and everything after typing runs
    unchanged. Valid only at the ``pretyping`` boundary; a document the file
    does not name runs its typing deterministically (recorded). The returned
    state's ``oracle_typing_header`` carries ``typing_source`` and the oracle's
    sha256 for the ledger header.
    ``unit_context`` (D13)
    is a ``kgspin.unit_context`` envelope (path or mapping,
    :mod:`kgspin_core.flow.unit_context`): after load (and after any oracle
    typing) the state is restricted to the unit's candidates and the sentences
    its spans cover, and only the declared step range runs. The envelope is
    validated structurally and refused by name; the returned state's
    ``unit_context_header`` carries ``{version, sha256}`` and the restriction
    record. Absent, the resume is exactly the resume it was.
    ``normalizer_record``
    is optional: the resume always carries the export's ``identity.normalizer``
    forward unchanged (an export older than 1.2.0 reads as unrecorded) on the
    returned state's ``normalizer_stamp``; a record handed here must be the
    export's, else ``NormalizerRecordRefused`` (``normalizer_resume_mismatch``).
    Returns the final FlowState (``graph_of`` reads it).
    """
    doc = read_state(state) if isinstance(state, (str, Path)) else state
    # a 1.0.0 export carries no name: it was taken at D7, the only boundary then
    exported_at = (doc.get("boundary") or {}).get("name") or POST_TYPING
    if boundary is not None and _boundary_name(boundary) != exported_at:
        raise StateExportError(
            f"refusing to resume at boundary {boundary!r}: the state was exported at "
            f"{exported_at!r}; re-export the run at {boundary!r}")
    oracle = None
    if oracle_typing is not None:
        from kgspin_core.flow import oracle_typing as OT
        if exported_at != PRETYPING:
            raise StateExportError(
                f"refusing oracle typing: the state was exported at {exported_at!r}, where "
                f"typing has already settled; oracle verdicts replace typing only at the "
                f"{PRETYPING!r} boundary (re-export the run at {PRETYPING!r})")
        try:
            oracle = OT.load_oracle_typing(oracle_typing)
        except OT.OracleTypingError as exc:
            raise StateExportError(f"refusing oracle typing: {exc}") from None
    from kgspin_core.provenance.normalizer_record import carry_on_resume
    normalizer = carry_on_resume((doc.get("identity") or {}).get("normalizer"),
                                 normalizer_record)
    unit = None
    if unit_context is not None:
        from kgspin_core.flow import unit_context as UC
        unit = UC.load_unit_context(unit_context)
    ident = doc.get("identity") or {}
    here = engine_identity()
    then = ident.get("engine") or {}
    if then.get("engine_src_digest") != here["engine_src_digest"] and not allow_engine_change:
        raise StateExportError(
            f"refusing to resume: the state was exported by engine "
            f"{then.get('engine_sha')} (src {str(then.get('engine_src_digest'))[:12]}) and this "
            f"is engine {here['engine_sha']} (src {here['engine_src_digest'][:12]}). A resume "
            f"under another engine is not the run the export describes")
    fl = _flow_identity(flow)
    if [fl["name"], fl["version"], fl["steps"]] != [ident["flow"]["name"], ident["flow"]["version"],
                                                     ident["flow"]["steps"]]:
        raise StateExportError(
            f"refusing to resume: the export is of flow {ident['flow']['name']}@"
            f"{ident['flow']['version']}, not {fl['name']}@{fl['version']} (or its steps differ)")
    at = int(doc["boundary"]["step_index"])
    if flow.steps[at].capability.name != doc["boundary"]["capability"]:
        raise StateExportError("refusing to resume: the boundary step does not match the flow")
    services = dict(services or {})
    want = (doc.get("services") or {}).get("digests") or {}
    got_genre = _genre_digest(services.get("genre"))
    if want.get("genre") and got_genre != want["genre"]:
        raise StateExportError(
            f"refusing to resume: genre digest {got_genre} differs from the export's {want['genre']}")
    for k in _DIGESTED_SERVICES:
        if want.get(k) and _digest_json(services.get(k)) != want[k]:
            raise StateExportError(f"refusing to resume: service {k!r} differs from the export's")
    run_services = {**((doc.get("services") or {}).get("plain") or {}), **services,
                    "bundle": bundle, "calibrator": services.get("calibrator") or _calibrator_for(bundle)}
    st = rehydrate(doc)
    st.normalizer_stamp = normalizer  # type: ignore[attr-defined]
    if st.wire.get("children_by_parent"):
        st.wire["children_by_parent"] = [bundle.ontology.eligibility]
    # The restriction runs BEFORE oracle
    # typing, so an oracle may birth an endpoint the envelope does not name; its
    # births land only in the unit's active sentences (masked ones are skipped)
    stop = None
    unit_header = None
    if unit is not None:
        start, stop = UC.step_range(flow, unit, at)
        names = [s.capability.name for s in flow.steps]
        _t = time.perf_counter()
        unit_header = UC.restrict_state(st, unit)
        unit_timing = {"restriction_s": time.perf_counter() - _t}
        unit_header["steps_run"] = names[start:stop]
        unit_header["steps_skipped"] = names[at:start] + names[stop:]
        at = start
    oracle_header = None
    if oracle is not None:
        try:
            oracle_header = OT.apply_oracle_typing(
                st, oracle, doc_identity=ident.get("doc") or {},
                type_names=sorted(n for n, _spec in bundle.ontology.items()))
        except OT.OracleTypingError as exc:
            raise StateExportError(f"refusing oracle typing: {exc}") from None
    if bindings is None:
        from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
        from kgspin_core.flow.spine_bindings import SPINE_BINDINGS
        bindings = ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)
    from kgspin_core.flow.executor import Executor
    st.record({"_record": "resume_from_state", "boundary": doc["boundary"],
               "bundle": _bundle_identity(bundle_identity), "exported_bundle": ident.get("bundle"),
               **({"typing_source": oracle_header["typing_source"],
                   "oracle_typing": oracle_header["oracle_typing"]} if oracle_header else {}),
               **({"unit_context": unit.stamp} if unit is not None else {})})
    if unit_header is not None:
        st.record(unit_header)
    _t = time.perf_counter()
    out = Executor(bindings).resume(flow, st, start_at=at, services=run_services,
                                    log_level=log_level,
                                    **({"stop_at": stop} if unit is not None else {}))
    out.normalizer_stamp = normalizer  # type: ignore[attr-defined]
    if oracle_header is not None:
        out.oracle_typing_header = oracle_header  # type: ignore[attr-defined]
    if unit_header is not None:
        out.unit_context_header = unit_header  # type: ignore[attr-defined]
        unit_timing["step_range_s"] = time.perf_counter() - _t
        out.unit_timing = unit_timing  # type: ignore[attr-defined]
    return out


def graph_of(state: FlowState) -> Dict[str, Any]:
    """The graph exactly as ``scripts/spec/run_extract.py`` writes it into
    ``-output.json`` (``admitted_entities`` + ``relationships``)."""
    from kgspin_core.flow.document_names import aliases_of, shown

    aliases = aliases_of(state.get("entity_candidate"))
    return {
        "admitted_entities": [
            {**shown(o), "span": o.attributes.get("span"),
             "verdict": o.verdict.state_label if o.verdict else None,
             **({"aliases": aliases[o.object_id]} if o.object_id in aliases else {}),
             **({"evidence_offsets": o.attributes["evidence_offsets"]}
                if o.attributes.get("evidence_offsets") else {}),
             **({"rule_provenance": o.attributes["rule_provenance"]}
                if o.attributes.get("rule_provenance") else {}),
             **{k: o.attributes[k] for k in ("decision", "decision_payload")
                if o.attributes.get(k)}}
            for o in state.get("admitted_entity")
        ],
        "relationships": state.get("admitted_relationship"),
    }
