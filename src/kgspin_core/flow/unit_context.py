"""UNIT-LOCAL RESUME: a mechanical restriction of a resumed state.

A tuning harness
measures one mutation on ONE UNIT — a fact's evidence sentence(s) and its
endpoint candidates with all their mentions — by running only a declared step
range over a state restricted to that unit. What a unit MEANS (window sizes,
which mentions, the self-reference policy) is the harness's; this module enforces
the SHAPE and nothing else.

THE ENVELOPE (schema ``kgspin.unit_context``, a version in
:data:`UNIT_CONTEXT_VERSIONS`)::

    {"schema": "kgspin.unit_context", "version": "1.0.0",
     "candidates": ["<object_id>", ...],
     "spans": [[start, end], ...],
     "steps": {"from": "<step>", "to": "<step>"},
     "source": "optional free text"}

VALIDATION IS STRUCTURAL AND VERSION-ONLY. Every refusal is a
:class:`UnitContextError` carrying a ``code`` (the table in the ADR). Nothing
here judges whether a window is too wide or whether an endpoint can seat a
predicate.

THE RESTRICTION (:func:`restrict_state`), after load and before the step range:
the kept candidates' mentions are resolved ONCE from a mention index;
``entity_candidate`` keeps the named candidates and every other object leaves
``state.objects``; ``relationship_candidate`` keeps an item only when both
endpoints are kept; every layout sentence no span overlaps is MASKED IN PLACE
(same ``index``, offsets and list length; text blanked same-length; marked
:data:`UNIT_MASKED`) and the chunks are blanked over it through their offset
maps, so a unit run's ``sentence_index`` values are the full run's; any other
wire item carrying a ``sentence_index`` of a masked sentence leaves the wire.
The document text, the layout's other records, ``doc_alias`` and the signal
ledger are untouched.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.execution._anchor_bind import UNIT_MASKED
from kgspin_core.flow.state import FlowState
from kgspin_core.flow.state_export import StateExportError

__all__ = [
    "UNIT_CONTEXT_SCHEMA", "UNIT_CONTEXT_VERSIONS", "UNIT_CONTEXT_MIN_VERSION",
    "UNIT_RESTRICTION_RECORD", "UNIT_MASKED", "UnitContext", "UnitContextError", "load_unit_context",
    "step_range", "restrict_state",
]

UNIT_CONTEXT_SCHEMA = "kgspin.unit_context"
#: the versions this core implements; any other is refused (a newer minor too:
#: core never reads an envelope whose fields it does not know)
UNIT_CONTEXT_VERSIONS = ("1.0.0",)
#: the floor; raising it retires older envelopes by name
UNIT_CONTEXT_MIN_VERSION = "1.0.0"
#: the run-trace note the restriction writes
UNIT_RESTRICTION_RECORD = "unit_restriction"

_REQUIRED = ("schema", "version", "candidates", "spans", "steps")
_OPTIONAL = ("source",)
_STEP_KEYS = ("from", "to")
#: wire kinds the restriction treats by rule (never by the sentence_index filter)
_BY_RULE = ("document", "layout_document", "chunk", "children_by_parent", "doc_alias",
            "entity_candidate", "relationship_candidate")


class UnitContextError(StateExportError):
    """A refused unit envelope (a refused resume); ``code`` names the refusal."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"refusing unit context ({code}): {message}")
        self.code = code


def _version_tuple(v: str) -> Tuple[int, ...]:
    return tuple(int(p) for p in v.split("."))


@dataclass(frozen=True)
class UnitContext:
    """A validated envelope and its stamp."""

    version: str
    candidates: Tuple[str, ...]
    spans: Tuple[Tuple[int, int], ...]
    step_from: str
    step_to: str
    sha256: str
    source: Optional[str] = None

    @property
    def stamp(self) -> Dict[str, str]:
        """The output-header stamp: ``{version, sha256}``."""
        return {"version": self.version, "sha256": self.sha256}


def load_unit_context(unit: Any) -> UnitContext:
    """Read and STRUCTURALLY validate an envelope (a path or a mapping)."""
    if isinstance(unit, (str, Path)):
        try:
            raw = json.loads(Path(unit).read_text())
        except (OSError, ValueError) as exc:
            raise UnitContextError("unit_envelope_malformed",
                                   f"{unit} is not a readable JSON file ({exc})") from None
    else:
        raw = unit
    if not isinstance(raw, Mapping):
        raise UnitContextError("unit_envelope_malformed", "the envelope is not a JSON object")
    missing = [k for k in _REQUIRED if k not in raw]
    if raw.get("schema", UNIT_CONTEXT_SCHEMA) != UNIT_CONTEXT_SCHEMA:
        raise UnitContextError("unit_schema_mismatch",
                               f"schema {raw.get('schema')!r} is not {UNIT_CONTEXT_SCHEMA!r}")
    if missing:
        raise UnitContextError("unit_envelope_malformed", f"required field(s) missing: {missing}")
    unknown = sorted(set(raw) - set(_REQUIRED) - set(_OPTIONAL))
    if unknown:
        raise UnitContextError("unit_unknown_key",
                               f"key(s) {unknown} are not declared by version {raw['version']!r}")
    version = raw["version"]
    if not isinstance(version, str) or version not in UNIT_CONTEXT_VERSIONS:
        try:
            below = _version_tuple(str(version)) < _version_tuple(UNIT_CONTEXT_MIN_VERSION)
        except ValueError:
            below = False
        if below:
            raise UnitContextError(
                "unit_version_below_minimum",
                f"version {version!r} is older than the minimum {UNIT_CONTEXT_MIN_VERSION!r}")
        raise UnitContextError(
            "unit_version_unknown",
            f"version {version!r} is not one this core implements {list(UNIT_CONTEXT_VERSIONS)}")
    cands = raw["candidates"]
    if not isinstance(cands, list) or not all(isinstance(c, str) and c for c in cands):
        raise UnitContextError("unit_envelope_malformed",
                               "`candidates` must be a list of non-empty candidate ids")
    spans = raw["spans"]
    if not isinstance(spans, list):
        raise UnitContextError("unit_envelope_malformed", "`spans` must be a list of [start, end]")
    clean: List[Tuple[int, int]] = []
    for sp in spans:
        if (not isinstance(sp, list) or len(sp) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in sp)
                or not 0 <= sp[0] < sp[1]):
            raise UnitContextError("unit_envelope_malformed",
                                   f"span {sp!r} is not [start, end] with 0 <= start < end")
        clean.append((sp[0], sp[1]))
    steps = raw["steps"]
    if not isinstance(steps, Mapping):
        raise UnitContextError("unit_envelope_malformed", "`steps` must be {from, to}")
    extra = sorted(set(steps) - set(_STEP_KEYS))
    if extra:
        raise UnitContextError("unit_unknown_key", f"`steps` key(s) {extra} are not declared")
    if not all(isinstance(steps.get(k), str) and steps.get(k) for k in _STEP_KEYS):
        raise UnitContextError("unit_envelope_malformed",
                               "`steps.from` and `steps.to` must both name a step")
    source = raw.get("source")
    if source is not None and not isinstance(source, str):
        raise UnitContextError("unit_envelope_malformed", "`source` must be text")
    sha = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode()).hexdigest()
    return UnitContext(version=version, candidates=tuple(cands), spans=tuple(clean),
                       step_from=steps["from"], step_to=steps["to"], sha256=sha,
                       source=source)


def step_range(flow: Any, unit: UnitContext, boundary_at: int) -> Tuple[int, int]:
    """``(start, stop)``: the flow indexes of ``steps.from`` and one past ``steps.to``."""
    names = [s.capability.name for s in flow.steps]

    def _at(name: str) -> int:
        hits = [i for i, n in enumerate(names) if n == name]
        if not hits:
            raise UnitContextError("unit_step_not_in_flow",
                                   f"step {name!r} is not a step of flow {getattr(flow, 'name', '?')!r}")
        if len(hits) > 1:
            raise UnitContextError("unit_step_ambiguous",
                                   f"flow {getattr(flow, 'name', '?')!r} names step {name!r} "
                                   f"{len(hits)} times (indexes {hits})")
        return hits[0]

    start, end = _at(unit.step_from), _at(unit.step_to)
    if start > end:
        raise UnitContextError("unit_step_range_out_of_order",
                               f"`from` {unit.step_from!r} (step {start}) comes after `to` "
                               f"{unit.step_to!r} (step {end}) in the flow")
    if start < boundary_at:
        raise UnitContextError("unit_step_before_boundary",
                               f"`from` {unit.step_from!r} (step {start}) is before the export's "
                               f"boundary (step {boundary_at}, {names[boundary_at]!r}); a state "
                               f"cannot be re-entered earlier than it was taken")
    return start, end + 1


def _sentence_index(item: Any) -> Optional[int]:
    val = item.get("sentence_index") if isinstance(item, Mapping) else getattr(item, "sentence_index", None)
    try:
        return None if val is None or isinstance(val, bool) else int(val)
    except (TypeError, ValueError):
        return None


def _resolved_mentions(state: FlowState, named: Sequence[str]) -> Dict[str, str]:
    """``alias object -> the named candidate it resolves to``: every object the
    STATE has already resolved (``resolves_to``, transitively) onto a named
    candidate. Identity resolution ran before the boundary, so such an object is
    a mention of the named candidate, written as a separate candidate; keeping
    it is reading the state, not judging it."""
    from kgspin_core.flow.spine_bindings import RESOLVES_TO
    want = set(named)
    out: Dict[str, str] = {}
    for oid, obj in state.objects.items():
        if oid in want:
            continue
        seen, to = {oid}, obj.attributes.get(RESOLVES_TO)
        while to is not None and to not in want and to not in seen and to in state.objects:
            seen.add(to)
            to = state.objects[to].attributes.get(RESOLVES_TO)
        if to in want:
            out[oid] = to
    return out


def _mentions(state: FlowState, kept: Sequence[str]) -> Dict[str, List[List[int]]]:
    """Each kept candidate's mentions, resolved ONCE from the document's
    mention index over every candidate's recorded inventory."""
    from kgspin_core.flow.spine_bindings import _candidate_mention_index
    index = _candidate_mention_index(list(state.objects.values()))
    want = set(kept)
    out: Dict[str, List[List[int]]] = {oid: [] for oid in kept}
    for m in index:
        obj = m.meta.get("obj")
        oid = getattr(obj, "object_id", None)
        if oid in want:
            out[oid].append([m.start, m.end])
    return out


def restrict_state(state: FlowState, unit: UnitContext) -> Dict[str, Any]:
    """Restrict ``state`` IN PLACE to the unit; return the record of what was kept."""
    text = state.one("document") if state.has("document") else ""
    for a, b in unit.spans:
        if b > len(text):
            raise UnitContextError("unit_span_outside_document",
                                   f"span [{a}, {b}] ends past the document ({len(text)} characters)")
    absent = [c for c in unit.candidates if c not in state.objects]
    if absent:
        raise UnitContextError("unit_candidate_not_in_state",
                               f"candidate(s) {absent} are not objects of the resumed state")
    named = list(dict.fromkeys(unit.candidates))
    resolved = _resolved_mentions(state, named)
    kept_ids = named + [oid for oid in resolved if oid not in named]
    mentions = _mentions(state, kept_ids)
    counts: Dict[str, Dict[str, int]] = {}

    def _count(kind: str, before: int, after: int) -> None:
        counts[kind] = {"kept": after, "dropped": before - after}

    # sentences: every one a span overlaps stays ACTIVE. Every other one is
    # MASKED IN PLACE : same index, same document offsets,
    # same list length, so a unit run's `sentence_index` values are the full
    # run's; its text is blanked SAME LENGTH (the section-exclusion idiom,
    # execution/_chunk_regions.blank_excluded) and it carries `unit_masked`, so a
    # reader finds nothing in it and a positional walk steps over it
    active: List[int] = []
    masked: set = set()
    if state.has("layout_document"):
        layout = state.one("layout_document")
        sents = list(layout.get("sentences") or ())
        out_sents = []
        for s_ in sents:
            if any(a < int(s_["end"]) and int(s_["start"]) < b for a, b in unit.spans):
                active.append(int(s_["index"]))
                out_sents.append(s_)
            else:
                masked.add(int(s_["index"]))
                out_sents.append({**s_, "text": " " * len(str(s_.get("text", ""))),
                                  UNIT_MASKED: True})
        state.wire["layout_document"] = [{**layout, "sentences": out_sents}]
        counts["layout_document.sentences"] = {"active": len(active), "masked": len(masked)}
    if "chunk" in state.wire and masked:
        blanked = []
        for ch in state.wire["chunk"]:
            text = str(ch["text"])
            hit = [i for i in (ch.get("sentence_indexes") or ()) if i in masked]
            for i, (rel, _doc, length) in zip(ch.get("sentence_indexes") or (),
                                              ch.get("offsets") or ()):
                if i in masked:
                    text = text[:rel] + " " * int(length) + text[rel + int(length):]
            blanked.append({**ch, "text": text, UNIT_MASKED + "_sentences": hit} if hit else ch)
        state.wire["chunk"] = blanked
        counts["chunk"] = {"chunks": len(blanked),
                           "with_masked_sentences": sum(1 for c in blanked if UNIT_MASKED + "_sentences" in c)}
    # candidates: the named ones; every other object leaves the state, so a later
    # birth at the same surface is a fresh candidate, never a resurrected one
    want = set(kept_ids)
    if "entity_candidate" in state.wire:
        before = state.wire["entity_candidate"]
        state.wire["entity_candidate"] = [o for o in before if o.object_id in want]
        _count("entity_candidate", len(before), len(state.wire["entity_candidate"]))
    n_objects = len(state.objects)
    state.objects = {oid: o for oid, o in state.objects.items() if oid in want}
    _count("objects", n_objects, len(state.objects))
    if "relationship_candidate" in state.wire:
        before = state.wire["relationship_candidate"]
        state.wire["relationship_candidate"] = [
            r for r in before if r.get("subject") in want and r.get("object") in want]
        _count("relationship_candidate", len(before), len(state.wire["relationship_candidate"]))
    # any other per-sentence item follows its sentence: an item on a masked one
    # leaves the wire (index unchanged on the ones that stay)
    for kind in sorted(set(state.wire) - set(_BY_RULE)):
        before = state.wire[kind]
        after = [it for it in before if _sentence_index(it) not in masked]
        state.wire[kind] = after
        _count(kind, len(before), len(after))
    return {
        "_record": UNIT_RESTRICTION_RECORD,
        "unit_context": unit.stamp,
        "source": unit.source,
        "candidates": [{"object_id": oid, "mentions": mentions[oid],
                        "resolved_mentions": [{"object_id": a, "mentions": mentions[a]}
                                              for a, to in resolved.items() if to == oid]}
                       for oid in named],
        "spans": [list(sp) for sp in unit.spans],
        "sentences_active": active,
        "counts": counts,
    }
