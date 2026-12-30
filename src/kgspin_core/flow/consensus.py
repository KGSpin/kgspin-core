"""The agentic consensus pattern's deterministic core.

N full shots → **merge** → **keep** (agreement ≥ k) → a judge on the disputed edges. This module is the part with no
LLM in it: the ``consensus:`` block's validation (the compiler and the step share it), the merge, the keep and the
evidence pooling. Every function here is a pure function of its inputs, iterated in shot → chunk → reply order, so
given the same shot outputs the merge is byte-identical (the replay test).

The YAML surface (N is configurable in the pipeline YAML):

    consensus:
      shot_groups:                      # one or more; deeper / multiple is a YAML edit
        - {n: 3, model_slot: primary, profile: main_inline}
      keep_if_agreement_at_least: 2
      judge:                            # {enabled: false} writes nothing more
        {enabled: true, task: grade, model_slot: primary, applies_to: disputed, keep_verdicts: [],
         evidence_max_sentences: 5, evidence_sentence_max_chars: 400, evidence_max_chars: 2000}
      max_parallel: 3

Every key of it is written; nothing fills one in.

A ``model_slot`` is a NAME bound at run time, never a model id.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.execution._agentic_helpers import relation_evidence_assertion

__all__ = ["ConsensusError", "ShotGroup", "Judge", "ConsensusConfig", "parse_consensus", "MergedEdge",
           "MergedEntity", "Merge", "merge_shots", "pool_evidence", "pool_composition", "POOL_ROLES",
           "parse_verdict"]

#: A slot name is a bare identifier. Anything with ``/``, ``:`` or ``.`` in it is a
#: model id (``vendor/model``, ``provider:model``), which never goes in a flow file.
_SLOT_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_GROUP_KEYS = {"n", "model_slot", "profile", "toggles"}
_JUDGE_KEYS = {"enabled", "task", "model_slot", "applies_to", "keep_verdicts",
               "evidence_max_sentences", "evidence_sentence_max_chars", "evidence_max_chars"}
_TOP_KEYS = {"shot_groups", "keep_if_agreement_at_least", "judge", "max_parallel"}
_APPLIES_TO = ("disputed",)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


class ConsensusError(ValueError):
    """The ``consensus:`` block is not valid; the message names what and why."""


@dataclass(frozen=True)
class ShotGroup:
    n: int
    model_slot: str
    profile: Optional[str] = None
    toggles: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Judge:
    """The judge's settings, as the flow writes them. A judge that is off has none."""
    enabled: bool
    task: str = ""
    model_slot: str = ""
    applies_to: str = ""
    keep_verdicts: Tuple[str, ...] = ()      # empty = the template's first (affirmative) verdict
    evidence_max_sentences: int = 0
    evidence_sentence_max_chars: int = 0
    evidence_max_chars: int = 0


@dataclass(frozen=True)
class ConsensusConfig:
    groups: Tuple[ShotGroup, ...]
    k: int
    judge: Judge
    max_parallel: int

    @property
    def total_shots(self) -> int:
        return sum(g.n for g in self.groups)

    @property
    def slots(self) -> Tuple[str, ...]:
        """Every model slot the block names, each once, in declaration order."""
        names = [g.model_slot for g in self.groups] + ([self.judge.model_slot] if self.judge.enabled else [])
        return tuple(dict.fromkeys(names))


def _int(value: Any, what: str, minimum: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ConsensusError(f"{what} must be an integer >= {minimum}, got {value!r}")
    return value


def _written(block: Mapping[str, Any], keys: Sequence[str], where: str) -> None:
    """Refuse a block that leaves one of its settings out: nothing fills it in."""
    if left := [k for k in keys if block.get(k) is None]:
        raise ConsensusError(f"{where} does not write {', '.join(left)}: every setting the engine reads is written in "
                             f"the flow")


def _slot(value: Any, what: str) -> str:
    if not isinstance(value, str) or not _SLOT_RE.match(value):
        raise ConsensusError(
            f"{what} {value!r} is not a slot NAME (a bare identifier such as primary). A model id never "
            f"goes in a flow file: the slot is bound to a model at run time")
    return value


def _judge(raw: Mapping[str, Any]) -> Judge:
    where = "consensus.judge"
    _written(raw, sorted(_JUDGE_KEYS), where)
    if raw["applies_to"] not in _APPLIES_TO:
        raise ConsensusError(f"{where}.applies_to must be one of {list(_APPLIES_TO)}, got {raw['applies_to']!r}")
    keep = raw["keep_verdicts"]
    if not isinstance(keep, (list, tuple)) or not all(isinstance(v, str) and v for v in keep):
        raise ConsensusError(f"{where}.keep_verdicts must be a list of verdict tokens")
    return Judge(enabled=True, task=str(raw["task"]), model_slot=_slot(raw["model_slot"], f"{where}.model_slot"),
                 applies_to=raw["applies_to"], keep_verdicts=tuple(keep),
                 **{name: _int(raw[name], f"{where}.{name}", low) for name, low in (
                     ("evidence_max_sentences", 1), ("evidence_sentence_max_chars", 20), ("evidence_max_chars", 20))})


def parse_consensus(block: Any) -> ConsensusConfig:
    """Validate the ``consensus:`` block; REFUSE (:class:`ConsensusError`) by name."""
    if not isinstance(block, Mapping):
        raise ConsensusError("consensus: must be a mapping")
    unknown = sorted(set(block) - _TOP_KEYS)
    if unknown:
        raise ConsensusError(f"consensus: unknown key(s) {unknown}; declared: {sorted(_TOP_KEYS)}")
    raw_groups = block.get("shot_groups")
    if not isinstance(raw_groups, Sequence) or isinstance(raw_groups, str) or not raw_groups:
        raise ConsensusError("consensus.shot_groups must be a non-empty list of {n, model_slot, profile?, toggles?}")
    groups = []
    for i, g in enumerate(raw_groups):
        at = f"consensus.shot_groups[{i}]"
        if not isinstance(g, Mapping):
            raise ConsensusError(f"{at} must be a mapping")
        bad = sorted(set(g) - _GROUP_KEYS)
        if bad:
            raise ConsensusError(f"{at}: unknown key(s) {bad}; declared: {sorted(_GROUP_KEYS)}")
        if "n" not in g or "model_slot" not in g:
            raise ConsensusError(f"{at} needs n and model_slot")
        toggles = g.get("toggles") or {}
        if not isinstance(toggles, Mapping):
            raise ConsensusError(f"{at}.toggles must be a mapping")
        profile = g.get("profile")
        if profile is not None and not isinstance(profile, str):
            raise ConsensusError(f"{at}.profile must be a profile name")
        groups.append(ShotGroup(n=_int(g["n"], f"{at}.n", 1), model_slot=_slot(g["model_slot"], f"{at}.model_slot"),
                                profile=profile or None, toggles=dict(toggles)))
    total = sum(g.n for g in groups)
    if "keep_if_agreement_at_least" not in block:
        raise ConsensusError("consensus.keep_if_agreement_at_least is required (k: an edge found by >= k shots is kept)")
    k = _int(block["keep_if_agreement_at_least"], "consensus.keep_if_agreement_at_least", 1)
    if k > total:
        raise ConsensusError(f"consensus.keep_if_agreement_at_least is {k} but the shot groups run {total} shot(s) "
                             f"in total: no edge could ever be kept by agreement (1 <= k <= {total})")
    _written(block, ("judge", "max_parallel"), "consensus")
    raw_judge = block["judge"]
    if not isinstance(raw_judge, Mapping):
        raise ConsensusError("consensus.judge must be a mapping")
    bad = sorted(set(raw_judge) - _JUDGE_KEYS)
    if bad:
        raise ConsensusError(f"consensus.judge: unknown key(s) {bad}; declared: {sorted(_JUDGE_KEYS)}")
    _written(raw_judge, ("enabled",), "consensus.judge")
    enabled = raw_judge["enabled"]
    if not isinstance(enabled, bool):
        raise ConsensusError(f"consensus.judge.enabled must be true or false, got {enabled!r}")
    judge = _judge(raw_judge) if enabled else Judge(enabled=False)
    if enabled and k == 1:
        raise ConsensusError("consensus.judge is enabled but keep_if_agreement_at_least is 1: every edge is kept by "
                             "agreement, so no edge is ever disputed (disable the judge, or raise k)")
    max_parallel = _int(block["max_parallel"], "consensus.max_parallel", 1)
    return ConsensusConfig(groups=tuple(groups), k=k, judge=judge, max_parallel=max_parallel)


# ---------------------------------------------------------------------------
# the merge
# ---------------------------------------------------------------------------


EntityKey = Tuple[str, str]
EdgeKey = Tuple[EntityKey, str, EntityKey]


@dataclass
class MergedEntity:
    key: EntityKey
    surface: str
    shots: List[int]


@dataclass
class MergedEdge:
    key: EdgeKey
    subject: Dict[str, str]
    object: Dict[str, str]
    predicate: str
    shots: List[int]
    #: (shot, window start, window text, the model's quote or "") per occurrence, in order
    occurrences: List[Tuple[int, int, str, str]]
    kept_by: str = ""                  # "agreement" / "judge" / "" (not kept)
    judge_verdict: Optional[str] = None
    judge_reason: Optional[str] = None
    pooled_evidence: List[str] = field(default_factory=list)
    #: what the pool is made of (:func:`pool_composition`), ledgered with the judge's verdict
    pool_composition: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Merge:
    total_shots: int
    entities: Dict[EntityKey, MergedEntity]
    edges: Dict[EdgeKey, MergedEdge]

    def histogram(self) -> Dict[int, int]:
        """Edges by agreement (shots that emitted them), for every agreement 1..N."""
        out = {a: 0 for a in range(1, self.total_shots + 1)}
        for e in self.edges.values():
            out[len(e.shots)] = out.get(len(e.shots), 0) + 1
        return out


def _member(m: Any) -> Dict[str, str]:
    m = m if isinstance(m, Mapping) else {}
    return {"text": str(m.get("text") or "").strip(), "entity_type": str(m.get("entity_type") or "").strip()}


def merge_shots(shots: Sequence[Sequence[Mapping[str, Any]]], normalize: Callable[[str], str]) -> Merge:
    """Merge N shots' payload lists (``agentic_extraction`` payloads, one list per shot, in shot order).

    Entity key ``(normalize(surface), entity_type)``; edge key ``(subject key, predicate, object key)``;
    agreement = the DISTINCT shots that emitted the key. The representative surface is the lowest-numbered
    shot's, at its first occurrence. Iteration is shot → payload → reply order, so the result is a pure
    function of ``shots``.
    """
    entities: Dict[EntityKey, MergedEntity] = {}
    edges: Dict[EdgeKey, MergedEdge] = {}

    def ent(m: Dict[str, str], shot: int) -> Optional[EntityKey]:
        if not m["text"]:
            return None
        key = (normalize(m["text"]), m["entity_type"])
        e = entities.get(key)
        if e is None:
            entities[key] = MergedEntity(key=key, surface=m["text"], shots=[shot])
        elif shot not in e.shots:
            e.shots.append(shot)
        return key

    for shot, payloads in enumerate(shots):
        for payload in payloads:
            for raw in payload.get("entities") or ():
                ent(_member(raw), shot)
            for raw in payload.get("relationships") or ():
                subj, obj = _member(raw.get("subject")), _member(raw.get("object"))
                pred = str(raw.get("predicate") or "").strip()
                sk, ok = ent(subj, shot), ent(obj, shot)
                if sk is None or ok is None or not pred:
                    continue
                key = (sk, pred, ok)
                quote = str(relation_evidence_assertion(raw).get("quote") or "").strip()
                occ = (shot, int(payload.get("chunk_start", 0) or 0), str(payload.get("chunk_text", "")), quote)
                e = edges.get(key)
                if e is None:
                    edges[key] = MergedEdge(key=key, subject=subj, object=obj, predicate=pred, shots=[shot],
                                            occurrences=[occ])
                else:
                    if shot not in e.shots:
                        e.shots.append(shot)
                    e.occurrences.append(occ)
    return Merge(total_shots=len(shots), entities=entities, edges=edges)


def _sentences(text: str) -> List[str]:
    return [s.strip() for s in _SENTENCE.split(text) if s.strip()]


#: The role each pooled sentence plays, in pool order: a shot QUOTED it; it names BOTH members; it is
#: the first sentence naming a member the pool would otherwise miss (``object_anchor`` / ``subject_anchor``); it
#: names EITHER member (the fill, only when nothing was quoted and no sentence names both).
POOL_ROLES = ("quoted", "both", "object_anchor", "subject_anchor", "either")


def pool_evidence(edge: MergedEdge, judge: Judge) -> List[str]:
    """The pooled, distinct evidence sentences for an edge, capped. See :func:`pool_composition`."""
    return pool_composition(edge, judge)[0]


def pool_composition(edge: MergedEdge, judge: Judge,
                     record_cap: Optional[Callable[..., Any]] = None) -> Tuple[List[str], Dict[str, Any]]:
    """``(sentences, composition)``: the pooled, distinct evidence sentences for an edge, capped, and
    what the pool is made of.

    ``record_cap`` is injected by the binding, like the normalizer: called for each kept sentence
    the per-sentence cap cuts. ``None`` records nothing (this module imports no core).

    (a) a sentence a shot quoted, when it is found in the chunk it came from; (b) the sentences of the emitting
    chunks that contain BOTH member surfaces; (d) when (a) and (b) are empty, the sentences that name EITHER
    member, in document order; and (c) for each member (the object first, then the subject when the two
    differ) that the emitting chunks name but the capped (a)+(b)/(d) pool does not, the FIRST sentence of the
    emitting chunks that names it — its anchor — placed after (a)+(b). A pool that already names every member
    the chunks name is the pre-fix pool, byte for byte.
    Case-insensitive containment. Each sentence is cut to ``evidence_sentence_max_chars``; at most
    ``evidence_max_sentences`` and ``evidence_max_chars`` in total, the anchors' budget reserved FIRST, so a
    frequent subject's sentences can no longer fill the cap before the object's sentence is reached (before
    this fix the fallback was (d) alone, and a judge saw no sentence naming the object on 69 of 148 DEV edges).

    ``composition`` (the ledger's record of the pool): each pooled sentence's role (:data:`POOL_ROLES`) and
    whether it names the subject / the object; per member, whether the emitting chunks name it at all and
    whether the pool does; and the counts the cap dropped.
    """
    subj, obj = edge.subject["text"].lower(), edge.object["text"].lower()
    both: List[str] = []
    either: List[str] = []
    quoted: List[str] = []
    first_naming: Dict[str, str] = {}
    seen_chunks = set()
    for _shot, start, text, quote in edge.occurrences:
        if quote and " ".join(quote.lower().split()) in " ".join(text.lower().split()):
            quoted.append(quote)
        if (start, text) in seen_chunks:
            continue
        seen_chunks.add((start, text))
        for s in _sentences(text):
            low = s.lower()
            for member in (subj, obj):
                if member and member in low:
                    first_naming.setdefault(member, s)
            if subj in low and obj in low:
                both.append(s)
            elif subj in low or obj in low:
                either.append(s)
    primary = list(dict.fromkeys(quoted + both))
    fill = [] if primary else either

    def capped(sentences: Sequence[str], reserve: Sequence[str] = ()) -> List[str]:
        # the reserved sentences' budget first, then the rest in order; returned in order
        taken: set = set()
        count = total = 0
        for s in list(reserve) + [s for s in sentences if s not in reserve]:
            piece = s[: judge.evidence_sentence_max_chars]
            if count >= judge.evidence_max_sentences or total + len(piece) > judge.evidence_max_chars:
                if s in reserve:
                    continue        # an anchor that cannot fit even first: the rest may still be smaller
                break
            taken.add(s)
            count += 1
            total += len(piece)
        return [s for s in sentences if s in taken]

    # the pre-fix pool, kept byte for byte whenever it already names every member the chunks name
    plain = capped(list(dict.fromkeys(primary + fill)))
    anchors: List[Tuple[str, str]] = []
    for role, member in (("object_anchor", obj), ("subject_anchor", subj)):
        if role == "subject_anchor" and member == obj:
            continue
        if member and member in first_naming and not any(member in s.lower() for s in plain):
            if first_naming[member] not in (a for _r, a in anchors):
                anchors.append((role, first_naming[member]))
    role_of: Dict[str, str] = {}
    for s in quoted:
        role_of.setdefault(s, "quoted")
    for s in both:
        role_of.setdefault(s, "both")
    for role, s in anchors:
        role_of.setdefault(s, role)
    for s in fill:
        role_of.setdefault(s, "either")
    if anchors:
        ordered = list(dict.fromkeys(primary + [s for _r, s in anchors] + fill))
        kept = capped(ordered, reserve=[s for _r, s in anchors])
    else:
        ordered, kept = list(dict.fromkeys(primary + fill)), plain
    for s in kept if record_cap is not None else ():
        record_cap('flow.consensus.pool_composition', limit=judge.evidence_sentence_max_chars,
                   observed=len(s), unit='chars')
    out = [s[: judge.evidence_sentence_max_chars] for s in kept]
    pooled = [{"role": role_of[s], "names_subject": bool(subj) and subj in s.lower(),
               "names_object": bool(obj) and obj in s.lower()} for s in kept]
    composition: Dict[str, Any] = {
        "sentences": pooled,
        "roles": {r: sum(1 for p in pooled if p["role"] == r) for r in POOL_ROLES},
        "subject_in_chunks": subj in first_naming, "object_in_chunks": obj in first_naming,
        "subject_in_pool": any(p["names_subject"] for p in pooled),
        "object_in_pool": any(p["names_object"] for p in pooled),
        "candidates": len(ordered), "dropped_by_cap": len(ordered) - len(out),
    }
    return out, composition


def parse_verdict(text: str, vocabulary: Sequence[str]) -> Tuple[Optional[str], str]:
    """``(verdict token or None, reason)`` from a grader reply ``{"truth": ..., "reason": ...}``.
    A reply that names no declared token is ``(None, why)``: never kept."""
    from kgspin_core.execution._agentic_helpers import reply_object
    raw = text or ""
    doc = reply_object(raw)
    if doc is None:
        return None, f"unparseable grader reply ({raw[:120]!r})"
    truth = str(doc.get("truth") or "").strip()
    reason = str(doc.get("reason") or "").strip()
    if truth not in vocabulary:
        return None, f"verdict {truth!r} is not one of {list(vocabulary)}"
    return truth, reason
