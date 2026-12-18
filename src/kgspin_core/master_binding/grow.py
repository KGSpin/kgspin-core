"""The growth step: after the curated ladder, decide each *due* entity of a growing type.

ONE pure function, :func:`decide_growth`, called by :func:`~kgspin_core.master_binding.bind_master`
when a growth plan is given. It reads the entities, their ladder results and makers, the
candidate sets a candidate source supplied and the resolved settings; it returns the binding
of every due entity, its sealed :class:`~kgspin_interface.master_growth.GrowthDecision`, and the
output block (writes, held rows, maker observations) the source stores. It never writes, reads
no file, and never searches: the candidates are its input.

**Offered** entities are those of a type whose mode is ``grow`` or ``snap_only``; each must have
exactly one candidate set. **Due** entities are offered entities the ladder left
``unmastered:no_match``, or out of coverage because their type declares no authority. Every
other ladder result stands. Due entities are decided in ascending entity id, ``seq`` from 1.

Per due entity, in order (one rule each, no exceptions by name or type):

1. **Eligible**: the offered candidates, plus masters admitted earlier in this document; when
   ``match.maker_must_agree``, a candidate whose known makers share none with the entity's
   known makers is not eligible. An entity's makers are its hierarchy parents the ladder
   bound to a master; a parent left with a provisional id is an UNKNOWN maker (its id is
   scoped to the document): it neither agrees nor conflicts, and never counts as a maker.
2. **Exact**: one eligible candidate with a name equal to the entity's under
   :func:`~kgspin_interface.master_binding.raw_name_of` binds (``exact_alias``); two or more
   are ambiguous (``ambiguous_tie``).
3. **Fuzzy** (offered candidates only; never for a short name): the score ``match.ranking``
   selects; the top candidate binds (``fuzzy_alias``) when it reaches ``match.threshold`` and
   beats the second by the fixed margin. A tie is ``ambiguous_tie``, a short margin
   ``below_margin`` (both ambiguous); below the threshold, the next step decides.
4. **Maker conflict**: a candidate with the entity's own name (or its would-be grown id) that
   the maker rule made ineligible leaves the entity unbound (``maker_conflict``).
5. **Admission** (``grow`` only): documents naming the name, distinct genres among them and
   documents where it had the same maker, each counting this document, against
   ``admission``; all pass -> a new master with the name's grown id (``admitted``).
6. **Hold** (``grow`` and ``snap_only``): otherwise, a name with at least the fixed number of
   relationships in this document gets a held row and ends ``admission_held`` (in both modes,
   recording the hold test); else none: ``admission_refused`` under ``grow`` (recording the
   tests it ran), ``snap_only`` under ``snap_only``.

Then the **same-document veto**: a ``fuzzy_alias`` whose master is also the final id of another
entity of this document becomes ambiguous (``same_document_veto``) and makes no write.

Ranking: ``core`` compares core's own score (:mod:`~kgspin_core.master_binding.growth_score`);
``source`` the candidate source's normalised score; ``blend`` the integer mix
``((10^6 - w) x core + w x source) // 10^6``. If any recorded candidate of the entity has no
source score, the entity uses core's score for all and records ``core_fallback`` -- unless
the exact step decided it, which compares names, not scores: then it records ``core``.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_interface.master_binding import (
    AMBIGUOUS,
    BOUND,
    NO_MATCH,
    OUT_OF_COVERAGE,
    BindingCandidate,
    BindingEvidence,
    raw_name_of,
)
from kgspin_interface.master_growth import (
    GROWN_AUTHORITY,
    GROWTH_STEP_OPS,
    GROWTH_STEP_RULES,
    HOLD_MIN_RELATIONSHIPS,
    HOLD_TEST,
    MATCH_MARGIN_PPM,
    PPM,
    AdmissionTest,
    CandidateScore,
    GrowthCandidate,
    GrowthCandidateSet,
    GrowthDecision,
    GrowthOutput,
    GrowthRefused,
    GrowthWrite,
    HeldRow,
    MakerObservation,
    MasterGrowthSettings,
    grown_master_id,
)

from kgspin_core.master_binding.growth_score import best_name_score, is_short
from kgspin_core.master_binding.growth_settings import GrowthPlan

__all__ = ["GrowthEntity", "GrowthOutcome", "decide_growth"]


@dataclass(frozen=True)
class GrowthEntity:
    """One entity as the growth step sees it: its key (the extract's entity id), name, type,
    its ladder state and whether its type declares an authority."""

    index: int
    key: str
    entity_type: str
    name: str
    ladder_state: str
    covered: bool


@dataclass
class GrowthOutcome:
    """What :func:`decide_growth` returns (plain data; the caller turns ``bindings`` into its
    own decision records)."""

    #: entity index -> the binding fields of a due entity (state, master_id, rule, evidence,
    #: candidates, reason, ambiguous_kind)
    bindings: Dict[int, Dict[str, Any]]
    #: entity key -> its sealed decision
    decisions: Dict[str, GrowthDecision]
    output: GrowthOutput
    #: master id -> the name a growth-bound entity is shown under
    display_names: Dict[str, str] = field(default_factory=dict)
    summary: Dict[str, Any] = field(default_factory=dict)


@dataclass
class _Draft:
    entity: GrowthEntity
    seq: int
    mode: str
    family: str
    makers: Tuple[str, ...]
    candidate_set: GrowthCandidateSet
    step: str = "none"
    reason: str = ""
    resulting_master: Optional[str] = None
    matched_name: Optional[str] = None
    display_name: Optional[str] = None
    scores: List[CandidateScore] = field(default_factory=list)
    close: List[CandidateScore] = field(default_factory=list)
    close_rule: str = "fuzzy_alias"
    ranking_used: str = "core"
    tests: List[AdmissionTest] = field(default_factory=list)
    hold: bool = False


def _known_makers_disagree(entity_makers: Sequence[str],
                           candidate_makers: Optional[Sequence[str]]) -> bool:
    """Both sides know makers and they share none."""
    return bool(entity_makers) and bool(candidate_makers) and not (
        set(entity_makers) & set(candidate_makers or ()))


def _check_input(doc_id: str, entities: Sequence[GrowthEntity], snapshot_id: Optional[str],
                 plan: GrowthPlan) -> Dict[str, GrowthEntity]:
    """The offered entities by key, after every input check (refusals before any decision)."""
    gi = plan.growth_input
    if gi.doc_id != doc_id:
        raise GrowthRefused("growth_refused", f"the growth input names document {gi.doc_id!r}, "
                            f"not {doc_id!r}")
    offered: Dict[str, GrowthEntity] = {}
    for e in entities:
        if plan.mode_of(e.entity_type) == "off":
            continue
        if e.key.startswith("@"):
            raise GrowthRefused("growth_refused", f"entity #{e.index} of growing type "
                                f"{e.entity_type!r} has no unique entity id")
        offered[e.key] = e
    missing = sorted(set(offered) - set(gi.entities))
    if missing:
        raise GrowthRefused("growth_refused", f"no candidate set for offered entities {missing}")
    extra = sorted(set(gi.entities) - set(offered))
    if extra:
        raise GrowthRefused("growth_refused", f"candidate sets for entities that are not "
                            f"offered (not in the document, or of a type not growing): {extra}")
    for key, cset in sorted(gi.entities.items()):
        e = offered[key]
        if cset.entity_type != e.entity_type:
            raise GrowthRefused("growth_refused", f"set {key!r} is for type "
                                f"{cset.entity_type!r}; the entity is {e.entity_type!r}")
        if raw_name_of(cset.name) != raw_name_of(e.name):
            raise GrowthRefused("growth_refused", f"set {key!r} names {cset.name!r}; the "
                                f"entity is {e.name!r}")
        family = plan.families.get(e.entity_type)
        if cset.type_family != family:
            raise GrowthRefused("growth_refused", f"set {key!r} is of family "
                                f"{cset.type_family!r}; type {e.entity_type!r} is of {family!r}")
        if snapshot_id is None or cset.master_before.snapshot_id != snapshot_id:
            raise GrowthRefused("growth_refused", f"set {key!r} was searched against snapshot "
                                f"{cset.master_before.snapshot_id!r}; this call binds against "
                                f"{snapshot_id!r}")
        settings = plan.settings[e.entity_type]
        assert settings.match is not None
        if settings.match.maker_must_agree:
            unsupplied = sorted(c.master_id for c in cset.candidates if c.makers is None)
            if unsupplied:
                raise GrowthRefused("makers_not_supplied", f"type {e.entity_type!r} needs "
                                    f"makers to agree; the source supplied none for "
                                    f"{unsupplied}")
    return offered


def _used(ranking: str, core: int, source: Optional[int], weight: Optional[int]) -> int:
    if ranking in ("core", "core_fallback"):
        return core
    assert source is not None
    if ranking == "source":
        return source
    assert weight is not None
    return ((PPM - weight) * core + weight * source) // PPM


def _score(draft: _Draft, candidates: Sequence[Tuple[str, str, Sequence[str], Optional[int],
                                                    Optional[int], Any]],
           settings: MasterGrowthSettings) -> None:
    """Score the recorded candidates ``(master_id, origin, names, search_rank, source score,
    metrics)`` under the setting's ranking (or the core fallback)."""
    assert settings.match is not None
    ranking = settings.match.ranking
    if ranking != "core" and any(c[4] is None for c in candidates):
        ranking = "core_fallback"
    draft.ranking_used = ranking
    for master_id, origin, names, rank, source, metrics in candidates:
        best = best_name_score(draft.entity.name, names)
        draft.scores.append(CandidateScore(
            master_id=master_id, origin=origin, matched_name=best.matched_name,
            token_overlap_ppm=best.token_overlap_ppm,
            edit_similarity_ppm=best.edit_similarity_ppm, score_ppm=best.score_ppm,
            source_score_ppm=source,
            used_ppm=_used(ranking, best.score_ppm, source, settings.match.blend_weight_ppm),
            search_rank=rank, source_metrics=metrics))
    draft.scores.sort(key=lambda c: (-c.used_ppm, c.master_id))


def _equal_name(name: str, names: Sequence[str]) -> bool:
    raw = raw_name_of(name)
    return any(raw_name_of(n) == raw for n in names)


def _decide_one(draft: _Draft, settings: MasterGrowthSettings, genre: str, relationships: int,
                document_masters: Dict[str, Dict[str, Any]]) -> None:
    e, cset = draft.entity, draft.candidate_set
    match = settings.match
    assert match is not None
    would_be = grown_master_id(GROWN_AUTHORITY, draft.family, e.name)

    def disagrees(makers: Optional[Sequence[str]]) -> bool:
        return match.maker_must_agree and _known_makers_disagree(draft.makers, makers)

    offered = [c for c in cset.candidates if not disagrees(c.makers)]
    removed = [c for c in cset.candidates if disagrees(c.makers)]
    in_doc = {mid: m for mid, m in document_masters.items()
              if m["type_family"] == draft.family and not disagrees(m["makers"])
              and _equal_name(e.name, (m["name"],))}
    in_doc_removed = [mid for mid, m in document_masters.items()
                      if m["type_family"] == draft.family and disagrees(m["makers"])
                      and _equal_name(e.name, (m["name"],))]
    recorded: List[Tuple[str, str, Sequence[str], Optional[int], Optional[int], Any]] = [
        (c.master_id, c.origin, sorted(c.names), c.search_rank, c.source_score_ppm,
         c.source_metrics) for c in offered]
    recorded += [(mid, "document", (m["name"],), None, None, None)
                 for mid, m in sorted(in_doc.items())]
    _score(draft, recorded, settings)
    by_id: Dict[str, GrowthCandidate] = {c.master_id: c for c in offered}

    # 2. exact
    misnamed = sorted(c.master_id for c in cset.candidates
                      if c.master_id == would_be and not _equal_name(e.name, sorted(c.names)))
    if misnamed:
        raise GrowthRefused("growth_refused", f"candidate {misnamed[0]!r} has the grown id of "
                            f"{e.name!r} but not that name: the id rule says it is this name")
    exact = sorted([c.master_id for c in offered if _equal_name(e.name, sorted(c.names))]
                   + list(in_doc))
    if exact:
        # an exact decision is made by name, not by score: the fallback decided nothing
        if draft.ranking_used == "core_fallback":
            draft.ranking_used = "core"
    if len(exact) == 1:
        mid = exact[0]
        draft.step = draft.reason = "exact_alias"
        draft.resulting_master = mid
        draft.matched_name = next(s.matched_name for s in draft.scores if s.master_id == mid)
        draft.display_name = (by_id[mid].canonical_name if mid in by_id
                              else document_masters[mid]["name"])
        return
    if len(exact) > 1:
        draft.reason, draft.close_rule = "ambiguous_tie", "exact_alias"
        draft.close = [s for s in draft.scores if s.master_id in exact]
        return

    # 3. fuzzy (offered candidates only; never a short name)
    fuzzy = [s for s in draft.scores if s.origin != "document"]
    if fuzzy and not is_short(e.name) and fuzzy[0].used_ppm >= match.threshold_ppm:
        top = fuzzy[0]
        second = fuzzy[1] if len(fuzzy) > 1 else None
        if second is not None and second.used_ppm == top.used_ppm:
            draft.reason = "ambiguous_tie"
            draft.close = [s for s in fuzzy if s.used_ppm == top.used_ppm]
            return
        if second is not None and top.used_ppm - second.used_ppm < MATCH_MARGIN_PPM:
            draft.reason = "below_margin"
            draft.close = [s for s in fuzzy
                           if s.used_ppm > top.used_ppm - MATCH_MARGIN_PPM]
            return
        draft.step = draft.reason = "fuzzy_alias"
        draft.resulting_master = top.master_id
        draft.matched_name = top.matched_name
        draft.display_name = by_id[top.master_id].canonical_name
        return

    # 4. maker conflict: the name (or its grown id) exists, under makers that disagree
    if in_doc_removed or any(c.master_id == would_be or _equal_name(e.name, sorted(c.names))
                             for c in removed):
        draft.reason = "maker_conflict"
        return

    hold = AdmissionTest(test=HOLD_TEST, required=HOLD_MIN_RELATIONSHIPS,
                         observed=relationships,
                         passed=relationships >= HOLD_MIN_RELATIONSHIPS)
    if draft.mode == "snap_only":
        # nothing is admitted: a name that passes the hold test is held (and its decision
        # records the test); else it ends snap_only
        draft.hold = hold.passed
        draft.reason = "admission_held" if hold.passed else "snap_only"
        draft.tests = [hold] if hold.passed else []
        return

    # 5. admission (grow)
    admission = settings.admission
    assert admission is not None
    held = cset.held
    documents = 1 + (held.documents if held is not None else 0)
    genres = len(set(held.genres if held is not None else ()) | {genre})
    if draft.makers:
        counts = {m.maker_id: m.documents for m in (held.maker_documents if held else ())}
        same_maker = 1 + max(counts.get(m, 0) for m in draft.makers)
    else:
        same_maker = 0
    tests = [AdmissionTest(test=name, required=required, observed=observed,
                           passed=observed >= required)
             for name, required, observed in (
                 ("min_documents", admission.min_documents, documents),
                 ("min_genres", admission.min_genres, genres),
                 ("min_same_maker_documents", admission.min_same_maker_documents,
                  same_maker))]
    if all(t.passed for t in tests):
        draft.step = draft.reason = "admitted"
        draft.resulting_master = would_be
        draft.matched_name = e.name
        draft.display_name = e.name
        draft.tests = tests
        return
    # 6. hold
    draft.tests = tests + [hold]
    draft.hold = hold.passed
    draft.reason = "admission_held" if hold.passed else "admission_refused"


def _binding_fields(d: _Draft) -> Dict[str, Any]:
    """The binding of a decided entity, in the binder's decision-record fields."""
    note = (f"growth {d.mode}: {d.reason} (ranking {d.ranking_used}; seq {d.seq})")
    if d.resulting_master is not None:
        rule = GROWTH_STEP_RULES[d.step]
        return {"state": BOUND, "master_id": d.resulting_master, "rule": rule,
                "evidence": [BindingEvidence(key_kind=d.step,
                                             value=d.matched_name or d.entity.name,
                                             source="growth")],
                "candidates": [], "reason": note, "ambiguous_kind": None}
    if d.close:
        rule = d.close_rule
        return {"state": AMBIGUOUS, "master_id": None, "rule": None, "evidence": [],
                "candidates": [BindingCandidate(master_id=c.master_id, rule=rule,
                                                key=c.matched_name)
                               for c in sorted(d.close, key=lambda c: c.master_id)],
                "reason": note, "ambiguous_kind": "tie" if d.reason == "ambiguous_tie"
                else d.reason}
    return {"state": NO_MATCH, "master_id": None, "rule": None, "evidence": [],
            "candidates": [], "reason": note, "ambiguous_kind": None}


def decide_growth(*, doc_id: str, genre: str, entities: Sequence[GrowthEntity],
                  makers: Mapping[str, Tuple[str, ...]], relationships: Mapping[str, int],
                  snapshot_id: Optional[str], plan: GrowthPlan,
                  final_ids: Callable[[Mapping[int, Mapping[str, Any]]], Mapping[str, str]]
                  ) -> GrowthOutcome:
    """Decide every due entity of one document (see the module docstring).

    ``makers`` maps an entity key to its KNOWN makers' ids (makers bound to a master on the
    ladder; a maker with a provisional id is unknown and is left out); ``relationships`` maps it to
    the number of relationships it takes part in; ``snapshot_id`` is the base snapshot the
    ladder bound against; ``final_ids(bindings)`` returns every entity's final id when the due
    entities' bindings are replaced by ``bindings`` (the caller's own id rule)."""
    offered = _check_input(doc_id, entities, snapshot_id, plan)
    gi = plan.growth_input
    due = [e for key, e in sorted(offered.items())
           if e.ladder_state == NO_MATCH or (e.ladder_state == OUT_OF_COVERAGE and not e.covered)]
    document_masters: Dict[str, Dict[str, Any]] = {}
    drafts: List[_Draft] = []
    for seq, e in enumerate(due, start=1):
        settings = plan.settings[e.entity_type]
        draft = _Draft(entity=e, seq=seq, mode=settings.mode, family=plan.families[e.entity_type],
                       makers=tuple(makers.get(e.key, ())), candidate_set=gi.entities[e.key])
        _decide_one(draft, settings, genre, relationships.get(e.key, 0), document_masters)
        if draft.step == "admitted":
            assert draft.resulting_master is not None
            document_masters[draft.resulting_master] = {
                "name": e.name, "type_family": draft.family, "makers": draft.makers}
        drafts.append(draft)

    # the same-document veto, against the final ids with every growth binding in place
    finals = final_ids({d.entity.index: _binding_fields(d) for d in drafts})
    for d in drafts:
        if d.step != "fuzzy_alias":
            continue
        others = [k for k, fid in finals.items() if fid == d.resulting_master and k != d.entity.key]
        if others:
            vetoed = next(s for s in d.scores if s.master_id == d.resulting_master)
            d.step, d.reason, d.close = "none", "same_document_veto", [vetoed]
            d.resulting_master = d.matched_name = d.display_name = None
    bindings = {d.entity.index: _binding_fields(d) for d in drafts}
    finals = final_ids(bindings)

    decisions: Dict[str, GrowthDecision] = {}
    writes: List[GrowthWrite] = []
    held: List[HeldRow] = []
    observations: List[MakerObservation] = []
    display: Dict[str, str] = {}
    for d in drafts:
        e = d.entity
        state = bindings[e.index]["state"]
        op = GROWTH_STEP_OPS.get(d.step) if d.mode == "grow" else None
        decision = GrowthDecision.seal(
            doc_id=doc_id, entity_id=e.key, seq=d.seq, name=e.name, entity_type=e.entity_type,
            type_family=d.family, genre=genre, mode=d.mode, step=d.step, state=state, op=op,
            makers=d.makers, candidates=tuple(d.scores), ranking_used=d.ranking_used,
            tests=tuple(d.tests), settings_hash=plan.settings_hashes[e.entity_type],
            master_before=d.candidate_set.master_before,
            resulting_id=d.resulting_master or finals[e.key], reason=d.reason)
        decisions[e.key] = decision
        if d.resulting_master is not None and d.display_name:
            display.setdefault(d.resulting_master, d.display_name)
        if op is not None:
            assert d.resulting_master is not None
            writes.append(GrowthWrite(
                op=op, master_id=d.resulting_master, name=e.name, entity_type=e.entity_type,
                type_family=d.family,
                authority=GROWN_AUTHORITY if op == "master.create"
                else d.resulting_master.split(":", 1)[0],
                makers=d.makers, decision_id=decision.decision_id, seq=d.seq))
        if d.hold and d.resulting_master is None and d.reason == "admission_held":
            held.append(HeldRow(
                would_be_id=grown_master_id(GROWN_AUTHORITY, d.family, e.name), doc_id=doc_id,
                entity_id=e.key, name=e.name, entity_type=e.entity_type, type_family=d.family,
                genre=genre, makers=d.makers, decision_id=decision.decision_id, seq=d.seq))
        if d.step in ("exact_alias", "fuzzy_alias") and d.makers:
            assert d.resulting_master is not None
            observations.append(MakerObservation(
                master_id=d.resulting_master, makers=d.makers,
                decision_id=decision.decision_id, seq=d.seq))
    output = GrowthOutput(settings_source=plan.settings_source, source=plan.source,
                          writes=tuple(writes), held=tuple(held),
                          observations=tuple(observations))
    summary = {
        "growth_by_step": dict(sorted(Counter(d.step for d in decisions.values()).items())),
        "growth_by_reason": dict(sorted(Counter(d.reason for d in decisions.values()).items())),
    }
    return GrowthOutcome(bindings=bindings, decisions=decisions, output=output,
                         display_names=display, summary=summary)
