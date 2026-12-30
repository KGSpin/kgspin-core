"""Within-family specificity and the monotone gate going UP — decisions of 2026-09-17.

Measured on the JPM
10-K (discovery_deep, financial-v6.3.13 with ``holds_position_at.subject_types``
widened to [CORPORATE_LEADER, PERSON] — the tuner's arm A1): the engine cast BOTH
seat priors (two ``seat_prior applied`` events, 0.5 each), CORPORATE_LEADER pooled
0.904 at re-observation and PERSON 0.85, the ratio 1.064 held the more specific
type AMBIGUOUS, the monotone gate kept the first-pass UNKNOWN, and the director's
``holds_position_at`` edge was refused as untyped.

Decisions:
  (a) siblings in one ``children_by_parent`` family do not contest each other for
      dominance; when both clear, the MORE SPECIFIC one (not the child named like
      its parent) is the verdict;
  (b) monotone means a verdict never goes DOWN; the gate freezes typed verdicts
      only, so a first-pass UNKNOWN moves on a later pass.

MODEL-FREE, on the recorded votes; the object id is a lorem name.
"""

from __future__ import annotations

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import (
    STATE_AMBIGUOUS, STATE_TYPED, STATE_UNKNOWN, observe,
)
from kgspin_core.algebra.ontology import OntologyEligibility
from kgspin_core.algebra.reentry import _may_move, re_observe
from kgspin_core.capabilities.contracts import ObservationPolicy, ReEntryLeashes

POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
LEASHES = ReEntryLeashes(1, "strictly_improving", "derived_markers", 2)
FLOORS = {"COMPANY": 0.5, "CORPORATE_LEADER": 0.5, "PERSON": 0.5}
_CELL = {"seat_prior": 0.5, "spacy": 0.35, "gliner": 0.7, "anchor": 0.85}
WEIGHTS = {"COMPANY": dict(_CELL), "CORPORATE_LEADER": dict(_CELL), "PERSON": dict(_CELL)}
FAMILIES = OntologyEligibility(children_by_parent={
    "ORG": ("COMPANY",), "PERSON": ("CORPORATE_LEADER", "PERSON")})


def _vote(arr, family, type_name, raw=1.0, source_id=None, mechanism="model_ner"):
    arr.append(EvidenceMarker(
        source_id=source_id or family, family=family, type_name=type_name,
        raw_score=raw, derivation=Derivation(mechanism, detail={})))


def _recorded_first_pass():
    """Mark A. Weinberger's markers before any relationship (JPM ledger, s6 arm)."""
    arr = MarkerArray()
    _vote(arr, "spacy", "PERSON")
    _vote(arr, "gliner", "PERSON", raw=0.52024)
    _vote(arr, "spacy", "PERSON")
    _vote(arr, "spacy", "PERSON")
    _vote(arr, "gliner", "CORPORATE_LEADER", raw=0.577771)
    return arr


def _first_pass_below_floor():
    """The recorded first pass WITHOUT GLiNER's PERSON vote.

    decision 2026-09-17 (dedupe keeps one claim per (source, TYPE)): on the
    recorded votes GLiNER's PERSON 0.52 now survives beside its CORPORATE_LEADER
    0.58, so spaCy + GLiNER put PERSON over its floor on the FIRST pass (see the
    Weinberger test). The two decisions below are about a first pass that is still
    UNKNOWN; this fixture keeps them testing that.
    """
    arr = MarkerArray()
    _vote(arr, "spacy", "PERSON")
    _vote(arr, "spacy", "PERSON")
    _vote(arr, "gliner", "CORPORATE_LEADER", raw=0.577771)
    return arr


def _two_type_seat_priors(arr):
    for type_name in ("CORPORATE_LEADER", "PERSON"):
        _vote(arr, "seat_prior", type_name, mechanism="seat_prior",
              source_id=f"seat_prior:holds_position_at:subject:{type_name}")


def _observe(arr, eligibility=FAMILIES):
    return observe(arr, POLICY, Calibrator(WEIGHTS), object_id="default:lorem holt",
                   type_confidence_floor=FLOORS, eligibility=eligibility)


def test_weinberger_two_type_seat_both_priors_present_and_the_verdict_is_corporate_leader():
    # The decision-(a)/(b) path, on a first pass that is UNKNOWN.
    obj = TypedObject(object_id="default:lorem holt", markers=_first_pass_below_floor())
    obj.verdict = _observe(obj.markers)
    assert obj.verdict.state == STATE_UNKNOWN, "first pass, no relationship yet"
    _two_type_seat_priors(obj.markers)
    priors = sorted(m.type_name for m in obj.markers.live() if m.family == "seat_prior")
    assert priors == ["CORPORATE_LEADER", "PERSON"], "one prior per declared type"
    re_observe([obj], POLICY, LEASHES, Calibrator(WEIGHTS),
               type_confidence_floor=FLOORS, eligibility=FAMILIES)
    assert obj.verdict.state == STATE_TYPED and obj.verdict.type_name == "CORPORATE_LEADER", (
        obj.verdict.state_label)


def test_weinberger_recorded_votes_under_the_per_type_dedupe_key():
    """The RECORDED votes, under the per-TYPE dedupe key, and
    the within-family move.

    GLiNER's PERSON vote is no longer suppressed by its stronger CORPORATE_LEADER
    vote, so the first pass types PERSON (spaCy 0.35 + GLiNER 0.364). On the
    relationship pass CORPORATE_LEADER clears as the family's SPECIFIC sibling,
    and a within-family move is a specificity resolution, never a monotone
    question: the verdict is CORPORATE_LEADER, ledgered
    `within_family_specificity`. (Measured before item 14: frozen at PERSON by
    the strictly-improving mass test.)
    """
    obj = TypedObject(object_id="default:lorem holt", markers=_recorded_first_pass())
    obj.verdict = _observe(obj.markers)
    assert obj.verdict.state == STATE_TYPED and obj.verdict.type_name == "PERSON"
    _two_type_seat_priors(obj.markers)
    result = re_observe([obj], POLICY, LEASHES, Calibrator(WEIGHTS),
                        type_confidence_floor=FLOORS, eligibility=FAMILIES)
    assert obj.verdict.state_label == "typed:CORPORATE_LEADER"
    gate = [e for rec in result.records for e in rec.events if e.mechanism == "monotone_gate"]
    assert any(e.outcome == "applied" and e.inputs.get("reason_code") == "within_family_specificity"
               for e in gate)


def test_control_a_cross_family_move_is_not_a_specificity_move():
    # cross-family moves keep the strictly-improving mass test (pinned in
    # test_bug419_order_by_quorum_quantity_20260916); here: not exempted
    from kgspin_core.algebra.reentry import _within_family_specific
    company = _observe(_one_type_votes("COMPANY", 0.9))
    leader = _observe(_one_type_votes("CORPORATE_LEADER", 0.9))
    assert not _within_family_specific(company, leader, FAMILIES)


def test_control_specific_to_generic_is_not_a_specificity_move():
    from kgspin_core.algebra.reentry import _within_family_specific
    leader = _observe(_one_type_votes("CORPORATE_LEADER", 0.9))
    person = _observe(_one_type_votes("PERSON", 0.9))
    assert _within_family_specific(person, leader, FAMILIES)
    assert not _within_family_specific(leader, person, FAMILIES)


def _one_type_votes(type_name, raw):
    arr = MarkerArray()
    _vote(arr, "gliner", type_name, raw=raw)
    _vote(arr, "anchor", type_name, raw=1.0, source_id=f"anchor:{type_name}")
    return arr

def test_a_within_family_sibling_pair_is_never_ambiguous():
    arr = _first_pass_below_floor()
    _two_type_seat_priors(arr)
    without_families = _observe(arr, eligibility=None)
    assert without_families.state == STATE_AMBIGUOUS, (
        "control: with no family declared the two types contest as before")
    verdict = _observe(arr)
    assert verdict.state == STATE_TYPED and verdict.type_name == "CORPORATE_LEADER"
    excluded = [e for e in verdict.events if e.mechanism == "dominance_test"
                and e.inputs.get("reason_code") == "within_family_siblings_excluded"]
    assert excluded and excluded[0].inputs["siblings"] == ["PERSON"]


def test_the_generic_sibling_leading_the_pool_yields_to_the_specific_one():
    arr = MarkerArray()
    _vote(arr, "spacy", "PERSON")
    _vote(arr, "gliner", "PERSON", raw=1.0)
    _vote(arr, "anchor", "PERSON", raw=1.0, source_id="anchor:PERSON:lorem")  # PERSON 1.9
    _vote(arr, "seat_prior", "CORPORATE_LEADER", mechanism="seat_prior",
          source_id="seat_prior:holds_position_at:subject")     # CORPORATE_LEADER 0.5
    _vote(arr, "anchor", "CORPORATE_LEADER", raw=1.0, source_id="anchor:CORPORATE_LEADER:officer")
    verdict = _observe(arr)
    assert verdict.distribution[0][0] == "PERSON", "the generic sibling leads the pool"
    assert verdict.state == STATE_TYPED and verdict.type_name == "CORPORATE_LEADER"
    promoted = [e for e in verdict.events if e.mechanism == "type_promotion"
                and e.inputs.get("reason_code") == "within_family_specificity"]
    assert promoted and promoted[0].inputs["considered"] == "PERSON"


def test_control_a_cross_family_runner_up_still_contests():
    arr = MarkerArray()
    _vote(arr, "gliner", "CORPORATE_LEADER", raw=1.0)             # 0.7
    _vote(arr, "gliner", "COMPANY", raw=0.9, source_id="gliner:2")  # 0.63
    verdict = _observe(arr)
    assert verdict.state == STATE_AMBIGUOUS


def test_an_unknown_first_pass_moves_up_on_the_relationship_pass():
    unknown = _observe(_first_pass_below_floor())
    arr = _first_pass_below_floor()
    _two_type_seat_priors(arr)
    ambiguous = _observe(arr, eligibility=None)
    assert unknown.state == STATE_UNKNOWN and ambiguous.state == STATE_AMBIGUOUS
    moved, blocked = _may_move(unknown, ambiguous)
    assert moved and not blocked, "UNKNOWN -> AMBIGUOUS is up; the gate freezes typed verdicts only"
    moved_back, _ = _may_move(ambiguous, unknown)
    assert not moved_back, "AMBIGUOUS -> UNKNOWN is down and stays blocked"


# ==========================================================================
# Phase-3 decisions: master data wins; the refused challenger
# rides on the verdict record
# ==========================================================================

def test_a_master_data_person_stays_person_beside_a_cleared_corporate_leader_sibling():
    """Lorem A08's shape: master data declares PERSON; a CORPORATE_LEADER sibling
    clears its quorum on a seat prior + gliner. A declared fact is not evidence,
    and within-family specificity never promotes it."""
    weights = {t: dict(c, master_data=0.8) for t, c in WEIGHTS.items()}
    arr = MarkerArray()
    _vote(arr, "spacy", "PERSON")
    _vote(arr, "master_data", "PERSON", source_id="master_data:lorem-bed")
    _vote(arr, "gliner", "PERSON", raw=1.0, source_id="gliner:person")   # PERSON 1.85
    _vote(arr, "gliner", "CORPORATE_LEADER", raw=0.8)
    _vote(arr, "seat_prior", "CORPORATE_LEADER", mechanism="seat_prior",
          source_id="seat_prior:holds_position_at:subject")
    verdict = observe(arr, POLICY, Calibrator(weights), object_id="default:lorem holt",
                      type_confidence_floor=FLOORS, eligibility=FAMILIES)
    assert "CORPORATE_LEADER" in {t for t, _m in verdict.distribution}, "the sibling is present"
    assert verdict.state == STATE_TYPED and verdict.type_name == "PERSON", verdict.state_label
    assert not [e for e in verdict.events
                if e.inputs.get("reason_code") in ("within_family_specificity",
                                                   "within_family_siblings_excluded")]


def test_the_verdict_record_carries_the_refused_challengers_universe():
    obj = TypedObject(object_id="default:lorem holt", markers=MarkerArray())
    _vote(obj.markers, "gliner", "CORPORATE_LEADER", raw=1.0)
    from dataclasses import replace

    # A PROTECTED incumbent (identity_confirmed_entropy_lock): the gate refuses
    # any move, which is the case where the record used to hide the challenger.
    obj.verdict = replace(_observe(obj.markers), locked=True)
    assert obj.verdict.state == STATE_TYPED
    _vote(obj.markers, "gliner", "COMPANY", raw=0.95, source_id="gliner:2")
    re_observe([obj], POLICY, LEASHES, Calibrator(WEIGHTS),
               type_confidence_floor=FLOORS, eligibility=FAMILIES)
    record = obj.verdict.to_ledger()
    assert record["state"] == STATE_TYPED, "the incumbent holds"
    refused = record["refused_challenger"]
    assert refused["state"] == STATE_AMBIGUOUS
    assert {c["type"] for c in refused["universe"]} == {"CORPORATE_LEADER", "COMPANY"}
    assert refused["blocked_reason"]
