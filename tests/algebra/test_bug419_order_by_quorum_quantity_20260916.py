"""BUG-419 — the candidate ORDER uses the quantity the QUORUM settles on.



THE LEDGER (AAPL 10-K, ``discovery_deep``, core 7ff130d / 27be2d2), ``App Store``::

    observe_type  quorum_gate applied  COMMERCIAL_OFFERING mass=0.587467 floor=0.5
    observe_type  dominance_test applied ratio 1.678 (vs PERSON 0.35) -> typed
    extract_relationships_hmodule seat_prior applied competes_with subject COMPANY 0.5
    extract_relationships_hmodule seat_prior applied competes_with object  COMPANY 0.5
    re_observe    candidates COMPANY 1.0, COMMERCIAL_OFFERING 0.587467, PERSON 0.35
    re_observe    quorum_gate refused  COMPANY mass 0.5 (BUG-412) !> 0.5
    re_observe    monotone_gate applied verdict moved to UNKNOWN

The pool SUMMED the two prior votes to lead the order; the quorum counted ONE
and refused; the type that had cleared was displaced into an abstention.

Model-free, on the recorded votes. The type names are the artifact's generic
classes; no instance token.
"""

from __future__ import annotations

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import STATE_AMBIGUOUS, STATE_TYPED, observe
from kgspin_core.algebra.reentry import re_observe
from kgspin_core.capabilities.contracts import ObservationPolicy, ReEntryLeashes

POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)
LEASHES = ReEntryLeashes(1, "strictly_improving", "derived_markers", 2)
FLOORS = {"COMPANY": 0.5, "COMMERCIAL_OFFERING": 0.5, "PERSON": 0.5}
WEIGHTS = {
    "COMPANY": {"seat_prior": 0.5, "spacy": 0.35, "gliner": 0.7, "anchor": 0.85},
    "COMMERCIAL_OFFERING": {"seat_prior": 0.5, "spacy": 0.35, "gliner": 0.7, "anchor": 0.85},
    "PERSON": {"seat_prior": 0.5, "spacy": 0.35, "gliner": 0.7, "anchor": 0.85},
}


def _vote(arr, family, type_name, raw=1.0, source_id=None, mechanism="model_ner"):
    arr.append(EvidenceMarker(
        source_id=source_id or family, family=family, type_name=type_name,
        raw_score=raw, derivation=Derivation(mechanism, detail={})))


def _prior(arr, predicate, seat, type_name):
    _vote(arr, "seat_prior", type_name, source_id=f"seat_prior:{predicate}:{seat}",
          mechanism="seat_prior")


def _observe(arr, oid="default:lorem"):
    return observe(arr, POLICY, Calibrator(WEIGHTS), object_id=oid,
                   type_confidence_floor=FLOORS)


def _events(verdict, mechanism):
    return [e for e in verdict.events if e.mechanism == mechanism]


def _recorded_observation_votes():
    """The App Store markers at observe_type: GLiNER 0.839239 raw, 16 spaCy PERSON."""
    arr = MarkerArray()
    _vote(arr, "gliner", "COMMERCIAL_OFFERING", raw=0.839239)
    for _ in range(16):
        _vote(arr, "spacy", "PERSON")
    return arr


def test_the_recorded_votes_type_the_offering_after_the_prior_arrives():
    obj = TypedObject(object_id="default:lorem store", markers=_recorded_observation_votes())
    first = _observe(obj.markers)
    assert first.state == STATE_TYPED and first.type_name == "COMMERCIAL_OFFERING"
    obj.verdict = first
    # the competes_with proposal and its mirror: COMPANY in both seats
    _prior(obj.markers, "competes_with", "subject", "COMPANY")
    _prior(obj.markers, "competes_with", "object", "COMPANY")
    result = re_observe([obj], POLICY, LEASHES, Calibrator(WEIGHTS),
                        type_confidence_floor=FLOORS)
    assert obj.verdict.state == STATE_TYPED and obj.verdict.type_name == "COMMERCIAL_OFFERING", (
        f"the type that cleared is displaced: {obj.verdict.state_label}")
    monotone = next(e for e in result.all_events() if e.mechanism == "monotone_gate")
    assert monotone.inputs["challenger"] == "typed:COMMERCIAL_OFFERING"
    verdict = _observe(obj.markers)          # the re-observation's own reading
    assert dict(verdict.distribution)["COMPANY"] == 0.5, (
        "one family weighs its strongest vote in the ORDER too — 1.0 here is "
        "the pooled sum that led the candidate list")
    assert verdict.distribution[0][0] == "COMMERCIAL_OFFERING"
    gate = next(e for e in result.all_events() if e.mechanism == "quorum_gate")
    assert gate.inputs["candidate_type"] == "COMMERCIAL_OFFERING"
    # The runner-up COMPANY (a prior alone, at exactly its floor) does not clear,
    # so it cannot turn the cleared type into an abstention.
    refused = [e for e in result.all_events() if e.mechanism == "dominance_test"
               and e.outcome == "refused"]
    assert refused and refused[0].inputs["reason_code"] == "runner_up_quorum_refused"


def test_a_type_whose_quorum_refuses_is_passed_over_for_one_that_clears():
    """A higher pool that cannot settle (its own floor) does not own the verdict."""
    floors = dict(FLOORS, COMPANY=0.9)
    arr2 = MarkerArray()
    _vote(arr2, "gliner", "COMPANY", raw=1.0)           # 0.7, floor 0.9 -> refuses
    _vote(arr2, "keyword", "COMMERCIAL_OFFERING", raw=1.0, source_id="keyword:x")  # 0.6 clears
    weights = {k: dict(v, keyword=0.6) for k, v in WEIGHTS.items()}
    verdict = observe(arr2, POLICY, Calibrator(weights), type_confidence_floor=floors)
    assert verdict.distribution[0] == ("COMPANY", 0.7)
    assert verdict.state == STATE_TYPED and verdict.type_name == "COMMERCIAL_OFFERING"
    passed = [e for e in _events(verdict, "type_promotion")
              if e.inputs.get("evidence") == "quorum_refused"]
    assert passed and passed[0].inputs["considered"] == "COMPANY"
    assert _events(verdict, "quorum_gate")[0].inputs["candidate_type"] == "COMMERCIAL_OFFERING"


def test_a_runner_up_that_clears_still_contests():
    arr = MarkerArray()
    _vote(arr, "gliner", "COMMERCIAL_OFFERING", raw=0.839239)   # 0.587
    _vote(arr, "anchor", "COMPANY", source_id="anchor:COMPANY:x")  # 0.85, clears
    _vote(arr, "spacy", "COMMERCIAL_OFFERING")                  # 0.35 -> 0.937
    verdict = _observe(arr)
    assert verdict.state == STATE_AMBIGUOUS, verdict.state_label


def test_a_verdict_the_whole_pool_already_decides_reads_exactly_as_before():
    arr = MarkerArray()
    _vote(arr, "anchor", "COMMERCIAL_OFFERING", source_id="anchor:COMMERCIAL_OFFERING:x")
    _vote(arr, "spacy", "COMPANY")
    verdict = _observe(arr)
    dominance = _events(verdict, "dominance_test")
    assert len(dominance) == 1 and dominance[0].outcome == "applied"
    assert abs(dominance[0].inputs["value"] - 0.85 / 0.35) < 1e-9
    assert not [e for e in _events(verdict, "type_promotion")
                if e.inputs.get("evidence") == "quorum_refused"]


def test_one_relationship_seating_one_candidate_in_both_seats_votes_once_per_type():
    from kgspin_core.execution._seat_prior import BASIS_MODEL_PROPOSAL, seat_prior_markers

    obj = TypedObject(object_id="x", markers=MarkerArray(), attributes={"surface": "X"})
    first = seat_prior_markers([obj], predicate="competes_with", seat="subject",
                               type_name="COMPANY", weight=0.5, basis=BASIS_MODEL_PROPOSAL)
    second = seat_prior_markers([obj], predicate="competes_with", seat="object",
                                type_name="COMPANY", weight=0.5, basis=BASIS_MODEL_PROPOSAL)
    assert len(first) == 1 and second == [], "one relationship observed twice is one vote"
    other_type = seat_prior_markers([obj], predicate="offers", seat="object",
                                    type_name="COMMERCIAL_OFFERING", weight=0.5,
                                    basis=BASIS_MODEL_PROPOSAL)
    subject_type = seat_prior_markers([obj], predicate="offers", seat="subject",
                                      type_name="COMPANY", weight=0.5,
                                      basis=BASIS_MODEL_PROPOSAL)
    assert len(other_type) == 1 and len(subject_type) == 1, (
        "seats wanting DIFFERENT types are two claims and both vote")


def test_the_monotone_leash_compares_the_challengers_own_mass():
    from kgspin_core.algebra.reentry import _may_move

    arr = MarkerArray()
    _vote(arr, "gliner", "COMPANY", raw=1.0)
    _vote(arr, "keyword", "COMMERCIAL_OFFERING", raw=1.0, source_id="keyword:x")
    weights = {k: dict(v, keyword=0.6) for k, v in WEIGHTS.items()}
    floors = dict(FLOORS, COMPANY=0.9)
    challenger = observe(arr, POLICY, Calibrator(weights), type_confidence_floor=floors)
    incumbent_arr = MarkerArray()
    _vote(incumbent_arr, "anchor", "PERSON", source_id="anchor:PERSON:x")
    incumbent = observe(incumbent_arr, POLICY, Calibrator(weights), type_confidence_floor=floors)
    moved, why = _may_move(incumbent, challenger)
    # PERSON carries no mass in the challenger's pool, so 0.6 > 0.0 moves it —
    # and the number compared is COMMERCIAL_OFFERING's 0.6, not COMPANY's 0.7.
    assert moved and why == ""
