"""build 1 — the quorum is agreeing MASS.

**AMENDMENT-3.**  A type SETTLES when (a) at least
``quorum_min_families`` families vote FOR IT and (b) the SUM of their calibrated
masses is STRICTLY GREATER than that type's ``ontology.<T>.confidence_floor``.

THIS FILE HAS BEEN THROUGH BOTH RULES IN ONE DAY, and the history is the point.
The first attempt counted families active ANYWHERE (any type), which let a seat
prior at 0.5 settle COVID-19 against a spaCy vote for something else.  The
second counted AGREEING families — right question, wrong instrument, and the
filings said so within one measurement: a ® mark is ONE family and spaCy
disagrees with it, so eleven real Apple products abstained while ``services``,
which two generic model votes AGREE on, typed.  Agreement between observers is
anti-correlated with correctness on this bed.  Mass is the quantity that
separates them, and the rule "counts, never wins alone" turns out to be a
statement about the prior's WEIGHT against the floor, not about cardinality.

The three consequences AMENDMENT-3 §2 names, at the layer the decision is made:

    iPad ®     anchor 0.85 alone          0.85 >  0.5  -> TYPED
    COVID-19   seat_prior 0.5 alone       0.50 !> 0.5  -> UNTYPED
    services   gliner 0.56 + prior 0.5    1.06 >  0.5  -> TYPED  (a CONTENT
               issue for the tuner's generic-noun sieve, asserted not hidden)

MUST FAIL at 21b5a42 (no agreement test at all) and at the intermediate
agreeing-COUNT engine (which refuses iPad ® and admits services on the count).
"""

from __future__ import annotations

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.observation import (
    STATE_TYPED, STATE_UNKNOWN, observe,
)
from kgspin_core.capabilities.contracts import ObservationPolicy

#: What blueprint sets in v6.3.12: `quorum_min_families: 1`.  The count is now a
#: floor on BREADTH and the mass test is what decides; a 1 makes that explicit
#: rather than leaving a second gate half-armed.
POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)

#: The artifact of record's own per-type floors — `ontology.<T>.confidence_floor`
#: is 0.5 for all four types in financial-v6.3.11 (59ed234b).  Core holds none of
#: these; they are here because a test of a mass rule that invented its own floor
#: would be testing arithmetic rather than the artifact's lever.
FLOORS = {"COMMERCIAL_OFFERING": 0.5, "COMPANY": 0.5}

#: The weights the artifact of record declares for the two families in play,
#: as the ledger recorded them: spaCy normalised to 0.35, the seat prior the
#: the stated 0.5 ("priors and scoreless families at 0.5").
WEIGHTS = {
    "COMMERCIAL_OFFERING": {"seat_prior": 0.5, "spacy": 0.35, "gliner": 0.7,
                            "anchor": 0.85},
    "COMPANY": {"seat_prior": 0.5, "spacy": 0.35, "gliner": 0.7,
                "anchor": 0.85},
}


def _quorum(verdict):
    return next(e for e in verdict.events if e.mechanism == "quorum_gate")


def _covid19_array() -> MarkerArray:
    """AAPL ``discovery_deep``, candidate ``default:covid19``.

    Ledger, verbatim in shape: spaCy COMPANY twice (normalised 0.35), seat
    prior COMMERCIAL_OFFERING 0.5.

    BOTH spaCy markers carry the family's bare `source_id`, which is what the
    producer emits and therefore what the A12 leash collapsed on the real run:
    the pooled COMPANY mass in the ledger is 0.35, not 0.70.  It matters to the
    fixture — two surviving markers would put COMPANY on top and the array
    would be a different measurement from the one this test is derived from.
    """
    arr = MarkerArray()
    for _mention in ("sentence 311", "sentence 407"):
        arr.append(EvidenceMarker(
            source_id="spacy", family="spacy", type_name="COMPANY",
            raw_score=1.0,
            derivation=Derivation("model_ner",
                                  detail={"score_source": "spacy",
                                          "mention": _mention})))
    arr.append(EvidenceMarker(
        source_id="seat_prior", family="seat_prior",
        type_name="COMMERCIAL_OFFERING", raw_score=1.0,
        derivation=Derivation("seat_prior", detail={"predicate": "offers"})))
    return arr


def _ipad_array() -> MarkerArray:
    """AAPL ``discovery_deep``, a ®-marked product: ONE anchor family, alone.

    The shape that the agreeing-COUNT engine refused and that removed eleven
    real products from the AAPL graph.  One family votes, at the artifact's
    `ontology.COMMERCIAL_OFFERING.evidence_weights.anchor` of 0.85, and spaCy disagrees
    with it — which is what a distinctive brand name looks like to a general
    NER model.
    """
    arr = MarkerArray()
    arr.append(EvidenceMarker(
        source_id="anchor", family="anchor", type_name="COMMERCIAL_OFFERING",
        raw_score=1.0,
        derivation=Derivation("anchor_assert", detail={"role": "delimiter"})))
    arr.append(EvidenceMarker(
        source_id="spacy", family="spacy", type_name="COMPANY", raw_score=1.0,
        derivation=Derivation("model_ner", detail={"score_source": "spacy"})))
    return arr


def _services_array() -> MarkerArray:
    """AAPL ``discovery_deep``, the generic noun ``services``.

    GLiNER really does vote COMMERCIAL_OFFERING for it, at 0.8 raw against the
    artifact's 0.7 weight, and the seat prior agrees.  1.06 clears the floor and
    the engine types it.  **That is a CONTENT result and it is asserted, not
    engineered around** — a common noun the model genuinely reads as an offering
    is the tuner's generic-noun sieve to remove, in the bundle, where domain
    vocabulary lives.
    """
    arr = MarkerArray()
    arr.append(EvidenceMarker(
        source_id="gliner", family="gliner", type_name="COMMERCIAL_OFFERING",
        raw_score=0.8,
        derivation=Derivation("model_ner", detail={"score_source": "gliner"})))
    arr.append(EvidenceMarker(
        source_id="seat_prior", family="seat_prior",
        type_name="COMMERCIAL_OFFERING", raw_score=1.0,
        derivation=Derivation("seat_prior", detail={"predicate": "offers"})))
    return arr


def _observe(array, object_id):
    return observe(array, POLICY,
                   Calibrator(WEIGHTS, type_paths={
                       "COMMERCIAL_OFFERING": "ontology.PRODUCT.COMMERCIAL_OFFERING"}),
                   object_id=object_id,
                   type_confidence_floor=FLOORS)


# ==========================================================================
# AMENDMENT-3 §2 — the three consequences, each as its own arithmetic
# ==========================================================================

def test_a_lone_prior_at_the_floor_does_not_settle_the_type():
    """COVID-19: seat_prior 0.5 alone, floor 0.5. 0.5 is NOT > 0.5 -> UNKNOWN.

    "Counts, never wins alone" IS the strict inequality: the prior's weight is set
    weight to exactly the floor, so a prior standing by itself lands exactly on
    the bar and never above it. One more observer of any weight clears it.
    """
    verdict = _observe(_covid19_array(), "default:covid19")
    assert verdict.state == STATE_UNKNOWN
    assert verdict.reason == "agreeing_mass_below_floor", (
        "and the abstention names the MASS half — 'too few families agreed' "
        "and 'the agreeing families did not outweigh the floor' are different "
        "findings and a tuner acts on them differently")

    gate = _quorum(verdict)
    assert gate.outcome == "refused"
    assert gate.inputs["agreeing"] == 1
    assert gate.inputs["present"] == 2
    assert gate.inputs["agreeing_mass"] == 0.5
    assert gate.inputs["value_used"] == 0.5
    assert gate.inputs["bundle_key"] == (
        "ontology.PRODUCT.COMMERCIAL_OFFERING.confidence_floor")
    assert gate.inputs["count_met"] is True, (
        "the COUNT half passes at quorum_min_families=1 — it is the MASS half "
        "that refuses, and the ledger has to say which")
    assert gate.inputs["mass_met"] is False
    assert "mass=0.5 floor=0.5" in gate.reason


def test_a_lone_anchor_above_the_floor_settles_the_type():
    """iPad ®: anchor 0.85 alone, floor 0.5. 0.85 > 0.5 -> TYPED.

    THE ELEVEN PRODUCTS RETURN. This array is exactly what the agreeing-COUNT
    engine refused: one family, with a second family disagreeing. Under the
    mass rule the mark carries its own weight and the disagreement costs it
    nothing it did not already lose in the dominance test.
    """
    verdict = _observe(_ipad_array(), "default:ipad")
    gate = _quorum(verdict)
    assert gate.outcome == "applied"
    assert gate.inputs["agreeing"] == 1
    assert gate.inputs["agreeing_mass"] == 0.85
    assert gate.inputs["mass_met"] is True
    assert verdict.state == STATE_TYPED
    assert verdict.type_name == "COMMERCIAL_OFFERING"


def test_two_agreeing_families_clear_the_floor_and_the_generic_noun_types():
    """services: gliner 0.56 + prior 0.5 = 1.06 > 0.5 -> TYPED.

    A CONTENT result, stated. The engine is not wrong here: GLiNER votes
    COMMERCIAL_OFFERING for the word `services` and the seat prior agrees, so
    two families really do carry it over the floor. Removing it is the tuner's
    common-noun object sieve in the v6.3.12 bundle — engine code holding a list
    of generic nouns is the thing this repo does not do.
    """
    verdict = _observe(_services_array(), "default:services")
    gate = _quorum(verdict)
    assert gate.outcome == "applied"
    assert gate.inputs["agreeing"] == 2
    assert gate.inputs["agreeing_mass"] == 1.06
    assert verdict.state == STATE_TYPED
    assert verdict.type_name == "COMMERCIAL_OFFERING"


def test_the_count_half_still_binds_where_the_artifact_asks_for_breadth():
    """`quorum_min_families` is not dead: at 2 it refuses the lone mark.

    Blueprint sets 1 in v6.3.12, but the key keeps its meaning and a domain
    that wants breadth can still ask for it. Pinned so the count half is not
    quietly unreachable — a gate nobody can arm is a gate that has been removed
    without anyone saying so.
    """
    strict = ObservationPolicy(2, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
    verdict = observe(_ipad_array(), strict, Calibrator(WEIGHTS),
                      object_id="default:ipad", type_confidence_floor=FLOORS)
    gate = _quorum(verdict)
    assert gate.outcome == "refused"
    assert gate.inputs["count_met"] is False
    assert gate.inputs["mass_met"] is True, (
        "the mass cleared; it is the COUNT that refuses here")
    assert verdict.reason == "quorum_not_met"


def test_a_type_the_artifact_declares_no_floor_for_is_judged_by_none():
    """Core holds no floor. An absent cell is not 0.0 and not 1.0.

    The pre-AMENDMENT-3 behaviour on the count alone, and the ledger says which
    case it was rather than printing a number nobody wrote.
    """
    verdict = observe(_ipad_array(), POLICY, Calibrator(WEIGHTS),
                      object_id="default:ipad", type_confidence_floor={})
    gate = _quorum(verdict)
    assert gate.outcome == "applied"
    assert gate.inputs["value_used"] is None
    assert gate.inputs["mass_met"] is True
    assert "no floor is declared for it" in gate.reason
    assert "core holds no floor of its own" in gate.reason


def test_the_gate_reports_when_no_type_carries_mass():
    """No distribution ⇒ no candidate to weigh, and the gate says so.

    R10: the gate reports whether or not it changed anything, and "there was
    nothing to weigh" must not read as "the mass fell short".
    """
    arr = MarkerArray()
    arr.append(EvidenceMarker(
        source_id="spacy", family="spacy", type_name="COMPANY", raw_score=1.0,
        derivation=Derivation("model_ner", detail={"score_source": "spacy"})))
    verdict = observe(arr, POLICY, Calibrator({"COMPANY": {"spacy": 0.0}}),
                      object_id="default:zeroed", type_confidence_floor=FLOORS)
    gate = _quorum(verdict)
    assert gate.outcome == "refused"
    assert "agreeing=0" in gate.reason
    assert gate.inputs["candidate_type"] is None
    assert verdict.state == STATE_UNKNOWN


def test_the_present_count_is_still_carried_for_the_diff():
    """`present` is what the count used to be, and it stays on the line.

    Two engines' runs of one document are only comparable if the ledger says
    what each gate saw, and the sprint moved this gate twice.
    """
    verdict = _observe(_covid19_array(), "default:covid19")
    gate = _quorum(verdict)
    assert gate.inputs["present"] == 2
    assert sorted(gate.inputs["active_families"]) == ["seat_prior", "spacy"]
    assert gate.inputs["agreeing_families"] == ["seat_prior"]
    assert set(verdict.active_families) == {"seat_prior", "spacy"}
