"""BUG-412 — one family's votes do not add up to a win the family could not earn once.



THE RULING. 2026-09-12: *"priors and scoreless families at 0.5 — counts,
never wins alone."* AMENDMENT-3 made that a MASS rule: a type settles where its
agreeing families' summed calibrated mass is STRICTLY greater than
``ontology.<T>.confidence_floor``, and 0.5 against a 0.5 floor is "never alone".

WHAT THE ENGINE DID. The sum was over MARKERS, not over FAMILIES. The seat prior
casts one vote per (predicate, seat) — ``seat_prior:<p>:<seat>`` — so a member
seated by two relationships carried two markers with two source ids, dedupe
kept both, and the quorum read::

    quorum_gate applied  agreeing=['seat_prior'] mass=1.0 floor=0.5

One family, 1.0 > 0.5, TYPED. On the NVDA 10-K (``fan_out_deep``) that is how
``If`` and ``These`` became COMPANY. Neither the strict comparison nor the family
count was at fault: the COUNT said one family, and the MASS let that one family
weigh twice.

THE FIX IS GENERAL, NOT A SEAT-PRIOR CASE (ADR-073 rejects both a prior special
case and a scored/scoreless split). In the settling test each agreeing family
contributes its STRONGEST single calibrated vote. That is already what dedupe
does for a family whose producer uses one bare source id (spaCy, GLiNER); it
now holds for the families whose producers mint a source id per token or per
predicate. The pooled distribution and the dominance test are untouched —
AMENDMENT-3 changes what SETTLES, not what OUTRANKS.

Model-free; lorem-shaped names.
"""

from __future__ import annotations

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.observation import STATE_TYPED, STATE_UNKNOWN, observe
from kgspin_core.capabilities.contracts import ObservationPolicy

POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)
FLOORS = {"ALPHA": 0.5, "BETA": 0.5}
WEIGHTS = {t: {"seat_prior": 0.5, "anchor": 0.85, "keyword": 0.3, "gliner": 0.7}
           for t in FLOORS}


def _prior(arr: MarkerArray, predicate: str, seat: str, type_name: str = "ALPHA"):
    arr.append(EvidenceMarker(
        source_id=f"seat_prior:{predicate}:{seat}", family="seat_prior",
        type_name=type_name, raw_score=1.0,
        derivation=Derivation("seat_prior", detail={"predicate": predicate,
                                                   "seat": seat})))


def _gate(verdict):
    return next(e for e in verdict.events if e.mechanism == "quorum_gate")


def _observe(arr, oid="default:lorem"):
    return observe(arr, POLICY, Calibrator(WEIGHTS), object_id=oid,
                   type_confidence_floor=FLOORS)


def test_a_prior_seated_by_two_relationships_still_does_not_win_alone():
    """The NVDA `If` shape: seat_prior only, two fixed points, 0.5 each."""
    arr = MarkerArray()
    _prior(arr, "lorem_rel_a", "subject")
    _prior(arr, "lorem_rel_b", "subject")
    verdict = _observe(arr, "default:if")
    gate = _gate(verdict)
    assert gate.inputs["agreeing_families"] == ["seat_prior"]
    assert gate.inputs["agreeing_mass"] == 0.5, (
        "one family weighs its strongest vote in the settling test; 1.0 here is "
        "the defect — the prior winning alone by being seated twice")
    assert gate.outcome == "refused"
    assert verdict.state == STATE_UNKNOWN
    assert verdict.reason == "agreeing_mass_below_floor"


def test_three_fixed_points_are_no_different_from_one():
    arr = MarkerArray()
    for pred, seat in (("lorem_rel_a", "subject"), ("lorem_rel_b", "subject"),
                       ("lorem_rel_b", "object")):
        _prior(arr, pred, seat)
    verdict = _observe(arr, "default:these")
    assert _gate(verdict).inputs["agreeing_mass"] == 0.5
    assert verdict.state == STATE_UNKNOWN


def test_the_ledger_names_the_votes_it_did_not_add():
    """R10: the collapse is visible — per-family mass and the stacked count."""
    arr = MarkerArray()
    _prior(arr, "lorem_rel_a", "subject")
    _prior(arr, "lorem_rel_b", "subject")
    gate = _gate(_observe(arr))
    assert gate.inputs["agreeing_mass_by_family"] == {"seat_prior": 0.5}
    assert gate.inputs["same_family_votes_not_added"] == {"seat_prior": 1}
    assert "strongest single vote" in gate.reason


def test_the_prior_still_counts_beside_a_second_family():
    """`services`: gliner + prior clears the floor — the prior COUNTS."""
    arr = MarkerArray()
    _prior(arr, "lorem_rel_a", "object")
    _prior(arr, "lorem_rel_b", "object")
    arr.append(EvidenceMarker(
        source_id="gliner", family="gliner", type_name="ALPHA", raw_score=0.1,
        derivation=Derivation("model_ner", detail={"score_source": "gliner"})))
    verdict = _observe(arr)
    gate = _gate(verdict)
    assert gate.inputs["agreeing_families"] == ["gliner", "seat_prior"]
    assert gate.inputs["agreeing_mass"] == 0.57   # 0.07 + 0.5, not 0.07 + 1.0
    assert verdict.state == STATE_TYPED and verdict.type_name == "ALPHA"


def test_a_prior_weighted_above_the_floor_still_wins_alone_that_is_the_artifacts_lever():
    """Core holds no weight: a tuner that sets the prior to 0.7 has said it may."""
    arr = MarkerArray()
    _prior(arr, "lorem_rel_a", "subject")
    verdict = observe(arr, POLICY, Calibrator({"ALPHA": {"seat_prior": 0.7}}),
                      object_id="default:lever", type_confidence_floor=FLOORS)
    assert verdict.state == STATE_TYPED


def test_the_collapse_is_general_not_a_seat_prior_case():
    """Two keyword tokens of one family at 0.3 each: 0.3, not 0.6 — refused.

    ADR-073 rejected a prior-only rule and a scored/scoreless split; the same
    arithmetic must hold for every family whose producer mints a source id per
    token.
    """
    arr = MarkerArray()
    for kw in ("lorem", "ipsum"):
        arr.append(EvidenceMarker(
            source_id=f"keyword:ALPHA:{kw}", family="keyword", type_name="ALPHA",
            raw_score=1.0, derivation=Derivation("keyword_capture", detail={"kw": kw})))
    gate = _gate(_observe(arr))
    assert gate.inputs["agreeing_mass"] == 0.3
    assert gate.outcome == "refused"


def test_the_pool_weighs_what_the_quorum_settles_on():
    """RETRACTED BY BUG-419 (2026-09-16): this test used to pin "what OUTRANKS
    is unchanged — pooled BETA mass keeps both prior votes" (BETA 1.0 over an
    ALPHA anchor 0.85, candidate BETA, verdict UNKNOWN). That is the App Store
    defect exactly: two prior votes led the ORDER on a quantity the quorum does
    not count, and a type that clears (ALPHA 0.85) was displaced into an
    abstention. The pool now carries each family's strongest vote, so ALPHA
    leads, clears and types; BETA's second vote is still COUNTED and not added.
    """
    arr = MarkerArray()
    _prior(arr, "lorem_rel_a", "subject", "BETA")
    _prior(arr, "lorem_rel_b", "subject", "BETA")
    arr.append(EvidenceMarker(
        source_id="anchor:ALPHA:x", family="anchor", type_name="ALPHA",
        raw_score=1.0, derivation=Derivation("anchor_assert", detail={})))
    verdict = _observe(arr)
    assert dict(verdict.distribution) == {"ALPHA": 0.85, "BETA": 0.5}
    gate = _gate(verdict)
    assert gate.inputs["candidate_type"] == "ALPHA"
    assert verdict.state == STATE_TYPED and verdict.type_name == "ALPHA"
