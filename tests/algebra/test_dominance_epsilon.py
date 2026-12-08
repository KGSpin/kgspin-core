"""The dominance test carries a declared epsilon (ruling 2026-09-02).

A 6e-8 drift in fingerprint payloads compiled in two environments flipped an
AMBIGUOUS seat on the fan-out spine. Within DOMINANCE_EPSILON of the threshold
the verdict is AMBIGUOUS by contract; a perturbation of 1e-7 on a payload
yields the identical verdict on either side of the tie.
"""
from __future__ import annotations

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.observation import STATE_AMBIGUOUS, STATE_TYPED, observe
from kgspin_core.capabilities.contracts import DOMINANCE_EPSILON, ObservationPolicy

POLICY = ObservationPolicy(2, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)
# calibrated mass = weight x raw_score, summed under `family_collapsed`:
# COMPANY 2 x 0.25 = 0.5 against PERSON 2 x 0.2 = 0.4, a ratio of exactly 1.25.
WEIGHTS = {"COMPANY": {"spacy": 0.25, "gliner": 0.25},
           "PERSON": {"spacy": 0.2, "gliner": 0.2}}


def _verdict(person_raw: float, company_raw: float = 1.0):
    """Two families on EACH type — the shape the dominance test is about.

    THE FIXTURE MOVED (build 1) and the
    contract did not.  It used to be one spaCy COMPANY marker against one
    GLiNER PERSON marker, and under the AGREEMENT quorum that array never
    reaches the dominance test at all: whichever type tops the distribution has
    exactly one family voting for it, so `quorum_gate` refuses at `agreeing=1`
    and the verdict is UNKNOWN before any ratio is computed.  That new answer
    is pinned in `tests/algebra/test_agreement_quorum_20260912.py`; this file
    is about the EPSILON, so the array now carries two agreeing families per
    type and the masses (0.5 against 0.4) are exactly what they were.
    """
    arr = MarkerArray()
    for source, family in (("spacy", "spacy"), ("gliner", "gliner")):
        arr.append(EvidenceMarker(source_id=source, family=family, type_name="COMPANY",
                                  raw_score=company_raw,
                                  derivation=Derivation("model_ner", detail={"score_source": "spacy"})))
    for source, family in (("spacy:2", "spacy"), ("gliner:2", "gliner")):
        arr.append(EvidenceMarker(source_id=source, family=family, type_name="PERSON",
                                  raw_score=person_raw,
                                  derivation=Derivation("fingerprint", detail={"score_source": "payload"})))
    return observe(arr, POLICY, Calibrator(WEIGHTS))


def test_a_payload_perturbed_by_1e_7_yields_the_identical_verdict_at_a_near_tie():
    exact = _verdict(1.0)                      # ratio == threshold
    plus = _verdict(1.0 - 1e-7)                # ratio a hair ABOVE the threshold
    minus = _verdict(1.0, 1.0 - 1e-7)          # ratio a hair below
    assert exact.state == plus.state == minus.state == STATE_AMBIGUOUS
    assert exact.reason == plus.reason == minus.reason == "ambiguous_near_tie"


def test_the_epsilon_is_declared_and_clear_margins_still_decide():
    assert DOMINANCE_EPSILON == 1e-6
    assert _verdict(0.9).state == STATE_TYPED and _verdict(0.9).type_name == "COMPANY"   # ratio 1.389
    assert _verdict(1.0, 1.0).state == STATE_AMBIGUOUS
    low = _verdict(1.0, 0.9)                     # ratio 1.125: below, a margin, not a near tie
    assert low.state == STATE_AMBIGUOUS and low.reason == "ambiguous_margin"
    tie = _verdict(1.0, 0.8)                     # 0.4 vs 0.4: an exact tie
    assert tie.state == STATE_AMBIGUOUS and tie.reason == "ambiguous_tie"


def test_the_ledger_event_carries_the_epsilon_and_the_near_tie_flag():
    v = _verdict(1.0 - 1e-7)
    ev = [e for e in v.events if e.mechanism == "dominance_test"]
    assert ev and ev[0].inputs["epsilon"] == DOMINANCE_EPSILON and ev[0].inputs["near_tie"] is True
    assert ev[0].outcome == "refused"
