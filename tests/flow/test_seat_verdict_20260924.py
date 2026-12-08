"""ADR-100 element T (typing read at the seat). Element I is parked (rd/identity-seat-parked).

Invented names only (no filing text). The brand shape is REMICADE's on the ledger
(`artifacts/miss-traces.txt`): a model COMPANY vote, a COMPANY prior cast by an `acquired`
OBJECT seat, and the `offers` object seat's own OFFERING prior + sibling vote.
"""

from __future__ import annotations

from types import SimpleNamespace

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.observation import STATE_AMBIGUOUS, STATE_TYPED, observe
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.flow._seat_verdict import (
    AMBIGUOUS_NOT_SEATED, SEATED, SeatReads, reads_seat, seat_decision, seat_verdict,
)

POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)
WEIGHTS = {"COMPANY": {"gliner": 0.7, "spacy": 0.35, "seat_prior": 0.5},
           "COMMERCIAL_OFFERING": {"seat_prior": 0.7, "sibling": 0.5}}
FAMILIES = {"COMPANY": {"ORG"}, "COMMERCIAL_OFFERING": {"PRODUCT"}}


def _m(family, type_name, raw, **detail):
    return EvidenceMarker(source_id=f"{family}:{detail.get('predicate', '')}:{detail.get('seat', '')}",
                          family=family, type_name=type_name, raw_score=raw,
                          derivation=Derivation(family if family != "gliner" else "model_ner",
                                                detail=detail))


def _brand(*, spacy=False):
    arr = MarkerArray()
    arr.append(_m("gliner", "COMPANY", 0.75))
    if spacy:
        arr.append(_m("spacy", "COMPANY", 1.0))
    arr.append(_m("seat_prior", "COMPANY", 1.0, predicate="acquired", seat="object", basis="declared_anchor"))
    arr.append(_m("seat_prior", "COMMERCIAL_OFFERING", 1.0, predicate="offers", seat="object", basis="cue_claim"))
    arr.append(_m("sibling", "COMMERCIAL_OFFERING", 0.4167, predicate="offers", list_unit="9:colon_list"))
    cal = Calibrator(WEIGHTS)
    g = observe(arr, POLICY, cal, object_id="default:velmora")
    return SimpleNamespace(object_id="default:velmora", markers=arr, verdict=g, generation=0,
                           attributes={"surface": "VELMORA"}), cal


def _sv(obj, cal, predicate, seat):
    return seat_verdict(obj, predicate, seat, policy=POLICY, calibrator=cal, eligibility=None,
                        floors={"COMPANY": 0.5, "COMMERCIAL_OFFERING": 0.5})


def test_the_global_verdict_pools_another_predicates_prior_and_is_ambiguous():
    obj, _ = _brand()
    assert obj.verdict.state == STATE_AMBIGUOUS


def test_a_seat_reads_only_its_own_seat_cast_markers():
    obj, _ = _brand()
    keep = {m.marker_id for m in obj.markers if reads_seat(m, "offers", "object")}
    fams = {(m.family, (m.derivation.detail or {}).get("predicate")) for m in obj.markers
            if m.marker_id in keep}
    assert ("seat_prior", "acquired") not in fams
    assert ("seat_prior", "offers") in fams and ("sibling", "offers") in fams
    keep_acq = {m.family for m in obj.markers if reads_seat(m, "acquired", "object")}
    assert "sibling" not in keep_acq          # an offers list's sibling vote is not the acquired seat's
    assert not reads_seat(obj.markers.all()[1], "acquired", "subject")   # the object seat's prior


def test_the_offers_seat_types_the_brand_the_global_verdict_left_ambiguous():
    obj, cal = _brand()
    sv = _sv(obj, cal, "offers", "object")
    assert sv.verdict.state == STATE_TYPED and sv.verdict.type_name == "COMMERCIAL_OFFERING"
    assert seat_decision(sv, ("COMMERCIAL_OFFERING",), FAMILIES) == SEATED
    led = sv.ledger()
    assert led["global_state"] == STATE_AMBIGUOUS and led["seat_rho"] and led["excluded_markers"]
    # the markers the seat excluded keep their ids (MarkerArray.subset)
    assert {x[0] for x in led["excluded_markers"]} == {2}   # the acquired seat's prior


def test_an_ambiguous_seat_is_never_seated():
    obj, cal = _brand(spacy=True)      # models COMPANY 0.525 + 0.35 vs the seat's OFFERING 0.908
    sv = _sv(obj, cal, "offers", "object")
    assert sv.verdict.state == STATE_AMBIGUOUS
    assert seat_decision(sv, ("COMMERCIAL_OFFERING",), FAMILIES) == AMBIGUOUS_NOT_SEATED


def test_a_locked_verdict_is_read_unchanged_at_every_seat():
    obj, cal = _brand()
    from dataclasses import replace
    obj.verdict = replace(obj.verdict, locked=True)
    sv = _sv(obj, cal, "offers", "object")
    assert sv.locked and sv.verdict is obj.verdict


def test_a_flow_with_no_observation_step_reads_the_global_verdict():
    obj, cal = _brand()
    common = dict(policy=POLICY, calibrator=cal, eligibility=None, floors={}, bar=None,
                  families=FAMILIES, seat_types_of=lambda p, r: ("COMMERCIAL_OFFERING",))
    off = SeatReads({"default:velmora": [obj]}, enabled=False, **common)
    on = SeatReads({"default:velmora": [obj]}, enabled=True, **common)
    assert off.read("default:velmora", "offers", "object")[0] == AMBIGUOUS_NOT_SEATED
    assert on.read("default:velmora", "offers", "object")[0] == SEATED


def test_a_declared_seat_ratio_is_read_and_named():
    obj, cal = _brand(spacy=True)
    sv = seat_verdict(obj, "offers", "object", policy=POLICY, calibrator=cal, eligibility=None,
                      floors={}, seat_threshold=1.0)
    assert sv.threshold == 1.0 and sv.threshold_source == "relationships.offers.seats.object.dominance_ratio"
