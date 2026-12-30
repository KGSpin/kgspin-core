"""The dropped-label vote never costs more than its weight (item 2; ledger
scope 2).

The Step-C flaw: the vote was cast at `discover_relationship_candidates`, where the seat rules read a candidate's
INDEPENDENT evidence before the collapse; Fennec Limited (COMPANY, mass 1.85) fell at a drop weight of 1.0 although
1.85 - 1.0 clears the 0.5 floor, because the vote also cost it its seat and seat prior. Now the vote is cast at the
collapse only (`observe_type`), and the seat steps after it never read it (`_agreeing_seat_mass`).

Fennec Limited is modelled by its evidence shape (lorem names are not needed: no surface is read): COMPANY from an
anchor (1.0), a seat prior (0.5) and spaCy (0.35) — agreeing mass 1.85 — with a dropped label on its span.
"""
from __future__ import annotations

import inspect

import pytest

from kgspin_core.algebra import Derivation, EvidenceMarker, TypedObject
from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.observation import STATE_TYPED, agreeing_votes, observe
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.capabilities.evidence_families import EVIDENCE_FAMILIES, MODEL_LABEL_DROP, MODEL_LABEL_DROP_KEY
from kgspin_core.flow import spine_bindings as sb

POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
FLOOR = {"COMPANY": 0.5}
GRID = (0.0, 0.25, 0.5, 0.75, 1.0)


def _weights(w):
    return {"COMPANY": {"anchor": 1.0, "seat_prior": 0.5, "spacy": 0.35, MODEL_LABEL_DROP: {"LAW": w}}}


def _fennec(with_vote: bool) -> TypedObject:
    o = TypedObject(object_id="default:fennec limited", attributes={"surface": "Fennec Limited"})
    for fam in ("anchor", "seat_prior", "spacy"):
        o.markers.append(EvidenceMarker(source_id=f"{fam}:COMPANY", family=fam, type_name="COMPANY", raw_score=1.0,
                                        derivation=Derivation("lorem", detail={})))
    if with_vote:
        o.markers.append(EvidenceMarker(source_id="model_label_drop:COMPANY:LAW", family=MODEL_LABEL_DROP,
                                        type_name="COMPANY", raw_score=1.0,
                                        derivation=Derivation(sb.LABEL_VOTE, detail={MODEL_LABEL_DROP_KEY: "LAW"})))
    return o


@pytest.mark.parametrize("w", GRID)
def test_fennec_limited_stands_at_every_weight_up_to_one(w):
    o = _fennec(with_vote=True)
    o.verdict = observe(o.markers, POLICY, Calibrator(_weights(w)), object_id=o.object_id,
                        type_confidence_floor=FLOOR)
    assert o.verdict.state == STATE_TYPED and o.verdict.type_name == "COMPANY"
    # the collapse subtracts the vote ONCE, at its weight
    assert sum(agreeing_votes(o.verdict.counted, "COMPANY")[0].values()) == pytest.approx(1.85 - w)
    # the seat steps after the collapse read the evidence FOR the seat type: the vote costs no seat
    assert sb._agreeing_seat_mass(o, ["COMPANY"], {}) == pytest.approx(1.85)


def test_the_vote_is_cast_at_the_collapse_only():
    """No pre-collapse step casts it: the seat rules before the collapse never see it."""
    assert EVIDENCE_FAMILIES[MODEL_LABEL_DROP].emitted_by_steps == ("observe_type",)
    assert "_cast_label_votes" not in inspect.getsource(sb.discover_relationship_candidates)
    from kgspin_core.flow import bindings
    assert "_cast_label_votes" in inspect.getsource(bindings.observe_type)
