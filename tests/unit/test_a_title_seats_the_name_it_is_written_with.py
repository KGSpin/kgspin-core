"""Seats that want different types: a trigger that is the title written with a name seats that name, however heavy the
other names of the sentence are. Every other trigger seats the heaviest. Every name is invented."""
from types import SimpleNamespace

import pytest

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import observe
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import ObservationPolicy
from tests._step import compiled_step
from kgspin_core.flow.spine_bindings import _seat_endpoints
from kgspin_core.flow.state import FlowState

TEXT = "Orvik Corporation heard Chairman Cedar Marlowe, President Wren Adair and Hollis Tarn, its chairman."
POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
WEIGHTS = {t: {"gliner": 1.0} for t in ("COMPANY", "LEADER")}
HOLDS = {"subject_types": ["LEADER"], "object_types": ["COMPANY"], "symmetric": False, "protagonist_role": None}
LED_BY = {**HOLDS, "subject_types": ["COMPANY"], "object_types": ["LEADER"]}


def _cand(name, type_name, mass, title=None):
    at = TEXT.index(name)
    attrs = {"surface": name, "all_spans": [(at, at + len(name))]}
    if title:
        start = TEXT.index(f"{title} {name}")
        attrs["titled_forms"] = [{"surface": f"{title} {name}", "span": (start, at + len(name))}]
    markers = MarkerArray()
    markers.append(EvidenceMarker(source_id="gliner", family="gliner", type_name=type_name, raw_score=mass))
    obj = TypedObject(object_id=f"default:{name.lower()}", markers=markers, attributes=attrs)
    obj.verdict = observe(markers, POLICY, Calibrator(WEIGHTS), type_confidence_floor={"COMPANY": 0.5, "LEADER": 0.5})
    return obj


def _seated(trigger, seats, marlowe=0.6, adair=0.6, tarn=0.6):
    cands = [_cand("Orvik Corporation", "COMPANY", 0.9), _cand("Cedar Marlowe", "LEADER", marlowe, "Chairman"),
             _cand("Wren Adair", "LEADER", adair, "President"), _cand("Hollis Tarn", "LEADER", tarn)]
    at = TEXT.index(trigger)
    hit = SimpleNamespace(predicate="holds", sentence_index=0, anchor_start=at, anchor_end=at + len(trigger))
    pair = _seat_endpoints(FlowState(), compiled_step(0, CAPABILITIES["bind_relationships"], (), {}), hit,
                           [(o.attributes["all_spans"][0][0], o) for o in cands], at, seats, None,
                           {o.object_id: o for o in cands}, [], None, [])
    return tuple(o.attributes["surface"] for o in pair)


@pytest.mark.parametrize("trigger, name", [("Chairman", "Cedar Marlowe"), ("President", "Wren Adair")])
@pytest.mark.parametrize("masses", [{}, {"tarn": 0.95}, {"marlowe": 0.95}, {"adair": 0.95}])
def test_each_title_seats_its_own_name_whatever_the_others_weigh(trigger, name, masses):
    assert _seated(trigger, HOLDS, **masses) == (name, "Orvik Corporation")
    assert _seated(trigger, LED_BY, **masses) == ("Orvik Corporation", name)


@pytest.mark.parametrize("trigger", ["heard", "chairman"])
def test_a_trigger_written_with_no_name_seats_the_heaviest(trigger):
    assert _seated(trigger, HOLDS, tarn=0.95) == ("Hollis Tarn", "Orvik Corporation")
    assert _seated(trigger, HOLDS, adair=0.95) == ("Wren Adair", "Orvik Corporation")


def test_a_titled_name_that_is_no_candidate_for_the_seat_leaves_the_order_as_it_was():
    assert _seated("Chairman", HOLDS, marlowe=0.0, adair=0.95) == ("Wren Adair", "Orvik Corporation")
