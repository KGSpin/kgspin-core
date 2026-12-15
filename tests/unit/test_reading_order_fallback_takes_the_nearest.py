"""Identical seat types, the registrant not a side, no parse: the edge is bound on reading order, so the subject is
the last candidate before the anchor and the object the first one at or after it, by position, whatever their mass."""
from types import SimpleNamespace

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import observe
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.spine_bindings import _seat_endpoints
from kgspin_core.flow.state import FlowState

POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)
WEIGHTS = {"COMPANY": {"gliner": 1.0, "spacy": 1.0, "seat_prior": 0.5}}
SEATS = {"subject_types": ["COMPANY"], "object_types": ["COMPANY"], "symmetric": False, "protagonist_role": None}


def _cand(name: str, pos: int, mass: float) -> TypedObject:
    markers = MarkerArray()
    markers.append(EvidenceMarker(source_id="gliner", family="gliner", type_name="COMPANY", raw_score=mass))
    obj = TypedObject(object_id=f"default:{name.lower()}", markers=markers,
                      attributes={"surface": name, "all_spans": [(pos, pos + len(name))]})
    obj.verdict = observe(markers, POLICY, Calibrator(WEIGHTS), type_confidence_floor={"COMPANY": 0.5})
    return obj


def _seat(cands, anchor_at):
    state = FlowState()
    step = CompiledStep(0, CAPABILITIES["bind_relationships"], (), {})
    hit = SimpleNamespace(predicate="merged_with", sentence_index=0)
    scope = [(o.attributes["all_spans"][0][0], o) for o in cands]
    pair = _seat_endpoints(state, step, hit, scope, anchor_at, SEATS, None, {o.object_id: o for o in cands},
                           [], None, [])
    return tuple(o.attributes["surface"] if o is not None else None for o in pair)


def test_both_sides_bind_the_nearest_candidates_not_the_lightest():
    cands = [_cand("Lorem", 0, 0.6), _cand("Ipsum", 10, 0.9), _cand("Dolor", 30, 0.6), _cand("Sit", 40, 0.9)]
    assert _seat(cands, anchor_at=20) == ("Ipsum", "Dolor")


def test_ties_at_one_position_take_the_heavier_on_both_sides():
    cands = [_cand("Ipsum Sit", 10, 0.9), _cand("Ipsum", 10, 0.6),
             _cand("Dolor", 30, 0.6), _cand("Dolor Amet", 30, 0.9)]
    assert _seat(cands, anchor_at=20) == ("Ipsum Sit", "Dolor Amet")


def test_the_seats_do_not_depend_on_the_input_order():
    from itertools import permutations
    cands = [_cand("Ipsum Sit", 10, 0.9), _cand("Ipsum", 10, 0.6),
             _cand("Dolor", 30, 0.6), _cand("Dolor Amet", 30, 0.9)]
    assert {_seat(list(p), anchor_at=20) for p in permutations(cands)} == {("Ipsum Sit", "Dolor Amet")}


def test_equal_mass_at_one_position_takes_the_smaller_id_on_both_sides():
    from itertools import permutations
    cands = [_cand("Lorem B", 10, 0.9), _cand("Lorem A", 10, 0.9),
             _cand("Dolor B", 30, 0.9), _cand("Dolor A", 30, 0.9)]
    assert {_seat(list(p), anchor_at=20) for p in permutations(cands)} == {("Lorem A", "Dolor A")}
