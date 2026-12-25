"""A declared contradictor in a reading's sentence lowers what the reading is worth, once; its confidence is what was read."""
from types import SimpleNamespace

from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.state import FlowState


def test_the_reading_is_judged_on_its_worth_and_the_edge_carries_its_confidence(monkeypatch):
    # through the admit step: the worth is lowered by the weight once, and one contradictor event is recorded
    from kgspin_core.algebra.calibration import Calibrator
    from kgspin_core.algebra.markers import EvidenceMarker, MarkerArray
    from kgspin_core.algebra.objects import TypedObject
    from kgspin_core.algebra.observation import observe
    from kgspin_core.capabilities.contracts import Graduation, ObservationPolicy
    from tests._native_bundle_double import minimal_native_bundle

    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)
    weights = {"COMPANY": {"gliner": 1.0}}

    def _cand(name, at):
        markers = MarkerArray()
        markers.append(EvidenceMarker(source_id="gliner", family="gliner", type_name="COMPANY", raw_score=0.9))
        obj = TypedObject(object_id=f"default:{name.lower()}", markers=markers,
                          attributes={"surface": name, "all_spans": [(at, at + len(name))]})
        obj.verdict = observe(markers, policy, Calibrator(weights), type_confidence_floor={"COMPANY": 0.5})
        return obj

    monkeypatch.setattr(sb, "_seat_spec_of", lambda bundle, predicate: SimpleNamespace(weights={"contradictor": 0.25}))
    monkeypatch.setattr(sb, "_seat_decl", lambda bundle, predicate: {"contradictors": ["formerly"]})
    monkeypatch.setattr(sb, "_rel_confidence_floors", lambda bundle: {"supplies": {"anchor": 0.65}})
    state = FlowState()
    state.put("entity_candidate", [_cand("Lorem", 0), _cand("Ipsum", 25)])
    state.put("relationship_candidate", [{"subject": "default:lorem", "predicate": "supplies", "object": "default:ipsum",
                                          "confidence": 0.9, "evidence": "Lorem formerly supplied Ipsum.",
                                          "source": "lorem_src", "evidence_source": "anchor"}])
    step = CompiledStep(0, CAPABILITIES["admit"], (), {}, graduation=Graduation(min_rel_support=0))
    ctx = SimpleNamespace(services={"bundle": minimal_native_bundle(), "calibrator": Calibrator(weights)})
    real_mark, applied = sb._mark, []

    def _counting_mark(state, step, mechanism, outcome, reason, **inputs):
        if inputs.get("reason_code") == "contradictor_applied":
            applied.append(inputs["seat_choice"]["pairs"][0]["confidence"])
        return real_mark(state, step, mechanism, outcome, reason, **inputs)

    monkeypatch.setattr(sb, "_mark", _counting_mark)
    sb.admit(state, step, ctx)
    (edge,) = state.get("admitted_relationship")
    assert edge["confidence"] == 0.9
    assert applied == [0.65]
