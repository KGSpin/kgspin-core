"""An edge the text formed and a proposal for the same fact become one edge at admission, each reading on its own floor.

Neither takes the other's place: a gate that removes one leaves the other as it was, and the edge stands on whichever
reading reaches its own source's floor.
"""
from types import SimpleNamespace

import pytest

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import observe
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import Graduation, ObservationPolicy
from kgspin_core.flow import _formations as FM
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.state import FlowState
from tests._native_bundle_double import minimal_native_bundle

WEIGHTS = {"COMPANY": {"gliner": 1.0}}
PAIR = {"subject": "default:lorem", "predicate": "supplies", "object": "default:ipsum"}


def _cand(name, at):
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)
    markers = MarkerArray()
    markers.append(EvidenceMarker(source_id="gliner", family="gliner", type_name="COMPANY", raw_score=0.9))
    obj = TypedObject(object_id=f"default:{name.lower()}", markers=markers,
                      attributes={"surface": name, "all_spans": [(at, at + len(name))]})
    obj.verdict = observe(markers, policy, Calibrator(WEIGHTS), type_confidence_floor={"COMPANY": 0.5})
    return obj


def _admit(monkeypatch, rels, floors=None, aliases=(), layout=None):
    monkeypatch.setattr(sb, "_rel_confidence_floors", lambda bundle: floors or {})
    state = FlowState()
    short = [_cand(name, 30 + 9 * i) for i, (name, _full) in enumerate(aliases)]
    for obj, (_name, full) in zip(short, aliases):
        obj.attributes["resolves_to"] = full
    state.put("entity_candidate", [_cand("Lorem", 0), _cand("Ipsum", 15), *short])
    if layout:
        state.put("layout_document", [layout])
    state.put("relationship_candidate", rels)
    step = CompiledStep(0, CAPABILITIES["admit"], (), {}, graduation=Graduation(min_rel_support=0))
    ctx = SimpleNamespace(services={"bundle": minimal_native_bundle(), "calibrator": Calibrator(WEIGHTS)})
    sb.admit(state, step, ctx)
    return state


def _reading(producer, confidence, **over):
    return FM.record(producer=producer, element=FM.ANCHOR_TOKEN if producer == "anchor" else FM.NO_ELEMENT,
                     reason="hand_written", confidence=confidence, basis=FM.MEASURED, support_span=(0, 21),
                     sentence_index=0, **over)


def _proposal(confidence=0.9, **over):
    return dict(PAIR, confidence=confidence, evidence="Lorem supplies Ipsum.", source="hmodule",
                evidence_source="model_proposal", formations=[_reading("model_proposal", confidence)], **over)


def _anchor_edge(confidence=0.3, **over):
    return dict(PAIR, confidence=confidence, evidence="Lorem supplies Ipsum.", source="trigger",
                evidence_source="anchor", formations=[_reading("anchor", confidence)], **over)


FLOORS = {"supplies": {"anchor": 0.35, "model_proposal": 0.5, "cue_claim": 0.5}}


def _codes(state):
    return [e.inputs.get("reason_code") for e in state.signals.events]


def test_a_proposal_whose_companion_was_removed_is_admitted_as_itself(monkeypatch):
    state = _admit(monkeypatch, [_proposal()])
    (edge,) = state.get("admitted_relationship")
    assert (edge["source"], edge["confidence"]) == ("hmodule", 0.9)
    assert "one_edge_per_triple" not in _codes(state)


@pytest.mark.parametrize("order", [1, -1])
@pytest.mark.parametrize("model, anchor", [(0.9, 0.4), (0.55, 0.8)])
def test_two_edges_of_one_fact_are_one_with_the_stronger_reading_in_front(monkeypatch, model, anchor, order):
    state = _admit(monkeypatch, [_proposal(model), _anchor_edge(anchor)][::order], FLOORS)
    (edge,) = state.get("admitted_relationship")
    front = "model_proposal" if model > anchor else "anchor"
    assert (edge["evidence_source"], edge["confidence"]) == (front, max(model, anchor))
    assert set(edge["producers"]) == {"anchor", "model_proposal"} and edge["support"] == 2
    assert [f["stands"] for f in edge["formations"]] == [True, True]
    assert _codes(state).count("one_edge_per_triple") == 1


def test_each_reading_meets_its_own_floor_and_neither_lends_the_other_its_number(monkeypatch):
    # neither reaches its own floor, though the model's number is above the anchor's
    floors = {"supplies": {"anchor": 0.35, "model_proposal": 0.95, "cue_claim": 0.5}}
    state = _admit(monkeypatch, [_proposal(), _anchor_edge()], floors)
    assert state.get("admitted_relationship") == []
    (refused,) = [e for e in state.signals.events if e.mechanism == "rel_confidence_floor" and e.outcome == "refused"]
    assert (refused.inputs["evidence_source"], refused.inputs["score"]) == ("model_proposal", 0.9)
    assert len(refused.inputs["readings"]) == 2
    # one that does is enough, and it is the one in front
    (edge,) = _admit(monkeypatch, [_proposal(), _anchor_edge()], FLOORS).get("admitted_relationship")
    assert (edge["evidence_source"], edge["confidence"]) == ("model_proposal", 0.9)
    assert [f["stands"] for f in edge["formations"]] == [False, True]
    floors = {"supplies": {"anchor": 0.3, "model_proposal": 0.95, "cue_claim": 0.5}}
    (edge,) = _admit(monkeypatch, [_proposal(), _anchor_edge()], floors).get("admitted_relationship")
    assert (edge["evidence_source"], edge["confidence"]) == ("anchor", 0.3)


def test_an_edge_of_another_relationship_on_the_same_pair_is_another_fact(monkeypatch):
    other = dict(_anchor_edge(), predicate="competes_with")
    state = _admit(monkeypatch, [_proposal(), other])
    assert {(e["predicate"], e["source"]) for e in state.get("admitted_relationship")} == {
        ("supplies", "hmodule"), ("competes_with", "trigger")}
    assert "one_edge_per_triple" not in _codes(state)


def test_a_contradictor_lowers_the_reading_whose_sentence_holds_it(monkeypatch):
    spec = SimpleNamespace(weights={"contradictor": 0.5})
    monkeypatch.setattr(sb, "_seat_spec_of", lambda b, p: spec if p == "supplies" else None)
    monkeypatch.setattr(sb, "_seat_decl", lambda b, p: {"contradictors": ("ceased",)})
    text = "Lorem ceased and supplies Ipsum. Lorem supplies Ipsum."
    sentences = [{"index": 0, "start": 0, "end": 32, "text": text[:32]}, {"index": 1, "start": 33, "end": len(text), "text": text[33:]}]
    model = _proposal()
    model["formations"] = [dict(model["formations"][0], sentence_index=1)]
    floors = {"supplies": {"anchor": 0.3, "model_proposal": 0.4, "cue_claim": 0.5}}
    state = _admit(monkeypatch, [model, _anchor_edge(0.48)], floors, layout={"text": text, "sentences": sentences})
    (edge,) = state.get("admitted_relationship")
    worths = {f["producer"]: (f["worth"], f["stands"]) for f in edge["formations"]}
    assert worths == {"anchor": (0.0, False), "model_proposal": (0.9, True)}


# -- an edge formed under a name that later resolved to another's ---------------------------------------------------

SHORT = [("Lor", "default:lorem")]


def test_an_edge_a_resolution_moved_onto_a_triple_joins_it(monkeypatch):
    moved = {"subject": "default:lor"}
    for rels in ([{**_proposal(), **moved}, _anchor_edge()], [_anchor_edge(), {**_proposal(), **moved}],
                 [{**_anchor_edge(), **moved}, _proposal()]):
        (edge,) = _admit(monkeypatch, rels, aliases=SHORT).get("admitted_relationship")
        assert (edge["evidence_source"], edge["confidence"], edge["subject"]) == ("model_proposal", 0.9, "default:lorem")
        assert set(edge["producers"]) == {"anchor", "model_proposal"}


def test_two_edges_of_one_source_that_become_one_triple_are_one_edge(monkeypatch):
    for make, best in ((_proposal, 0.9), (_anchor_edge, 0.3)):
        weak, strong = {**make(0.2), "subject": "default:lor", "support": 2}, make(best)
        for rels in ([dict(weak), dict(strong)], [dict(strong), dict(weak)]):
            (edge,) = _admit(monkeypatch, rels, aliases=SHORT).get("admitted_relationship")
            assert (edge["confidence"], edge["support"]) == (best, 3)
