"""A model proposal an anchor re-assertion superseded is dropped at admission only while the superseding edge stands.

When a sieve removes the anchor's own edge, the proposal it replaced is judged as itself: it met every lever on its
own evidence, so no producer's refusal removed it and admission does not drop it.
"""
from types import SimpleNamespace

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import EvidenceMarker, MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import observe
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.capabilities.contracts import Graduation, ObservationPolicy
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


def _admit(monkeypatch, rels):
    monkeypatch.setattr(sb, "_rel_confidence_floors", lambda bundle: {})
    state = FlowState()
    state.put("entity_candidate", [_cand("Lorem", 0), _cand("Ipsum", 15)])
    state.put("relationship_candidate", rels)
    step = CompiledStep(0, CAPABILITIES["admit"], (), {}, graduation=Graduation(min_rel_support=0))
    ctx = SimpleNamespace(services={"bundle": minimal_native_bundle(), "calibrator": Calibrator(WEIGHTS)})
    sb.admit(state, step, ctx)
    return state


def _proposal():
    return dict(PAIR, confidence=0.9, evidence="Lorem supplies Ipsum.", source="hmodule",
                evidence_source="model_proposal", superseded_by="anchor")


def _anchor_edge():
    return dict(PAIR, confidence=0.3, evidence="Lorem supplies Ipsum.", source="trigger", evidence_source="anchor")


def test_a_superseded_proposal_whose_superseder_was_removed_is_admitted_as_itself(monkeypatch):
    state = _admit(monkeypatch, [_proposal()])
    (edge,) = state.get("admitted_relationship")
    assert (edge["source"], edge["confidence"]) == ("hmodule", 0.9)
    assert "superseded_by" not in edge
    codes = [e.inputs.get("reason_code") for e in state.signals.events]
    assert "superseding_edge_removed" in codes and "anchor_edge_over_proposal" not in codes


def test_a_superseded_proposal_whose_superseder_stands_is_dropped(monkeypatch):
    state = _admit(monkeypatch, [_proposal(), _anchor_edge()])
    (edge,) = state.get("admitted_relationship")
    assert edge["evidence_source"] == "anchor"
    codes = [e.inputs.get("reason_code") for e in state.signals.events]
    assert "anchor_edge_over_proposal" in codes and "superseding_edge_removed" not in codes


def test_an_edge_of_another_predicate_on_the_same_pair_does_not_keep_the_proposal_dropped(monkeypatch):
    # the superseder is gone; an edge of a DIFFERENT predicate on the same two endpoints is no superseder
    other = dict(_anchor_edge(), predicate="competes_with")
    state = _admit(monkeypatch, [_proposal(), other])
    admitted = {(e["predicate"], e["source"]) for e in state.get("admitted_relationship")}
    assert ("supplies", "hmodule") in admitted
    codes = [e.inputs.get("reason_code") for e in state.signals.events]
    assert "superseding_edge_removed" in codes
