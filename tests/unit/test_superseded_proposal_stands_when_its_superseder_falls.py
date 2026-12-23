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


def _admit(monkeypatch, rels, floors=None, aliases=()):
    monkeypatch.setattr(sb, "_rel_confidence_floors", lambda bundle: floors or {})
    state = FlowState()
    short = [_cand(name, 30 + 9 * i) for i, (name, _full) in enumerate(aliases)]
    for obj, (_name, full) in zip(short, aliases):
        obj.attributes["resolves_to"] = full
    state.put("entity_candidate", [_cand("Lorem", 0), _cand("Ipsum", 15), *short])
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


def test_the_edge_that_supersedes_a_proposal_carries_the_stronger_confidence(monkeypatch):
    for proposal, anchor in ((0.9, 0.3), (0.55, 0.8)):
        (edge,) = _admit(monkeypatch, [dict(_proposal(), confidence=proposal), dict(_anchor_edge(), confidence=anchor)]
                         ).get("admitted_relationship")
        assert (edge["evidence_source"], edge["confidence"]) == ("anchor", max(proposal, anchor))
        assert set(edge["producers"]) == {"anchor", "model_proposal"}


def test_the_stronger_confidence_never_carries_an_anchors_edge_over_its_own_floor(monkeypatch):
    # the anchor's edge is below its floor, and so is the proposal below its own: neither stands
    floors = {"supplies": {"anchor": 0.35, "model_proposal": 0.95, "cue_claim": 0.5}}
    assert _admit(monkeypatch, [_proposal(), _anchor_edge()], floors).get("admitted_relationship") == []


def test_an_edge_of_another_predicate_on_the_same_pair_does_not_keep_the_proposal_dropped(monkeypatch):
    # the superseder is gone; an edge of a DIFFERENT predicate on the same two endpoints is no superseder
    other = dict(_anchor_edge(), predicate="competes_with")
    state = _admit(monkeypatch, [_proposal(), other])
    admitted = {(e["predicate"], e["source"]) for e in state.get("admitted_relationship")}
    assert ("supplies", "hmodule") in admitted
    codes = [e.inputs.get("reason_code") for e in state.signals.events]
    assert "superseding_edge_removed" in codes


def test_a_superseder_below_its_own_floor_does_not_take_the_proposal_with_it(monkeypatch):
    floors = {"supplies": {"anchor": 0.35, "model_proposal": 0.5, "cue_claim": 0.5}}
    state = _admit(monkeypatch, [_proposal(), _anchor_edge()], floors)
    (edge,) = state.get("admitted_relationship")
    assert (edge["source"], edge["confidence"]) == ("hmodule", 0.9)
    # the ledger says why: the anchor's edge is on the wire, below its floor - it was not removed
    codes = [e.inputs.get("reason_code") for e in state.signals.events]
    assert "superseding_edge_below_floor" in codes and "superseding_edge_removed" not in codes


def _lowered(monkeypatch, *, contradictor=0.0, distance=None, apart=0):
    """A superseder that clears its floor as formed (0.48 against 0.3) and is lowered at admission."""
    spec = SimpleNamespace(weights={"contradictor": contradictor,
                                    **({"sentence_distance": distance} if distance is not None else {})})
    monkeypatch.setattr(sb, "_seat_spec_of", lambda b, p: spec if p == "supplies" else None)
    monkeypatch.setattr(sb, "_seat_decl", lambda b, p: {"contradictors": ("ceased",)})
    anchor = dict(_anchor_edge(), confidence=0.48)
    if contradictor:
        anchor["evidence"] = "Lorem ceased and supplies Ipsum."
    if apart:
        anchor[sb._RP.SENTENCES_APART_KEY] = apart
    floors = {"supplies": {"anchor": 0.3, "model_proposal": 0.4, "cue_claim": 0.5}}
    return _admit(monkeypatch, [_proposal(), anchor], floors)


def test_a_superseder_a_contradictor_takes_below_its_floor_does_not_take_the_proposal_with_it(monkeypatch):
    (edge,) = _lowered(monkeypatch, contradictor=0.5).get("admitted_relationship")
    assert edge["source"] == "hmodule"


def test_a_superseder_its_distance_takes_below_its_floor_does_not_take_the_proposal_with_it(monkeypatch):
    (edge,) = _lowered(monkeypatch, distance=0.2, apart=1).get("admitted_relationship")
    assert edge["source"] == "hmodule"


def test_a_superseder_that_clears_its_floor_lowered_still_supersedes(monkeypatch):
    (edge,) = _lowered(monkeypatch, distance=0.1, apart=1).get("admitted_relationship")
    assert edge["evidence_source"] == "anchor"


def test_a_superseder_at_its_floor_still_supersedes(monkeypatch):
    floors = {"supplies": {"anchor": 0.3, "model_proposal": 0.5, "cue_claim": 0.5}}
    state = _admit(monkeypatch, [_proposal(), _anchor_edge()], floors)
    (edge,) = state.get("admitted_relationship")
    assert edge["evidence_source"] == "anchor"


# -- an edge formed under a name that later resolved to another's ---------------------------------------------------

SHORT = [("Lor", "default:lorem")]


def _under_the_short_name(edge):
    return {**{k: v for k, v in edge.items() if k != "superseded_by"}, "subject": "default:lor"}


def test_a_proposal_that_becomes_an_anchors_triple_is_superseded_as_if_they_had_met_when_formed(monkeypatch):
    for rels in ([_under_the_short_name(_proposal()), _anchor_edge()],
                 [_anchor_edge(), _under_the_short_name(_proposal())],
                 [_under_the_short_name(_anchor_edge()), {**_proposal(), "superseded_by": None}]):
        (edge,) = _admit(monkeypatch, rels, aliases=SHORT).get("admitted_relationship")
        assert (edge["evidence_source"], edge["confidence"]) == ("anchor", 0.9)
        assert set(edge["producers"]) == {"anchor", "model_proposal"}


def test_a_proposal_is_judged_as_itself_where_the_anchors_edge_is_below_its_floor(monkeypatch):
    floors = {"supplies": {"anchor": 0.35, "model_proposal": 0.5, "cue_claim": 0.5}}
    # in either order: folded into the anchor's edge, the proposal would lift it over a floor it does not clear
    rels = [_under_the_short_name(_proposal()), _anchor_edge()]
    for wire in (rels, rels[::-1]):
        (edge,) = _admit(monkeypatch, [dict(r) for r in wire], floors, SHORT).get("admitted_relationship")
        assert (edge["source"], edge["confidence"]) == ("hmodule", 0.9)


def test_two_edges_of_one_source_that_become_one_triple_are_one_edge(monkeypatch):
    for make, best in ((_proposal, 0.9), (_anchor_edge, 0.3)):
        weak = {**_under_the_short_name(make()), "confidence": 0.2, "support": 2}
        strong = {k: v for k, v in make().items() if k != "superseded_by"}
        for rels in ([dict(weak), dict(strong)], [dict(strong), dict(weak)]):
            (edge,) = _admit(monkeypatch, rels, aliases=SHORT).get("admitted_relationship")
            assert (edge["confidence"], edge["support"]) == (best, 3)


def test_only_a_triple_a_later_resolution_moved_is_folded(monkeypatch):
    """Two edges of one triple that no resolution moved are not this rule's to join; one moved elsewhere changes
    nothing for them."""
    supplies = {k: v for k, v in _proposal().items() if k != "superseded_by"}
    other = dict(_under_the_short_name(_proposal()), predicate="competes_with")
    state = _admit(monkeypatch, [dict(supplies), dict(supplies, confidence=0.6), other], aliases=SHORT)
    kept = [(e["predicate"], e["confidence"]) for e in state.get("admitted_relationship")]
    assert sorted(kept) == [("competes_with", 0.9), ("supplies", 0.6), ("supplies", 0.9)]
    codes = [e.inputs.get("reason_code") for e in state.signals.events]
    assert "endpoints_became_one_triple" not in codes
