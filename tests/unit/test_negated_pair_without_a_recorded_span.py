"""An edge whose endpoint has no recorded span in its sentence is still judged by the anchor that governs it.

A detector may join two names across a sentence break, so the second name has no span of its own. The binder seats it
by its written name; the negation gate places it the same way.
"""
from kgspin_core.algebra.markers import MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.flow import spine_bindings as sb
from tests.unit.test_relationship_negation_governs_every_producer import _STEP, _TEXT, _anchor, _edge, _state


def _unrecorded(state, name):
    kept = [o for o in state.get("entity_candidate") if o.attributes["surface"] != name]
    state.replace("entity_candidate", kept + [TypedObject(object_id=f"default:{name.lower()}", markers=MarkerArray(),
                                                          attributes={"surface": name, "all_spans": []})])
    return state


def test_an_endpoint_is_placed_by_its_written_name():
    state = _unrecorded(_state(hits=[_anchor(_TEXT, "divested")]), "Lorem Corporation")
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "trigger")
    assert sb._negated_edges(state, _STEP, [edge]) == []
    assert edge[sb.REL_ADMISSION_REFUSED] == sb.RELATIONSHIP_NEGATED


def test_a_live_anchor_still_keeps_the_edge_of_a_name_with_no_span():
    text = "Lorem Corporation divested Ipsum Corporation but has not divested Dolor Corporation."
    state = _unrecorded(_state(text, hits=[_anchor(text, "divested", 0, killed=False), _anchor(text, "divested", 1)]),
                        "Lorem Corporation")
    live = _edge("Lorem Corporation", "Ipsum Corporation", "trigger", text=text)
    far = _edge("Lorem Corporation", "Dolor Corporation", "trigger", text=text)
    assert sb._negated_edges(state, _STEP, [live, far]) == [live]


def test_an_edge_it_cannot_place_is_refused_when_every_anchor_of_its_evidence_is_negated():
    state = _state(hits=[_anchor(_TEXT, "divested")])
    edge = _edge("Lorem Corporation", "Quenby Works", "trigger")        # written nowhere in the sentence
    assert sb._negated_edges(state, _STEP, [edge]) == []
    (refusal,) = [e for e in state.signals.events if e.inputs.get("reason_code") == sb.RELATIONSHIP_NEGATED]
    assert refusal.inputs["anchor_place"] == "evidence"
