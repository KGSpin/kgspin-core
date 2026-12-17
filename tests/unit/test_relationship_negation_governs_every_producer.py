"""A relationship anchor negated at hit birth refuses, at admission, every producer's edge on the pair it governs.

The negation binds once (`_negation_bind`, `negated` on the `rel_signal` hit). The trigger rule re-scans the
anchors and the relation model reads none, so their candidates reach `admit` unaware of it; `_negated_edges` is the
one place they all meet. The governing anchor of a pair is the predicate's anchor nearest the later mention among
those written between the two mentions.
"""
from types import SimpleNamespace

from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow.state import FlowState

# --------------------------------------------------------------------------------------------- the governing anchor


def test_the_anchor_between_the_mentions_governs():
    assert sb._governing_anchor((0, 5), (20, 25), [(8, 16, True)]) == (8, 16, True)


def test_no_anchor_between_the_mentions_governs_nothing():
    # before the first mention, after the second, or overlapping a mention
    assert sb._governing_anchor((10, 15), (20, 25), [(0, 8, True), (30, 34, True), (14, 18, True)]) is None


def test_the_anchor_nearest_the_later_mention_governs():
    # "A divested B and has not divested C": for (A, C) the later, negated anchor governs ...
    assert sb._governing_anchor((0, 1), (40, 41), [(2, 10, False), (25, 33, True)]) == (25, 33, True)
    # ... and "A has not divested B but divested C": for (A, C) the later, live one does
    assert sb._governing_anchor((0, 1), (40, 41), [(2, 10, True), (25, 33, False)]) == (25, 33, False)


def test_the_seat_order_does_not_matter():
    # a passive pair (object written first) is governed by the same anchor
    assert sb._governing_anchor((20, 25), (0, 5), [(8, 16, True)]) == (8, 16, True)


def test_the_closest_pair_skips_overlapping_mentions():
    assert sb._closest_pair([(0, 5), (50, 55)], [(30, 35)]) == ((50, 55), (30, 35))
    assert sb._closest_pair([(0, 10)], [(2, 6)]) is None


# --------------------------------------------------------------------------------------------- the rule over the wire

_TEXT = "Lorem Corporation has not divested Ipsum Corporation."


def _state(text=_TEXT, hits=()):
    from kgspin_core.algebra.markers import MarkerArray
    from kgspin_core.algebra.objects import TypedObject

    state = FlowState()
    state.put("layout_document", [{"text": text, "sentences": [{"index": 0, "start": 0, "end": len(text),
                                                                 "text": text}]}])
    for name in ("Lorem Corporation", "Ipsum Corporation", "Dolor Corporation"):
        at = text.find(name)
        if at >= 0:
            state.put("entity_candidate", [TypedObject(object_id=f"default:{name.lower()}", markers=MarkerArray(),
                                                       attributes={"surface": name,
                                                                   "all_spans": [(at, at + len(name))]})])
    state.put("rel_signal", [SimpleNamespace(predicate=p, sentence_index=0, anchor_start=a, anchor_end=b,
                                             anchor_span=text[a:b], confidence=0.0 if n else 0.3, negated=n)
                             for p, a, b, n in hits])
    return state


def _edge(subject, obj, source, predicate="divested", text=_TEXT, **extra):
    return {"subject": f"default:{subject.lower()}", "predicate": predicate, "object": f"default:{obj.lower()}",
            "confidence": 0.83, "evidence": text, "source": source, **extra}


def _anchor(text, token, nth=0, predicate="divested", killed=True):
    at = -1
    for _ in range(nth + 1):
        at = text.find(token, at + 1)
    return (predicate, at, at + len(token), killed)


_STEP = CompiledStep(0, CAPABILITIES["admit"], (), {})


def test_a_model_proposal_on_a_negated_pair_is_refused():
    state = _state(hits=[_anchor(_TEXT, "divested")])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", evidence_source="model_proposal")
    assert sb._negated_edges(state, _STEP, [edge]) == []
    assert edge[sb.REL_ADMISSION_REFUSED] == sb.RELATIONSHIP_NEGATED


def test_an_anchor_edge_on_a_negated_pair_is_refused_by_its_written_seats():
    state = _state(hits=[_anchor(_TEXT, "divested")])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "trigger",
                 seat_spans={"subject": [0, 17], "object": [35, 52]})
    assert sb._negated_edges(state, _STEP, [edge]) == []


def test_a_live_anchor_leaves_the_edge_to_the_collapse():
    text = "Lorem Corporation divested Ipsum Corporation."
    state = _state(text, hits=[_anchor(text, "divested", killed=False)])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text=text)
    assert sb._negated_edges(state, _STEP, [edge]) == [edge]
    # no negated hit on the wire: nothing is judged and nothing is recorded
    assert not [e for e in state.signals.events if e.mechanism == "negation_bind"]


def test_another_predicate_is_not_negated():
    state = _state(hits=[_anchor(_TEXT, "divested")])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", predicate="acquired")
    assert sb._negated_edges(state, _STEP, [edge]) == [edge]


def test_the_negated_cue_beside_a_live_one_refuses_only_its_own_pair():
    text = "Lorem Corporation divested Ipsum Corporation and has not divested Dolor Corporation."
    state = _state(text, hits=[_anchor(text, "divested", 0, killed=False), _anchor(text, "divested", 1)])
    live = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text=text)
    far = _edge("Lorem Corporation", "Dolor Corporation", "hmodule", text=text)
    near = _edge("Ipsum Corporation", "Dolor Corporation", "trigger", text=text)
    assert sb._negated_edges(state, _STEP, [live, far, near]) == [live]


def test_an_edge_it_cannot_place_is_left_alone_and_counted():
    state = _state(hits=[_anchor(_TEXT, "divested")])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text="a sentence the layout does not hold")
    assert sb._negated_edges(state, _STEP, [edge]) == [edge]
    (summary,) = [e for e in state.signals.events if e.inputs.get("reason_code") == "relationship_negation_summary"]
    assert summary.inputs["unplaced"] == 1 and summary.inputs["refused"] == 0


def test_admit_emits_no_edge_on_a_negated_pair(monkeypatch):
    from kgspin_core.algebra.calibration import Calibrator
    from kgspin_core.algebra.markers import EvidenceMarker
    from kgspin_core.algebra.observation import observe
    from kgspin_core.capabilities.contracts import Graduation, ObservationPolicy
    from tests._native_bundle_double import minimal_native_bundle

    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5)
    weights = {"COMPANY": {"gliner": 1.0}}
    state = _state(hits=[_anchor(_TEXT, "divested")])
    for obj in state.get("entity_candidate"):
        obj.markers.append(EvidenceMarker(source_id="gliner", family="gliner", type_name="COMPANY", raw_score=0.9))
        obj.verdict = observe(obj.markers, policy, Calibrator(weights), type_confidence_floor={"COMPANY": 0.5})
    monkeypatch.setattr(sb, "_rel_confidence_floors", lambda _bundle: {"divested": {"model_proposal": 0.5}})
    monkeypatch.setattr(sb, "source_of", lambda _r: "model_proposal")
    state.put("relationship_candidate", [_edge("Lorem Corporation", "Ipsum Corporation", "hmodule",
                                               evidence_source="model_proposal")])
    step = CompiledStep(0, CAPABILITIES["admit"], (), {}, graduation=Graduation(min_rel_support=0))
    ctx = SimpleNamespace(services={"bundle": minimal_native_bundle(), "calibrator": Calibrator(weights)})
    sb.admit(state, step, ctx)
    assert state.get("admitted_relationship") == []
    assert {o.attributes["surface"] for o in state.get("admitted_entity")} == {"Lorem Corporation",
                                                                              "Ipsum Corporation"}


def test_a_zero_signal_strength_is_not_a_negation():
    # an anchor entry may declare signal_strength 0.0; its hits carry confidence 0.0 and are not negated
    state = _state(hits=[_anchor(_TEXT, "divested", killed=False)])
    state.get("rel_signal")[0].confidence = 0.0
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule")
    assert sb._negated_edges(state, _STEP, [edge]) == [edge]


def test_a_scanned_hit_is_not_negated_until_the_bind_says_so():
    from kgspin_core.execution._fan_out_types import AnchorHit

    hit = AnchorHit(sentence_text=_TEXT, sentence_index=0, chunk_id="c0", predicate="divested", similarity=0.0,
                    threshold_used=0.0, anchor_span="divested", match_source="keyword", confidence=0.0)
    assert hit.negated is False


def test_a_governing_anchor_outside_the_pair_is_not_judged():
    # KNOWN GAP (lorem NG07): the negated anchor stands after both mentions, so no anchor governs the pair and the
    # edge is left to the collapse; the rule does not parse the relative clause
    text = "Ipsum Corporation, which Lorem Corporation has not divested, remains in the group."
    state = _state(text, hits=[_anchor(text, "divested")])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text=text)
    assert sb._negated_edges(state, _STEP, [edge]) == [edge]
