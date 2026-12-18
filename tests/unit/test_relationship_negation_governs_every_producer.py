"""A relationship anchor negated at hit birth refuses, at admission, every producer's edge on the pair it governs.

The negation binds once (`_negation_bind`, `negated` on the `rel_signal` hit). The trigger rule re-scans the
anchors and the relation model reads none, so their candidates reach `admit` unaware of it; `_negated_edges` is the
one place they all meet. The governing anchor of a pair is the predicate's anchor nearest the later mention among
those written between the two mentions; when none stands between them, the first anchor after both, in their
sentence, with no other mention and no clause break (comma, semicolon, dash, bracket) between the later mention
and it, and with its object the relative-clause gap (nothing but punctuation, or the sentence's end, written right
after it).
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


def test_a_negated_anchor_after_both_mentions_reaches_back_to_them():
    # lorem NG07: no anchor stands between the mentions; the negated one after both, with the later mention right
    # before it and its object the clause's gap (a comma follows it), governs the pair
    text = "Ipsum Corporation, which Lorem Corporation has not divested, remains in the group."
    state = _state(text, hits=[_anchor(text, "divested")])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text=text)
    assert sb._negated_edges(state, _STEP, [edge]) == []
    (refusal,) = [e for e in state.signals.events if e.inputs.get("reason_code") == sb.RELATIONSHIP_NEGATED]
    assert refusal.inputs["anchor_place"] == "after"


def test_a_live_anchor_after_both_mentions_leaves_the_edge():
    # lorem NG08
    text = "Ipsum Corporation, which Lorem Corporation divested, remains in the group."
    state = _state(text, hits=[_anchor(text, "divested", killed=False), ("acquired", 0, 1, True)])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text=text)
    assert sb._negated_edges(state, _STEP, [edge]) == [edge]


def test_an_anchor_with_another_name_later_in_its_sentence_still_reaches_back():
    # lorem NG11: the gap is the object; a name later in the sentence is not the anchor's object
    text = "Ipsum Corporation, which Lorem Corporation has not divested, remains beside Dolor Corporation."
    state = _state(text, hits=[_anchor(text, "divested")])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text=text)
    assert sb._negated_edges(state, _STEP, [edge]) == []


def test_an_anchor_with_a_written_object_does_not_reach_back():
    # lorem NG12: the anchor's object is written ("it"), and is no entity; the true edge before it stands
    text = "Ipsum Corporation, which Lorem Corporation sold to a buyer that has not divested it, remains listed."
    state = _state(text, hits=[_anchor(text, "divested")])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text=text)
    assert sb._negated_edges(state, _STEP, [edge]) == [edge]


def test_an_anchor_across_a_clause_break_does_not_reach_back():
    # lorem NG13: the comma ends the pair's clause; the negated anchor is the next clause's
    text = "Lorem Corporation sold Ipsum Corporation in May, and its rival has not divested."
    state = _state(text, hits=[_anchor(text, "divested")])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text=text)
    assert sb._negated_edges(state, _STEP, [edge]) == [edge]


def test_an_anchor_after_both_mentions_with_a_mention_after_it_governs_its_own_pair():
    # lorem NG09: the negated anchor follows the later mention, but its object is written after it
    text = "The divestiture of Ipsum Corporation by Lorem Corporation, which has not divested Dolor Corporation, closed."
    state = _state(text, hits=[_anchor(text, "divested")])
    kept = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text=text)
    gone = _edge("Lorem Corporation", "Dolor Corporation", "hmodule", text=text)
    assert sb._negated_edges(state, _STEP, [kept, gone]) == [kept]


def test_an_anchor_after_another_mention_does_not_reach_back_past_it():
    # lorem NG10: another mention stands between the pair's later mention and the negated anchor
    text = "Ipsum Corporation and Lorem Corporation said Dolor Corporation has not divested."
    state = _state(text, hits=[_anchor(text, "divested")])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text=text)
    assert sb._negated_edges(state, _STEP, [edge]) == [edge]


def test_an_anchor_in_another_sentence_does_not_reach_back():
    text = "Ipsum Corporation and Lorem Corporation met. It has not divested anything."
    first = text.index(".") + 1
    state = FlowState()
    state.put("layout_document", [{"text": text, "sentences": [
        {"index": 0, "start": 0, "end": first, "text": text[:first]},
        {"index": 1, "start": first + 1, "end": len(text), "text": text[first + 1:]}]}])
    from kgspin_core.algebra.markers import MarkerArray
    from kgspin_core.algebra.objects import TypedObject
    for name in ("Lorem Corporation", "Ipsum Corporation"):
        at = text.find(name)
        state.put("entity_candidate", [TypedObject(object_id=f"default:{name.lower()}", markers=MarkerArray(),
                                                   attributes={"surface": name,
                                                               "all_spans": [(at, at + len(name))]})])
    a = text.find("divested") - (first + 1)
    state.put("rel_signal", [SimpleNamespace(predicate="divested", sentence_index=1, anchor_start=a,
                                             anchor_end=a + len("divested"), anchor_span="divested",
                                             confidence=0.0, negated=True)])
    edge = _edge("Lorem Corporation", "Ipsum Corporation", "hmodule", text=text,
                 seat_spans={"subject": [text.find("Lorem"), text.find("Lorem") + 17], "object": [0, 17]})
    assert sb._negated_edges(state, _STEP, [edge]) == [edge]


_PLAIN = lambda _a, _b: " has not "  # noqa: E731  the words between the later mention and the anchor


def test_the_trailing_anchor_rule_alone():
    sent = {(30, 38): (0, 60), (50, 58): (0, 60)}
    gaps = {(30, 38), (50, 58)}
    # the first anchor after the later mention, nothing between, its object the gap
    assert sb._trailing_anchor((0, 5), (10, 20), [(30, 38, True)], sent, gaps, [(0, 5), (10, 20)], _PLAIN) == (30, 38, True)
    # a mention later in the sentence does not change that
    assert sb._trailing_anchor((0, 5), (10, 20), [(30, 38, True)], sent, gaps,
                               [(0, 5), (10, 20), (40, 45)], _PLAIN) == (30, 38, True)
    # its object written after it: it governs nothing behind it
    assert sb._trailing_anchor((0, 5), (10, 20), [(30, 38, True)], sent, set(), [(0, 5), (10, 20)], _PLAIN) is None
    # a mention between: the anchor is that mention's
    assert sb._trailing_anchor((0, 5), (10, 20), [(30, 38, True)], sent, gaps, [(0, 5), (10, 20), (22, 27)], _PLAIN) is None
    # the first anchor after decides, live or not
    assert sb._trailing_anchor((0, 5), (10, 20), [(50, 58, True), (30, 38, False)], sent, gaps, [], _PLAIN) == (30, 38, False)
    # a clause break between the later mention and the anchor: the anchor is the next clause's
    assert sb._trailing_anchor((0, 5), (10, 20), [(30, 38, True)], sent, gaps, [], lambda _a, _b: " in May, and ") is None
    # no anchor after: nothing
    assert sb._trailing_anchor((30, 35), (40, 45), [(0, 8, True)], {(0, 8): (0, 60)}, {(0, 8)}, [], _PLAIN) is None


def test_the_object_gap_is_what_follows_the_anchors_word():
    text = "which B has not divested, remains; which B has not divest it; which B has not divested."
    assert sb._object_gap(text, text.index("divested,") + len("divested"))
    assert sb._object_gap(text, text.index("divested,") + len("divest"))         # an anchor matched on its stem
    assert not sb._object_gap(text, text.index("divest it") + len("divest"))
    assert sb._object_gap(text, len(text) - 1)
    assert sb._object_gap(text, len(text))
