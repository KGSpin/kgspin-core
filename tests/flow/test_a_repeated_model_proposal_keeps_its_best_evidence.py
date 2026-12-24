"""A claim the relation model proposes from several sentences stands on its best one, wherever that is written."""
from __future__ import annotations

from types import SimpleNamespace as NS

from kgspin_core.flow import spine_bindings as sb


def _state(*signals):
    return NS(has=lambda _k: bool(signals), get=lambda _k: list(signals))


def _hit(label, score):
    return {"label": label, "score": score, "head_text": "Orvane Corp", "tail_text": "Tellmark Inc"}


def _signal(sentence, predicate, negated):
    return NS(sentence_index=sentence, predicate=predicate, negated=negated)


SENTENCES = [{"index": 0}, {"index": 1}, {"index": 2}]


def _order(state, *found):
    def claim(h):
        return frozenset((h["head_text"], h["tail_text"]))
    return [(s["index"], h["score"]) for s, (h,) in sb._best_proposals_first(state, SENTENCES, found, claim)]


def test_the_higher_score_comes_first():
    assert _order(_state(), [_hit("acquired", 0.35)], [_hit("acquired", 0.9)], None) == [(1, 0.9), (0, 0.35)]


def test_equal_scores_keep_the_order_written():
    assert _order(_state(), [_hit("acquired", 0.5)], [], [_hit("acquired", 0.5)]) == [(0, 0.5), (2, 0.5)]


def test_one_sentence_speaks_with_its_first_proposal_of_a_claim():
    # a second, stronger proposal of the same claim in the same sentence neither leads it nor ranks the sentence
    assert _order(_state(), [_hit("acquired", 0.48), _hit("acquired", 0.73)]) == [(0, 0.48), (0, 0.73)]
    assert _order(_state(), [_hit("acquired", 0.48), _hit("acquired", 0.73)], [_hit("acquired", 0.6)]) == [
        (1, 0.6), (0, 0.48), (0, 0.73)]


def test_a_sentence_that_only_denies_the_claim_comes_last():
    state = _state(_signal(0, "acquired", True))
    assert _order(state, [_hit("acquired", 0.9)], [_hit("acquired", 0.6)], []) == [(1, 0.6), (0, 0.9)]
    # another predicate's negation, or a live anchor beside the negated one, denies nothing
    for signals in ([_signal(0, "divested", True)], [_signal(0, "acquired", True), _signal(0, "acquired", False)]):
        assert _order(_state(*signals), [_hit("acquired", 0.9)], [_hit("acquired", 0.6)], [])[0] == (0, 0.9)


def _propose(monkeypatch, text, scores):
    """fan-out's relation-model step over ``text``; the model scores ``acquired`` by the word a sentence holds."""
    from kgspin_core.capabilities import CAPABILITIES
    from kgspin_core.flow.compiler import CompiledStep
    import kgspin_core.tools.relation_model as rm
    from kgspin_core.algebra.markers import MarkerArray
    from kgspin_core.algebra.objects import TypedObject
    from kgspin_core.flow.native_bundle import NativeBundle
    from kgspin_core.flow.state import FlowState
    from tests.fixtures.unread_levers.synthetic import build_artifact

    class Tool:
        def predict_relations_batch(self, windows, _labels, threshold=0.0, top_k=None):
            return [[_hit("acquired", v) for word, vs in scores.items() if word in w["text"]
                     for v in (vs if isinstance(vs, tuple) else (vs,))] for w in windows]
    monkeypatch.setattr(rm, "get_relation_tool", lambda *_a, **_k: Tool())
    sentences, at = [], 0
    for i, s in enumerate(text):
        sentences.append({"index": i, "start": at, "end": at + len(s), "text": s, "section_id": "default"})
        at += len(s) + 1
    state = FlowState()
    whole = " ".join(text)
    state.put("layout_document", [{"text": whole, "sentences": sentences}])
    for name in ("Orvane Corp", "Tellmark Inc"):
        spans = [(i, i + len(name)) for i in range(len(whole)) if whole.startswith(name, i)]
        state.put("entity_candidate", [TypedObject(object_id=f"default:{name.lower()}", markers=MarkerArray(),
                                                   attributes={"surface": name, "span": spans[0], "all_spans": spans})])
    step = CompiledStep(0, CAPABILITIES["enrich_relation_model"], (), {})
    sb._relation_model_propose(state, step, NS(services={"bundle": NativeBundle(build_artifact())}, flow=None),
                               source="relation_model", typed_only=False, seat_check=False)
    return [(r["subject"], r["object"], r["confidence"], r["evidence"]) for r in state.get("relationship_candidate")]


def test_the_edge_carries_the_best_score_and_its_sentence_in_either_order(monkeypatch):
    weak, strong = "Orvane Corp met Tellmark Inc on Monday.", "Orvane Corp now owns all of Tellmark Inc."
    for text in ([weak, strong], [strong, weak]):
        got = _propose(monkeypatch, text, {"met": 0.35, "owns": 0.9})
        assert got == [("default:orvane corp", "default:tellmark inc", 0.9, strong)]


def test_a_second_proposal_inside_one_sentence_does_not_replace_the_first(monkeypatch):
    got = _propose(monkeypatch, ["Orvane Corp met Tellmark Inc on Monday."], {"met": (0.48, 0.73)})
    assert [r[2] for r in got] == [0.48]
