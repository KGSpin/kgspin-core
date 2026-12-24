"""Writing an undirected edge in its canonical order moves everything recorded of a seat with the endpoint in it."""
from types import SimpleNamespace as NS

from kgspin_core.algebra import MarkerArray, TypedObject
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow._rel_producers import SENTENCE_INDEXES_KEY, SENTENCES_APART_KEY

A, B = "default:orvane corp", "default:tellmark inc"


def _write(monkeypatch, *rels):
    monkeypatch.setattr(sb, "_mark", lambda *_a, **_k: None)
    monkeypatch.setattr(sb, "_bundle", lambda _c: NS(
        relationships={"competes_with": NS(direction="undirected", direction_source="direction")}))
    ends = [TypedObject(object_id=i, markers=MarkerArray(), attributes={"surface": s})
            for i, s in ((A, "Orvane Corp"), (B, "Tellmark Inc"))]
    return sb._write_undirected_once(NS(), NS(), NS(), list(rels), ends)


def _edge(subject, obj, sentences, apart=1):
    at = {A: [27, 38], B: [0, 12]}
    return {"subject": subject, "predicate": "competes_with", "object": obj, "confidence": 0.5, "support": 1,
            "source": "trigger", "seat_spans": {"subject": at[subject], "object": at[obj]},
            "bound_on": [{"seat": "subject", "object_id": subject}, {"seat": "object", "object_id": obj}],
            SENTENCES_APART_KEY: apart, SENTENCE_INDEXES_KEY: sentences}


def test_each_seat_keeps_its_own_span_and_sentence(monkeypatch):
    proposed = _edge(B, A, {"subject": 0, "object": 1, "anchor": 0})
    (out,) = _write(monkeypatch, proposed)
    assert (out["subject"], out["object"]) == (A, B)
    assert out["seat_spans"] == {"subject": [27, 38], "object": [0, 12]}
    assert out[SENTENCE_INDEXES_KEY] == {"subject": 1, "object": 0, "anchor": 0}
    assert {b["seat"]: b["object_id"] for b in out["bound_on"]} == {"subject": A, "object": B}
    assert proposed["seat_spans"]["subject"] == [0, 12]                  # the wire keeps what was proposed


def test_the_other_order_folds_in_with_its_ends_the_right_way_round(monkeypatch):
    (out,) = _write(monkeypatch, _edge(A, B, {"subject": 5, "object": 3, "anchor": 3}, apart=2),
                    _edge(B, A, {"subject": 8, "object": 9, "anchor": 8}))
    assert out["support"] == 2 and out[SENTENCES_APART_KEY] == 1
    assert out[SENTENCE_INDEXES_KEY] == {"subject": 9, "object": 8, "anchor": 8}
