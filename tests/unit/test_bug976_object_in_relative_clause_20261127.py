"""BUG-976: a model proposal whose OBJECT stands only inside a relative clause about ANOTHER
candidate is refused at admit, beside the agent check.

"Talbrin Corporation acquired Orvel Corporation, which owned Kesh Corporation.": the trigger licenses Talbrin as the
agent, and GLiREL proposes Talbrin -> Kesh (E1568). Kesh is the object of "which owned", a clause about Orvel. Before,
the clause licence checked only the subject, and the edge was admitted.
"""
from __future__ import annotations

from types import SimpleNamespace as N

import kgspin_core.flow.spine_bindings as SB

TEXT = "Talbrin Corporation acquired Orvel Corporation, which owned Kesh Corporation."
SPANS = {"talbrin": (0, 19), "orvel": (29, 46), "kesh": (60, 76)}


def _tok(i, idx, text, dep, head=None):
    return N(i=i, idx=idx, text=text, dep_=dep, head=head)


def _doc_relcl():
    """... Orvel Corporation(head) , which owned(relcl -> Corporation@35) Kesh Corporation ."""
    corp_o = _tok(4, 35, "Corporation", "dobj")
    owned = _tok(7, 54, "owned", "relcl", corp_o)
    owned.subtree = [_tok(6, 48, "which", "nsubj"), owned, _tok(8, 60, "Kesh", "compound"),
                     _tok(9, 65, "Corporation", "dobj")]
    return [_tok(0, 0, "Talbrin", "compound"), corp_o, owned]


class _State:
    def __init__(self, events, cands):
        self.signals, self._cands = N(events=events), cands

    def get(self, kind):
        assert kind == "entity_candidate"
        return self._cands

    def has(self, kind):
        return kind == "layout_document"

    def one(self, _kind):
        return {"sentences": [{"index": 0, "start": 0, "end": len(TEXT), "text": TEXT}]}


def _run(monkeypatch, *, doc, licensed=("talbrin",), armed=True, spans=SPANS):
    cands = [N(object_id=k) for k in spans]
    monkeypatch.setattr(SB, "identity_of", lambda o: o.object_id)
    monkeypatch.setattr(SB, "_formation_spans", lambda o: [spans[o.object_id]])
    monkeypatch.setattr(SB, "_bundle", lambda _ctx: object())
    monkeypatch.setattr(SB, "_clause_licence_on", lambda _b, _p: (armed, None))
    monkeypatch.setattr(SB, "main_entity_id", lambda _st: None)
    monkeypatch.setattr(SB, "_seat_parse", lambda _text: doc)
    marks = _run.marks = []
    monkeypatch.setattr(SB, "_mark", lambda _st, _sp, mech, outcome, _why="", **kw:
                        marks.append((mech, outcome, dict(kw, why=_why))))
    read = N(mechanism=SB.CLAUSE_LICENCE, inputs={"reason_code": SB.CLAUSE_LICENCE_READ, "predicate": "acquired",
                                                  "sentence_index": 0, "licensed": list(licensed)})
    rels = [{"subject": "talbrin", "predicate": "acquired", "object": o, "evidence": TEXT,
             "evidence_source": SB.SOURCE_MODEL_PROPOSAL, "source": "hmodule"} for o in ("orvel", "kesh")]
    kept = SB._clause_licence_gate(_State([read], cands), None, None, rels)
    return [r["object"] for r in kept], [kw.get("reason_code") for _, o, kw in marks if o == "refused"]


def test_the_object_inside_a_relative_clause_about_another_candidate_is_refused(monkeypatch):
    kept, refused = _run(monkeypatch, doc=_doc_relcl())
    assert kept == ["orvel"]
    assert refused == [SB.MODEL_PROPOSAL_OBJECT_IN_RELATIVE_CLAUSE]


def test_control_without_a_relative_clause_keeps_both_objects(monkeypatch):
    kept, refused = _run(monkeypatch, doc=[_tok(0, 0, "Talbrin", "nsubj")])   # "acquired Orvel and Kesh": no relcl
    assert kept == ["orvel", "kesh"] and refused == []


def test_a_relative_clause_about_the_subject_refuses_nothing(monkeypatch):
    # "Talbrin Corporation, which owned Kesh Corporation, ...": the clause's antecedent IS the subject
    spans = {"talbrin": (0, 19), "orvel": (100, 117), "kesh": (60, 76)}
    corp_t = _tok(1, 8, "Corporation", "nsubj")
    owned = _tok(7, 54, "owned", "relcl", corp_t)
    owned.subtree = [_tok(6, 48, "which", "nsubj"), owned, _tok(9, 65, "Corporation", "dobj")]
    kept, refused = _run(monkeypatch, doc=[corp_t, owned], spans=spans)
    assert "kesh" in kept and refused == []


def test_a_predicate_with_the_licence_off_is_untouched(monkeypatch):
    kept, refused = _run(monkeypatch, doc=_doc_relcl(), armed=False)
    assert kept == ["orvel", "kesh"] and refused == []


def test_the_agent_check_is_unchanged(monkeypatch):
    kept, refused = _run(monkeypatch, doc=_doc_relcl(), licensed=("orvel",))
    assert kept == [] and refused == [SB.MODEL_PROPOSAL_AGENT_UNLICENSED] * 2


def test_the_refusal_names_the_clause_by_its_candidate_not_its_head_word(monkeypatch):
    """the record named the clause "about 'Corporation'" (the parse's head word); it names the
    candidate mention holding that head ("Orvel Corporation"). The decision is unchanged."""
    _run(monkeypatch, doc=_doc_relcl())
    (kw,) = [kw for _, o, kw in _run.marks if o == "refused"]
    assert kw["antecedent"] == list(SPANS["orvel"])
    assert "which is about 'Orvel Corporation'" in kw["why"]
    assert kw["relative_clause"] == [48, 76]


def test_a_head_word_in_no_candidate_mention_is_named_as_itself(monkeypatch):
    spans = {"talbrin": (0, 19), "orvel": (100, 117), "kesh": (60, 76)}   # no candidate holds Corporation@35
    _run(monkeypatch, doc=_doc_relcl(), spans=spans)
    (kw,) = [kw for _, o, kw in _run.marks if o == "refused"]
    assert kw["antecedent"] == [35, 46] and "which is about 'Corporation'" in kw["why"]
