"""The designation-tail veto refuses a name only where the parse reads it as the apposition of the name before it.

``_register_truncated_surfaces`` refuses a candidate that ends in a declared legal form and is written directly after
``<Name>, `` (``<Bank>, Federal Savings Corporation``: the tail is the bank's designation, not an entity). It applies
only where the sentence parse gives one of the two names' head token a label of the pack's
``dependency_roles.apposition`` group, attached to the other name. The subject of a new clause ("..., Larkspan
Corporation said ...") and a possessor ("..., Larkspan Corporation's board ...") are not appositions and are kept.
No parse: the veto applies as before.
"""
from __future__ import annotations

from types import SimpleNamespace as N
from typing import List, Optional, Sequence, Tuple

import pytest

from kgspin_core.algebra import TypedObject
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.flow import spine_bindings as sb
from tests._step import compiled_step
from kgspin_core.flow.state import FlowState

TRAILING = frozenset({"corporation"})
CONNECTORS = frozenset({"and", "or", "the", "a", "an"})


def _doc(text: str, words: Sequence[Tuple[str, str, int]]) -> List[N]:
    """A parse stand-in: ``(word, label, head index)`` per token, offsets found left to right in ``text``."""
    toks: List[N] = []
    at = 0
    for i, (w, dep, _h) in enumerate(words):
        at = text.index(w, at)
        toks.append(N(i=i, idx=at, text=w, dep_=dep))
        at += len(w)
    for t, (_w, _d, h) in zip(toks, words):
        t.head = toks[h]
    return toks


def _run(monkeypatch, text: str, doc: Optional[List[N]], surfaces: Sequence[str]) -> List[str]:
    """The surfaces the arm refused as a designation tail."""
    st = FlowState()
    cands = [TypedObject(object_id=f"default:{s.lower()}", attributes={"surface": s}) for s in surfaces]
    for o in cands:
        st.register(o)
    st.put("layout_document", [{"text": text, "sentences": [
        {"index": 0, "start": 0, "end": len(text), "text": text}]}])
    monkeypatch.setattr(sb, "_seat_parse", lambda _t: doc)
    step = compiled_step(8, CAPABILITIES["register_doc_aliases"], (), {})
    sb._register_truncated_surfaces(st, step, cands, TRAILING, CONNECTORS, [], lambda _name, _cut: False)
    return [e.inputs["alias"] for e in st.signals.events
            if e.mechanism == "doc_alias_registration" and e.outcome == "refused"
            and e.inputs.get("reason_code") == sb.DESIGNATION_TAIL]


PAIR = ["Brassvane Corporation", "Larkspan Corporation"]
NEW_CLAUSE = "After a review by Brassvane Corporation, Larkspan Corporation said it agreed."
NEW_CLAUSE_WORDS = [("After", "prep", 9), ("a", "det", 2), ("review", "pobj", 0), ("by", "prep", 2),
                    ("Brassvane", "compound", 5), ("Corporation", "pobj", 3), (",", "punct", 9),
                    ("Larkspan", "compound", 8), ("Corporation", "nsubj", 9), ("said", "ROOT", 9),
                    ("it", "nsubj", 11), ("agreed", "ccomp", 9), (".", "punct", 9)]


def test_the_subject_of_a_new_clause_is_not_a_designation_tail(monkeypatch):
    assert _run(monkeypatch, NEW_CLAUSE, _doc(NEW_CLAUSE, NEW_CLAUSE_WORDS), PAIR) == []


def test_a_possessor_is_not_a_designation_tail(monkeypatch):
    text = "After a review by Brassvane Corporation, Larkspan Corporation's board said it agreed."
    words = [("After", "prep", 11), ("a", "det", 2), ("review", "pobj", 0), ("by", "prep", 2),
             ("Brassvane", "compound", 5), ("Corporation", "pobj", 3), (",", "punct", 5),
             ("Larkspan", "compound", 8), ("Corporation", "poss", 10), ("'s", "case", 8), ("board", "nsubj", 11),
             ("said", "ROOT", 11), ("it", "nsubj", 13), ("agreed", "ccomp", 11), (".", "punct", 11)]
    assert _run(monkeypatch, text, _doc(text, words), PAIR) == []


@pytest.mark.parametrize("text,words", [
    # the tail in apposition, then a phrase
    ("The notes were issued by Brassvane Bank, Federal Savings Corporation, as trustee.",
     [("The", "det", 1), ("notes", "nsubjpass", 3), ("were", "auxpass", 3), ("issued", "ROOT", 3),
      ("by", "agent", 3), ("Brassvane", "compound", 6), ("Bank", "pobj", 4), (",", "punct", 6),
      ("Federal", "compound", 10), ("Savings", "compound", 10), ("Corporation", "appos", 6), (",", "punct", 6),
      ("as", "prep", 3), ("trustee", "pobj", 12), (".", "punct", 3)]),
    # the tail in apposition directly before the verb the WHOLE name governs
    ("Brassvane Bank, Federal Savings Corporation divested Orvik Corporation.",
     [("Brassvane", "compound", 1), ("Bank", "nsubj", 6), (",", "punct", 1), ("Federal", "compound", 5),
      ("Savings", "compound", 5), ("Corporation", "appos", 1), ("divested", "ROOT", 6), ("Orvik", "compound", 8),
      ("Corporation", "dobj", 6), (".", "punct", 6)]),
])
def test_an_appositive_designation_is_still_refused(monkeypatch, text, words):
    refused = _run(monkeypatch, text, _doc(text, words),
                   ["Brassvane Bank", "Federal Savings Corporation", "Orvik Corporation"])
    assert refused == ["Federal Savings Corporation"]


def test_an_apposition_the_other_way_round_is_refused(monkeypatch):
    # the parse makes the name before the comma the apposition of the tail
    text = "The trustee is Brassvane Bank, Federal Savings Corporation."
    words = [("The", "det", 1), ("trustee", "nsubj", 2), ("is", "ROOT", 2), ("Brassvane", "compound", 4),
             ("Bank", "appos", 8), (",", "punct", 4), ("Federal", "compound", 8), ("Savings", "compound", 8),
             ("Corporation", "attr", 2), (".", "punct", 2)]
    refused = _run(monkeypatch, text, _doc(text, words), ["Brassvane Bank", "Federal Savings Corporation"])
    assert refused == ["Federal Savings Corporation"]


def test_without_a_parse_the_veto_holds(monkeypatch):
    assert _run(monkeypatch, NEW_CLAUSE, None, PAIR) == ["Larkspan Corporation"]
