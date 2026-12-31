"""A noun in apposition opens no list, and a title makes no second person of the name behind it. Every name is
invented."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.execution._coordinated_pair import co_member_gap
from kgspin_core.execution._possessive_fixed_point import find_constructions
from kgspin_core.flow import spine_bindings as sb


def _doc(*words):
    """A parse written out: ``(text, label, head index)`` per word, one space between two."""
    doc, at = [], 0
    for i, (text, label, _head) in enumerate(words):
        doc.append(SimpleNamespace(i=i, idx=at, text=text, dep_=label, children=[]))
        at += len(text) + 1
    for token, (_text, _label, head) in zip(doc, words):
        token.head = doc[head]
        if head != token.i:
            doc[head].children.append(token)
    return doc


def _co_members(doc, first, second, tags):
    text = " ".join(t.text for t in doc)
    span = lambda s: (text.index(s), text.index(s) + len(s))                               # noqa: E731
    return co_member_gap(text, span(first), span(second), separators=(",", "and"), anchors=(),
                         token_pos=[(t.idx, t.idx + len(t.text), tags.get(t.text, "PROPN")) for t in doc],
                         appositions=sb._appositions(doc)) is not None


TAGS = {",": "PUNCT", "the": "DET", "a": "DET", "and": "CCONJ", "maker": "NOUN", "tools": "NOUN", "subsidiary": "NOUN"}


def test_the_name_a_noun_in_apposition_belongs_to_is_no_list_member():
    listed = _doc(("Halden", "nsubj", 3), (",", "punct", 0), ("Orvik", "appos", 0), ("grew", "ROOT", 3))
    assert _co_members(listed, "Halden", "Orvik", TAGS)
    doc = _doc(("Halden", "nsubj", 6), (",", "punct", 0), ("the", "det", 4), ("Orvik", "compound", 4),
               ("subsidiary", "appos", 0), (",", "punct", 0), ("grew", "ROOT", 6))
    assert not _co_members(doc, "Halden", "Orvik", TAGS)


@pytest.mark.parametrize("words", [
    # a name in apposition: how a parser reads a short list
    (("Halden", "nsubj", 3), (",", "punct", 0), ("Orvik", "appos", 0), ("grew", "ROOT", 3)),
    # the noun stands in the list, and the next name with it
    (("Halden", "nsubj", 7), (",", "punct", 0), ("a", "det", 4), ("tools", "compound", 4), ("maker", "appos", 0),
     (",", "punct", 4), ("Orvik", "conj", 4), ("grew", "ROOT", 7)),
])
def test_a_list_stays_a_list(words):
    doc = _doc(*words)
    orvik = next(t for t in doc if t.text == "Orvik")
    assert orvik.idx not in {a[4] for a in sb._appositions(doc)}


TEXT = "Halden Corporation's Chairman Anna Lorre grew."
NAME = (TEXT.index("Anna"), TEXT.index(" grew"))
FIRM = (0, len("Halden Corporation"))


def _possessed(occupied, behind_title):
    (found,) = find_constructions(TEXT, [FIRM], occupied, behind_title)
    return TEXT[found.possessed_start:found.possessed_end]


@pytest.mark.parametrize("occupied, behind_title, possessed", [
    ([FIRM, NAME], lambda run: len("Chairman "), "Anna Lorre"),
    # no candidate behind the title, or a type that keeps its titles: the name as the text writes it
    ([FIRM], lambda run: len("Chairman "), "Chairman Anna Lorre"),
    ([FIRM, NAME], lambda run: 0, "Chairman Anna Lorre"),
    ([FIRM, (NAME[0], NAME[0] + 4)], lambda run: len("Chairman "), "Chairman Anna Lorre"),
])
def test_the_possessed_is_the_person_found_behind_the_title(occupied, behind_title, possessed):
    assert _possessed(occupied, behind_title) == possessed
