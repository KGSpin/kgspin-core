"""The run an anchor entry's `birth: true` reads, and the key's refusals."""

from __future__ import annotations

import pytest

from kgspin_core.capabilities.adornments import AnchorEntryError, validate_entry
from kgspin_core.execution._anchor_birth import anchor_occurrences, birth_run, births
from kgspin_core.execution._positional_case import CAPITALISED, UNINFORMATIVE, SentenceIndex

FW = frozenset({"the", "a", "an", "of", "and", "for", "on", "to", "in"})


def _run(text, token, position="trailing", max_tokens=4, nth=0):
    idx = SentenceIndex([{"start": 0, "end": len(text)}])
    occ = list(anchor_occurrences(text, token, case_sensitive=True))[nth]
    r = birth_run(text, idx, occ, position=position, max_tokens=max_tokens, function_words=FW)
    return (text[r.run[0]:r.run[1]], r.guard) if r else None


@pytest.mark.parametrize("text, token, want", [
    ("Customers rely on Glasp Inc for search.", "Inc", ("Glasp", CAPITALISED)),
    ("Customers rely on Glasp Inc. for search.", "Inc", ("Glasp", CAPITALISED)),
    ("Engineers used Zynq® boards.", "®", ("Zynq", CAPITALISED)),
    ("Engineers used Xeon (R) parts.", "(R)", ("Xeon", CAPITALISED)),
    ("Copyright 2026 HT Digital Streams Limited. All rights.", "Limited", ("HT Digital Streams", CAPITALISED)),
    ("Glasp Inc ships search.", "Inc", ("Glasp", UNINFORMATIVE)),             # a sentence start
    ("Galven Corp, Inc. approved it.", "Inc", None),                           # a comma breaks the run
    ("we sell to many inc buyers.", "inc", None),                              # no capitalised run
])
def test_bug871_the_trailing_run(text, token, want):
    assert _run(text, token) == want


def test_bug871_a_leading_anchor_reads_the_run_after_it():
    assert _run("Rights held by © Velmora Analytics, all reserved.", "©", position="leading") == \
        ("Velmora Analytics", CAPITALISED)


def test_bug871_max_tokens_bounds_the_run():
    assert _run("The fund held Tudor Investment Holdings Corp shares.", "Corp", max_tokens=2)[0] == \
        "Investment Holdings"


def test_bug871_a_token_never_matches_inside_a_word():
    assert list(anchor_occurrences("Incident at Corpus Co-op", "Inc", case_sensitive=True)) == []
    assert list(anchor_occurrences("Incident at Corpus Co-op", "Co", case_sensitive=True)) == []


def test_bug871_only_a_capitalised_guard_births():
    text = "Glasp Inc ships search."
    idx = SentenceIndex([{"start": 0, "end": len(text)}])
    r = birth_run(text, idx, next(anchor_occurrences(text, "Inc", case_sensitive=True)), position="trailing",
                  max_tokens=4, function_words=FW)
    assert not births(r)


def test_bug871_the_key_refusals():
    with pytest.raises(AnchorEntryError, match="no birth_max_tokens"):
        validate_entry("type_anchors", {"tokens": ["Inc"], "position": "trailing", "birth": True})
    assert validate_entry("type_anchors", {"tokens": ["Inc"], "position": "trailing", "birth": True,
                                           "birth_max_tokens": 6})
    with pytest.raises(AnchorEntryError, match="names no side"):
        validate_entry("type_anchors", {"tokens": ["CEO"], "position": "adjacent", "birth": True, "birth_max_tokens": 4})
    assert validate_entry("type_anchors", {"tokens": ["Inc"], "position": "trailing", "birth": False,
                                           "birth_max_tokens": 3}), "a switch that is off keeps its number"
    with pytest.raises(AnchorEntryError, match="`birth` is not written"):
        validate_entry("type_anchors", {"tokens": ["Inc"], "position": "trailing", "birth_max_tokens": 3})
    with pytest.raises(AnchorEntryError, match="1..6"):
        validate_entry("type_anchors", {"tokens": ["Inc"], "position": "trailing", "birth": True, "birth_max_tokens": 7})
