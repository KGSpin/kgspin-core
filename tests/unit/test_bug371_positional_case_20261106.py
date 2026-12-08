"""BUG-371 (ruling 2026-11-06): the occurrence classifier behind `case: positional`.

Capitalisation counts only MID-SENTENCE: a sentence's first word, a line's first word (a heading, a table cell, a
list row) and a Title-Case line are UNINFORMATIVE. `zero_determiner` refines it: a capitalised occurrence right
after a declared determiner does not count.
"""

from __future__ import annotations

import pytest

from kgspin_core.capabilities.adornments import AnchorEntryError, validate_entry
from kgspin_core.execution._positional_case import (CAPITALISED, LOWERCASE, UNINFORMATIVE, SentenceIndex,
                                                    any_capitalised, classify)

FW = frozenset({"the", "a", "an", "of", "and", "to", "in", "on", "for", "with"})


def _doc(text):
    """One sentence per line, as the layout records them."""
    sents, at = [], 0
    for line in text.split("\n"):
        sents.append({"start": at, "end": at + len(line)})
        at += len(line) + 1
    return text, SentenceIndex(sents)


def _cls(text, word, nth=0):
    t, idx = _doc(text)
    a = -1
    for _ in range(nth + 1):
        a = t.find(word, a + 1)
    return classify(t, idx, a, a + len(word), FW)


@pytest.mark.parametrize("text, word, want", [
    ("Customers use Orbit daily.", "Orbit", CAPITALISED),
    ("Customers watch the orbit daily.", "orbit", LOWERCASE),
    ("Orbit ships today.", "Orbit", UNINFORMATIVE),                       # a sentence's first word
    ("Products\nOrbit\nVessal", "Orbit", UNINFORMATIVE),                    # a line's first word (cell, heading)
    ("New Orbit Launch Dates Announced", "Orbit", UNINFORMATIVE),           # a Title-Case line
    ("The Board of Orbit Holdings", "Orbit", UNINFORMATIVE),                # Title-Case, function words aside
])
def test_bug371_the_occurrence_classes(text, word, want):
    assert _cls(text, word) == want


def test_bug371_any_capitalised_with_and_without_zero_determiner():
    t, idx = _doc("Customers use the Orbit daily. Others prefer Orbit at night.")
    first = t.find("Orbit")
    second = t.find("Orbit", first + 1)
    dets = frozenset({"the", "a", "an"})
    assert any_capitalised(t, idx, [(first, first + 5)], function_words=FW)
    assert not any_capitalised(t, idx, [(first, first + 5)], function_words=FW, determiners=dets)
    assert any_capitalised(t, idx, [(first, first + 5), (second, second + 5)], function_words=FW,
                           determiners=dets)


def test_bug371_a_positional_token_must_itself_be_written_capitalised():
    t, idx = _doc("Customers rely on Vantor labs for testing.")
    a = t.find("Vantor labs")
    assert not any_capitalised(t, idx, [(a, a + 11)], function_words=FW, token="labs")
    assert any_capitalised(t, idx, [(a, a + 11)], function_words=FW, token="vantor")


def test_bug371_zero_determiner_is_refused_without_case_positional():
    assert validate_entry("stoplist", {"tokens": ["orbit"], "case": "positional", "zero_determiner": True})
    with pytest.raises(AnchorEntryError, match="refines case: positional"):
        validate_entry("stoplist", {"tokens": ["orbit"], "zero_determiner": True})
