"""A mark never opens a name (execution/_mark_runs.marked_run_start).

A detector that splits at a glyph glued to the word before it can propose the glyph alone ("®" of
"Dirve 2000® Index"); the mark-run continuation then carried it to "® Index", a name with its head lost. The span's
start now moves back to where the run the mark closes starts: the glued word, then the name-shaped words before it.
The walk stops at a word that never leads a name, a possessive, the sentence's first word, a number before the
glued word, and any other gap (a word ending in a period included). A detector span ending where the glued word ends
names the head (the sentence-start and number stops are waived inside it), and the word after an opening quote or
bracket is taken. The patterns and clitics are the test pack's
real blocks (bound by the unit conftest), not stand-ins. Names that end with a mark or carry one inside are
unchanged, and a mark written after a space opens nothing.
"""
from __future__ import annotations

from typing import Any, Dict

import pytest

from kgspin_core.execution._mark_runs import declared_marks, marked_run_end, marked_run_start
from kgspin_core.flow.spine_bindings import _mark_run_extend

BRAND = {"tokens": ["™", "®", "©", "℠", "(R)", "(TM)", "(SM)"], "position": "trailing", "surface": "strip",
         "role": "delimiter"}
VOCAB: Dict[str, Any] = {"OFFERING": {"keywords": [], "anchors": [BRAND], "stoplist": []}}
MARKS = declared_marks(VOCAB)
NEVER_LEADS = frozenset({"the", "and", "of", "a", "an"})


def _never_leads(word: str) -> bool:
    return word.casefold() in NEVER_LEADS


def _grown(text: str, at: int, end: int, sentence_start: int = 0, heads=()) -> str:
    first = marked_run_start(text, at, end, MARKS, never_leads=_never_leads, sentence_start=sentence_start, heads=heads)
    return text[first:marked_run_end(text, at, end, MARKS)]


@pytest.mark.parametrize("text,glyph_after,run", [
    ("Total return of Orvik Corporation and the Dirve 2000® Index.", "2000", "Dirve 2000® Index"),
    ("Shares are compared with the Velloran Ipsum® Index today.", "Ipsum", "Velloran Ipsum® Index"),
    ("Members use Tamsin® Fitness daily.", "Tamsin", "Tamsin® Fitness"),
    ("Total return of the lorem 500® Index.", "500", "500® Index"),           # a lower-case word ends the walk
    ("Shares of Orvik, Kelvar® Index and more.", "Kelvar", "Kelvar® Index"),  # a comma ends the walk
])
def test_a_span_opening_on_a_glued_mark_starts_where_the_run_starts(text, glyph_after, run):
    at = text.index(glyph_after) + len(glyph_after)
    assert text[at] == "®"
    assert _grown(text, at, at + 1) == run                      # the glyph alone
    second = at + 2 + len(text[at + 2:].split(" ")[0].rstrip(".,"))
    assert _grown(text, at, second) == run                      # "® Index" or "® Fitness"


def test_a_walk_stops_at_a_word_that_never_leads_a_name():
    text = "Shares of the Dirve 2000® Index rose."
    at = text.index("®")
    assert _grown(text, at, at + 1) == "Dirve 2000® Index"


@pytest.mark.parametrize("text,run", [
    ("Shares of Larkspan's Dirve 2000® Index rose.", "Dirve 2000® Index"),     # a possessive owner is its own name
    ("Shares of Larkspan’s Dirve® Index rose.", "Dirve® Index"),               # the typographic apostrophe too
    ("Shares of Larkspan Holdings' Dirve® Index rose.", "Dirve® Index"),       # the plural possessive
    ("Today Dirve 2000® Index rose.", "Dirve 2000® Index"),                    # the sentence's first word
    ("See Item 7 Dirve 2000® Index.", "Dirve 2000® Index"),                    # a number before the glued word
    ("Shares of U.S. Dirve® Index rose.", "Dirve® Index"),                     # a word ending in a period
])
def test_the_walk_takes_only_what_the_mark_covers(text, run):
    at = text.index("®")
    assert _grown(text, at, at + 1) == run


def test_the_glued_word_is_taken_even_at_the_sentence_start_and_nothing_before_it():
    # the cost of the sentence rule: a name whose first word opens the sentence loses that word
    assert _grown("Dirve® Index rose.", 5, 6) == "Dirve® Index"
    assert _grown("Dirve 2000® Index rose.", 10, 11) == "2000® Index"
    text = "Lorem rose. Velloran Dirve® Index fell."
    at = text.index("®")
    assert _grown(text, at, at + 1, sentence_start=text.index("Velloran")) == "Dirve® Index"
    assert _grown(text, at, at + 1) == "Velloran Dirve® Index"


def test_the_walk_is_bounded():
    text = "Alpha Beta Gamma Delta Epsilon Zeta® Index rose."
    at = text.index("®")
    assert _grown(text, at, at + 1) == "Beta Gamma Delta Epsilon Zeta® Index"


@pytest.mark.parametrize("text,surface", [
    ("Clinics buy Kestrel Holdings® products.", "Kestrel Holdings®"),       # a name that ends with a mark
    ("Orvik markets the Pellam® Covered Lorem Stents.", "Pellam® Covered Lorem Stents"),  # a mark inside
    ("Maxel launched Sweet ® - Dreams.", "® - Dreams"),                    # a mark after a space opens nothing
    ("Line one\n® Index rose.", "® Index"),                                 # nor one after a line break
])
def test_other_spans_keep_their_start(text, surface):
    at = text.index(surface)
    assert marked_run_start(text, at, at + len(surface), MARKS, never_leads=_never_leads, sentence_start=0, heads=()) == at


def test_no_declared_mark_moves_nothing():
    text = "Total return of the Dirve 2000® Index."
    at = text.index("®")
    assert marked_run_start(text, at, at + 1, declared_marks({}), never_leads=_never_leads, sentence_start=0, heads=()) == at


def test_the_detector_span_grows_and_counts_as_grown():
    """At the detector's own span: the glyph alone grows to the whole run, and ``grew`` says so, so the detector's
    type vote cast on the fragment is not carried onto the name."""
    text = "Total return of Orvik Corporation and the Dirve 2000® Index."
    chunk = {"text": text, "offsets": [(0, 0, len(text))]}
    at = text.index("®")
    a, b, grew = _mark_run_extend(text, at, at + 1, MARKS, chunk, _never_leads, [])
    assert (text[a:b], grew) == ("Dirve 2000® Index", True)
    s = text.index("Orvik")
    assert _mark_run_extend(text, s, s + len("Orvik Corporation"), MARKS, chunk, _never_leads, []) == \
        (s, s + len("Orvik Corporation"), False)


def test_the_detector_span_reads_the_sentence_start_from_the_chunk_map():
    """Chunk text joins the layout sentences; the chunk's offset rows say where each one starts."""
    text = "Lorem rose. Today Dirve® Index fell."
    second = text.index("Today")
    chunk = {"text": text, "offsets": [(0, 0, second - 1), (second, second, len(text) - second)]}
    at = text.index("®")
    a, b, grew = _mark_run_extend(text, at, at + 1, MARKS, chunk, _never_leads, [])
    assert (text[a:b], grew) == ("Dirve® Index", True)


@pytest.mark.parametrize("text,head,run", [
    ("Dirve 2000® Index\t100\t112", "Dirve 2000", "Dirve 2000® Index"),     # a table row opening on the name
    ("Series 7 Pro® Tablet sales rose.", "Series 7 Pro", "Series 7 Pro® Tablet"),  # a number inside the head
    ("Today Dirve 2000® Index rose.", "Dirve 2000", "Dirve 2000® Index"),      # the head, and nothing before it
])
def test_a_detector_head_ending_at_the_mark_names_where_the_run_starts(text, head, run):
    at = text.index("®")
    h = text.index(head)
    assert _grown(text, at, at + 1, heads=[(h, h + len(head))]) == run


def test_a_head_still_stops_at_a_possessive_and_a_function_word():
    text = "Shares of Larkspan's Dirve® Index rose."
    at = text.index("®")
    assert _grown(text, at, at + 1, heads=[(text.index("Larkspan"), at)]) == "Dirve® Index"
    text = "Shares of the Dirve® Index rose."
    at = text.index("®")
    assert _grown(text, at, at + 1, heads=[(text.index("the"), at)]) == "Dirve® Index"


def test_a_head_that_does_not_end_at_the_mark_is_no_head():
    text = "Dirve 2000® Index rose."
    at = text.index("®")
    assert _grown(text, at, at + 1, heads=[(0, 5)]) == "2000® Index"


@pytest.mark.parametrize("text,run", [
    ('Holders follow "Larkspan Dirve® Index" closely.', "Larkspan Dirve® Index"),
    ("Holders follow “Larkspan Dirve® Index” closely.", "Larkspan Dirve® Index"),
    ("Holders follow (Larkspan Dirve® Index) closely.", "Larkspan Dirve® Index"),
    ('"Larkspan Dirve® Index" rose.', "Larkspan Dirve® Index"),
    ('Holders follow "the Dirve® Index" closely.', "Dirve® Index"),
])
def test_the_word_after_an_opening_quote_or_bracket_is_taken_and_the_walk_stops(text, run):
    at = text.index("®")
    assert _grown(text, at, at + 1) == run
