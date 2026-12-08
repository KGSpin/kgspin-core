"""BUG-875 at the mark run (execution/_mark_runs, BUG-418): a declared mark written in letters ("(R)", "(TM)") is
the same mark in any case, and a span a detector cut INSIDE such a mark ("Larkspan(r") is read from the mark's start
so the whole mark is consumed ."""
from __future__ import annotations

from typing import Any, Dict

import pytest

from kgspin_core.execution._mark_runs import declared_marks, mark_at, marked_run_end

BRAND = {"tokens": ["™", "®", "©", "℠", "(R)", "(TM)", "(SM)"], "source": "linguistic/vocabulary/brand_symbols",
         "position": "trailing", "surface": "strip", "role": "delimiter"}
VOCAB: Dict[str, Any] = {"OFFERING": {"keywords": [], "anchors": [BRAND], "stoplist": []}}
MARKS = declared_marks(VOCAB)
GLYPHS_ONLY = declared_marks({"OFFERING": {"anchors": [dict(BRAND, tokens=["™", "®"])]}})


def _run(text: str, surface: str, marks=MARKS) -> str:
    at = text.index(surface)
    return text[at:marked_run_end(text, at, at + len(surface), marks)]


@pytest.mark.parametrize("text,detected,run", [
    ("Tallowmere lists Larkspan(r) Console(Tm) as its flagship.", "Larkspan(r", "Larkspan(r) Console(Tm)"),
    ("Tallowmere lists Larkspan(r) Console(Tm) as its flagship.", "Larkspan", "Larkspan(r) Console(Tm)"),
    ("Tallowmere lists Larkspan(R) Console(tm) as its flagship.", "Larkspan", "Larkspan(R) Console(tm)"),
    ("Tallowmere lists Larkspan(R) Console(TM) as its flagship.", "Larkspan", "Larkspan(R) Console(TM)"),  # as before
    ("It ships Acme(sm) to clinics.", "Acme(s", "Acme(sm)"),
    ("Tallowmere® Widget™ ships.", "Tallowmere®", "Tallowmere® Widget™"),                                  # glyphs
])
def test_lettered_marks_match_in_any_case_and_a_cut_mark_is_taken_whole(text, detected, run):
    assert _run(text, detected) == run


def test_a_real_r_token_is_untouched():
    text = "Clinics buy the Quillon R Series daily."
    assert _run(text, "Quillon R Series") == "Quillon R Series"
    assert mark_at(text, text.index("R Series"), MARKS) is None


def test_parentheses_that_are_not_a_declared_mark_do_not_move():
    text = "Harbor(Rt) Fund buys."
    assert _run(text, "Harbor(R") == "Harbor(R"          # "(Rt)" is no declared mark: nothing grows
    assert _run(text, "Harbor") == "Harbor"


def test_only_declared_marks_count():
    """Core holds no list: an artifact declaring only the glyphs has no lettered mark, in any case."""
    text = "Tallowmere lists Larkspan(r) Console as its flagship."
    assert _run(text, "Larkspan(r", GLYPHS_ONLY) == "Larkspan(r"
    assert mark_at(text, text.index("(r)"), GLYPHS_ONLY) is None


def test_mark_at_reports_the_declared_token():
    text = "Larkspan(tm) ships"
    assert mark_at(text, text.index("(tm)"), MARKS) == (4, "(TM)")
