"""C3 — an officer-table title cell is bounded by the row's cell delimiters, not by length.

(Decided: no
character cap; the recognizer reads the cell's structure). Evidence: one measured
executive-officer table rendered ``name / age / title`` one cell per line; five of
its seven title cells (232–275 characters, career history after the office) were
rejected by ``len(cell) > 200`` although each opens on a declared office, so two
gold ``holds_position_at`` facts could never be seated.

MODEL-FREE, lorem names; the office tokens are passed in as a declared set.
"""

from __future__ import annotations

from kgspin_core.execution.officer_tables import officer_rows

_TOKENS = frozenset({"chief operating officer", "officer", "president"})

_HISTORY = (", prior to which she was Head of Lorem Research for the former Ipsum "
            "Division since February 2021. She previously served as Head of Dolor "
            "Operations and before that as Treasurer of the Sit Amet unit, having "
            "joined the firm in 2001.")


def _doc(title_a: str, title_b: str) -> str:
    return ("Executive officers of the registrant\n\n"
            "Wren Oyelaran\n\n61\n\n" + title_a + "\n\n"
            "Marisol Adeyinka(a)(b)\n\n54\n\n" + title_b + "\n\n"
            "Unless otherwise noted, the officers above held senior positions.\n\n")


def test_a_title_cell_longer_than_two_hundred_characters_is_recognised():
    long_title = "President and Chief Operating Officer since January 2022" + _HISTORY
    assert len(long_title) > 200
    rows = officer_rows(_doc("Chief Officer since a date.", long_title), _TOKENS)
    assert {r.name for r in rows} == {"Wren Oyelaran", "Marisol Adeyinka"}, rows
    assert {r.token for r in rows} == {"officer", "chief operating officer"}


def test_every_row_long_is_still_a_table():
    long_a = "Chief Officer since May 2021" + _HISTORY
    long_b = "President since January 2024" + _HISTORY
    rows = officer_rows(_doc(long_a, long_b), _TOKENS)
    assert len(rows) == 2


def test_control_a_lowercase_paragraph_is_never_a_title_cell():
    """What keeps prose out is structural and unchanged: a title cell OPENS on a
    capital and carries a declared office at its opening."""
    doc = ("Wren Oyelaran\n\n61\n\nand then the president spoke at length.\n\n"
           "Marisol Adeyinka\n\n54\n\nwhose officer duties were many.\n\n")
    assert officer_rows(doc, _TOKENS) == []


def test_control_a_single_row_is_still_a_sentence_and_not_a_table():
    long_title = "President and Chief Operating Officer since January 2022" + _HISTORY
    doc = f"Wren Oyelaran\n\n61\n\n{long_title}\n\nRunning prose follows here.\n\n"
    assert officer_rows(doc, _TOKENS) == []


def test_footnote_references_on_a_name_cell_are_not_part_of_the_name():
    from kgspin_core.execution.officer_tables import _without_footnote_refs

    assert _without_footnote_refs("Marisol Adeyinka(a)(b)") == "Marisol Adeyinka"
    assert _without_footnote_refs("Wren Oyelaran (1)") == "Wren Oyelaran"
    assert _without_footnote_refs("Lorem Ipsum (Retired)") == "Lorem Ipsum (Retired)"
    assert _without_footnote_refs("(a)") == "(a)"
