"""BUG-450 (row-width tables) and BUG-399 (multi-column tables) at the officer-table recogniser.

Model-free: layout geometry and the
title vocabulary only. Every name is invented (lorem bed).

BUG-450 — a trading-arrangement table writes five value cells after each row's
title cell (action, date, mark, count, expiry), so its name cells stand seven
lines apart and the line-gap run rule saw two tables of one row each. The run
is now also measured in ROWS: two rows of the same width (same name→title
step, the same number of short value cells after the title) are one table.

BUG-399 — a two-column director layout writes two name cells side by side and
their titles and employers interleaved beneath. Pairing each name with the
next title cell read across the columns and seated the EMPLOYER as a name cell
("<Employer> holds a position at <filer>"). A run whose span holds two name
cells on adjacent lines is refused whole.
"""
from __future__ import annotations

from kgspin_core.execution.officer_tables import (
    MULTI_COLUMN_TABLE, officer_rows,
)
from kgspin_core.execution.signature_blocks import LayoutLexicon

_TOKENS = frozenset({"chief", "officer", "director", "president", "chair",
                     "vice president", "executive vice president",
                     "chief executive officer", "chief technology officer"})
_LEX = LayoutLexicon(title_tokens=_TOKENS)

#: The Item 9B render: header cells, then name / title / five value cells per row.
TRADING_TABLE = (
    "During the quarter the following directors and officers adopted trading plans:\n"
    "Name\nTitle of Director or Officer\nAction\nDate\nTrading Arrangement\n"
    "Total Shares to be Sold\nExpiration Date\n"
    "Orla Venn\n"
    "Chair, President and Chief Executive Officer\n"
    "Adopt\nDecember 2, 2024\nX\n750,000\nDecember 10, 2025\n"
    "Tobin Quarle\n"
    "Executive Vice President, Chief Technology Officer\n"
    "Adopt\nNovember 5, 2024\nX\n173,006\nDecember 31, 2025\n"
    "* Intended to satisfy the affirmative defense of the lorem rule.\n"
)

#: Two name→title pairs at the same distance, but what stands between them is
#: a biography PARAGRAPH, not value cells — two sentences about people.
PROSE_BETWEEN = (
    "Orla Venn\n"
    "Chief Executive Officer of the lorem division.\n"
    "Ms. Venn led the lorem division for a decade and sat on three ipsum boards before joining.\n"
    "She also chaired the dolor committee for many years of the period.\n"
    "Her appointment followed a long review by the sit amet committee here.\n"
    "The committee met eleven times during the year in several locations.\n"
    "Tobin Quarle\n"
    "Chief Financial Officer of the ipsum division.\n"
    "Mr. Quarle was previously treasurer of an ipsum holding company and later its controller.\n"
    "He joined the dolor group in the year the lorem division was formed by merger.\n"
    "He holds a degree in lorem studies from an ipsum university of the region.\n"
    "His term runs through the next annual meeting of the lorem holders.\n"
)

#: A conformed-signature page: marker / title / qualifier / date / name, one width.
SIGNATURE_PAGE = (
    "Signature\nTitle\nDate\n"
    "/s/ ORLA VENN\n"
    "President, Chief Executive Officer and Director\n"
    "(Principal Executive Officer)\n"
    "February 26, 2025\n"
    "Orla Venn\n"
    "/s/ TOBIN QUARLE\n"
    "Executive Vice President and Chief Financial Officer\n"
    "(Principal Financial Officer)\n"
    "February 26, 2025\n"
    "Tobin Quarle\n"
    "/s/ ILSE MARROW\n"
    "Vice President and Chief Accounting Officer\n"
    "(Principal Accounting Officer)\n"
    "February 26, 2025\n"
    "Ilse Marrow\n"
)

#: The two-column director render: names in pairs, then each pair's titles and
#: employers interleaved (left title, left employer, right title, right employer).
TWO_COLUMN_DIRECTORS = (
    "The following sets forth certain information regarding our directors:\n"
    "Orla Venn\n"
    "Tobin Quarle\n"
    "President\n"
    "Brassvane Lorem Association\n"
    "Lead Independent Director\n"
    "Quintar Holdings\n"
    "President and Chief Executive Officer\n"
    "The Ipsum Council\n"
    "Ilse Marrow\n"
    "Dorran Pell\n"
    "Retired Chair\n"
    "Tessaly International\n"
    "Former Chairman and Chief Executive Officer\n"
    "The Orvik Group, Inc.\n"
)

#: The one-column name / age / title table every earlier test covers (control).
ONE_COLUMN = (
    "Executive officers of the registrant\n"
    "Name\nAge\nPosition\n"
    "Orla Venn\n61\nChief Executive Officer since March 2019.\n"
    "Tobin Quarle\n54\nChief Financial Officer since May 2021.\n"
    "Ilse Marrow\n49\nVice President since January 2016.\n"
)


def _names(text, refused=None):
    return [r.name for r in officer_rows(text, _TOKENS, _LEX, refused=refused)]


def test_bug450_MUSTFAIL_a_wide_trading_table_is_one_table_of_two_rows():
    """RED at base: name cells 7 lines apart → two runs of one → no rows."""
    rows = officer_rows(TRADING_TABLE, _TOKENS, _LEX)
    assert [r.name for r in rows] == ["Orla Venn", "Tobin Quarle"]
    assert all(r.token in _TOKENS for r in rows)
    # each row's span is its own name → title cells, never the value cells
    assert TRADING_TABLE[rows[1].title_line[0]:rows[1].title_line[1]].startswith(
        "Executive Vice President")


def test_bug450_guard_prose_between_rows_is_not_a_row_width():
    """Same distance, but the lines between are sentences, not value cells."""
    assert _names(PROSE_BETWEEN) == []


def test_bug450_guard_a_signature_page_is_not_read_as_a_wide_table():
    """The /s/ family repeats one width too; the next signer's marker sits
    between a name and the title it would be paired with. Never this rule's."""
    assert _names(SIGNATURE_PAGE) == []


def test_bug399_MUSTFAIL_two_column_director_table_is_refused_whole():
    """RED at base: employers are seated as name cells ("Brassvane Lorem
    Association" → "Lead Independent Director")."""
    refused = []
    names = _names(TWO_COLUMN_DIRECTORS, refused)
    assert names == []
    assert refused and refused[0]["reason_code"] == MULTI_COLUMN_TABLE
    assert "Brassvane Lorem Association" in refused[0]["names"]


def test_control_one_column_table_unchanged():
    assert _names(ONE_COLUMN) == ["Orla Venn", "Tobin Quarle", "Ilse Marrow"]
