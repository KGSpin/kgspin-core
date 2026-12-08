"""The officer BIOGRAPHY TABLE, as an adjudicated layout region.

WHAT THE FILING WRITES, AND WHY NOTHING REACHED IT
----------------------------------------------------
A plain-text rendering of the executive-officer table is one cell per line::

    Wren Oyelaran
    68
    Chairman of the Board since <year> and Chief Executive Officer …
    Marisol Adeyinka
    55
    Chief Risk Officer since <year>.

Three mechanisms could each have read that page and none of them did:

* ``signature_blocks.extract_officer_bio_sentences`` recognises exactly this
  shape — and is called only from ``normalize_layout_blocks``, which no step on
  the discovery path calls. The spine calls ``normalize_signature_blocks``,
  which is the ``/s/`` marker family, and this page carries no marker;
* (both REMOVED 2026-09-18 with the legacy key) it was gated on ``lexicon.strong_title_tokens``, read from
  ``bundle.layout_normalization`` — a key no v6.3 artifact serves, so
  the lexicon is empty and the title test cannot return True at all;
* ``anchor_match.match_adjacent_layout`` reads a name line and an adorning line
  within a blank-line window, and this table stands a CELL (the age) between
  them, so the walk stops on the age and reports a refusal.

Two silent absences and one wrong answer. Every one of them looks, from the
outside, exactly like a filing that names no officers.

WHAT THIS MODULE ADDS, AND WHAT IT TAKES FROM THE ARTIFACT
------------------------------------------------------------
The SHAPE — a name cell, up to :data:`MAX_CELLS_BETWEEN` intervening cells, a
title cell, repeated for at least :data:`MIN_ROWS` rows — is core's, because a
table of people and their offices is document geometry rather than a domain
fact. The WORDS are entirely the artifact's: the title vocabulary is read from
``ontology.<T>.anchors`` entries that declare ``position: adjacent``, which is
the domain's own statement that those tokens stand NEXT TO a name of that type.
Reading that declaration is what lets the mechanism work on a v6.3 artifact
today without waiting for ``layout_normalization`` to be served, and it is a
read of a key the artifact HAS rather than a vocabulary core invented.

A table is REQUIRED to have :data:`MIN_ROWS` rows, and that is the safety
argument: one name followed by a line mentioning an office is a sentence about
somebody, and it is everywhere in a filing. Two in a row with the same cell
geometry is a table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.execution.signature_blocks import (
    _SIG_BARE, LayoutLexicon, _name_shaped_line, _nonempty_lines, _officer_name_line,
)

__all__ = [
    "MAX_CELLS_BETWEEN",
    "MAX_ROW_CELLS",
    "MAX_TRAILING_CELL_WORDS",
    "MIN_ROWS",
    "MULTI_COLUMN_TABLE",
    "OFFICER_TABLE_SHAPE",
    "OfficerRow",
    "officer_rows",
    "officer_table_regions",
    "officer_table_sentences",
    "shift_spans",
    "title_tokens_from_types",
]

#: The genre/layout SHAPE name this module recognises. Core owns the shape
#: enum (the genre schema's own words: "a SHAPE is an engine-recognizable
#: structure"); a genre attaches its own section NAME to it.
OFFICER_TABLE_SHAPE = "officer_table"

#: How many cells may stand between the name cell and the title cell. Two: the
#: observed renders put an age cell there, and one render puts a blank-valued
#: cell beside it.
MAX_CELLS_BETWEEN = 2

#: How many rows make a TABLE. Two — see the module docstring's last paragraph.
MIN_ROWS = 2

#: How many cells one ROW may span, name cell through its last
#: trailing cell. A trading-arrangement table carries five cells after the title
#: (action, date, a mark, a share count, an expiry), so its name cells stand 6–7
#: lines apart and the line-gap rule below saw every row as a table of one. The
#: run is measured in ROWS when the rows repeat one width; this bounds the width.
MAX_ROW_CELLS = 10

#: A TRAILING cell (after the title cell, before the next row's name
#: cell) is a short value cell: a date, a count, a mark, an action word. A line
#: longer than this is prose, and prose between two rows is not a row's cell.
MAX_TRAILING_CELL_WORDS = 4

#: Reason code: a run whose line span holds two NAME cells in a row is
#: a multi-column layout (two people side by side, their titles and employers
#: interleaved below), so name→next-title pairing reads the wrong column.
MULTI_COLUMN_TABLE = "officer_table_multi_column"

# There is NO
# character cap on a title cell. A 200-character cap stood here, and a
# biography title cell carries career history — five of the seven rows of one
# measured executive-officer table (232–275 characters) were rejected for their
# length while their cells opened on declared offices. A title cell is bounded
# by the row's cell DELIMITERS: it is one line of the table, whatever that
# line's length. What keeps a paragraph out is unchanged and structural — the
# name cell, the title token at the cell's OPENING (:func:`_title_cell`), and at
# least :data:`MIN_ROWS` consecutive rows of the same geometry.

#: How far into a title cell a declared token must appear.
TITLE_SCAN_CHARS = 120

_TRIM = " \t\r\n.,;:()[]{}'\"`"


@dataclass(frozen=True)
class OfficerRow:
    """One row of the table: who, and where the row's cells stand."""

    name: str
    #: ``(start, end)`` of the NAME cell's line, document-absolute.
    name_line: Tuple[int, int]
    #: ``(start, end)`` of the TITLE cell's line.
    title_line: Tuple[int, int]
    #: The declared token that identified the title cell.
    token: str

    @property
    def span(self) -> Tuple[int, int]:
        """The whole row, name cell through title cell."""
        return (self.name_line[0], self.title_line[1])


def title_tokens_from_types(types: Mapping[str, Any]) -> FrozenSet[str]:
    """Every token some type declares ``position: adjacent``, case-folded.

    The layout-lexicon bridge, stated as a read rather than as a default: the
    ``layout_normalization`` block that was meant to carry a layout lexicon is
    unserved on v6.3, and ``ontology.<T>.anchors`` already carries the same
    claim about the same words. An artifact declaring no ``adjacent`` entry
    yields an empty set and every function below returns nothing.
    """
    out: set = set()
    for spec in (types or {}).values():
        if not isinstance(spec, Mapping):
            continue
        for entry in (spec.get("anchors") or ()):
            if not isinstance(entry, Mapping):
                continue
            if str(entry.get("position", "")).strip().lower() != "adjacent":
                continue
            tokens = entry.get("tokens")
            tokens = [tokens] if isinstance(tokens, str) else list(tokens or ())
            for token in tokens:
                if isinstance(token, str) and token.strip():
                    out.add(token.strip().lower())
    return frozenset(out)


def _title_cell(line: str, tokens: FrozenSet[str]) -> str:
    """The declared token this line's opening carries, or ``""``.

    CONTAINS rather than OPENS-WITH, and bounded to the cell's opening. A title
    cell states the office and then qualifies it ("Chief Risk Officer since June
    2013"), and the declared vocabulary is a list of office WORDS rather than of
    whole cells — ``chief risk officer`` is not in any artifact's list and
    ``officer`` is. The bound is what keeps a paragraph out: prose that mentions
    an office does so past the first :data:`TITLE_SCAN_CHARS` characters far
    more often than a cell does. A cell's LENGTH is not a test (C3).
    """
    if not tokens or not line:
        return ""
    head = line[:TITLE_SCAN_CHARS]
    if not head or not head[0].isupper():
        return ""
    words = [w.strip(_TRIM).lower() for w in head.split()]
    words = [w for w in words if w]
    if not words:
        return ""
    joined = " ".join(words)
    # Longest declared token first, so a multi-word office reports itself
    # rather than the single word inside it; equal lengths alphabetically, never
    # in the set's hash-seed order.
    for token in sorted(tokens, key=lambda t: (-len(t), t)):
        if " " in token:
            if token in joined:
                return token
        elif token in words:
            return token
    return ""


def _without_footnote_refs(cell: str) -> str:
    """A name cell with its trailing FOOTNOTE REFERENCES removed.

    ``<Name>(a)(b)`` — a parenthesis holding one or two letters or digits,
    glued to the cell's end, is a reference to a note under the table, not part
    of the name (C3: the cell's structure, read). Orthography only; no pattern
    over document text.
    """
    out = cell.rstrip()
    while out.endswith(")"):
        opened = out.rfind("(")
        inner = out[opened + 1:-1] if opened >= 0 else ""
        if opened <= 0 or not (1 <= len(inner) <= 2 and inner.isalnum()):
            break
        out = out[:opened].rstrip()
    return out


def officer_rows(text: str, tokens: FrozenSet[str],
                 lexicon: Optional[LayoutLexicon] = None,
                 refused: Optional[List[Dict[str, Any]]] = None) -> List[OfficerRow]:
    """Every ``name cell … title cell`` row of an officer biography TABLE.

    Rows are returned only where at least :data:`MIN_ROWS` of them stand
    CONSECUTIVELY — the same geometry, one after another — because a lone
    name-then-office pair is a sentence about somebody and a filing is full of
    them.

    ``refused``, when given, receives one record per run the recogniser saw and
    refused as a multi-column layout, so the caller can ledger it.
    """
    if not text or not tokens:
        return []
    lexicon = lexicon or LayoutLexicon()
    lines = _nonempty_lines(text)
    found: List[Tuple[int, OfficerRow]] = []
    for index, (start, end, stripped) in enumerate(lines):
        name = _officer_name_line(_without_footnote_refs(stripped), lexicon)
        if not name:
            continue
        if _title_cell(stripped, tokens):
            # The line is BOTH name-shaped and title-shaped ("Chairman Emeritus
            # Jane Roe"). It is a title cell; a name cell states only the name.
            continue
        for step in range(1, MAX_CELLS_BETWEEN + 2):
            probe = index + step
            if probe >= len(lines):
                break
            cell = lines[probe][2]
            token = _title_cell(cell, tokens)
            if token:
                found.append((index, OfficerRow(
                    name=name, name_line=(start, end),
                    title_line=(lines[probe][0], lines[probe][1]),
                    token=token)))
                break
            if _name_shaped_line(cell, lexicon):
                # The next NAME cell: this row has no title and the table's
                # geometry says so. Stop rather than reach into the next row.
                break
    if not found:
        return []
    # Keep only runs of at least MIN_ROWS rows whose name cells are close
    # together in the line table — a TABLE, not two unrelated sentences — or
    # stand one repeating ROW WIDTH apart.
    out: List[OfficerRow] = []
    run: List[Tuple[int, OfficerRow]] = []

    def _close(rows_: List[Tuple[int, OfficerRow]]) -> None:
        if len(rows_) < MIN_ROWS:
            return
        if _multi_column(rows_, lines, lexicon, tokens):
            if refused is not None:
                refused.append({
                    "reason_code": MULTI_COLUMN_TABLE,
                    "names": [row.name for _i, row in rows_],
                    "span": [rows_[0][1].name_line[0], rows_[-1][1].title_line[1]]})
            return
        out.extend(row for _i, row in rows_)

    for item in found:
        if run and not _same_table(run[-1], item, lines, lexicon, tokens):
            _close(run)
            run = []
        run.append(item)
    _close(run)
    return out


def _step(item: Tuple[int, OfficerRow], lines: Sequence[Tuple[int, int, str]]) -> int:
    """How many lines the row's title cell stands below its name cell."""
    index, row = item
    for k in range(index + 1, min(len(lines), index + MAX_CELLS_BETWEEN + 2)):
        if lines[k][0] == row.title_line[0]:
            return k - index
    return 0


def _trailing_cell(cell: str, lexicon: LayoutLexicon, tokens: FrozenSet[str]) -> bool:
    """A short value cell — not a name, not a title, not prose.

    Nor a signature marker: a conformed-signature page repeats marker / title /
    date / name at a fixed width too, and it is the ``/s/`` family's shape
    (``signature_blocks``), read there with its own pairing — reading it here
    as well pairs each name with the NEXT signer's title.
    """
    return (len(cell.split()) <= MAX_TRAILING_CELL_WORDS
            and not _SIG_BARE.search(cell)
            and not _name_shaped_line(cell, lexicon)
            and not _title_cell(cell, tokens))


def _same_table(prev: Tuple[int, OfficerRow], item: Tuple[int, OfficerRow],
                lines: Sequence[Tuple[int, int, str]], lexicon: LayoutLexicon,
                tokens: FrozenSet[str]) -> bool:
    """Does ``item`` continue the table ``prev`` belongs to?

    Both rows place the title cell at the same step below the name cell, and:
    close name cells (the line-gap rule) — or the ROW-WIDTH
    rule: both rows place their title cell the same number of lines below the
    name, the gap is at most :data:`MAX_ROW_CELLS`, and the cells after each
    row's title are the SAME NUMBER of short value cells. Reading the second
    row's trailing cells as well as the first's is what makes the width a
    repetition rather than a coincidence: two name→title pairs separated by a
    paragraph fail it on the paragraph.
    """
    gap = item[0] - prev[0]
    step = _step(prev, lines)
    if not step or step != _step(item, lines):
        # One table places every title cell the same number of lines below its
        # name cell. A run that changes step mid-way is pairing across columns
        # (measured only on a multi-column render; every one-column
        # table on the five filings holds one step).
        return False
    if gap <= MAX_CELLS_BETWEEN + 2:
        return True
    if gap > MAX_ROW_CELLS:
        return False
    width = gap - step - 1
    first = range(prev[0] + step + 1, item[0])
    second = range(item[0] + step + 1, item[0] + step + 1 + width)
    if second.stop > len(lines):
        return False
    # No row of the two may hold a signature marker anywhere — between its
    # name and title cells either (a conformed-signature page puts the NEXT
    # signer's marker there).
    if any(_SIG_BARE.search(lines[k][2]) for k in range(prev[0], second.stop)):
        return False
    return all(_trailing_cell(lines[k][2], lexicon, tokens)
               for k in list(first) + list(second))


def _multi_column(rows: Sequence[Tuple[int, OfficerRow]],
                  lines: Sequence[Tuple[int, int, str]], lexicon: LayoutLexicon,
                  tokens: FrozenSet[str]) -> bool:
    """Two NAME cells on consecutive lines inside the table's span.

    A one-column table writes one name cell per row, so its name cells are
    never adjacent. Two adjacent name cells are a row of a MULTI-column layout
    (people side by side, their titles and employers interleaved beneath), and
    pairing a name with the next title cell then reads across columns: the
    measured render seats each person's EMPLOYER as a name cell and gives it
    the neighbour's title. The span is the run's own lines, first name cell
    through last title cell — not the line above it, which in a one-column
    table is a HEADER cell and may be name-shaped ("Expiration Date").
    """
    lo = rows[0][0]
    hi = max(k for k in range(len(lines)) if lines[k][0] <= rows[-1][1].title_line[0])

    def _name(k: int) -> bool:
        cell = lines[k][2]
        return bool(_officer_name_line(_without_footnote_refs(cell), lexicon)) \
            and not _title_cell(cell, tokens)

    return any(_name(k) and _name(k + 1) for k in range(lo, hi))


def officer_table_regions(rows: Sequence[OfficerRow]) -> List[Tuple[int, int]]:
    """One ``(start, end)`` character range per ROW.

    Per row rather than per table, because the ``row`` position kind's whole
    claim is that a token adjoins a name INSIDE ITS OWN ROW — a region covering
    the table would let the next officer's title adorn this officer's name,
    which is the wrong answer the blank-line window already gives.
    """
    return [row.span for row in rows]


def officer_table_sentences(rows: Sequence[OfficerRow], self_reference: str
                            ) -> List[Tuple[int, str]]:
    """``(offset, sentence)`` per row — the parseable form of each table row.

    The same normalization ``signature_blocks`` performs for the marker shapes
    and for the same reason: the row has no dependency clause to walk, so the
    layout is rendered as one neutral clause the ordinary binder can read. No
    type is assigned and no company is named — the self-reference is the
    caller's, resolved to the filer by the runtime.
    """
    return [(row.name_line[1], f"{row.name} holds a position at {self_reference}.")
            for row in rows]


def shift_spans(spans: Sequence[Tuple[int, int]],
                insertions: Sequence[Tuple[int, str]]) -> List[Tuple[int, int]]:
    """Move ``spans`` from the ORIGINAL text's coordinates to the enriched one's.

    Computed ARITHMETICALLY from the insertion list rather than by running the
    recogniser again over the enriched text, and that is a correctness point
    rather than a performance one: the rendered clause is itself a non-empty
    line, so re-derivation asks the cell-geometry rule about a table that now
    has an extra cell in every row and it answers differently. Measured while
    building this — re-derivation found 16 rows on one filing before the splice
    and 2 after.

    ``insertions`` is the ``(offset, sentence)`` list handed to
    ``signature_blocks._apply_insertions``, whose splice is
    ``"\n\n" + sentence + "\n\n"`` at ``offset``. An insertion at or before a
    boundary moves it; one after it does not.
    """
    grown = [(int(offset), len(sentence) + 4) for offset, sentence in insertions]
    out: List[Tuple[int, int]] = []
    for start, end in spans:
        lo = int(start) + sum(n for at, n in grown if at <= int(start))
        hi = int(end) + sum(n for at, n in grown if at <= int(end))
        out.append((lo, hi))
    return out
