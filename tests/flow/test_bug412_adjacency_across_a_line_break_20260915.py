"""BUG-412 — a separator run that crosses a line break is a LAYOUT claim.



THE LEDGER LINE (NVDA 10-K, ``fan_out_balanced``, financial-v6.3.12, 48cf21c)::

    anchor_assert applied  'director' asserts CORPORATE_LEADER on 'February'
        (match: word_boundary, position: adjacent, side: leading)
    quorum_gate  applied   agreeing=['anchor'] mass=0.85 floor=0.5
    graduation_gate applied 'February' graduated with 9 support

The filing's signature page writes::

    /s/ ROBERT K. BURGESS
    Director
    February 26, 2025

``match_adjacent`` treated the newline as whitespace, so ``Director`` adjoined
``February`` on the left. Not the seat prior: one anchor vote at 0.85 clears the
0.5 floor BY DESIGN (the iPad ® consequence of AMENDMENT-3), and the defect is
that the vote should never have been cast.

THE RULE. Across a line break the claim is the layout arm's, and the layout arm
already says what it needs: the name STANDS ALONE on its line, bar a bounded
marker prefix (``_is_name_line``). A same-line separator run is unchanged, and
F17's signature fixture (``/s/Jane Okonkwo`` → the title line) still matches.
Model-free; core adds no token.
"""

from __future__ import annotations

from kgspin_core.execution.anchor_match import LEADING, TRAILING, match_adjacent

#: Lorem-shaped: invented names and an invented title token, the NVDA geometry.
PAGE = (
    "/s/ QUILL A. VARNE\n"
    "Warden\n"
    "Octember 26, 2025\n"
    "Quill A. Varne\n"
)


def _span(text: str, surface: str) -> list:
    at = text.index(surface)
    return [(at, at + len(surface))]


def test_a_title_on_the_line_above_a_date_does_not_adorn_the_date():
    hit = match_adjacent(PAGE, _span(PAGE, "Octember"), "warden", surface="Octember")
    assert not hit.matched, (
        "the title belongs to the signatory ABOVE; 'Octember' does not stand "
        "alone on its line, so the run may not cross the line break")


def test_a_name_standing_alone_after_a_marker_still_takes_the_next_line():
    """F17's shape: the /s/ line is a name line and the title is under it."""
    hit = match_adjacent(PAGE, _span(PAGE, "QUILL A. VARNE"), "warden",
                         surface="QUILL A. VARNE")
    assert hit.matched and hit.side == TRAILING


def test_a_name_alone_on_its_line_still_takes_a_title_above_it():
    page = "Warden\nQuill A. Varne\n"
    hit = match_adjacent(page, _span(page, "Quill A. Varne"), "warden",
                         surface="Quill A. Varne")
    assert hit.matched and hit.side == LEADING


def test_same_line_prose_is_unchanged_on_both_sides():
    text = "Quill A. Varne, Warden, said. Warden Octavia Lune agreed."
    assert match_adjacent(text, _span(text, "Quill A. Varne"), "warden",
                          surface="Quill A. Varne").side == TRAILING
    assert match_adjacent(text, _span(text, "Octavia Lune"), "warden",
                          surface="Octavia Lune").side == LEADING


def test_a_mention_inside_a_prose_line_cannot_reach_the_next_line():
    text = "The board thanked Quill A. Varne\nWarden of the estate, for service."
    assert not match_adjacent(text, _span(text, "Quill A. Varne"), "warden",
                              surface="Quill A. Varne").matched
