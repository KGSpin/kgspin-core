"""A text searched in lower case keeps every character at its own offset.

One letter's lower case is two characters (U+0130, the capital dotted I), so an offset found after one pointed past
the place it was found at: a trigger after it formed no edge, or a weaker one.
"""
import sys

import pytest

from kgspin_core.execution._word_edges import lower_in_place

DOTTED = "\u0130"


def test_no_character_moves():
    every = [chr(c) for c in range(sys.maxunicode + 1) if not 0xD800 <= c < 0xE000]
    assert all(len(lower_in_place(c)) == 1 for c in every)
    assert lower_in_place(f"{DOTTED}lmar ORVANE") == "ilmar orvane"


def test_an_adjacent_token_after_the_letter_is_found():
    from kgspin_core.execution.anchor_match import match_adjacent
    text = f"{DOTTED * 4} Works hired Dana Quill, Warden of it."
    at = text.index("Dana Quill")
    assert match_adjacent(text, [(at, at + 10)], "warden", surface="Dana Quill").matched


def test_an_anchor_is_placed_at_its_own_words():
    from kgspin_core.execution._cue_claim import compile_cue_block, score_sentence
    text = f"In {DOTTED}lmar they market tools"
    cues = compile_cue_block({"threshold": 0.5, "tokens": [{"token": "market", "weight": 1.0}]}, where="cues")
    (hit,) = score_sentence(cues, text, mask=False).hits
    assert text[hit.at:hit.at + 6] == "market"


@pytest.mark.parametrize("name", ("f", "d"))
def test_an_edge_after_the_letter_is_no_weaker_than_without_it(name):
    from tests.flow.test_fan_out_reads_seats_as_discovery import run

    def edges(place):
        st = run(name, f"Pellwater Limited reported results.\n\nIn {place}, Orvik Corporation acquired Castrel "
                       f"Corporation.\n\n")
        return {(r["subject"], r["predicate"], r["object"]): r["confidence"] for r in st.get("admitted_relationship")}
    plain, dotted = edges("Ilmar and Iskren"), edges(f"{DOTTED}lmar and {DOTTED}skren")
    assert plain and set(dotted) == set(plain)
    assert all(dotted[e] >= plain[e] for e in plain)
