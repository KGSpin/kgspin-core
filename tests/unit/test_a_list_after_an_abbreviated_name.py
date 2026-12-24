"""The period of an abbreviation ("Orvane Corp.") does not end the clause a list's colon or copula stands in."""
import pytest

from kgspin_core.execution._list_unit import find_list_unit, find_list_units_without_cue

NAMES = ("Tellmark", "Quill", "Brisk")
ABBREVIATIONS = frozenset({"corp", "inc"})


def _spans(text):
    return [(text.index(n), text.index(n) + len(n), n) for n in NAMES]


def _members(text, abbreviations=ABBREVIATIONS):
    unit = find_list_unit(text, [(0, 6)], _spans(text), [",", "and"], abbreviations=abbreviations)
    return [o for _a, _b, o in unit.members] if unit else None


@pytest.mark.parametrize("text", ["Rivals of Orvane Corp. are: Tellmark, Quill, Brisk.",
                                  "Rivals of Orvane are: Tellmark, Quill, Brisk."])
def test_the_list_after_the_colon_is_read(text):
    assert _members(text) == list(NAMES)
    (unit,) = find_list_units_without_cue(text, _spans(text), [",", "and"], abbreviations=ABBREVIATIONS)
    assert len(unit.members) == 3


def test_a_sentence_that_ended_opens_no_list():
    text = "Rivals grew. Others are: Tellmark, Quill, Brisk."
    assert _members(text) is None
    assert _members("Rivals of Orvane Corp. are: Tellmark, Quill, Brisk.", frozenset()) is None    # none declared


def test_the_copula_after_an_abbreviated_name_is_reached():
    from kgspin_core.execution._list_unit import _copula_after
    text = "Rivals of Orvane Corp. are Tellmark, Quill and Brisk."
    assert _copula_after(text, 6, ("are",), ABBREVIATIONS) == text.index("Tellmark")
    assert _copula_after("Rivals grew. They are Tellmark", 6, ("are",), ABBREVIATIONS) is None
