"""A list ends with the member its first joining word brings in ("A, B and C, and D attended" lists three). The joining
words are the entries of ``list_delimiters`` that are words; a comma joins nothing, and a word inside a name is the
name's own."""
import pytest

from kgspin_core.execution._list_unit import find_list_unit, find_list_units_without_cue

WORDS = ["and", "or", "as well as"]
NAMES = ["Marrow and Velt", "Halvane", "Morrick", "Quarrin", "Sorvel", "Marrow", "Velt"]


def _spans(text, names):
    return [(text.index(n), text.index(n) + len(n), n) for n in names if n in text]


def _members(text, names=NAMES[:5], words=WORDS, **kw):
    unit = find_list_unit(text, [(0, len("Rivals"))], _spans(text, names), words, **kw)
    return [m[2] for m in unit.members] if unit else []


@pytest.mark.parametrize("text, members", [
    ("Rivals Halvane, Morrick and Quarrin.", ["Halvane", "Morrick", "Quarrin"]),
    ("Rivals Halvane, Morrick, and Quarrin.", ["Halvane", "Morrick", "Quarrin"]),
    ("Rivals Halvane, Morrick and Quarrin, and Sorvel attended.", ["Halvane", "Morrick", "Quarrin"]),
    ("Rivals Halvane, Morrick, and Quarrin, and Sorvel attended.", ["Halvane", "Morrick", "Quarrin"]),
    ("Rivals Halvane and Morrick.", ["Halvane", "Morrick"]),
    ("Rivals Halvane, Morrick, Quarrin.", ["Halvane", "Morrick", "Quarrin"]),
    ("Rivals Halvane, Morrick or Quarrin, and Sorvel attended.", ["Halvane", "Morrick", "Quarrin"]),
    # an item the engine records no name for is still the last one
    ("Rivals Halvane, Morrick and others, and Sorvel attended.", ["Halvane", "Morrick"]),
    # the known cost: more than one joining word in one list
    ("Rivals Halvane and Morrick and Quarrin.", ["Halvane", "Morrick"]),
    ("Rivals Halvane and Morrick, as well as Quarrin.", ["Halvane", "Morrick"]),
])
def test_the_first_joining_word_brings_in_the_last_member(text, members):
    assert _members(text) == members


@pytest.mark.parametrize("text, members", [
    ("Rivals Marrow and Velt, Quarrin and Sorvel, and Halvane attended.", ["Marrow and Velt", "Quarrin", "Sorvel"]),
    ("Rivals Quarrin and Marrow and Velt, and Sorvel attended.", ["Quarrin", "Marrow and Velt"]),
])
def test_a_joining_word_inside_a_name_does_not_end_the_list(text, members):
    assert _members(text) == members


def test_a_span_the_caller_calls_several_names_is_no_name():
    text = "Rivals Marrow and Velt, and Sorvel attended."
    names = ["Marrow and Velt", "Marrow", "Velt", "Sorvel"]
    assert _members(text, names) == ["Marrow and Velt", "Sorvel"]
    assert _members(text, names, several=lambda a, b, o: o == "Marrow and Velt") == []


def test_only_the_words_of_the_list_join():
    text = "Rivals Halvane, Morrick plus Quarrin, plus Sorvel."
    assert _members(text, words=["and"]) == ["Halvane", "Morrick"]
    assert _members(text, words=["plus"]) == ["Halvane", "Morrick", "Quarrin"]


@pytest.mark.parametrize("text, members", [
    ("Rivals: Halvane; Morrick; and Quarrin; Sorvel attended.", ["Halvane", "Morrick", "Quarrin"]),
    # a joining word inside one item ends that item's own list, not the list of items
    ("Rivals: Halvane and Morrick for parts; Quarrin and Sorvel for tools.", ["Halvane", "Morrick", "Quarrin", "Sorvel"]),
])
def test_the_items_of_a_colon_list(text, members):
    assert _members(text) == members


def test_a_list_no_cue_heads_ends_the_same_way():
    text = "Halvane, Morrick and Quarrin, and Sorvel attended."
    assert [[m[2] for m in u.members] for u in find_list_units_without_cue(text, _spans(text, NAMES[:5]), WORDS)] == [
        ["Halvane", "Morrick", "Quarrin"]]


def test_a_name_written_like_the_members_does_not_re_enter_behind_the_last_one():
    text = "Rivals: DOLVARA (quentimab) and TARVEXA (lorevir), and CASTRELLE (amexaban) was sold that year."
    names = ["DOLVARA", "TARVEXA", "CASTRELLE"]
    assert _members(text, names, birth=lambda lead, end, last: None) == ["DOLVARA", "TARVEXA"]


def test_the_engine_tells_a_span_over_several_candidates_from_a_name():
    from kgspin_core.algebra import MarkerArray, TypedObject
    from kgspin_core.flow.spine_bindings import _several_among

    def obj(name):
        return TypedObject(object_id=f"default:{name.lower()}", markers=MarkerArray(), attributes={"surface": name})
    row = [(0, 15, obj("Marrow and Velt")), (0, 6, obj("Marrow")), (11, 15, obj("Velt")), (17, 24, obj("Halvane"))]
    several = _several_among(row, {})
    assert several(*row[0])
    assert not any(several(*span) for span in row[1:])
