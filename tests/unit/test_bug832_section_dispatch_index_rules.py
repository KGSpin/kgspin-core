"""BUG-832: section dispatch reads the genre's index-scoped label forms (p2-b8) and refuses
every sub_regions key it does not read. Patterns are the lorem / sec_filing 6.3.4 genre's (blueprint 9aa4f4a5),
inlined; text is lorem passage E598's shape. ADR-119 addendum 1."""
from __future__ import annotations

import copy

import pytest

from kgspin_core.execution._section_dispatch import SectionDispatchError, classify_lines, plan_of

SUB = {
    "heading_pattern": r"(?i)^\*{0,2}(?:exhibit\s+)?(?P<label>\d{1,3})(?:[.(][0-9A-Za-z]{1,4}\)?)*\*{0,2}$",
    "next_line_pattern": r"^(?=[A-Za-z0-9])(?:.*?\b[A-Za-z][A-Za-z'-]+\b){3}",
    "index_open_patterns": [r"(?i)^item\s+15\.", r"(?i)^exhibit index$"],
    "index_heading_pattern": r"^\*{0,2}\((?P<label>\d{1,3})\)(?:[.(][0-9A-Za-z]{1,4}\)?)*\*{0,2}$",
    "class_by_label": {"4": "boilerplate", "21": "boilerplate"},
    "default_class": "prose",
}
GENRE = {"layout_signals": {"exhibit": {"shape": "prose", "sub_regions": SUB}},
         "section_classes": {"prose": {"route": "default"}, "boilerplate": {"route": "skip"}}}


def _classify(lines, genre=GENRE, heading=(0,)):
    text = "\n".join(lines)
    sections = ["exhibit"] * len(lines)
    heads = [i in heading for i in range(len(lines))]
    return classify_lines(text, plan_of(genre), sections, heads)


def test_e598_paren_number_inside_the_index_opens_a_skipped_sub_region():
    out = _classify(["Item 15. Exhibits and Financial Statement Schedules", "(21)",
                     "Subsidiaries of the Registrant, including Pindar Corp. of Tarsk"])
    assert out[1].opened and out[1].label == "21"
    assert [(o.cls, o.route) for o in out[1:]] == [("boilerplate", "skip")] * 2


def test_outside_an_index_block_the_paren_form_opens_nothing():
    # the section heading here is not an index opener
    out = _classify(["Exhibits Overview", "(21)", "Subsidiaries of the Registrant, including Pindar Corp. of Tarsk"])
    assert not any(o.opened for o in out) and {o.route for o in out} == {"default"}


def test_a_descending_label_closes_the_block_and_opens_nothing():
    out = _classify(["Item 15. Exhibits", "(10)", "Material contracts of the company listed here",
                     "(21)", "Subsidiaries of the Registrant listed here", "(4)",
                     "Instruments defining the rights of holders"])
    assert [o.label for o in out if o.opened] == ["10", "21"]
    assert out[5].label == "21" and not out[5].opened          # (4) below the sequence is not a row
    # once closed, a later ascending paren line does not reopen the block
    out = _classify(["Item 15. Exhibits", "(21)", "Subsidiaries of the Registrant listed here", "(4)",
                     "Instruments defining rights of holders", "(23)", "Consents of experts listed here"])
    assert [o.label for o in out if o.opened] == ["21"]


def test_the_alternate_heading_form_needs_the_next_line_confirmation():
    out = _classify(["Item 15. Exhibits", "(21)", "Tarsk"])     # the next line is not a description
    assert not any(o.opened for o in out)


def test_the_bare_number_form_is_unchanged_and_still_needs_its_description():
    out = _classify(["Item 15. Exhibits", "21", "Subsidiaries of the Registrant, including Halvey Ltd."])
    assert out[1].opened and out[2].route == "skip"
    out = _classify(["Item 15. Exhibits", "21", "Halvey"])
    assert not any(o.opened for o in out)


def test_a_genre_without_index_keys_classifies_exactly_as_before():
    bare = copy.deepcopy(GENRE)
    for k in ("index_open_patterns", "index_heading_pattern"):
        bare["layout_signals"]["exhibit"]["sub_regions"].pop(k)
    lines = ["Item 15. Exhibits", "(21)", "Subsidiaries of the Registrant listed here", "21",
             "Subsidiaries of the Registrant listed here"]
    out = _classify(lines, bare)
    assert [o.label for o in out if o.opened] == ["21"] and out[1].route == "default" and out[4].route == "skip"


@pytest.mark.parametrize("mutate, match", [
    (lambda s: s.update(index_lookahead="x"), r"not read by the engine"),
    (lambda s: s.pop("index_open_patterns"), r"index_scope_incomplete"),
    (lambda s: s.pop("index_heading_pattern"), r"index_scope_incomplete"),
    (lambda s: s.update(index_open_patterns=[]), r"index_open_patterns_invalid"),
    (lambda s: s.update(index_open_patterns="(?i)^item"), r"index_open_patterns_invalid"),
    (lambda s: s.update(index_heading_pattern=r"^\((\d+)\)$"), r"no \(\?P<label>"),
    (lambda s: s.update(incorporated_by_reference=[{"referring_section": "x", "patterns": [], "scope": "y"}]),
     r"not read by the engine"),
])
def test_unread_and_malformed_sub_region_keys_are_refused(mutate, match):
    g = copy.deepcopy(GENRE)
    mutate(g["layout_signals"]["exhibit"]["sub_regions"])
    with pytest.raises(SectionDispatchError, match=match):
        plan_of(g)
