"""A colon later in the sentence that heads no list does not hide the cue's own comma list."""
from kgspin_core.execution._list_unit import find_list_unit


def _spans(text, *names):
    return [(text.index(n), text.index(n) + len(n), n) for n in names]


def test_stray_colon_after_the_list_keeps_the_comma_list():
    text = "Customers include Lorem, Ipsum and Dolor, as noted in Note 4: Revenue."
    cue = text.index("include")
    unit = find_list_unit(text, [(cue, cue + 7)], _spans(text, "Lorem", "Ipsum", "Dolor"), ["and"])
    assert unit is not None
    assert [m[2] for m in unit.members] == ["Lorem", "Ipsum", "Dolor"]


def test_colon_list_is_unchanged():
    text = "Customers include the following: Lorem, Ipsum and Dolor."
    cue = text.index("include")
    unit = find_list_unit(text, [(cue, cue + 7)], _spans(text, "Lorem", "Ipsum", "Dolor"), ["and"])
    assert unit is not None and unit.kind == "colon_list"
    assert [m[2] for m in unit.members] == ["Lorem", "Ipsum", "Dolor"]
