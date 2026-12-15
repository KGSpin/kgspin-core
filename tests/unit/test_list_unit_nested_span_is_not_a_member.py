"""A recorded span nested inside the previous member's own span ("Johnson" inside "Johnson and Johnson") is not a
second member of the list, with or without birth."""
from kgspin_core.execution._list_unit import find_list_unit


def test_a_nested_span_is_not_a_second_member():
    text = "Customers include Johnson and Johnson, Lorem and Ipsum."
    whole = text.index("Johnson and Johnson")
    nested = text.index("Johnson", whole + 1)
    spans = [(whole, whole + len("Johnson and Johnson"), "Johnson and Johnson"),
             (nested, nested + len("Johnson"), "Johnson"),
             (text.index("Lorem"), text.index("Lorem") + 5, "Lorem"),
             (text.index("Ipsum"), text.index("Ipsum") + 5, "Ipsum")]
    cue = text.index("include")
    unit = find_list_unit(text, [(cue, cue + 7)], spans, ["and"])
    assert unit is not None
    assert [m[2] for m in unit.members] == ["Johnson and Johnson", "Lorem", "Ipsum"]
