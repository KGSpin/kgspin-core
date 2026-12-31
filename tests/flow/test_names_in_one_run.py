"""A capitals run that holds two listed names is cut into them, and one name that holds a list word or an ampersand
is not. Every name is invented."""
from __future__ import annotations

import pytest

from kgspin_core.flow import spine_bindings as sb
from tests.flow.test_fan_out_reads_seats_as_discovery import _reads, _surfaces, run

LEGAL = frozenset({"corporation", "company"})


def _part(family, text, surface):
    at = text.index(surface)
    return (family, surface, "", 0.0, False, surface, {sb._AT: (at, at + len(surface))})


def _runs(written, read, declared=()):
    text = f"Yesterday {written} met Castrel Corporation."
    dets = [_part(sb._PROPER_RUN_FAMILY, text, written), *(_part("model", text, r) for r in read)]
    if declared:
        dets[0][6][sb._KEPT_AT] = sb._kept_names(written, sb._declared_identities(declared, LEGAL), text.index(written))
    out = sb._split_named_parts(dets, text, ("and",), LEGAL, (), declared)[0]
    return [d[1] for d in out if d[0] == sb._PROPER_RUN_FAMILY]


@pytest.mark.parametrize("written, read, names", [
    ("Boris Tannek and Anna Lorre", ("Boris Tannek", "Anna Lorre"), ["Boris Tannek", "Anna Lorre"]),
    # a reading across the word: one name
    ("Kelmouth School of Mines and Forestry", ("Kelmouth School of Mines and Forestry",), None),
    ("Halden Foundry and Steel Works", ("Halden Foundry and Steel Works", "Halden Foundry", "Steel Works"), None),
    # the left part is read only in part
    ("Duke of Halden and Orvik", ("Halden", "Orvik"), None),
    # one side is not read
    ("Boris Tannek and Anna Lorre", ("Boris Tannek",), None),
    ("Boris Tannek and Anna Lorre", ("Anna Lorre",), None),
    ("Boris Tannek and Anna Lorre", (), None),
])
def test_a_run_is_cut_at_a_list_word_only_between_two_names_the_models_read(written, read, names):
    assert _runs(written, read) == (names or [written])


def test_a_declared_name_that_holds_a_list_word_is_whole():
    written, read = "Tannek Mills and Lorre Works", ("Tannek Mills", "Lorre Works")
    assert _runs(written, read) == ["Tannek Mills", "Lorre Works"]
    assert _runs(written, read, declared=(written,)) == [written]


@pytest.mark.parametrize("name", ("f", "d"))
def test_every_name_of_a_list_is_a_candidate_on_both_flows(monkeypatch, name):
    _reads(monkeypatch, "Halden Works", "Morvane Mills", "Orvik Foundry")
    got = set(_surfaces(run(name, "Pellwater Limited reported results.\n\n"
                                  "Halden Works and Morvane Mills and Orvik Foundry grew.\n\n")))
    assert {"Halden Works", "Morvane Mills", "Orvik Foundry"} <= got and not [s for s in got if " and " in s]


@pytest.mark.parametrize("written, read, names", [
    # two legal names, whatever is read
    ("Halden Corporation & Morvane Corporation", (), ["Halden Corporation", "Morvane Corporation"]),
    ("Halden Corporation & Morvane Corporation", ("Halden Corporation & Morvane Corporation",),
     ["Halden Corporation", "Morvane Corporation"]),
    ("Brask & Harvell Corporation & Morvane Company", (), ["Brask & Harvell Corporation", "Morvane Company"]),
    # one side ends in no legal form, or is a legal form and no name
    ("Brask & Harvell Corporation", ("Brask", "Harvell Corporation"), None),
    ("Halden Corporation & Morvane Mills", ("Halden Corporation", "Morvane Mills"), None),
    ("Halden Corporation & Company", ("Halden Corporation",), None),
    ("Orvik Railway & Navigation Company", ("Orvik Railway",), None),
    # two names that are no legal names, read apart or not
    ("Boris Tannek & Anna Lorre", ("Boris Tannek", "Anna Lorre"), None),
])
def test_an_ampersand_parts_two_legal_names_only(written, read, names):
    assert _runs(written, read) == (names or [written])


@pytest.mark.parametrize("words", (("and",), ()))
def test_an_ampersand_parts_a_reading_too_and_needs_no_list_word(words):
    text = "Yesterday Halden Corporation & Morvane Corporation grew."
    det = _part("model", text, "Halden Corporation & Morvane Corporation")
    out = sb._split_named_parts([det], text, words, LEGAL, (), ())[0]
    assert [d[1] for d in out] == ["Halden Corporation", "Morvane Corporation"]
    assert [text[slice(*d[6][sb._AT])] for d in out] == [d[1] for d in out]


def _grown(text, surface):
    """A reading of ``surface``, grown over an ampersand as ``detect_entities`` grows it."""
    at = text.index(surface)
    a, b = sb._ampersand_extend(text, at, at + len(surface))
    extra = {sb._AT: (a, b)}
    if (a, b) != (at, at + len(surface)):
        extra[sb._AMP_READ] = (at, at + len(surface))
    return ("model", text[a:b], "", 0.0, False, text[a:b], extra)


def test_a_reading_never_takes_a_piece_of_the_name_across_an_ampersand():
    text = "The film starred Boris Tannek & Anna Lorre."
    grown = [_grown(text, "Boris Tannek &"), _grown(text, "Anna Lorre")]
    assert [d[1] for d in grown] != ["Boris Tannek &", "Anna Lorre"]        # a piece was taken
    out, undone = sb._undo_ampersand(grown, text)
    assert [d[1] for d in out] == ["Boris Tannek", "Anna Lorre"] and undone
    assert [text[slice(*d[6][sb._AT])] for d in out] == [d[1] for d in out]
    assert not any(sb._AMP_READ in d[6] for d in out)


def test_the_two_halves_of_a_firms_name_still_grow_together():
    text = "Yesterday Brask & Harvell grew."
    out, undone = sb._undo_ampersand([_grown(text, "Brask")], text)
    assert [d[1] for d in out] == ["Brask & Harvell"] and undone == 0
