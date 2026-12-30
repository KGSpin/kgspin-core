"""The declared main entity is the candidate whose name, without a declared title in front of it, is the declared name;
and a candidate that is the main name outranks one that is only an alias. Every name is invented."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.flow import protagonist as P
from kgspin_core.flow import spine_bindings as sb

LEAD, TRAIL = frozenset(), frozenset({"corporation"})
LISTS = {"honorifics": ["Dr.", "Ms."], "office_titles": ["chairman"]}


@pytest.fixture
def remover(monkeypatch):
    monkeypatch.setattr(sb, "_strip_sets", lambda _b: (LEAD, TRAIL))
    lists = SimpleNamespace(require=lambda field, **_: list(LISTS[field]), get=lambda field, **_: list(LISTS[field]))
    return sb._title_remover(SimpleNamespace(lists=lists))


@pytest.mark.parametrize("surface, name", [
    ("Dr. Orla Vennick", "Orla Vennick"),
    ("Chairman Orla Vennick", "Orla Vennick"),
    ("Chairman Dr. Orla Vennick", "Orla Vennick"),
    ("Orla Vennick", None),                     # no title
    ("Orla Vennick, Chairman", None),           # a title behind the name
    ("the Dr. Orla Vennick", None),             # opens on a word that is no title
    ("Professor Orla Vennick", None),           # a title nothing declares
    ("Dr.", None),
])
def test_only_a_declared_title_in_front_of_the_name_is_removed(remover, surface, name):
    assert remover(surface) == name


@pytest.mark.parametrize("surfaces, main, aliases, chosen, basis", [
    # the titled main name, wherever the bare alias stands
    (["Dr. Orla Vennick", "Vennick"], "Orla Vennick", ("Vennick",), "Dr. Orla Vennick", P.UNTITLED),
    (["Vennick", "Dr. Orla Vennick"], "Orla Vennick", ("Vennick",), "Dr. Orla Vennick", P.UNTITLED),
    (["Dr. Orla Vennick"], "Orla Vennick", (), "Dr. Orla Vennick", P.UNTITLED),
    # the name as declared outranks the titled one, and any alias, in either order
    (["Dr. Orla Vennick", "Orla Vennick"], "Orla Vennick", (), "Orla Vennick", "exact"),
    (["Vennick", "Orla Vennick"], "Orla Vennick", ("Vennick",), "Orla Vennick", "exact"),
    (["Vennick", "Dr. Orla Vennick"], "Dr. Orla Vennick", ("Vennick",), "Dr. Orla Vennick", "exact"),
    # another person's title and family name; an alias is never read behind a title
    (["Dr. Pell Vennick", "Vennick"], "Orla Vennick", ("Vennick",), "Vennick", "exact"),
    (["Dr. Vennick"], "Orla Vennick", ("Vennick",), None, None),
    # a legal form still outranks the bare short name, whichever of the two is the main one
    (["Orvik", "Orvik Corporation"], "Orvik Corporation", ("Orvik",), "Orvik Corporation", "exact"),
    (["Orvik", "Orvik Corporation"], "Orvik", ("Orvik Corporation",), "Orvik Corporation", "exact"),
    (["Orvik", "Orvik Corporation"], "Orvik", (), "Orvik Corporation", "stripped"),
    # an anchored alias does not outrank the main name
    (["Tarnfield Corporation", "Orvik"], "Orvik", ("Tarnfield Corporation",), "Orvik", "exact"),
])
def test_the_main_name_is_matched_with_or_without_its_title_and_before_an_alias(remover, surfaces, main, aliases, chosen,
                                                                               basis):
    m = P.match(surfaces, P.Declaration(main, tuple(aliases)), LEAD, TRAIL, without_title=remover)
    assert (m and m.surface, m and m.basis) == (chosen, basis)
