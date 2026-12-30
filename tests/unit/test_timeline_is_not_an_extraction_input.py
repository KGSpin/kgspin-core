"""``relationships.<REL>.timeline`` (blueprint schema 6.3.51) is for a consumer of the extracts: the engine loads a
bundle that declares it, and nothing the engine reads of a relationship changes with it.

The bundle is the vendored public 2Wiki example."""
from __future__ import annotations

import copy

from kgspin_core.flow.native_bundle import NativeBundle, RelationshipView
from tests._starting_values import complete_bundle

TIMELINES = {"employed_by": {"family": "employment", "marks": "state"},
             "spouse_of": {"family": "marriage", "marks": "state"}}


def _bundle(declared: bool) -> NativeBundle:
    from tests._round import round_bundle
    data = copy.deepcopy(round_bundle("twowiki"))
    for name, block in TIMELINES.items():
        if declared:
            data["relationships"][name]["timeline"] = dict(block)
        else:
            data["relationships"][name].pop("timeline", None)
    return complete_bundle(data)


def _read(view: RelationshipView) -> dict:
    """Every property of a relationship's view, the engine's one way to read the block."""
    names = [n for c in type(view).__mro__ for n, member in vars(c).items() if isinstance(member, property)]
    assert "definition" in names and "timeline" not in names
    return {n: repr(getattr(view, n)) for n in names}


def test_a_bundle_with_timelines_loads_and_reads_the_same_as_one_without():
    plain, declared = _bundle(False), _bundle(True)
    assert list(plain.relationships) == list(declared.relationships)
    for name in plain.relationships:
        assert _read(plain.relationships[name]) == _read(declared.relationships[name]), name
