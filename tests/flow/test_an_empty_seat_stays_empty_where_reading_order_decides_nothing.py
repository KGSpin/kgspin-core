"""`reading_order_first_seat: none` forms no edge where every name stands on one side of the cue, also where the parse seats
one of them; and a possessive casts its cue's role vote on every flow. Every name is invented."""
from __future__ import annotations

import ast
import importlib
import inspect

import pytest

from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.flow import spine_bindings as sb
from tests.flow.test_fan_out_reads_seats_as_discovery import _artifact, run

DUNMORE, CALLOWAY = "default:dunmore corporation", "default:calloway corporation"
BOTH_BEHIND = "Last week, acquired Dunmore Corporation and Calloway Corporation."


def state_of(flow, sentence, **fields):
    art = _artifact()
    art["relationships"]["acquired"].update({"protagonist_role": "none", **fields})
    return run(flow, f"Tarnwick Corporation published its ledger.\n\n{sentence}\n\n", main="Tarnwick Corporation", artifact=art)


def edges(state, predicate="acquired"):
    found = state.get("admitted_relationship") if state.has("admitted_relationship") else []
    return {(r["subject"], r["object"]) for r in found if r["predicate"] == predicate}


@pytest.mark.parametrize("first, made", [("none", set()), ("subject", {(DUNMORE, CALLOWAY)}), ("object", {(DUNMORE, CALLOWAY)})])
def test_the_seat_the_parse_leaves_open(first, made):
    state = state_of("f", BOTH_BEHIND, reading_order_first_seat=first)
    assert edges(state) == made
    refused = [e for e in state.signals.events if e.mechanism == "endpoint_direction" and e.outcome == "refused"]
    assert bool(refused) == (first == "none")


def test_discovery_forms_none_either():
    assert edges(state_of("d", BOTH_BEHIND, reading_order_first_seat="none")) == set()


def test_an_undirected_relationship_does_not_read_it():
    made = edges(state_of("f", BOTH_BEHIND, reading_order_first_seat="none", direction="undirected",
                          symmetric=True))
    assert made and {frozenset(pair) for pair in made} == {frozenset((DUNMORE, CALLOWAY))}


@pytest.mark.parametrize("flow", ["d", "f"])
def test_names_on_both_sides_are_seated_as_before(flow):
    sentence = "Last week, Calloway Corporation acquired Dunmore Corporation."
    assert edges(state_of(flow, sentence, reading_order_first_seat="none")) == {(CALLOWAY, DUNMORE)}


def _marked_from(root):
    """The mechanisms the functions of the module reached by name from ``root`` record."""
    functions = {n.name: n for n in ast.parse(inspect.getsource(sb)).body if isinstance(n, ast.FunctionDef)}
    seen, todo, marked, named = set(), [root], set(), dict(vars(sb))
    while todo:
        name = todo.pop()
        if name in seen:
            continue
        seen.add(name)
        for node in ast.walk(functions[name]):
            if isinstance(node, ast.Name) and node.id in functions:
                todo.append(node.id)
            if isinstance(node, ast.ImportFrom):
                named.update((a.asname or a.name, getattr(importlib.import_module(node.module), a.name)) for a in node.names)
            if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_mark" and len(node.args) > 2:
                what = node.args[2]
                marked.add(what.value if isinstance(what, ast.Constant) else named[what.id])
    return marked


def test_every_step_that_reads_possessives_declares_what_they_record():
    # a step that only seats says so once under `collapse_order`; these two do not only seat
    recorded = _marked_from("_possessive_fixed_points") - {sb.COLLAPSE_ORDER}
    assert "role_vote" in recorded
    for step in ("claim_spans", "discover_relationship_candidates"):
        assert recorded <= set(CAPABILITIES[step].mechanisms), step
