"""The seat-scoped model's vote names the seat it was cast for, so the seat verdict reads it.

`_seat_scoped_votes` casts a ``seat_prior`` marker. `_seat_verdict.reads_seat` reads a ``seat_prior`` only at the
seat its derivation names. Before this fix the marker named a predicate and no seat, so every seat dropped it: the
vote reached the global verdict and no seat verdict. Model-free: the model's answer is handed in as ``votes``.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest

from kgspin_core.flow import spine_bindings as SB
from kgspin_core.flow._seat_verdict import reads_seat


class _Markers:
    def __init__(self):
        self.all = []

    def append(self, m):
        self.all.append(m)
        return m


def _bundle():
    onto = {"COMPANY": SimpleNamespace(evidence_weights={"seat_prior": 1.0}),
            "COMMERCIAL_OFFERING": SimpleNamespace(evidence_weights={"seat_prior": 1.0})}
    return SimpleNamespace(ontology=SimpleNamespace(items=onto.items))


def _cast(seat, predicate="offers", type_name="COMMERCIAL_OFFERING"):
    out = []
    SB._seat_scoped_votes(SimpleNamespace(markers=_Markers()), "Lorvex Dalinor", 0, text="", predicate=predicate,
                          seat=seat, admitted=[type_name], votes={"lorvex dalinor": {type_name: 0.6}},
                          markers=out, bundle=_bundle())
    (m,) = out
    return m


@pytest.mark.parametrize("seat,other", [("object", "subject"), ("subject", "object")])
def test_the_vote_is_read_at_the_seat_it_names_and_only_there(seat, other):
    m = _cast(seat)
    assert m.family == "seat_prior" and m.derivation.detail["seat"] == seat
    assert reads_seat(m, "offers", seat)
    assert not reads_seat(m, "offers", other)
    assert not reads_seat(m, "acquired", seat)            # another predicate's seat never reads it


def test_on_a_symmetric_predicate_both_seats_read_it():
    m = _cast("object", predicate="competes_with", type_name="COMPANY")
    assert reads_seat(m, "competes_with", "subject", symmetric=True)
    assert reads_seat(m, "competes_with", "object", symmetric=True)


def test_the_old_marker_shape_was_read_at_no_seat():
    # the defect, stated: a seat_prior naming no seat is dropped at both seats
    m = _cast("object")
    m.derivation.detail.pop("seat")
    assert not reads_seat(m, "offers", "object") and not reads_seat(m, "offers", "subject")


def test_the_seat_is_required_of_every_caller():
    p = inspect.signature(SB._seat_scoped_votes).parameters["seat"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY and p.default is inspect.Parameter.empty


def test_the_possessive_caller_names_the_seat_of_the_name_it_asks_about():
    # opened from the possessed side, the name asked about is the possessor (subject seat); otherwise the possessed
    src = inspect.getsource(SB._possessive_fixed_points)
    assert 'seat=("subject" if _left else "object")' in src
