"""BUG-962 (S20): ``type_signature`` is selected PER SEAT, within that seat's declared types.

Before: ``_type_signature_pairs`` selected one type over the UNION of both seats' types and cast that type's weight
on every pool the candidate stood in. On ``advises`` (lorem v32 E2110), a COMPANY candidate that entered the
PERSON/CORPORATE_LEADER subject pool through a small type share carried the COMPANY weight there and pushed out the
only PERSON pair. Now each seat selects within its own types, and a type outside a seat's types casts nothing there.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import kgspin_core.flow.spine_bindings as SB
from kgspin_core.execution import _seat_choice as SC


class _Stop(Exception):
    pass


class _Cand:
    def __init__(self, key, verdict):
        self.key, self.obj, self.puts = key, SimpleNamespace(verdict=verdict), {}

    def put(self, seat, signal, value):
        self.puts[(seat, signal)] = value


def _run(monkeypatch, cands, sp, op, *, subj_types, obj_types, weights):
    monkeypatch.setattr(SB, "_seat_decl", lambda b, p: {})
    monkeypatch.setattr(SB, "_seat_candidates", lambda occ, **kw: (cands, sp, op))
    # the place's selection: the candidate's verdict when the seat admits it, else none
    monkeypatch.setattr(SB, "_selection_type",
                        lambda obj, b, admitted: obj.verdict if obj.verdict in set(admitted) else None)
    marks = []
    monkeypatch.setattr(SB, "_mark", lambda *a, **k: marks.append(k.get("object_type")))
    monkeypatch.setattr(SB, "_type_key", lambda b, t: t)
    monkeypatch.setattr(SB, "_bundle_input", lambda *a, **k: {})
    monkeypatch.setattr(SB, "identity_of", lambda o: id(o))
    try:
        SB._type_signature_pairs(None, None, None, predicate="advises", sent={"start": 0, "text": "", "index": 0},
                                 score=None, here=[], canonical={}, subjects=[], objects=[],
                                 subj_types=set(subj_types), obj_types=set(obj_types), seats={}, by_triple={},
                                 rels=[], module="m", bundle=object(), type_weights=weights)
    except Exception:  # noqa: BLE001 - only the cast loop is under test; what follows needs a real flow
        pass
    return marks


def test_a_type_outside_the_seat_casts_nothing_on_that_seat(monkeypatch):
    company = _Cand("kestavo", "COMPANY")              # in the subject pool by a small PERSON share
    person = _Cand("bob", "PERSON")
    _run(monkeypatch, [company, person], sp={"kestavo", "bob"}, op={"kestavo"},
         subj_types={"PERSON", "CORPORATE_LEADER"}, obj_types={"COMPANY"}, weights={"PERSON": 3.0, "COMPANY": 0.5})
    assert (SC.SUBJECT, "type_signature") not in company.puts         # was 0.5 x 3 = 1.5 before the fix
    assert company.puts[(SC.OBJECT, "type_signature")] == 0.5         # its own seat's type still weighs
    assert person.puts[(SC.SUBJECT, "type_signature")] == 3.0         # the PERSON pair keeps its weight


def test_a_candidate_in_both_pools_gets_each_seats_own_type(monkeypatch):
    both = _Cand("x", "COMPANY")
    _run(monkeypatch, [both], sp={"x"}, op={"x"}, subj_types={"COMPANY"}, obj_types={"COMPANY"},
         weights={"COMPANY": 2.0})
    assert both.puts == {(SC.SUBJECT, "type_signature"): 2.0, (SC.OBJECT, "type_signature"): 2.0}


def test_the_weight_read_is_recorded_once_per_type(monkeypatch):
    a, b = _Cand("a", "PERSON"), _Cand("b", "PERSON")
    marks = _run(monkeypatch, [a, b], sp={"a", "b"}, op=set(), subj_types={"PERSON"}, obj_types={"COMPANY"},
                 weights={"PERSON": 1.0})
    assert marks.count("PERSON") == 1


@pytest.mark.parametrize("weights", [{}, {"PERSON": None}])
def test_no_weight_no_cast(monkeypatch, weights):
    p = _Cand("p", "PERSON")
    _run(monkeypatch, [p], sp={"p"}, op=set(), subj_types={"PERSON"}, obj_types=set(), weights=weights)
    assert p.puts == {}
