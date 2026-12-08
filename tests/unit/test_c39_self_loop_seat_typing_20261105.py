"""a self-loop's second seat takes the first seat's typing verdict.

Typing is a property of the entity, not of the seat. When both seats of an edge bind the same identity, the object
seat reads the subject seat's verdicts (decided against the object seat's declared types): no second seat-prior
vote, so no second refusal on a mass the entity's subject seat already settled.

E791 (lorem_d, BUG-855 bind, `self_loop: allow`) was the case: "Brisa 9000 is built on Brisa 9000." The subject
seat was typed COMMERCIAL_OFFERING; the object seat had no seat-prior vote (one relationship, one vote), read
UNKNOWN at 0.35, and `endpoint_untyped` refused the edge. Guard: two different entities still read seat by seat.
"""

from __future__ import annotations

from types import SimpleNamespace

from kgspin_core.algebra.observation import STATE_TYPED
from kgspin_core.flow._seat_verdict import SEATED, UNTYPED, SeatReads, SeatVerdict

STATE_UNKNOWN = "UNKNOWN"


def _sv(seat, state, type_name):
    v = SimpleNamespace(state=state, type_name=type_name, universe=(), distribution=())
    return SeatVerdict("derives_from", seat, v, v, (), 0.5, "test")


class _Stub(SeatReads):
    """Per-seat reads as the lorem_d run produced them for E791: subject typed, object UNKNOWN."""

    def __init__(self, table):
        super().__init__({}, enabled=True, policy=None, calibrator=None, eligibility=None, floors={}, bar=None,
                         families={}, seat_types_of=lambda _p, _r: ("COMMERCIAL_OFFERING",))
        self._table = table
        self.calls = []

    def read(self, identity, predicate, seat):
        self.calls.append((identity, seat))
        sv = self._table[(identity, seat)]
        dec = SEATED if sv.verdict.state == STATE_TYPED else UNTYPED
        return dec, (sv,)


_E791 = {("default:brisa 9000", "subject"): _sv("subject", STATE_TYPED, "COMMERCIAL_OFFERING"),
         ("default:brisa 9000", "object"): _sv("object", STATE_UNKNOWN, "")}


def test_c39_e791_the_self_loops_object_seat_takes_the_subject_seats_verdict():
    reads = _Stub(_E791)
    rel = {"subject": "default:brisa 9000", "predicate": "derives_from", "object": "default:brisa 9000"}
    assert reads.read(rel["object"], "derives_from", "object")[0] == UNTYPED      # the seat on its own: refused
    dec, svs = reads.read_rel(rel, "object")
    assert dec == SEATED
    assert svs[0].verdict.type_name == "COMMERCIAL_OFFERING"
    assert reads.seated_types_rel(rel, "object") == {"COMMERCIAL_OFFERING"}


def test_c39_guard_two_different_entities_still_read_seat_by_seat():
    table = dict(_E791)
    table[("default:vessal kit", "object")] = _sv("object", STATE_UNKNOWN, "")
    reads = _Stub(table)
    rel = {"subject": "default:brisa 9000", "predicate": "derives_from", "object": "default:vessal kit"}
    assert reads.read_rel(rel, "object")[0] == UNTYPED
    assert reads.read_rel(rel, "subject")[0] == SEATED
    assert ("default:vessal kit", "object") in reads.calls


def test_c39_the_subject_seat_of_a_self_loop_is_read_as_before():
    reads = _Stub(_E791)
    rel = {"subject": "default:brisa 9000", "predicate": "derives_from", "object": "default:brisa 9000"}
    assert reads.read_rel(rel, "subject") == reads.read("default:brisa 9000", "derives_from", "subject")


def test_c39_the_object_seats_declared_types_still_decide():
    """The subject seat's verdict is decided against the OBJECT seat's types: a type outside them is not seated."""
    reads = _Stub(_E791)
    reads._types = lambda _p, r: ("COMMERCIAL_OFFERING",) if r == "subject" else ("COMPANY",)
    rel = {"subject": "default:brisa 9000", "predicate": "derives_from", "object": "default:brisa 9000"}
    assert reads.read_rel(rel, "object")[0] != SEATED
