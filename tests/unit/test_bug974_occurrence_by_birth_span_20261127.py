"""BUG-974: a seat site places a candidate at EVERY occurrence, where it was BORN.

Before: ``_identity_occurrences``, the one occurrence rule the seat indexes share, returned the FIRST word-bounded
occurrence of the surface only, and ``_list_unit_pairs`` placed a list member with ``row.text.find(surface)``. A name
written again later ("Lantern" after "Lantern Vexal Systems") was seated inside the earlier, longer name, where the
parse gives it no role. Now the object's recorded spans in the sentence are its occurrences; only where it has none is
it found by its written surface, at every word-bounded occurrence, and that fallback is recorded
(``occurrence_by_surface``).
"""
from __future__ import annotations

from types import SimpleNamespace as N

import kgspin_core.flow.spine_bindings as SB
from kgspin_core.algebra.markers import MarkerArray
from kgspin_core.algebra.objects import TypedObject

TEXT = "Lantern Vexal Systems said Lantern acquired Quorvex in May."
S0 = 100                                     # the sentence's document offset
SENT = {"index": 3, "start": S0, "end": S0 + len(TEXT), "text": TEXT}
LOW = TEXT.lower()


def _obj(oid, surface, spans=()):
    return TypedObject(oid, MarkerArray(), attributes={"surface": surface, "all_spans": [list(s) for s in spans]})


def _capture(monkeypatch):
    marks = []
    monkeypatch.setattr(SB, "_mark", lambda _st, _sp, mech, outcome, _why="", **kw: marks.append((mech, outcome, kw)))
    seen = set()
    monkeypatch.setattr(SB, "_once", lambda _st, key, emit: None if key in seen else (seen.add(key), emit()))
    return marks


def test_a_name_inside_an_earlier_longer_name_is_seated_where_it_was_born():
    lantern = _obj("default:lantern", "Lantern", spans=[(S0 + 27, S0 + 34)])
    found, by_surface = SB._occurrences_for(SENT, lantern, LOW, "lantern")
    assert found == [(27, 7, None)] and by_surface is False          # not 0, inside "Lantern Vexal Systems"


def test_a_repeated_surface_yields_every_occurrence():
    assert SB._identity_occurrences(LOW, "lantern") == [(0, 7, None), (27, 7, None)]
    text = "kestavo sells nimbrel; kestavo also sells corlix."
    assert [a for a, _l, _f in SB._identity_occurrences(text, "kestavo")] == [0, 23]


def test_a_recorded_span_inside_another_word_is_not_an_occurrence():
    text = "the august report"
    assert SB._identity_occurrences(text, "us", spans=[(6, 8)]) == []        # "us" inside "august": refused, and
    assert SB._identity_occurrences(text, "us") == []                        # no word-bounded "us" to fall back to


def test_the_fallback_by_surface_is_recorded_once(monkeypatch):
    marks = _capture(monkeypatch)
    lantern = _obj("default:lantern", "Lantern")                              # no recorded span in this sentence
    found, by_surface = SB._occurrences_for(SENT, lantern, LOW, "lantern")
    assert by_surface is True and [a for a, _l, _f in found] == [0, 27]
    SB._note_occurrence_by_surface(object(), object(), SENT, lantern, found)
    SB._note_occurrence_by_surface(object(), object(), SENT, lantern, found)
    assert marks == [("seat_choice", "no_op", {"object_id": "default:lantern", "sentence_index": 3,
                                                "occurrences": [0, 27], "reason_code": SB.OCCURRENCE_BY_SURFACE})]


def test_an_object_with_a_recorded_span_records_nothing():
    lantern = _obj("default:lantern", "Lantern", spans=[(S0 + 27, S0 + 34)])
    _found, by_surface = SB._occurrences_for(SENT, lantern, LOW, "lantern")
    assert by_surface is False


def _list_unit_occ(monkeypatch, member):
    row_text = "Our offerings include Nimbrel Solution and the Nimbrel line."
    seen = {}
    marks = _capture(monkeypatch)

    class _Stop(Exception):
        pass

    def _cands(occ, **_kw):
        seen["occ"] = occ
        raise _Stop

    monkeypatch.setattr(SB, "_seat_decl", lambda _b, _p: {})
    monkeypatch.setattr(SB, "_seat_candidates", _cands)
    try:
        SB._list_unit_pairs(object(), object(), N(list_member_seat="object", anchor_seats={}), predicate="offers",
                            sent={"start": 500, "end": 500 + len(row_text), "text": row_text, "index": 7},
                            named=[], members=[member],
                            written_in={SB.identity_of(member): {"start": 500, "text": row_text, "index": 7}},
                            first_cue=14, canonical={}, subj_types=set(), obj_types=set(), protagonist=None,
                            registrant_fits=False, seats={}, by_triple={}, rels=[], module="m", bundle=None)
    except _Stop:
        pass
    return seen["occ"], marks


def test_a_repeated_list_member_takes_its_own_span(monkeypatch):
    # "Nimbrel" is written twice in the row; the member was born at the SECOND occurrence (offset 47 in the row)
    member = _obj("default:nimbrel", "Nimbrel", spans=[(547, 554)])
    occ, marks = _list_unit_occ(monkeypatch, member)
    assert occ == [(547, member)] and marks == []


def test_a_list_member_with_no_recorded_span_falls_back_and_says_so(monkeypatch):
    member = _obj("default:nimbrel", "Nimbrel")
    occ, marks = _list_unit_occ(monkeypatch, member)
    assert occ == [(522, member)]                                            # first word-bounded occurrence in row
    assert [kw["reason_code"] for _m, _o, kw in marks] == [SB.OCCURRENCE_BY_SURFACE]
