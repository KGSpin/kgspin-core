"""(ledger).

A resolved self-reference mention ("we", "our", "the Company") is an ORDINARY candidate of the registrant: type,
position, role and the noun frame read it exactly as a named mention. There is no ``self_reference`` seat signal and
no ``self_reference_seat`` declaration (c42's surface is retired). The mention is FLAGGED - the written token and its
offsets - on the candidate, its pairs and the edge; the flag casts nothing. A NOUN cue reads role from the verb that
governs it (pobj / prep / dobj climb, at most 4 hops, first VERB / AUX). Test tokens, not language content.
"""
from __future__ import annotations

from types import SimpleNamespace as N

import pytest

from kgspin_core.execution import _seat_choice as SC
from kgspin_core.flow.spine_bindings import _seat_candidates


def _spec(**over):
    raw = {"relationship_defaults": {"seat_choice": {"weights": {"role": {"value": 1.0}}}},
           "relationships": {"p": {"seat_choice": over}}}
    return SC.seat_spec(raw, "p")


def test_the_signal_and_its_seat_declaration_are_gone():
    assert "self_reference" not in SC.SIGNALS and "self_reference" not in SC.GRAMMAR
    with pytest.raises(ValueError, match="self_reference_seat: retired"):
        _spec(self_reference_seat="either")
    with pytest.raises(ValueError, match="not a seat signal"):
        SC.seat_spec({"relationship_defaults": {"seat_choice": {"weights": {"self_reference": {"value": 1.0}}}}}, "p")


def _obj(oid, surface):
    from kgspin_core.algebra.markers import MarkerArray
    from kgspin_core.algebra.objects import TypedObject
    return TypedObject(object_id=oid, markers=MarkerArray(), attributes={"surface": surface})


def test_a_self_reference_mention_is_an_ordinary_candidate_with_the_flag_only():
    filer = _obj("default:varnel corporation", "Varnel Corporation")
    cands, _sp, _op = _seat_candidates([(10, filer), (40, filer)], canonical={filer.object_id: filer},
                                       subj_types=set(), obj_types=set(),
                                       self_ref=lambda p, _o: p == 10, written=lambda p, _o: "we" if p == 10 else None)
    we, named = sorted(cands, key=lambda c: c.start)
    assert we.self_reference == {"token": "we", "start": 10, "end": 12}
    assert named.self_reference is None
    # the flag casts nothing: both carry exactly the same signals
    assert we.raw == named.raw


def test_the_flag_is_recorded_on_the_pair_and_casts_nothing():
    spec = SC.seat_spec({"relationship_defaults": {"seat_choice": {"weights": {"role": {"value": 1.0}}}}}, "p")
    s = SC.SeatCandidate("k:filer", None, 0, 2)
    s.both("role", SC.SUBJECT)
    s.self_reference = {"token": "we", "start": 0, "end": 2}
    o = SC.SeatCandidate("k:x", None, 20, 25)
    o.both("role", SC.OBJECT)
    pairs, record = SC.all_pairs([s, o], spec)
    pr = [p for p in pairs if p.subject.key == "k:filer"][0]
    assert pr.record["self_reference"] == {SC.SUBJECT: {"token": "we", "start": 0, "end": 2}}
    assert next(c for c in record["candidates"] if c["key"] == "k:filer")["self_reference"]["token"] == "we"
    plain = SC.SeatCandidate("k:filer", None, 0, 2)
    plain.both("role", SC.SUBJECT)
    p2, _ = SC.all_pairs([plain, o], spec)
    assert [p.confidence for p in p2] == [p.confidence for p in pairs]     # same confidence with or without


def _tok(i, dep, pos, idx=0):
    return N(i=i, dep_=dep, pos_=pos, idx=idx, children=[], lefts=[], rights=[], text=f"t{i}", tag_="", lemma_="",
             morph=N(get=lambda _k: []))


def _parse(verb_pos="VERB"):
    """we(0) <-nsubj- face(1, ROOT) -dobj-> competition(2) -prep-> from(3) -pobj-> competitors(4)"""
    we, face, comp, frm, cmp_ = (_tok(0, "nsubj", "PRON"), _tok(1, "ROOT", verb_pos), _tok(2, "dobj", "NOUN"),
                                 _tok(3, "prep", "ADP"), _tok(4, "pobj", "NOUN"))
    we.head, face.head, comp.head, frm.head, cmp_.head = face, face, face, comp, frm
    face.children, comp.children, frm.children = [we, comp], [frm], [cmp_]
    return we, face, comp, frm, cmp_


def test_a_noun_cue_climbs_to_the_verb_that_governs_it(monkeypatch):
    from kgspin_core.execution import _dependency_seating as DS
    we, face, _comp, _frm, cmp_ = _parse()
    monkeypatch.setattr(DS, "_subject_role", lambda _v: (DS.Role("nsubj", (we,), "test"), ""))
    monkeypatch.setattr(DS, "_object_role", lambda _v: None)
    f = SC.governing_frame(cmp_)
    assert f is not None and f.verb is face and [h.i for h in f.subject.heads] == [0]


def test_the_climb_stops_without_a_verb_on_its_links():
    _we, face, comp, _frm, cmp_ = _parse(verb_pos="NOUN")          # no verb above: the root is not a verb
    face.dep_ = "ROOT"
    assert SC.governing_frame(cmp_) is None
    assert SC.governing_frame(N(pos_="VERB")) is None              # not a noun anchor
    comp.dep_ = "nsubj"                                             # a link outside the climb set stops it
    assert SC.governing_frame(cmp_) is None
