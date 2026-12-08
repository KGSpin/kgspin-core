"""change 2 (the list unit reads its cue noun's possessor) and the c56 code-placement findings:
list_member_seat, the named climb caps, lone_candidate_keeps_type, possessive_seat, the parse cache's model key.
Model-free, on hand-built parses. Test keys only.
"""
from __future__ import annotations

from types import SimpleNamespace as N

from kgspin_core.execution import _seat_choice as SC


def _spec(**blk):
    base = {"weights": {"type": {"value": 0.4}, "position": {"value": 0.3}, "role": {"value": 1.0},
                        "list_member": {"value": 0.5}, "anchor_possessor": {"value": 0.5}}}
    base.update(blk)
    return SC.seat_spec({"relationship_defaults": {"seat_choice": base}}, "p")


# ── c56 item 1: list_member_seat ──────────────────────────────────────────────────────────────────────────────────

def test_list_member_seat_defaults_to_the_object_seat():
    assert _spec().list_member_seat == SC.OBJECT == SC.LIST_MEMBER_SEAT_DEFAULT


def test_list_member_seat_is_declared_and_validated():
    assert _spec(list_member_seat="subject").list_member_seat == "subject"
    try:
        _spec(list_member_seat="left")
    except ValueError as exc:
        assert "list_member_seat" in str(exc)
    else:
        raise AssertionError("an undeclared seat value is refused")


def test_mark_list_members_votes_the_declared_seat():
    for seat, want in (("object", ({"subject": -1.0}, {"object": 1.0})),
                       ("subject", ({"subject": 1.0}, {"object": -1.0})),
                       ("either", ({"subject": 1.0}, {"object": 1.0})),
                       ("none", ({}, {}))):
        c = SC.SeatCandidate("m@0", None, 0, 3)
        SC.mark_list_members([c], ["m@0"], seat)
        got = ({k: v for k, v in c.raw[SC.SUBJECT].items() if k == "list_member"} and
               {"subject": c.raw[SC.SUBJECT]["list_member"]},
               {"object": c.raw[SC.OBJECT]["list_member"]} if "list_member" in c.raw[SC.OBJECT] else {})
        assert (got[0] or {}, got[1]) == want, seat
        assert c.group == ("list", 0)                 # the list is one group whatever the seat


def test_mark_detected_list_members_keeps_the_c31_precedence_and_the_declared_seat():
    framed, plain = SC.SeatCandidate("f@0", None, 0, 3), SC.SeatCandidate("p@5", None, 5, 8)
    for c in (framed, plain):
        c.group = ("list", 1)
    framed.both("anchor_complement", SC.OBJECT)
    SC.mark_detected_list_members([framed, plain], "subject")
    assert "list_member" not in framed.raw[SC.SUBJECT]          # a declared frame vote wins over the list vote
    assert plain.raw[SC.SUBJECT]["list_member"] == 1.0 and plain.raw[SC.OBJECT]["list_member"] == -1.0


# ── c56 item 2: the climb caps, named ─────────────────────────────────────────────────────────────────────────────

def test_the_conj_climb_stops_at_the_named_cap():
    root = N(i=0, dep_="ROOT")
    root.head = root
    chain = [root]
    for i in range(1, 8):
        chain.append(N(i=i, dep_="conj", head=chain[-1]))
    node, hops = SC._conj_head(chain[-1])
    assert hops == SC.CONJ_CLIMB_MAX_HOPS == 4 and node is chain[-1 - SC.CONJ_CLIMB_MAX_HOPS]
    node, hops = SC._conj_head(chain[2])              # a short chain climbs to its head
    assert node is root and hops == 2
    assert SC.ASIDE_CLIMB_MAX_HOPS == 8


# ── c56 item 3: lone_candidate_keeps_type ─────────────────────────────────────────────────────────────────────────

def _c(key, start, ts, to, pos_s=0.0, pos_o=0.0):
    c = SC.SeatCandidate(key, None, start, start + 3)
    c.put(SC.SUBJECT, "type", ts)
    c.put(SC.OBJECT, "type", to)
    if pos_s:
        c.put(SC.SUBJECT, "position", pos_s)
    if pos_o:
        c.put(SC.OBJECT, "position", pos_o)
    return c


def test_lone_candidate_keeps_type_defaults_true_and_can_be_declared_off():
    p, co = _c("p@0", 0, 1.0, 0.0, pos_s=1.0), _c("co@20", 20, 0.0, 1.0, pos_o=1.0)
    same = (lambda a, b: a.key.split("@")[0] == b.key.split("@")[0])
    assert _spec().lone_candidate_keeps_type is True
    on, rec_on = SC.all_pairs([p, co], _spec(), same=same, anchored=True)
    off, rec_off = SC.all_pairs([p, co], _spec(lone_candidate_keeps_type=False), same=same, anchored=True)
    assert rec_on["lone_candidate"] == {SC.SUBJECT: ["p@0"], SC.OBJECT: ["co@20"]}
    assert rec_off["lone_candidate"] == {SC.SUBJECT: [], SC.OBJECT: []}
    pick = (lambda prs: [x for x in prs if x.subject.key == "p@0"][0].record["grammar_scale"])
    assert pick(on) == {SC.SUBJECT: 1.0, SC.OBJECT: 1.0} and pick(off) == {SC.SUBJECT: 0.0, SC.OBJECT: 0.0}


def test_lone_candidate_keeps_type_must_be_a_boolean():
    try:
        _spec(lone_candidate_keeps_type="yes")
    except ValueError as exc:
        assert "lone_candidate_keeps_type" in str(exc)
    else:
        raise AssertionError("a non-boolean is refused")


# ── c56 item 4: possessive_seat ───────────────────────────────────────────────────────────────────────────────────

def test_possessive_seat_undeclared_is_none_and_declared_values_are_validated():
    assert _spec().possessive_seat is None
    assert _spec(possessive_seat="object").possessive_seat == "object"
    assert _spec(possessive_seat="none").possessive_seat == "none"
    try:
        _spec(possessive_seat="either")
    except ValueError as exc:
        assert "possessive_seat" in str(exc)
    else:
        raise AssertionError("either is not a possessive seat")


def test_the_declared_possessive_seat_replaces_the_derivation(monkeypatch):
    # c58: undeclared casts nothing, like its siblings - no derivation from protagonist_role / possessor_parent
    from kgspin_core.flow import spine_bindings as SB
    monkeypatch.setattr(SB, "_rel_seats", lambda _b, _p: {"protagonist_role": "subject"})
    monkeypatch.setattr(SB, "_possessor_parent_on", lambda _b, _p: (True, "test"))
    bundle = N(relationships={})
    monkeypatch.setattr(SB, "_seat_spec_of", lambda _b, _p: None)
    assert SB._seat_decl(bundle, "p")["possessor"] is None
    monkeypatch.setattr(SB, "_seat_spec_of", lambda _b, _p: _spec())
    assert SB._seat_decl(bundle, "p")["possessor"] is None              # a block that does not declare it
    for declared, want in (("object", "object"), ("subject", "subject"), ("none", None)):
        monkeypatch.setattr(SB, "_seat_spec_of", lambda _b, _p, _d=declared: _spec(possessive_seat=_d))
        assert SB._seat_decl(bundle, "p")["possessor"] == want


# ── c56 item 5: the parse cache is keyed by the bound syntax model ────────────────────────────────────────────────

def test_the_seat_parse_cache_is_keyed_by_the_model_pin(monkeypatch):
    from kgspin_core.flow import spine_bindings as SB
    from kgspin_core.utils import nlp as NLP
    model = {"key": ("m", "1", "a", "o")}
    calls = []
    monkeypatch.setattr(SB, "_seat_parse_model_key", lambda: model["key"])
    monkeypatch.setattr(NLP, "get_nlp_full", lambda: (lambda t: calls.append((model["key"], t)) or (model["key"], t)))
    monkeypatch.setattr(SB, "_SEAT_PARSES", {})
    first = SB._seat_parse("Varnel offers Quill.")
    assert SB._seat_parse("Varnel offers Quill.") is first and len(calls) == 1      # same model, same text: cached
    model["key"] = ("m", "2", "b", "o")
    second = SB._seat_parse("Varnel offers Quill.")
    assert second != first and len(calls) == 2                                      # another model: parsed again


# ── c55 change 2: the cue noun's possessor (BUG-969: the list unit reads it through the shared ``syntax`` pass) ──

def _our_offerings():
    """'Our offerings include Quill and Vane': include(ROOT) <- offerings(nsubj) <- Our(poss); Quill(dobj), Vane(conj)."""
    include = N(i=2, idx=14, text="include", pos_="VERB", dep_="ROOT")
    include.head = include
    offerings = N(i=1, idx=4, text="offerings", pos_="NOUN", dep_="nsubj", head=include)
    our = N(i=0, idx=0, text="Our", pos_="PRON", dep_="poss", head=offerings)
    quill = N(i=3, idx=22, text="Quill", pos_="PROPN", dep_="dobj", head=include)
    and_ = N(i=4, idx=28, text="and", pos_="CCONJ", dep_="cc", head=quill)
    vane = N(i=5, idx=32, text="Vane", pos_="PROPN", dep_="conj", head=quill)
    return [our, offerings, include, quill, and_, vane]


def test_the_cue_nouns_possessor_votes_the_declared_seat():
    doc = _our_offerings()
    us, q = SC.SeatCandidate("us@0", None, 0, 3), SC.SeatCandidate("q@22", None, 22, 27)
    SC.syntax([us, q], doc, 0, 4, 21, anchor_seats={"anchor_possessor": "subject"})
    assert us.raw[SC.SUBJECT]["anchor_possessor"] == 1.0 and us.raw[SC.OBJECT]["anchor_possessor"] == -1.0
    assert "anchor_possessor" not in q.raw[SC.SUBJECT] and "anchor_possessor" not in q.raw[SC.OBJECT]


def test_an_undeclared_possessor_seat_or_no_parse_casts_nothing():
    doc = _our_offerings()
    for seats, d in (({}, doc), ({"anchor_possessor": "subject"}, None)):
        us = SC.SeatCandidate("us@0", None, 0, 3)
        SC.syntax([us], d, 0, 4, 21, anchor_seats=seats)
        assert "anchor_possessor" not in us.raw[SC.SUBJECT] and "anchor_possessor" not in us.raw[SC.OBJECT]


def test_the_standalone_possessor_reader_is_gone():
    # BUG-969: the list unit reads the shared parse, so there is one possessor reading (``syntax``), not two
    assert not hasattr(SC, "anchor_possessor")
