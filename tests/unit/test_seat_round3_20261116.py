"""(seat experiment round 3): the pure pieces of fixes 2 and 3 and item 4's weight row.

Undirected dominance runs once over the groups (both seats kept for a kept group's members); the list detector's
list is the coordination group; the noun frame's seats are declared per relationship (``none`` casts nothing); the
pack's trailing decorations are stripped for the parse with the offsets mapped back. The tokens used are test
tokens, not language content.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.execution import _seat_choice as SC
from kgspin_core.flow.spine_bindings import _strip_trailing_decorations

BLOCK = {"weights": {"type": {"value": 1.0}, "co_member": {"value": 0.5}, "birth_anchor": {"value": 0.5},
                     "anchor_complement": {"value": 1.0}, "anchor_attachment": {"value": 1.0}}}


def _spec(**over):
    raw = {"relationship_defaults": {"seat_choice": BLOCK}, "relationships": {"p": {"seat_choice": over}}}
    return SC.seat_spec(raw, "p")


def _cand(key, s, o, group=None, start=-1, end=-1):
    # the seat masses s / o carried by one GRAMMAR signal at weight 1.0 and no type, so under the c27 rule
    # (R + G + gamma * T) each seat's mass is exactly s / o
    c = SC.SeatCandidate(key, None, start, end)
    c.put(SC.SUBJECT, "anchor_complement", s)
    c.put(SC.OBJECT, "anchor_complement", o)
    c.group = group
    return c


def test_anchor_seats_are_declared_per_relationship_and_none_casts_nothing():
    s = _spec(anchor_complement_seat="subject", anchor_attachment_seat="none")
    assert s.anchor_seats == {"anchor_complement": "subject"}
    assert s.weights["birth_anchor"] == 0.5
    with pytest.raises(ValueError, match="anchor_complement_seat"):
        _spec(anchor_complement_seat="sideways")


def test_undirected_dominance_is_per_seat_and_a_kept_group_pairs_within():
    # the two seats are the two SIDES; a kept coordination group also pairs among itself
    spec = _spec()
    a, b = _cand("a", 1.0, 1.0, group=("list", 1)), _cand("b", 1.0, 1.0, group=("list", 1))
    weak = _cand("w", 0.05, 0.05)
    pairs, rec = SC.all_pairs([a, b, weak], spec, dominance={"subject": 1.25, "object": 1.25}, undirected=True)
    formed = {(p.subject.key, p.object.key) for p in pairs}
    assert formed == {("a", "b"), ("b", "a")}
    assert rec["dominance"]["subject"]["dropped"] == ["w"] and rec["dominance"]["object"]["dropped"] == ["w"]
    assert rec["dominance"]["intra_group"]["pairs"] == 2


def test_an_entity_holds_one_side_of_an_undirected_pair_and_is_no_rival_for_the_other():
    # the possessor speaks for either side; the one name left has the other side, however weak its own evidence is
    spec, ratios = _spec(), {"subject": 1.25, "object": 1.25}
    same = lambda a, b: a.key[0] == b.key[0]  # noqa: E731

    def formed(*cands, **kw):
        return {(p.subject.key, p.object.key) for p in SC.all_pairs(list(cands), spec, dominance=ratios, same=same,
                                                                    undirected=True, **kw)[0]}
    assert formed(_cand("a", 1.0, 1.0), _cand("b", -0.2, 0.2)) == {("a", "b")}
    assert formed(_cand("a", 0.9, 1.0), _cand("b", 0.2, -0.2)) == {("b", "a")}           # the side it is stronger on
    alone = _cand("a", 1.0, 1.0, group=("conj", 0))                                       # a chain of one is no list
    assert formed(alone, _cand("b", -0.2, 0.2, group=("conj", 1))) == {("a", "b")}
    assert formed(_cand("a", 1.0, 1.0), _cand("a2", 0.9, 0.9), _cand("b", 0.2, 0.2)) == {("a", "b"), ("a2", "b")}
    assert formed(_cand("a", 1.0, 1.0), _cand("b", 0.1, 0.9), _cand("c", 0.1, 0.2)) == {("a", "b")}
    # a list that leads both sides pairs within itself, and the name outside it is still dominated
    listed = [_cand(k, 1.0, 1.0, group=("list", 1)) for k in "ab"]
    assert formed(*listed, _cand("w", 0.05, 0.05)) == {("a", "b"), ("b", "a")}
    # a directed predicate's seats are not interchangeable
    assert not SC.all_pairs([_cand("a", 1.0, 1.0), _cand("b", -0.2, 0.2)], spec, dominance=ratios, same=same)[0]


def test_undirected_filer_and_its_list_are_the_two_sides():
    # "we compete with X and Y": the filer leads the subject seat, the list leads the object seat; the filer pairs
    # with both members, and the members pair with each other (the c22 rule kept only the filer: no pair at all)
    spec = _spec()
    filer = _cand("f", 1.7, -0.9)
    x, y = _cand("x", 0.24, 0.56, group=("list", 2)), _cand("y", 0.31, 0.49, group=("list", 2))
    pairs, rec = SC.all_pairs([filer, x, y], spec, dominance={"subject": 1.25, "object": 1.25}, undirected=True)
    formed = {(p.subject.key, p.object.key) for p in pairs}
    assert {("f", "x"), ("f", "y"), ("x", "y"), ("y", "x")} <= formed
    assert rec["dominance"]["subject"]["dropped"] == ["x", "y"]


def test_directed_keeps_no_intra_group_pairs():
    spec = _spec()
    filer = _cand("f", 1.7, -0.9)
    x, y = _cand("x", 0.24, 0.56, group=("list", 2)), _cand("y", 0.31, 0.49, group=("list", 2))
    pairs, rec = SC.all_pairs([filer, x, y], spec, dominance={"subject": 1.25, "object": 1.25})
    assert {(p.subject.key, p.object.key) for p in pairs} == {("f", "x"), ("f", "y")}
    assert "intra_group" not in rec["dominance"]


def test_directed_dominance_stays_per_seat():
    spec = _spec()
    a, b = _cand("a", 1.0, 0.0), _cand("b", 0.0, 1.0)
    _pairs, rec = SC.all_pairs([a, b], spec, dominance={"subject": 1.25, "object": None})
    assert "subject" in rec["dominance"] and "intra_group" not in rec["dominance"]


def test_the_detected_list_is_the_group():
    a, b, c = _cand("a", 1, 1, start=10, end=15), _cand("b", 1, 1, start=20, end=25), _cand("c", 1, 1, start=40, end=44)
    a.group, b.group = ("conj", 1), ("conj", 9)                 # the parse split them
    SC.apply_list_groups([a, b, c], [("L", [(10, 15), (20, 25)])])
    assert a.group == b.group == ("list", "L") and c.group is None


def test_trailing_decorations_are_stripped_with_offsets_mapped():
    text = "Brandx® Pro and Brandy™ Max"
    out, to = _strip_trailing_decorations(text, ("®", "™"))
    assert out == "Brandx Pro and Brandy Max"
    assert out[to(text.index("Pro")):].startswith("Pro")
    assert out[to(text.index("Brandy")):].startswith("Brandy")
    same, ident = _strip_trailing_decorations("no marks here", ("®",))
    assert same == "no marks here" and ident is None


def _tok(i, dep, head, pos="PROPN", idx=0):
    return SimpleNamespace(i=i, dep_=dep, head=head, pos_=pos, idx=idx)


def test_noun_frame_complement_and_attachment():
    root = _tok(0, "ROOT", None, pos="VERB")
    root.head = root
    anchor = _tok(1, "nsubj", root, pos="NOUN")
    attr = _tok(2, "attr", root)
    assert SC._complement_of(attr, anchor)                     # "<anchor> is X" (copular, either way)
    appos = _tok(3, "appos", anchor)
    assert SC._complement_of(appos, anchor)                    # "<anchor>, X"
    prep = _tok(4, "prep", anchor, pos="ADP")
    pobj = _tok(5, "pobj", prep)
    assert SC._attachment_of(pobj, anchor) and not SC._complement_of(pobj, anchor)


def test_noun_frame_possessor_is_the_anchor_nouns_poss_child():
    """`anchor_possessor` — "X's acquisition of Y": X is the poss child of the anchor noun."""
    root = _tok(0, "ROOT", None, pos="VERB")
    root.head = root
    anchor = _tok(1, "nsubj", root, pos="NOUN")
    poss = _tok(2, "poss", anchor)
    assert SC._possessor_of(poss, anchor) and not SC._attachment_of(poss, anchor)
    other = _tok(3, "nsubj", root)
    other_poss = _tok(4, "poss", other)
    assert not SC._possessor_of(other_poss, anchor)            # the possessor of ANOTHER noun is not the frame's
    s = _spec(anchor_possessor_seat="subject")
    assert s.anchor_seats == {"anchor_possessor": "subject"}


def test_a_member_of_a_detected_list_votes_object_at_the_trigger_site():
    """: the list unit's own rule, extended to the trigger site."""
    a, b, c = _cand("a", 0, 0, start=10, end=15), _cand("b", 0, 0, start=20, end=25), _cand("c", 0, 0, start=40, end=44)
    SC.apply_list_groups([a, b, c], [("L", [(10, 15), (20, 25)])])
    SC.mark_detected_list_members([a, b, c], SC.OBJECT)
    assert a.raw[SC.OBJECT]["list_member"] == 1.0 and a.raw[SC.SUBJECT]["list_member"] == -1.0
    assert "list_member" not in c.raw[SC.OBJECT]


def test_a_noun_frame_vote_takes_precedence_over_the_list_vote():
    """frame present -> no list re-vote; the list vote applies only where the frame is silent."""
    a, b = _cand("a", 0, 0, start=10, end=15), _cand("b", 0, 0, start=20, end=25)
    a.put(SC.SUBJECT, "anchor_complement", 1.0)
    a.put(SC.OBJECT, "anchor_complement", -1.0)
    SC.apply_list_groups([a, b], [("L", [(10, 15), (20, 25)])])
    SC.mark_detected_list_members([a, b], SC.OBJECT)
    assert "list_member" not in a.raw[SC.OBJECT] and "list_member" not in a.raw[SC.SUBJECT]
    assert b.raw[SC.OBJECT]["list_member"] == 1.0
