"""rule 1 (ledger;
condition approved c51; scoped by c52 to hits with an anchor token): per hit and seat, the candidates of the LONE entity - the only entity (mentions of one entity
count once) in the seat's pool with type share > 0 - keep full type credit (gamma = 1) in their own seat mass and in
the pair masses; counted before dominance; never on an undirected pair's shared co-filler seat. Test keys only.
"""
from __future__ import annotations

from kgspin_core.execution import _seat_choice as SC


def _spec():
    return SC.seat_spec({"relationship_defaults": {"seat_choice": {"weights": {
        "type": {"value": 0.4}, "position": {"value": 0.3}, "role": {"value": 1.0}}}}}, "p")


def _c(key, start, ts, to, pos_s=0.0, pos_o=0.0, group=None):
    c = SC.SeatCandidate(key, None, start, start + 3, group=group)
    c.put(SC.SUBJECT, "type", ts)
    c.put(SC.OBJECT, "type", to)
    if pos_s:
        c.put(SC.SUBJECT, "position", pos_s)
    if pos_o:
        c.put(SC.OBJECT, "position", pos_o)
    return c


def _ap(*a, **kw):
    """c52: rule 1 fires only in a hit with an anchor token; these tests are anchored hits unless they say otherwise."""
    kw.setdefault("anchored", True)
    return SC.all_pairs(*a, **kw)


def _same_ent(a, b):
    return a.key.split("@")[0] == b.key.split("@")[0]


def test_one_person_one_company_both_keep_type():
    # "<officer> ... <company>": no grammar on either seat; each seat's lone typed entity keeps gamma = 1
    p, co = _c("p@0", 0, 1.0, 0.0, pos_s=1.0), _c("co@20", 20, 0.0, 1.0, pos_o=1.0)
    pairs, rec = _ap([p, co], _spec(), same=_same_ent)
    pr = [x for x in pairs if x.subject.key == "p@0"][0]
    assert rec["lone_candidate"] == {SC.SUBJECT: ["p@0"], SC.OBJECT: ["co@20"]}
    assert pr.record["grammar_scale"] == {SC.SUBJECT: 1.0, SC.OBJECT: 1.0}
    assert pr.record["subject_mass"] == round(0.3 + 0.4, 6) and pr.record["object_mass"] == round(0.3 + 0.4, 6)
    # the candidate's own seat mass carries the type too
    assert rec["candidates"][0]["mass"][SC.SUBJECT] == round(0.3 + 0.4, 6)


def test_two_people_of_the_seat_type_scale_type_by_grammar():
    # the crowded case: two subject-typed entities -> the subject seat has no lone entity; the object's lone one keeps
    a, b, co = _c("a@0", 0, 1.0, 0.0, pos_s=1.0), _c("b@8", 8, 1.0, 0.0, pos_s=0.5), _c("co@20", 20, 0.0, 1.0)
    pairs, rec = _ap([a, b, co], _spec(), same=_same_ent)
    assert rec["lone_candidate"][SC.SUBJECT] == [] and rec["lone_candidate"][SC.OBJECT] == ["co@20"]
    pr = [x for x in pairs if x.subject.key == "a@0" and x.object.key == "co@20"][0]
    assert pr.record["grammar_scale"][SC.SUBJECT] == 0.0          # no grammar, rivals present: type scaled out
    assert pr.record["subject_mass"] == 0.3


def test_two_mentions_of_one_entity_count_once():
    # the registrant named and written as a self-reference in one hit: one entity, still lone
    named, we, other = _c("co@0", 0, 0.0, 1.0), _c("co@30", 30, 0.0, 1.0), _c("p@10", 10, 1.0, 0.0)
    _pairs, rec = _ap([named, we, other], _spec(), same=_same_ent)
    assert rec["lone_candidate"][SC.OBJECT] == ["co@0", "co@30"]
    # without the identity test the two mentions are two entities: no lone object
    _pairs, rec = _ap([named, we, other], _spec())
    assert rec["lone_candidate"][SC.OBJECT] == []


def test_counted_over_the_pool_before_dominance():
    # a rival outside the seat's pool is not a competitor; a rival in the pool that dominance drops still is
    a, b, co = _c("a@0", 0, 1.0, 0.0, pos_s=1.0), _c("b@8", 8, 1.0, 0.0), _c("co@20", 20, 0.0, 1.0)
    _pairs, rec = _ap([a, b, co], _spec(), same=_same_ent, subject_pool={"a@0"}, object_pool={"co@20"})
    assert rec["lone_candidate"][SC.SUBJECT] == ["a@0"]
    _pairs, rec = _ap([a, b, co], _spec(), same=_same_ent, dominance={SC.SUBJECT: 1.01})
    assert "b@8" in rec["dominance"][SC.SUBJECT]["dropped"]
    assert rec["lone_candidate"][SC.SUBJECT] == []


def test_a_zero_type_share_is_not_a_candidate_of_the_seat():
    p, co = _c("p@0", 0, 1.0, 0.0), _c("co@20", 20, 0.0, 1.0)
    _pairs, rec = _ap([p, co], _spec(), same=_same_ent)
    assert rec["lone_candidate"] == {SC.SUBJECT: ["p@0"], SC.OBJECT: ["co@20"]}


def test_never_on_a_shared_co_filler_seat():
    # undirected: two members of one kept coordination group pair on their shared seat - by definition two candidates
    # x is the subject seat's lone typed entity; the intra-group pair still reads grammar on the shared seat
    x, y = _c("x@0", 0, 1.0, 1.0, group="g"), _c("y@8", 8, 0.0, 1.0, group="g")
    pairs, rec = _ap([x, y], _spec(), same=_same_ent, undirected=True,
                              dominance={SC.SUBJECT: 1.25, SC.OBJECT: 1.25})
    assert rec["lone_candidate"][SC.SUBJECT] == ["x@0"]
    shared = [pr for pr in pairs if pr.record.get("co_filler_seat")]
    assert shared
    for pr in shared:
        assert pr.record["grammar_scale"] == {SC.SUBJECT: 0.0, SC.OBJECT: 0.0}


def test_a_cue_less_hit_has_no_anchor_and_no_lift():
    # c52: one person, one company, no anchor token (a cue-less type-signature sub-hit): item 3 stands - no grammar,
    # no type
    p, co = _c("p@0", 0, 1.0, 0.0, pos_s=1.0), _c("co@20", 20, 0.0, 1.0, pos_o=1.0)
    pairs, rec = SC.all_pairs([p, co], _spec(), same=_same_ent)          # anchored defaults to False
    pr = [x for x in pairs if x.subject.key == "p@0"][0]
    assert rec["anchored"] is False and rec["lone_candidate"] == {SC.SUBJECT: [], SC.OBJECT: []}
    assert pr.record["grammar_scale"] == {SC.SUBJECT: 0.0, SC.OBJECT: 0.0}
    assert pr.record["subject_mass"] == 0.3 and pr.record["object_mass"] == 0.3
    # the same hit with an anchor token: both seats lone, full type credit
    pairs, rec = SC.all_pairs([p, co], _spec(), same=_same_ent, anchored=True)
    pr = [x for x in pairs if x.subject.key == "p@0"][0]
    assert pr.record["grammar_scale"] == {SC.SUBJECT: 1.0, SC.OBJECT: 1.0}
