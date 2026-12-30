"""The seat signals, `execution/_seat_choice`.

Pure-function tests: the spec read from a bundle (absent = not armed; floor and margin retired), the signals' signs,
every ordered pair formed in both directions with nothing chosen, the pair confidence (the weaker saturated seat
mass) and the contributor record. No word list: the one preposition used is a test token, not language content.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.execution import _seat_choice as SC

BLOCK = {"weights": {"type": {"value": 1.0}, "role": {"value": 1.0}, "position": {"value": 0.3},
                     "list_member": {"value": 0.5},
                     "filer_unwritten": {"value": 0.0},
                     "clause_licence": {"value": 1.0}}}


def _spec(**over):
    raw = {"relationship_defaults": {"seat_choice": BLOCK}, "relationships": {"p": {"seat_choice": over}}}
    return SC.seat_spec(raw, "p")


def test_no_block_means_the_choice_is_not_armed():
    assert SC.seat_spec({"relationships": {"p": {}}}, "p") is None


def test_the_override_wins_key_by_key_and_bad_cells_are_refused():
    s = _spec(weights={"position": {"value": 0.9}})
    assert s.weights["position"] == 0.9 and s.weights["role"] == 1.0
    with pytest.raises(ValueError, match="not a seat signal"):
        _spec(weights={"nonsense": {"value": 1.0}})
    with pytest.raises(ValueError, match=">= 0"):
        _spec(weights={"role": {"value": -1}})


def test_the_floor_and_the_margin_are_no_keys():
    for cell in ({"floor": {"subject": 0.5}}, {"margin": 0.1}):
        with pytest.raises(ValueError, match="not a seat-choice key"):
            _spec(**cell)


def _cands(*spans):
    return [SC.SeatCandidate(f"c{i}", None, a, b) for i, (a, b) in enumerate(spans)]


def _rival():
    """rule 1: a candidate typed for BOTH seats, with no other signal - a competitor on each seat, so
    no seat of the hit has a lone typed entity and item 3's grammar scaling is what the test reads."""
    r = SC.SeatCandidate("rival", None, 90, 94)
    r.put(SC.SUBJECT, "type", 1.0)
    r.put(SC.OBJECT, "type", 1.0)
    return r


def _pairs(cands, **kw):
    pairs, rec = SC.all_pairs(cands, _spec(), **kw)
    return {(p.subject.key, p.object.key): p.confidence for p in pairs}, rec


def test_saturate_is_bounded_and_ignores_negative_mass():
    assert SC.saturate(-3.0) == 0.0 and SC.saturate(0.0) == 0.0
    assert SC.saturate(1.0) == pytest.approx(0.5) and 0.5 < SC.saturate(2.0) < 1.0


def test_every_ordered_pair_is_formed_in_both_directions_and_nothing_is_chosen():
    a, b, c = _cands((0, 4), (10, 14), (30, 34))
    for x in (a, b, c):
        x.put(SC.SUBJECT, "type", 1.0)
        x.put(SC.OBJECT, "type", 1.0)
    got, rec = _pairs([a, b, c])
    assert set(got) == {(s, o) for s in ("c0", "c1", "c2") for o in ("c0", "c1", "c2") if s != o}
    # item 3: type with no grammatical reason carries nothing (formed, at no confidence)
    assert rec["pairs_formed"] == 6 and all(v == 0.0 for v in got.values())


def test_the_pair_confidence_is_the_weaker_saturated_seat():
    a, b = _cands((0, 4), (10, 14))
    a.put(SC.SUBJECT, "type", 1.0)
    a.both("role", SC.SUBJECT)                      # G 1 on the subject seat, -1 on the object seat
    b.put(SC.OBJECT, "type", 1.0)
    b.put(SC.OBJECT, "role", 0.5)                   # G 0.5 on the object seat
    got, rec = _pairs([a, b, _rival()])
    # T = 1 * min(1, 1); subject 1 + 1*T = 2.0; object 0.5 + 0.5*T = 1.0
    assert got[("c0", "c1")] == pytest.approx(min(SC.saturate(2.0), SC.saturate(1.0)))
    assert got[("c1", "c0")] == 0.0                 # the reverse reading is formed, at no confidence
    terms = {t["signal"] for c in rec["candidates"] if c["key"] == "c0" for t in c["contributors"][SC.SUBJECT]}
    assert terms == {"type", "role"}


def test_a_negative_repair_signal_lowers_only_the_seat_it_speaks_against():
    a, b = _cands((0, 4), (10, 14))
    for x in (a, b):
        for s in SC.SEATS:
            x.put(s, "type", 1.0)
            x.put(s, "role", 1.0)                  # every seat: G 1, so 1 + 1*T = 2.0
    a.put(SC.SUBJECT, "clause_licence", -1.0)
    got, _ = _pairs([a, b])
    assert got[("c0", "c1")] == pytest.approx(SC.saturate(1.0)) and got[("c1", "c0")] == pytest.approx(SC.saturate(2.0))


def test_pools_keep_the_ontology_gate_and_one_entity_is_never_paired_with_itself():
    a, b, c = _cands((0, 4), (10, 14), (20, 24))
    got, _ = _pairs([a, b, c], subject_pool=["c0"], same=lambda x, y: {x.key, y.key} == {"c0", "c2"})
    assert set(got) == {("c0", "c1")}
    _, rec = _pairs([a, b, c], subject_pool=["c0"])
    assert rec["subject_pool"] == ["c0"] and rec["object_pool"] == ["c0", "c1", "c2"]


def test_the_filer_competes_only_through_its_weight():
    filer = SC.SeatCandidate("filer", None)
    filer.put(SC.SUBJECT, "filer_unwritten", 1.0)
    m = SC.SeatCandidate("m", None, 0, 4)
    m.put(SC.OBJECT, "type", 1.0)
    m.both("role", SC.OBJECT)                        # G 1; the unwritten filer has no type, so T = 0 here
    got, _ = _pairs([filer, m])
    assert got[("filer", "m")] == 0.0                # weight 0: the G behaviour (formed, no confidence)
    on, _ = SC.all_pairs([filer, m], _spec(weights={"filer_unwritten": {"value": 1.0}}))
    assert {(p.subject.key, p.object.key): p.confidence for p in on}[("filer", "m")] == pytest.approx(0.5)


def test_position_speaks_for_the_subject_before_the_cue_and_the_object_after():
    a, b = _cands((0, 4), (30, 34))
    for x in (a, b):
        SC.position(x, 20, 25, 40)
    assert a.raw[SC.SUBJECT].get("position", 0) > 0 and b.raw[SC.OBJECT].get("position", 0) > 0


def test_the_type_signal_is_the_normalised_share_never_the_raw_mass():
    unsettled = SimpleNamespace(distribution=(("COMPANY", 3.0), ("PERSON", 1.0)), type_name="UNKNOWN", typed=False)
    assert SC.type_share(unsettled, {"COMPANY"}) == pytest.approx(0.75)
    assert SC.type_share(unsettled, {"PRODUCT"}) == 0.0


def test_a_candidate_settled_in_a_seat_type_takes_the_whole_type_signal():
    """Its distribution spreads mass over the type's own lineage (a child type carries its parent's mass)."""
    child = SimpleNamespace(distribution=(("CHILD", 0.44), ("PARENT", 0.56)), type_name="CHILD", typed=True)
    assert SC.type_share(child, {"CHILD"}) == 1.0
    assert SC.type_share(child, {"OTHER"}) == 0.0


def test_a_signal_outside_the_set_is_refused_and_values_are_clamped():
    c = SC.SeatCandidate("c", None)
    with pytest.raises(ValueError):
        c.put(SC.SUBJECT, "nonsense", 1.0)
    c.put(SC.SUBJECT, "type", 7.0)
    assert c.raw[SC.SUBJECT]["type"] == 1.0


def test_a_pair_signal_adds_to_both_seats_of_its_pair_and_is_recorded_on_it():
    a, b = _cands((0, 4), (10, 14))
    a.put(SC.SUBJECT, "type", 1.0)
    b.put(SC.OBJECT, "type", 1.0)
    spec = _spec(weights={"cue": {"value": 1.0}, "co_member": {"value": 1.0}})
    pairs, _ = SC.all_pairs([a, b, _rival()], spec, pair_signals=lambda _s, _o: {"cue": 1.0})
    ab = next(p for p in pairs if p.subject is a)
    assert ab.confidence == pytest.approx(SC.saturate(1.0))     # no grammar: the type term is not read; the cue is
    assert ab.record["type_term"] == pytest.approx(1.0) and ab.record["grammar_scale"] == {"subject": 0.0, "object": 0.0}
    assert [t["signal"] for t in ab.record["pair_contributors"]] == ["cue"]
    pairs, _ = SC.all_pairs([a, b], spec, pair_signals=lambda _s, _o: {"co_member": -1.0})
    assert next(p for p in pairs if p.subject is a).confidence == 0.0
    with pytest.raises(ValueError, match="not a pair signal"):
        SC.all_pairs([a, b], spec, pair_signals=lambda _s, _o: {"type": 1.0})


def test_the_word_list_signals_are_gone_and_co_member_alone_carries_a_signed_weight():
    """No preposition signal (no word list); `co_member`'s weight carries its direction."""
    for gone in ("preposition", "construction"):
        with pytest.raises(ValueError, match="not a seat signal"):
            _spec(weights={gone: {"value": 1.0}})
    assert _spec(weights={"co_member": {"value": -0.5}}).weights["co_member"] == -0.5
    with pytest.raises(ValueError, match=">= 0"):
        _spec(weights={"cue": {"value": -0.5}})
    a, b = _cands((0, 4), (10, 14))
    for x in (a, b):
        x.put(SC.SUBJECT, "type", 1.0)
        x.put(SC.OBJECT, "type", 1.0)
    neg, _ = SC.all_pairs([a, b], _spec(weights={"co_member": {"value": -1.0}}), pair_signals=lambda _s, _o: {"co_member": 1.0})
    pos, _ = SC.all_pairs([a, b], _spec(weights={"co_member": {"value": 1.0}}), pair_signals=lambda _s, _o: {"co_member": 1.0})
    assert all(p.confidence == 0.0 for p in neg) and all(p.confidence == pytest.approx(0.5) for p in pos)


def test_dominance_keeps_a_group_whole_and_a_runner_up_only_within_the_ratio():
    """per seat, over coordination groups."""
    lead, mate, rival = _cands((0, 4), (10, 14), (20, 24))
    lead.put(SC.SUBJECT, "type", 1.0)
    lead.put(SC.SUBJECT, "role", 1.0)            # strong
    mate.put(SC.SUBJECT, "type", 0.2)            # weak, but in the leader's group
    mate.put(SC.SUBJECT, "role", 0.1)            # (its own mass above 0: it rides the group)
    rival.put(SC.SUBJECT, "type", 0.6)           # a separate, weaker group: 0.6 + 0.6 * 0.6 = 0.96
    rival.put(SC.SUBJECT, "role", 0.6)
    lead.group = mate.group = ("conj", 1)
    obj = SC.SeatCandidate("o", None, 40, 44)
    obj.put(SC.OBJECT, "type", 1.0)
    cands = [lead, mate, rival, obj]
    _, rec = SC.all_pairs(cands, _spec(), subject_pool=["c0", "c1", "c2"], object_pool=["o"],
                          dominance={"subject": 1.0})
    assert rec["dominance"]["subject"]["dropped"] == ["c2"]                 # the group whole; the rival out
    _, rec = SC.all_pairs(cands, _spec(), subject_pool=["c0", "c1", "c2"], object_pool=["o"],
                          dominance={"subject": 2.0})
    assert rec["dominance"]["subject"]["dropped"] == []                     # within the ratio
    _, rec = SC.all_pairs(cands, _spec(), subject_pool=["c0", "c1", "c2"], object_pool=["o"])
    assert "dominance" not in rec                                           # no ratio declared: no test


def test_a_group_member_without_its_own_mass_does_not_ride_the_group():
    """A kept group's member whose own mass on the seat is not above 0 is dropped; the group stays."""
    lead, mate = _cands((0, 4), (10, 14))
    lead.put(SC.SUBJECT, "type", 1.0)
    lead.put(SC.SUBJECT, "role", 1.0)
    mate.put(SC.SUBJECT, "position", -1.0)       # its own subject mass is below 0
    lead.group = mate.group = ("conj", 1)
    obj = SC.SeatCandidate("o", None, 40, 44)
    obj.put(SC.OBJECT, "type", 1.0)
    pairs, rec = SC.all_pairs([lead, mate, obj], _spec(), subject_pool=["c0", "c1"], object_pool=["o"],
                              dominance={"subject": 1.25})
    assert rec["dominance"]["subject"]["dropped"] == ["c1"]
    assert [(p.subject.key, p.object.key) for p in pairs] == [("c0", "o")]


# ── item 3 (formula approved c28) ─────────────────────────────────────────────────────────────

def test_type_is_read_once_per_pair_as_the_weaker_share_and_scaled_by_each_seats_grammar():
    a, b = _cands((0, 4), (10, 14))
    a.put(SC.SUBJECT, "type", 1.0)
    a.both("role", SC.SUBJECT)
    b.put(SC.OBJECT, "type", 0.4)                # the weaker share
    b.put(SC.OBJECT, "anchor_attachment", 1.0)
    spec = _spec(weights={"anchor_attachment": {"value": 0.5}})
    pairs, _ = SC.all_pairs([a, b, _rival()], spec)
    ab = next(p for p in pairs if p.subject is a)
    assert ab.record["type_term"] == pytest.approx(0.4)                     # w_type 1.0 * min(1.0, 0.4)
    assert ab.record["grammar_scale"] == {"subject": 1.0, "object": 0.5}
    assert ab.record["subject_mass"] == pytest.approx(1.0 + 1.0 * 0.4)
    assert ab.record["object_mass"] == pytest.approx(0.5 + 0.5 * 0.4)


def test_a_position_only_seat_carries_position_only_and_grammar_against_a_seat_adds_no_type():
    a, b = _cands((0, 4), (30, 34))
    for x in (a, b):
        for s in SC.SEATS:
            x.put(s, "type", 1.0)
        SC.position(x, 20, 25, 40)
    pairs, _ = SC.all_pairs([a, b], _spec())
    ab = next(p for p in pairs if p.subject is a)
    assert ab.record["subject_mass"] == pytest.approx(0.3 * a.raw[SC.SUBJECT]["position"])
    b.both("role", SC.SUBJECT)                   # b is the subject by grammar: on the object seat G = -1
    pairs, _ = SC.all_pairs([a, b], _spec())
    ab = next(p for p in pairs if p.subject is a)
    assert ab.record["grammar_scale"]["object"] == 0.0
    assert ab.record["object_mass"] == pytest.approx(0.3 * b.raw[SC.OBJECT]["position"] - 1.0)


def test_dominance_reads_each_candidates_own_type_scaled_by_its_own_grammar():
    a = SC.SeatCandidate("a", None, 0, 4)
    a.put(SC.SUBJECT, "type", 0.5)
    a.put(SC.SUBJECT, "role", 0.5)
    _, rec = SC.all_pairs([a, _rival()], _spec())
    assert rec["candidates"][0]["mass"]["subject"] == pytest.approx(0.5 + 0.5 * 1.0 * 0.5)


def test_a_list_member_is_a_grammatical_reason():
    """`list_member` is in the grammar set — a member's seat comes from the list structure."""
    assert "list_member" in SC.GRAMMAR and "anchor_possessor" in SC.GRAMMAR
    filer, m = _cands((0, 4), (20, 24))
    filer.put(SC.SUBJECT, "type", 1.0)
    filer.both("role", SC.SUBJECT)
    m.put(SC.OBJECT, "type", 1.0)
    SC.mark_list_members([m], ["c1"], SC.OBJECT)
    pairs, _ = SC.all_pairs([filer, m, _rival()], _spec())
    fm = next(p for p in pairs if p.subject is filer)
    # object: list_member (weight 0.5) is G = 0.5, so gamma = 0.5 scales T = w_type 1.0 * min(1, 1) -> 0.5 + 0.5 * 1.0
    assert fm.record["grammar_scale"]["object"] == 0.5
    assert fm.record["object_mass"] == pytest.approx(0.5 + 0.5 * 1.0)
