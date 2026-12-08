"""(ruling, ledger core-list-check-undirected-passive-and-declared-passive-seat-before-tech-tuning-
20261119): 1A a list member that names no maker takes the nearest maker named before it; 1B a possessive clitic + space
is "right before the member" (read from the pack); 2A a passive subject is one side of an undirected pair; 2B
`seat_choice.passive_voice` (renamed from `passive_subject_seat` by) declares what a passive does to
the seats on a directed predicate."""
from __future__ import annotations

import re
from types import SimpleNamespace as N

import pytest

from kgspin_core.execution import _seat_choice as SC
from kgspin_core.execution._list_maker import (
    ANOTHER_MEMBERS_MAKER, MAKER_OUTSIDE_MEMBER, makers_in_span, maker_refusal,
)
from tests._parser_facts_double import english_facts

CONNECTORS = ["and", "or"]


def _m(text, pairs):
    return [(m.start(), m.end(), ident) for surface, ident in pairs for m in re.finditer(re.escape(surface), text)]


def _ref(text, subject, obj, makers, members, **kw):
    got = maker_refusal(text, subject=subject, obj=obj, object_mentions=_m(text, members),
                        maker_mentions=_m(text, makers), connectors=CONNECTORS, **kw)
    return got[0] if got else None


# -- 1B ---------------------------------------------------------------------------------------------------------------

def test_the_pack_clitic_and_a_space_is_right_before_the_member():
    clitic = english_facts().clitic_space
    for text in ("Dravenholt Group's Basalt Store", "Dravenholt Group’s Basalt Store", "Dravenholt Group' Basalt Store"):
        span = (text.index("Basalt"), len(text))
        assert makers_in_span(text, span, _m(text, [("Dravenholt Group", "dg")]), "bs", clitic) == {"dg"}
        # without the pack's clitic: the bare apostrophe was already a mark; the clitic letters were not
        assert makers_in_span(text, span, _m(text, [("Dravenholt Group", "dg")]), "bs") == (
            {"dg"} if "' " in text else set())


def test_a_clitic_gap_with_more_than_whitespace_is_not_adjacent():
    clitic = english_facts().clitic_space
    text = "Dravenholt Group's new Basalt Store"
    assert makers_in_span(text, (text.index("Basalt"), len(text)), _m(text, [("Dravenholt Group", "dg")]), "bs",
                          clitic) == set()


def test_shape_a_the_possessed_member_is_its_possessors():
    text = "Our competition includes Auvel Ltd., Halden Air's Skyrest, Morrow Radio's Capeline and Vexa."
    makers = [("Halden Air", "ha"), ("Morrow Radio", "mr"), ("Auvel Ltd.", "au"), ("Vexa", "vx")]
    members = [("Skyrest", "sk"), ("Capeline", "cp")]
    clitic = english_facts().clitic_space
    assert _ref(text, "us", "sk", makers, members, clitic=clitic) == MAKER_OUTSIDE_MEMBER
    assert _ref(text, "ha", "sk", makers, members, clitic=clitic) is None
    assert _ref(text, "us", "sk", makers, members) is None                      # before p4: the miss


# -- 1A ---------------------------------------------------------------------------------------------------------------

SHAPE_B = "We use Orvane Systems Orrery Grid and Orrery Mini and Dravenholt Group Basalt Store and Basalt Lite."
B_MAKERS = [("Orvane Systems", "o"), ("Dravenholt Group", "d")]
B_MEMBERS = [("Orrery Grid", "og"), ("Orrery Mini", "om"), ("Basalt Store", "bs"), ("Basalt Lite", "bl")]


@pytest.mark.parametrize("subject, obj, code", [
    ("o", "og", None), ("o", "om", None), ("d", "bs", None), ("d", "bl", None),           # each maker's own products
    ("d", "om", MAKER_OUTSIDE_MEMBER), ("o", "bl", MAKER_OUTSIDE_MEMBER),                 # no cross pair
    ("d", "og", MAKER_OUTSIDE_MEMBER), ("o", "bs", MAKER_OUTSIDE_MEMBER),
])
def test_shape_b_a_member_takes_the_nearest_maker_before_it(subject, obj, code):
    assert _ref(SHAPE_B, subject, obj, B_MAKERS, B_MEMBERS) == code


def test_shape_b_was_the_miss_before_p4():
    # the earlier rule: Maker2-Y2 refused another_members_maker. Now inherited from Maker2's Y1
    assert _ref(SHAPE_B, "d", "bl", B_MAKERS, B_MEMBERS) is None


def test_a_member_carrying_its_own_possessor_does_not_inherit():
    text = "Orvane Systems resells Dravenholt Group's Basalt Store and its own Orrery Grid."
    makers, members = [("Orvane Systems", "o"), ("Dravenholt Group", "d")], [("Basalt Store", "bs"), ("Orrery Grid", "og")]
    kw = dict(clitic=english_facts().clitic_space, own_possessor=frozenset({"og", "bs"}))
    assert _ref(text, "d", "og", makers, members, **kw) == ANOTHER_MEMBERS_MAKER       # the earlier rule, not inheritance
    assert _ref(text, "o", "og", makers, members, **kw) is None
    assert _ref(text, "d", "bs", makers, members, **kw) is None


def test_inheritance_stops_at_a_member_with_its_own_possessor_on_the_way():
    text = "We use Orvane Systems Orrery Grid and our Fennel Cache and Basalt Lite."
    makers, members = [("Orvane Systems", "o")], [("Orrery Grid", "og"), ("Fennel Cache", "fc"), ("Basalt Lite", "bl")]
    assert _ref(text, "o", "bl", makers, members, own_possessor=frozenset({"fc"})) == ANOTHER_MEMBERS_MAKER
    assert _ref(text, "o", "bl", makers, members) is None                                # no stop: inherited


def test_no_member_names_a_maker_keeps_the_earlier_rule():
    text = "Orvane Systems sells Orrery Grid, Cindral Engine and Basalt Store."
    makers, members = [("Orvane Systems", "o")], [("Orrery Grid", "og"), ("Cindral Engine", "ce"), ("Basalt Store", "bs")]
    for obj in ("og", "ce", "bs"):
        assert _ref(text, "o", obj, makers, members) is None


# -- 2B / 2A ----------------------------------------------------------------------------------------------------------

def _bundle(**sc):
    return {"relationship_defaults": {"seat_choice": {"weights": {"role": {"value": 1.0}}}},
            "relationships": {"builds_on": {"seat_choice": sc}}}


def test_passive_voice_is_declared_per_relationship():
    assert SC.seat_spec(_bundle(), "builds_on").passive_voice is None                   # undeclared: swaps_seats
    assert SC.seat_spec(_bundle(passive_voice="keeps_seats"), "builds_on").passive_voice == "keeps_seats"
    assert SC.seat_spec(_bundle(passive_voice="swaps_seats"), "builds_on").passive_voice == "swaps_seats"
    with pytest.raises(ValueError, match="passive_voice"):
        SC.seat_spec(_bundle(passive_voice="subject"), "builds_on")


def test_the_old_key_is_refused_with_no_alias():
    # no alias, no fallback - the retired key is refused at load like every retired seat_choice key
    for v in ("subject", "object"):
        with pytest.raises(ValueError, match="passive_subject_seat: retired"):
            SC.seat_spec(_bundle(passive_subject_seat=v), "builds_on")


def test_the_caller_reads_direction_first_then_the_declaration():
    from kgspin_core.flow.spine_bindings import _passive_seat
    from kgspin_core.relation_direction import UNDIRECTED
    rels = {"compared_against": N(direction=UNDIRECTED), "builds_on": N(direction="directed"),
            "acquired": N(direction="directed")}
    b = N(relationships=rels)
    assert _passive_seat(b, "compared_against", N(passive_voice=None)) == "subject"           # 2A
    assert _passive_seat(b, "builds_on", N(passive_voice="keeps_seats")) == "subject"         # 2B
    assert _passive_seat(b, "builds_on", N(passive_voice="swaps_seats")) is None              # as today
    assert _passive_seat(b, "acquired", N(passive_voice=None)) is None                        # as today
    assert _passive_seat(None, "acquired", None) is None


# -- --------------------------------------------------------------------------------------------------

class _Morph:
    def __init__(self, feats=None):
        self._f = feats or {}

    def get(self, k):
        return self._f.get(k, [])


class _Tok:
    """A parse token as the seat choice reads it (text, index, character offset, label, part of speech, head,
    children, morphology)."""

    def __init__(self, i, text, idx, dep, pos, tag="", feats=None):
        self.i, self.text, self.idx, self.dep_, self.pos_, self.tag_ = i, text, idx, dep, pos, tag
        self.morph, self.lemma_, self.head, self.children = _Morph(feats), text.lower(), self, []

    def __len__(self):
        return len(self.text)


def _parse(text, rows):
    """rows: (text, dep, pos, head index[, feats]) - the labels the real parser gives the sentence (probe p6)."""
    toks, at = [], 0
    for i, row in enumerate(rows):
        at = text.index(row[0], at)
        toks.append(_Tok(i, row[0], at, row[1], row[2], feats=row[4] if len(row) > 4 else None))
        at += len(row[0])
    for t, row in zip(toks, rows):
        t.head = toks[row[3]]
        if row[3] != t.i:
            toks[row[3]].children.append(t)
    return toks


RIVALLED = "Orvane Systems is rivalled by Kelbridge Labs in payments."
RIVALLED_ROWS = [("Orvane", "compound", "PROPN", 1), ("Systems", "nsubjpass", "PROPN", 3), ("is", "auxpass", "AUX", 3),
                 ("rivalled", "ROOT", "VERB", 3, {"Tense": ["Past"], "VerbForm": ["Part"]}), ("by", "agent", "ADP", 3),
                 ("Kelbridge", "compound", "PROPN", 6), ("Labs", "pobj", "PROPN", 4), ("in", "prep", "ADP", 3),
                 ("payments", "pobj", "NOUN", 7), (".", "punct", "PUNCT", 3)]


def _rivalled(passive_seat):
    doc = _parse(RIVALLED, RIVALLED_ROWS)
    cands = [SC.SeatCandidate(n, None, RIVALLED.index(n), RIVALLED.index(n) + len(n))
             for n in ("Orvane Systems", "Kelbridge Labs")]
    cue = RIVALLED.index("rivalled by")
    SC.syntax(cands, doc, 0, cue, cue + len("rivalled by"), passive_seat=passive_seat)
    return {c.key: (c.raw[SC.SUBJECT].get("role"), c.raw[SC.OBJECT].get("role")) for c in cands}


def test_p6_an_undirected_passive_with_a_by_agent_seats_the_agent_on_the_other_side():
    # before p6 the re-seated passive subject AND the agent both read subject (+1 subject, -1 object each): neither
    # name was the object side. The agent now speaks for the other seat (the pack's `passive_agent` group)
    assert _rivalled("subject") == {"Orvane Systems": (1.0, -1.0), "Kelbridge Labs": (-1.0, 1.0)}


def test_p6_undeclared_the_passive_reads_as_before(monkeypatch):
    # no re-seating (a directed predicate that declares nothing): the role TABLE still reads passive subject = object,
    # agent = subject (shown with the p16 vote switched off) ...
    monkeypatch.setattr(SC, "cue_preposition_vote", lambda *_a, **_k: None)
    assert _rivalled(None) == {"Orvane Systems": (-1.0, 1.0), "Kelbridge Labs": (1.0, -1.0)}


def test_p16_undeclared_a_by_ended_cue_cancels_the_table_reading():
    # ... and the cue ends in its own `by` (the pack's `passive_agent` group), so the
    # by-object votes object and the passive subject votes subject; against the table's reading both rows cancel to
    # 0 and the other signals decide. The declared re-seating (above) agrees with the vote and is unchanged
    assert _rivalled(None) == {"Orvane Systems": (0.0, 0.0), "Kelbridge Labs": (0.0, 0.0)}
    assert _rivalled("subject") == {"Orvane Systems": (1.0, -1.0), "Kelbridge Labs": (-1.0, 1.0)}


def test_p6_the_possessor_sets_are_computed_once_per_sentence_and_object_types():
    from kgspin_core.flow.spine_bindings import _OnMiss
    calls = []
    cache = _OnMiss()

    def compute(tag):
        calls.append(tag)
        return frozenset({tag})

    k1, k2 = (3, frozenset({"COMMERCIAL_OFFERING"})), (3, frozenset({"COMPANY"}))
    assert cache.get_or(k1, lambda: compute("offering")) == {"offering"}
    assert cache.get_or(k1, lambda: compute("offering-again")) == {"offering"}      # a hit computes nothing
    assert cache.get_or(k2, lambda: compute("company")) == {"company"}              # other object types: own set
    assert calls == ["offering", "company"]


def test_p6_the_gate_keys_the_possessor_cache_by_sentence_and_object_types():
    import inspect
    from kgspin_core.flow import spine_bindings as sb
    src = inspect.getsource(sb._list_maker_gate)
    assert "poss_cache.get_or(" in src and "frozenset(obj_types)" in src
