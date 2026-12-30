"""The cue's own preposition votes in the seat choice, in any voice. Its object (and conj chain) votes OBJECT, the
frame's other role holders and a participle cue's head noun vote SUBJECT; the vote is added to the `role` row and
clamped (no new setting). Fires on the pack's `preposition` and `passive_agent` groups, never a word list; a noun
anchor's preposition stays `anchor_attachment`'s. The parses are en_core_web_sm 3.8.0's, captured as rows."""
from __future__ import annotations

import pytest

from kgspin_core.execution import _seat_choice as SC

PART = {"Tense": ["Past"], "VerbForm": ["Part"]}


class _Morph:
    def __init__(self, feats=None):
        self._f = feats or {}

    def get(self, k):
        return self._f.get(k, [])


class _Tok:
    def __init__(self, i, text, idx, dep, pos, feats=None):
        self.i, self.text, self.idx, self.dep_, self.pos_, self.tag_ = i, text, idx, dep, pos, ""
        self.morph, self.lemma_, self.head, self.children = _Morph(feats), text.lower(), self, []

    def __len__(self):
        return len(self.text)

    @property
    def subtree(self):
        out, todo = [], [self]
        while todo:
            t = todo.pop()
            out.append(t)
            todo.extend(t.children)
        return sorted(out, key=lambda t: t.i)


def _parse(text, rows):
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


PASSIVE = ("Orrery Grid is built upon Basalt Core.", "built upon", [
    ("Orrery", "compound", "PROPN", 1), ("Grid", "nsubjpass", "PROPN", 3), ("is", "auxpass", "AUX", 3),
    ("built", "ROOT", "VERB", 3, PART), ("upon", "prep", "SCONJ", 3), ("Basalt", "compound", "PROPN", 6),
    ("Core", "pobj", "PROPN", 4), (".", "punct", "PUNCT", 3)])
ACTIVE_CONJ = ("Orrery Grid builds upon Basalt Core and Basalt Lite.", "builds upon", [
    ("Orrery", "compound", "PROPN", 1), ("Grid", "nsubj", "PROPN", 2), ("builds", "ROOT", "VERB", 2),
    ("upon", "prep", "SCONJ", 2), ("Basalt", "compound", "PROPN", 5), ("Core", "pobj", "PROPN", 3),
    ("and", "cc", "CCONJ", 5), ("Basalt", "compound", "PROPN", 8), ("Lite", "conj", "PROPN", 5),
    (".", "punct", "PUNCT", 2)])
ACL = ("Orrery Grid, built upon Basalt Core, is shipping now.", "built upon", [
    ("Orrery", "compound", "PROPN", 1), ("Grid", "nsubj", "PROPN", 9), (",", "punct", "PUNCT", 1),
    ("built", "acl", "VERB", 1, PART), ("upon", "prep", "SCONJ", 3), ("Basalt", "compound", "PROPN", 6),
    ("Core", "pobj", "PROPN", 4), (",", "punct", "PUNCT", 1), ("is", "aux", "AUX", 9), ("shipping", "ROOT", "VERB", 9),
    ("now", "advmod", "ADV", 9), (".", "punct", "PUNCT", 9)])
ACL_DOBJ = ("Orvane Systems released Orrery Grid, based on Basalt Core.", "based on", [
    ("Orvane", "compound", "PROPN", 1), ("Systems", "nsubj", "PROPN", 2), ("released", "ROOT", "VERB", 2),
    ("Orrery", "compound", "PROPN", 4), ("Grid", "dobj", "PROPN", 2), (",", "punct", "PUNCT", 4),
    ("based", "acl", "VERB", 4, PART), ("on", "prep", "ADP", 6), ("Basalt", "compound", "PROPN", 9),
    ("Core", "pobj", "PROPN", 7), (".", "punct", "PUNCT", 2)])
BY = ("Kelbridge Labs is controlled by Orvane Systems.", "is controlled by", [
    ("Kelbridge", "compound", "PROPN", 1), ("Labs", "nsubjpass", "PROPN", 3), ("is", "auxpass", "AUX", 3),
    ("controlled", "ROOT", "VERB", 3, PART), ("by", "agent", "ADP", 3), ("Orvane", "compound", "PROPN", 6),
    ("Systems", "pobj", "PROPN", 4), (".", "punct", "PUNCT", 3)])
NOUN = ("Basalt Core and Orrery Grid are trademarks of Orvane Systems.", "trademarks of", [
    ("Basalt", "compound", "PROPN", 1), ("Core", "nsubj", "PROPN", 5), ("and", "cc", "CCONJ", 1),
    ("Orrery", "compound", "PROPN", 4), ("Grid", "conj", "PROPN", 1), ("are", "ROOT", "AUX", 5),
    ("trademarks", "attr", "NOUN", 5), ("of", "prep", "ADP", 6), ("Orvane", "compound", "PROPN", 9),
    ("Systems", "pobj", "PROPN", 7), (".", "punct", "PUNCT", 5)])
PARTICLE = ("Kelbridge Labs was spun off from Orvane Systems.", "spun off", [
    ("Kelbridge", "compound", "PROPN", 1), ("Labs", "nsubjpass", "PROPN", 3), ("was", "auxpass", "AUX", 3),
    ("spun", "ROOT", "VERB", 3, PART), ("off", "prt", "ADP", 3), ("from", "prep", "ADP", 3),
    ("Orvane", "compound", "PROPN", 7), ("Systems", "pobj", "PROPN", 5), (".", "punct", "PUNCT", 3)])
TITLE = ("Mira Tell serves as chief executive officer of Orvane Systems.", "serves as", [
    ("Mira", "compound", "PROPN", 1), ("Tell", "nsubj", "PROPN", 2), ("serves", "ROOT", "VERB", 2),
    ("as", "prep", "ADP", 2), ("chief", "amod", "ADJ", 6), ("executive", "amod", "ADJ", 6),
    ("officer", "pobj", "NOUN", 3), ("of", "prep", "ADP", 6), ("Orvane", "compound", "PROPN", 9),
    ("Systems", "pobj", "PROPN", 7), (".", "punct", "PUNCT", 2)])


def _seat(case, names, passive_seat=None, anchor_seats=None, vote=True):
    text, cue, rows = case
    doc = _parse(text, rows)
    cands = [SC.SeatCandidate(n, None, text.index(n), text.index(n) + len(n)) for n in names]
    a = text.index(cue)
    if not vote:
        orig = SC.cue_preposition_vote
        SC.cue_preposition_vote = lambda *_a, **_k: None
    try:
        SC.syntax(cands, doc, 0, a, a + len(cue), passive_seat=passive_seat,
                  anchor_seats=anchor_seats)
    finally:
        if not vote:
            SC.cue_preposition_vote = orig
    return {c.key: c for c in cands}


#: every signal written, the role the only one that weighs
ROLE_ONLY = SC.SeatSpec(weights={**dict.fromkeys(SC.SIGNALS, 0.0), "role": 1.0})


def _role(c):
    return c.raw[SC.SUBJECT].get("role"), c.raw[SC.OBJECT].get("role")


def test_the_cue_preposition_object_votes_object_and_the_frame_subject_votes_subject_active():
    got = _seat(ACTIVE_CONJ, ["Orrery Grid", "Basalt Core", "Basalt Lite"])
    assert _role(got["Orrery Grid"]) == (1.0, -1.0)
    assert _role(got["Basalt Core"]) == (-1.0, 1.0)
    # the conj chain votes with its head, in `role` and in `coordination`
    assert _role(got["Basalt Lite"]) == (-1.0, 1.0)
    assert got["Basalt Lite"].raw[SC.OBJECT]["coordination"] == 1.0
    assert got["Basalt Core"].cue_preposition == {"seat": "object", "label": "prep", "group": "preposition",
                                                  "token": "upon"}


def test_where_the_frame_agrees_the_row_is_unchanged():
    # passive_voice: keeps_seats (the 2B declaration as landed) already reads it: the vote adds nothing (clamped), byte-identical rows
    for case, names, pss in ((PASSIVE, ["Orrery Grid", "Basalt Core"], "subject"),
                             (ACTIVE_CONJ, ["Orrery Grid", "Basalt Core", "Basalt Lite"], None),
                             (BY, ["Kelbridge Labs", "Orvane Systems"], "subject")):
        on, off = _seat(case, names, pss), _seat(case, names, pss, vote=False)
        assert {k: c.raw for k, c in on.items()} == {k: c.raw for k, c in off.items()}, case[0]


def test_where_the_frame_disagrees_the_role_cancels_and_other_signals_decide():
    # passive with no passive_voice declaration (swaps_seats): the role table reads the passive subject as object, the vote subject
    got = _seat(PASSIVE, ["Orrery Grid", "Basalt Core"])
    assert _role(got["Orrery Grid"]) == (0.0, 0.0)
    assert _role(got["Basalt Core"]) == (-1.0, 1.0)          # the frame was silent on it: the vote stands alone


def test_the_passive_declaration_is_untouched():
    off = _seat(PASSIVE, ["Orrery Grid", "Basalt Core"], "subject", vote=False)
    assert _role(off["Orrery Grid"]) == (1.0, -1.0) and _role(off["Basalt Core"]) == (-1.0, 1.0)


def test_by_fires_from_the_passive_agent_group():
    got = _seat(BY, ["Kelbridge Labs", "Orvane Systems"])
    # no declaration: the table reads the agent as subject (reversed for is_subsidiary_of); the vote cancels it
    assert _role(got["Kelbridge Labs"]) == (0.0, 0.0) and _role(got["Orvane Systems"]) == (0.0, 0.0)
    assert got["Orvane Systems"].cue_preposition["group"] == "passive_agent"
    assert got["Orvane Systems"].cue_preposition["seat"] == "object"


@pytest.mark.parametrize("case, names, head", [
    (ACL, ["Orrery Grid", "Basalt Core"], "Orrery Grid"),
    (ACL_DOBJ, ["Orvane Systems", "Orrery Grid", "Basalt Core"], "Orrery Grid"),
])
def test_a_participle_cue_votes_its_head_noun_subject(case, names, head):
    got, off = _seat(case, names), _seat(case, names, vote=False)
    assert got[head].cue_preposition["seat"] == "subject"
    assert _role(got["Basalt Core"]) == (-1.0, 1.0)
    # the table reads the participle's head noun as its object (`acl` is in the pack's object seat group); the
    # vote cancels that reading to 0 rather than overriding it
    assert _role(off[head]) == (-1.0, 1.0) and _role(got[head]) == (0.0, 0.0)
    assert _role(off["Basalt Core"]) == (None, None)               # before: the preposition's object had no role
    if "Orvane Systems" in got:
        assert got["Orvane Systems"].cue_preposition is None


def test_a_noun_anchor_stays_with_its_declared_attachment_seat():
    on = _seat(NOUN, ["Basalt Core", "Orrery Grid", "Orvane Systems"], anchor_seats={"anchor_attachment": "subject"})
    off = _seat(NOUN, ["Basalt Core", "Orrery Grid", "Orvane Systems"], anchor_seats={"anchor_attachment": "subject"},
                vote=False)
    assert {k: c.raw for k, c in on.items()} == {k: c.raw for k, c in off.items()}
    assert all(c.cue_preposition is None for c in on.values())
    assert on["Orvane Systems"].raw[SC.SUBJECT]["anchor_attachment"] == 1.0


def test_a_particle_is_not_a_preposition():
    got = _seat(PARTICLE, ["Kelbridge Labs", "Orvane Systems"])
    assert all(c.cue_preposition is None for c in got.values())


def test_a_title_object_that_is_no_candidate_moves_nothing():
    got = _seat(TITLE, ["Mira Tell", "Orvane Systems"])
    assert _role(got["Mira Tell"]) == (1.0, -1.0)                 # agrees with the frame
    assert got["Orvane Systems"].cue_preposition is None          # the of-object under the title is not the as-object


def test_the_vote_is_recorded_on_the_seat_choice_record():
    got = _seat(ACTIVE_CONJ, ["Orrery Grid", "Basalt Core", "Basalt Lite"])
    spec = ROLE_ONLY
    _pairs, rec = SC.all_pairs(list(got.values()), spec)
    by_key = {c["key"]: c for c in rec["candidates"]}
    assert by_key["Basalt Core"]["cue_preposition"]["seat"] == "object"


def test_no_vote_no_record_key():
    got = _seat(PARTICLE, ["Kelbridge Labs", "Orvane Systems"])
    _pairs, rec = SC.all_pairs(list(got.values()), ROLE_ONLY)
    assert all("cue_preposition" not in c for c in rec["candidates"])


def test_add_both_clamps():
    c = SC.SeatCandidate("x", None)
    c.both("role", SC.SUBJECT)
    c.add_both("role", SC.SUBJECT)
    assert _role(c) == (1.0, -1.0)
    c.add_both("role", SC.OBJECT)
    assert _role(c) == (0.0, 0.0)
