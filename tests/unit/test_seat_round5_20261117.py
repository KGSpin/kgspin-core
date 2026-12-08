"""the cue-less branch of the type-signature site reads role relative to each pair's nearest common
verb ancestor. (Round 5's item 1, the independent-evidence admission rule, and its tests were removed: admission is as in round 4.) Model-free, on hand-built parses.
"""
from __future__ import annotations


# ──: the cue-less branch of the type-signature site (nearest common verb ancestor) ─────────────

def _parse_said_heads():
    """'Tomas said Dana heads Quintar': said(ROOT) <- Tomas(nsubj), heads(ccomp) <- Dana(nsubj), Quintar(dobj)."""
    from types import SimpleNamespace as N
    said = N(i=1, idx=6, text="said", pos_="VERB", dep_="ROOT")
    said.head = said
    tomas = N(i=0, idx=0, text="Tomas", pos_="PROPN", dep_="nsubj", head=said)
    heads = N(i=3, idx=16, text="heads", pos_="VERB", dep_="ccomp", head=said)
    dana = N(i=2, idx=11, text="Dana", pos_="PROPN", dep_="nsubj", head=heads)
    quin = N(i=4, idx=22, text="Quintar", pos_="PROPN", dep_="dobj", head=heads)
    return "Tomas said Dana heads Quintar", [tomas, said, dana, heads, quin]


def test_each_pair_reads_its_nearest_common_verb_not_the_root(monkeypatch):
    from kgspin_core.execution import _seat_choice as SC
    from kgspin_core.flow import spine_bindings as SB
    text, doc = _parse_said_heads()
    monkeypatch.setattr(SB, "_seat_parse", lambda _t: doc)
    monkeypatch.setattr(SB, "_trailing_decorations", lambda _b: ())
    t, d, q = (SC.SeatCandidate(k, None, a, b) for k, a, b in (("t", 0, 5), ("d", 11, 15), ("q", 22, 29)))
    groups = dict((v[2] if v else None, keep) for v, keep in
                  SB._common_verb_groups([t, d, q], text=text, sent_start=0, bundle=None))
    assert ("q", "d") in groups["heads"] and ("d", "q") in groups["heads"]
    assert ("q", "t") in groups["said"] and ("t", "d") in groups["said"]       # X said ...: X pairs on "said"


def test_no_common_verb_falls_to_the_parse_free_group(monkeypatch):
    from types import SimpleNamespace as N
    from kgspin_core.execution import _seat_choice as SC
    from kgspin_core.flow import spine_bindings as SB
    lead = N(i=0, idx=0, text="Officers", pos_="NOUN", dep_="ROOT")
    lead.head = lead
    a = N(i=1, idx=10, text="Dana", pos_="PROPN", dep_="appos", head=lead)
    b = N(i=2, idx=16, text="Tomas", pos_="PROPN", dep_="conj", head=a)
    monkeypatch.setattr(SB, "_seat_parse", lambda _t: [lead, a, b])
    monkeypatch.setattr(SB, "_trailing_decorations", lambda _b: ())
    ca, cb = SC.SeatCandidate("a", None, 10, 14), SC.SeatCandidate("b", None, 16, 21)
    groups = SB._common_verb_groups([ca, cb], text="Officers: Dana Tomas", sent_start=0, bundle=None)
    assert [v for v, _k in groups] == [None]
