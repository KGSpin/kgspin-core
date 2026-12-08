"""BUG-969 (72): the list-unit seat site reads the SHARED PARSE, as the type-signature site does.

Before: ``_list_unit_pairs`` read only the cue noun's possessor. The subject never carried its frame `role` there, so
every list-unit pair scored on the type term alone (0.285714 on lorem v32 E2012), below every cue-claim floor (0.3).
`list_member` could never decide a member: the weight was inert for its stated purpose. ADR-120 §1 names the list
unit among the choice sites of the one shared function; the neutral arm's no-parse switch (§7) is retired.
"""
from __future__ import annotations

from types import SimpleNamespace as N

import kgspin_core.flow.spine_bindings as SB
from kgspin_core.execution import _seat_choice as SC

TEXT = "Kestavo sells Quill and Vane."


def _doc():
    """sells(ROOT) <- Kestavo(nsubj); Quill(dobj) <- Vane(conj)."""
    sells = N(i=1, idx=8, text="sells", pos_="VERB", dep_="ROOT", lemma_="sell")
    sells.head = sells
    kestavo = N(i=0, idx=0, text="Kestavo", pos_="PROPN", dep_="nsubj", head=sells)
    quill = N(i=2, idx=14, text="Quill", pos_="PROPN", dep_="dobj", head=sells)
    and_ = N(i=3, idx=20, text="and", pos_="CCONJ", dep_="cc", head=quill)
    vane = N(i=4, idx=24, text="Vane", pos_="PROPN", dep_="conj", head=quill)
    dot = N(i=5, idx=28, text=".", pos_="PUNCT", dep_="punct", head=sells)
    doc = [kestavo, sells, quill, and_, vane, dot]
    for t in doc:
        t.children = [c for c in doc if c is not t and c.head is t]
    return doc


def _cands():
    return [SC.SeatCandidate("kestavo", None, 0, 7), SC.SeatCandidate("quill", None, 14, 19),
            SC.SeatCandidate("vane", None, 24, 28)]


def _run(monkeypatch, *, parse):
    cands = _cands()
    seen = {}
    monkeypatch.setattr(SB, "_seat_decl", lambda _b, _p: {})
    monkeypatch.setattr(SB, "_seat_candidates", lambda _occ, **_kw: (cands, {"kestavo"}, {"quill", "vane"}))
    monkeypatch.setattr(SB, "_seat_parse", parse)
    monkeypatch.setattr(SB, "_trailing_decorations", lambda _b: ())
    monkeypatch.setattr(SB, "_detected_lists", lambda *_a, **_k: [])
    monkeypatch.setattr(SB, "_passive_seat", lambda *_a: None)
    monkeypatch.setattr(SB, "_hit_pair_signals", lambda *_a, **_k: None)
    monkeypatch.setattr(SB, "_mark", lambda *_a, **k: seen.setdefault("marks", []).append(k.get("reason_code")))

    def _pairs(cs, _spec, **_kw):
        seen["cands"] = {c.key: c for c in cs}
        return [], {}

    monkeypatch.setattr(SC, "all_pairs", _pairs)
    monkeypatch.setattr(SB, "_emit_seat_pairs", lambda *_a, **kw: seen.setdefault("record", kw["record"]) and 0)
    spec = N(list_member_seat=SC.OBJECT, anchor_seats={})
    SB._list_unit_pairs(object(), object(), spec, predicate="offers", sent={"start": 0, "text": TEXT, "index": 0},
                        named=[], members=[], written_in={}, first_cue=8, canonical={}, subj_types=set(),
                        obj_types=set(), protagonist=None, registrant_fits=False, seats={}, by_triple={}, rels=[],
                        module="m", bundle=object(), first_cue_end=13)
    return seen


def test_the_subject_carries_its_frame_role_at_the_list_unit(monkeypatch):
    seen = _run(monkeypatch, parse=lambda _t: _doc())
    c = seen["cands"]
    assert c["kestavo"].raw[SC.SUBJECT].get("role", 0) > 0          # was absent before the fix: type term only
    assert c["quill"].raw[SC.OBJECT].get("role", 0) > 0
    assert "parse_unavailable" not in seen["record"]


def test_control_no_parse_casts_no_role_and_says_so(monkeypatch):
    def _fail(_t):
        raise RuntimeError("no model")

    seen = _run(monkeypatch, parse=_fail)
    assert "role" not in seen["cands"]["kestavo"].raw[SC.SUBJECT]
    assert seen["record"].get("parse_unavailable") is True
    assert "seat_parse_unavailable" in seen["marks"]
