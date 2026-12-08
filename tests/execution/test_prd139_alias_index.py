"""PRD-139 T3 — the master alias index: longest-alias, token-bounded, O(1) per token.

Invented surfaces only. The index takes the engine's identity rule (``_normalize``,
the rule ``identity_snap`` reads) as a parameter, so these tests pass the real one.
"""

from __future__ import annotations

import time

import pytest

from kgspin_core.execution._master_alias_index import MasterAliasIndex, alias_index_for
from kgspin_core.flow.spine_bindings import _normalize

RECORDS = {
    "zentrix": {"id": "M1", "type": "T_HEAD", "surface": "Zentrix", "common": False},
    "pelk": {"id": "M2", "type": "T_HEAD", "surface": "Pelk", "common": True},
    "quell inc": {"id": "M3", "type": "T_HEAD", "surface": "Quell Inc.", "common": False},
    "quell": {"id": "M3", "type": "T_HEAD", "surface": "Quell", "common": False},
    "brin brin": {"id": "M4", "type": "T_HEAD", "surface": "Brin & Brin"},
    # a producer keyed under an older rule: still found under its own surface (BUG-421)
    "OLDKEY-vanta": {"id": "M5", "type": "T_HEAD", "surface": "Vanta Grid"},
    "untyped": {"id": "M6", "surface": "Untyped"},
    "not-a-record": "x",
}


def _hits(text, records=RECORDS):
    return [(text[h.start:h.end], h.id, h.common, h.tokens)
            for h in MasterAliasIndex(records, _normalize).heads(text)]


def test_token_bounded_never_inside_a_longer_word():
    assert _hits("Pelkish Pelks and Zentrixes") == []
    assert _hits("a Zentrix-Hollow board") == []


def test_longest_alias_wins_and_the_record_is_returned():
    assert _hits("Quell Inc. reported; Quell Vanta") == [
        ("Quell Inc", "M3", False, 2), ("Quell", "M3", False, 1)]


def test_common_is_read_not_derived():
    assert _hits("the Zentrix Q100 and Pelk Cortiq board") == [
        ("Zentrix", "M1", False, 1), ("Pelk", "M2", True, 1)]
    # absent `common` is reported as None (ledgered alias_common_unreported by the caller)
    assert _hits("Brin & Brin Labs") == [("Brin & Brin", "M4", None, 3)]


def test_surface_is_indexed_beside_the_key():
    assert _hits("the Vanta Grid Q7 board") == [("Vanta Grid", "M5", None, 2)]


def test_untyped_and_malformed_records_are_not_indexed():
    assert _hits("Untyped Q7") == []
    # zentrix, pelk, quell inc, quell, brin brin, oldkey vanta + its surface vanta grid
    assert len(MasterAliasIndex(RECORDS, _normalize)) == 7


def test_head_excludes_trailing_punctuation_and_clitic():
    text = "Zentrix's Hollow, and Zentrix, again"
    assert [(text[h.start:h.end], h.end) for h in MasterAliasIndex(RECORDS, _normalize).heads(text)] == [
        ("Zentrix", 7), ("Zentrix", 29)]


def test_legal_name_matches_across_its_internal_comma():
    recs = dict(RECORDS, **{"quell holdings inc": {"id": "M3", "type": "T_HEAD",
                                                   "surface": "Quell Holdings, Inc.", "common": False}})
    assert _hits("Quell Holdings, Inc. reported", recs) == [("Quell Holdings, Inc", "M3", False, 3)]


def test_walk_is_bounded_by_the_alias_cap():
    from kgspin_core.execution._master_alias_index import MAX_ALIAS_TOKENS
    long_alias = " ".join(f"w{i}" for i in range(MAX_ALIAS_TOKENS + 1))
    recs = dict(RECORDS, **{long_alias: {"id": "L", "type": "T_HEAD", "surface": long_alias}})
    index = MasterAliasIndex(recs, _normalize)
    assert index.skipped_long == 1
    assert index.max_tokens <= MAX_ALIAS_TOKENS


def test_empty_master_is_a_no_op():
    assert MasterAliasIndex({}, _normalize).heads("Zentrix Q100") == []


def test_built_once_per_service_object():
    records = dict(RECORDS)
    a = alias_index_for(records, _normalize)
    assert alias_index_for(records, _normalize) is a
    assert alias_index_for(dict(RECORDS), _normalize) is not a


def test_lookup_cost_does_not_scale_with_the_master():
    """O(1) per token: 100x the aliases, about the same lookup time."""
    text = " ".join(["the Zentrix Q100 and the Pelk Cortiq board ran"] * 200)

    def per_lookup(n):
        recs = dict(RECORDS)
        for i in range(n):
            recs[f"alias{i} word{i}"] = {"id": f"X{i}", "type": "T_HEAD", "surface": f"Alias{i} Word{i}"}
        index = MasterAliasIndex(recs, _normalize)
        # best of five: a wall-clock sample under a loaded host (the full suite) is
        # noise; the minimum is the lookup's own cost (it failed once at T15, load)
        best = float("inf")
        for _ in range(5):
            t = time.perf_counter()
            assert len(index.heads(text)) == 400
            best = min(best, time.perf_counter() - t)
        return best

    small, large = per_lookup(500), per_lookup(50_000)
    assert large < small * 3 + 0.05, (small, large)
