"""Tests for the cheap-retrieve tier + the real retrieval eval (BLOCKER B).

The eval scores hybrid (BM25 + dense + RRF) against a BM25-only baseline on
n=60 known surface->master mappings, on Recall@10 and MRR@10, and asserts
the hybrid tier ADDS VALUE over lexical retrieval (it must recover the
semantic surfaces that share no lexical token with their master).
"""

from __future__ import annotations

import pytest

from kgspin_core.resolver.candidate_retriever import CandidateRetriever

from tests.resolver.eval_data import (
    EVAL_QUERIES,
    build_semantic_embedder,
    masters,
)


# --- basic behavior ---------------------------------------------------------


def test_nvidia_fuzzy_query_returns_nvidia_master() -> None:
    r = CandidateRetriever(masters(), embed_fn=build_semantic_embedder())
    out = r.retrieve("nvidia corp", top_k=10)
    assert out, "expected candidates for 'nvidia corp'"
    assert any(c.master_id == "CO:NVDA" for c in out)
    assert out[0].master_id == "CO:NVDA"


def test_non_entity_returns_empty_or_no_false_candidate() -> None:
    r = CandidateRetriever(masters(), embed_fn=build_semantic_embedder())
    out = r.retrieve("xqzptv lorem ipsum gibberish", top_k=10)
    assert out == [], "out-of-domain surface must not yield false candidates"


def test_empty_surface_returns_empty() -> None:
    r = CandidateRetriever(masters(), embed_fn=build_semantic_embedder())
    assert r.retrieve("   ", top_k=10) == []


def test_bm25_only_when_no_embedder() -> None:
    r = CandidateRetriever(masters(), embed_fn=None)
    assert not r.hybrid_enabled
    out = r.retrieve("apple inc", top_k=10)
    assert any(c.master_id == "CO:AAPL" for c in out)


# --- the eval (BLOCKER B) ---------------------------------------------------


def _recall_and_mrr(retriever: CandidateRetriever, queries, k: int = 10):
    hits = 0
    rr_sum = 0.0
    per_kind = {"lexical": [0, 0], "semantic": [0, 0]}  # [hits, total]
    for q in queries:
        cands = retriever.retrieve(q.surface, top_k=k)
        ids = [c.master_id for c in cands]
        per_kind[q.kind][1] += 1
        if q.expected_master_id in ids:
            hits += 1
            rr_sum += 1.0 / (ids.index(q.expected_master_id) + 1)
            per_kind[q.kind][0] += 1
    n = len(queries)
    return {
        "recall_at_k": hits / n,
        "mrr_at_k": rr_sum / n,
        "lexical_recall": per_kind["lexical"][0] / max(1, per_kind["lexical"][1]),
        "semantic_recall": per_kind["semantic"][0] / max(1, per_kind["semantic"][1]),
        "n": n,
    }


@pytest.fixture(scope="module")
def eval_results():
    ms = masters()
    embed = build_semantic_embedder()
    hybrid = CandidateRetriever(ms, embed_fn=embed)
    bm25_only = CandidateRetriever(ms, embed_fn=None)
    return {
        "hybrid": _recall_and_mrr(hybrid, EVAL_QUERIES),
        "bm25": _recall_and_mrr(bm25_only, EVAL_QUERIES),
    }


def test_eval_set_size_is_real() -> None:
    assert len(EVAL_QUERIES) >= 50, "eval must be n>=50 (not an anecdote)"


def test_hybrid_beats_bm25_baseline_on_recall(eval_results) -> None:
    hybrid = eval_results["hybrid"]
    bm25 = eval_results["bm25"]
    # The hybrid tier must add value over lexical-only retrieval.
    assert hybrid["recall_at_k"] > bm25["recall_at_k"], (
        f"hybrid Recall@10={hybrid['recall_at_k']:.3f} did not beat "
        f"BM25-only={bm25['recall_at_k']:.3f}"
    )


def test_hybrid_beats_bm25_baseline_on_mrr(eval_results) -> None:
    assert eval_results["hybrid"]["mrr_at_k"] >= eval_results["bm25"]["mrr_at_k"]


def test_bm25_alone_misses_semantic_surfaces(eval_results) -> None:
    """The baseline structurally cannot retrieve no-lexical-overlap surfaces."""
    assert eval_results["bm25"]["semantic_recall"] < 0.25


def test_hybrid_recovers_semantic_surfaces(eval_results) -> None:
    """The dense+RRF tier recovers what BM25 misses."""
    assert eval_results["hybrid"]["semantic_recall"] >= 0.8


def test_lexical_recall_strong_for_both(eval_results) -> None:
    assert eval_results["hybrid"]["lexical_recall"] >= 0.9
    assert eval_results["bm25"]["lexical_recall"] >= 0.9
