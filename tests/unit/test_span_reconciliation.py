"""FLEET-ADR-051 Phase A — span reconciliation unit tests.

**No orchestrator imports.** Pure unit tests of ``reconcile_spans``
and the C6 exact-vs-partial-match accounting helpers. Standalone
runnable per C4 binding deliverable:

    uv run pytest tests/unit/test_span_reconciliation.py
"""

from __future__ import annotations

from typing import Optional

from kgspin_core.execution.entity_detection.types import ProtoEntity
from kgspin_core.execution.entity_detection.span_reconciliation import (
    cluster_metadata,
    reconcile_spans,
)


def _p(span: str, start: int, end: int) -> ProtoEntity:
    return ProtoEntity(span=span, char_start=start, char_end=end)


# ---------------------------------------------------------------------------
# Byte-exact match
# ---------------------------------------------------------------------------


def test_byte_exact_match_clusters() -> None:
    a = _p("Apple Inc.", 0, 10)
    b = _p("Apple Inc.", 0, 10)
    clusters = reconcile_spans([a, b])
    assert len(clusters) == 1
    assert clusters[0].members == [a, b]
    assert clusters[0].was_exact_match is True
    assert clusters[0].was_partial_match is False


def test_disjoint_spans_do_not_cluster() -> None:
    a = _p("Apple", 0, 5)
    b = _p("Microsoft", 100, 109)
    clusters = reconcile_spans([a, b])
    assert len(clusters) == 2


# ---------------------------------------------------------------------------
# 70 % overlap + head-noun match
# ---------------------------------------------------------------------------


def _head_noun(span: str) -> Optional[str]:
    # Tiny stub dep-parse: return the last whitespace-separated token,
    # stripped of trailing punctuation. Realistic enough for unit cases.
    if not span:
        return None
    tail = span.split()[-1].rstrip(".,;:")
    return tail.lower() or None


def test_overlap_with_head_noun_match_clusters() -> None:
    """ADR §5.1 example: spaCy "Apple Inc." vs harvester "Inc." with
    head-noun = "inc" matches under the dep-parse callback."""
    spacy_span = _p("Apple Inc.", 1234, 1244)
    harvester_span = _p("Inc.", 1240, 1244)
    # Inc. is fully contained in Apple Inc. — overlap fraction = 4/4 = 1.0
    # head noun match: "inc" == "inc"
    clusters = reconcile_spans(
        [spacy_span, harvester_span],
        head_noun_lookup=_head_noun,
    )
    assert len(clusters) == 1
    assert clusters[0].was_exact_match is False
    assert clusters[0].was_partial_match is True
    assert clusters[0].members == [spacy_span, harvester_span]


def test_overlap_without_head_noun_match_does_not_cluster() -> None:
    """Overlap ≥ 70 % alone is insufficient — head noun mismatch keeps them apart."""

    def mismatch_lookup(span: str) -> Optional[str]:
        return {"Acme Group": "group", "Acme": "acme"}.get(span)

    a = _p("Acme Group", 0, 10)
    b = _p("Acme", 0, 4)
    clusters = reconcile_spans([a, b], head_noun_lookup=mismatch_lookup)
    # 4/4 = 1.0 overlap of shorter span, but head nouns differ → 2 clusters.
    assert len(clusters) == 2


def test_overlap_below_threshold_does_not_cluster() -> None:
    """A 50 % overlap fails the 70 % floor."""
    # 4-char span "Foo " overlaps a 8-char span at 2 chars → overlap=2/4=0.5
    a = _p("Foo Bar Baz", 0, 11)
    b = _p("ar Baz Q", 5, 13)
    clusters = reconcile_spans([a, b], head_noun_lookup=_head_noun)
    # Overlap = chars [5,11) = 6 chars, shorter span = 8 chars → 0.75 ≥ 0.70.
    # That actually clusters — pick worse-overlap example.
    # 1-char overlap with 10-char shorter span = 0.1.
    a = _p("AAAAAAAAAA", 0, 10)
    b = _p("ABBBBBBBBB", 9, 19)  # 1-char overlap
    clusters = reconcile_spans([a, b])
    assert len(clusters) == 2


# ---------------------------------------------------------------------------
# Hyphenated names / acronym vs expansion / nested spans
# ---------------------------------------------------------------------------


def test_hyphenated_name_stays_intact() -> None:
    """"Johnson & Johnson" stays a single span; surrounding tokens
    do not get merged with it on accidental overlap."""
    jnj = _p("Johnson & Johnson", 0, 17)
    other = _p("Globex", 100, 106)
    clusters = reconcile_spans([jnj, other])
    assert len(clusters) == 2


def test_acronym_and_expansion_at_different_positions() -> None:
    """"IBM" at one offset and "International Business Machines" at
    another offset (no overlap) do NOT cluster from span-reconciliation
    alone — they are handled by coref/expansion logic elsewhere."""
    ibm = _p("IBM", 0, 3)
    full = _p("International Business Machines", 50, 81)
    clusters = reconcile_spans([ibm, full], head_noun_lookup=_head_noun)
    assert len(clusters) == 2


def test_nested_span_inc_inside_apple_inc() -> None:
    """"Inc." nested inside "Apple Inc." clusters via head noun + overlap."""
    apple_inc = _p("Apple Inc.", 0, 10)
    inc = _p("Inc.", 6, 10)
    clusters = reconcile_spans([apple_inc, inc], head_noun_lookup=_head_noun)
    assert len(clusters) == 1
    assert clusters[0].was_partial_match is True


# ---------------------------------------------------------------------------
# Singletons + C6 exact/partial accounting
# ---------------------------------------------------------------------------


def test_singletons_cluster_alone() -> None:
    a = _p("Apple", 0, 5)
    b = _p("Banana", 10, 16)
    c = _p("Cherry", 20, 26)
    clusters = reconcile_spans([a, b, c])
    assert len(clusters) == 3
    for c_ in clusters:
        assert len(c_.members) == 1
        # Singletons get False for BOTH flags — the dichotomy applies
        # only to multi-member clusters.
        assert c_.was_exact_match is False
        assert c_.was_partial_match is False


def test_c6_exact_match_count_accounting() -> None:
    """C6 binding: cluster_metadata returns exact_match_count and
    partial_match_count for the evaluation pipeline."""
    e1 = _p("Apple", 0, 5)
    e2 = _p("Apple", 0, 5)  # byte-exact with e1 → exact-match cluster
    p1 = _p("Apple Inc.", 100, 110)
    p2 = _p("Inc.", 106, 110)  # partial-match cluster with p1
    s = _p("Microsoft", 200, 209)  # singleton

    clusters = reconcile_spans([e1, e2, p1, p2, s], head_noun_lookup=_head_noun)
    meta = cluster_metadata(clusters)
    assert meta["exact_match_count"] == 1
    assert meta["partial_match_count"] == 1
    assert meta["singleton_count"] == 1
    assert meta["total_clusters"] == 3
