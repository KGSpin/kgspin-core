"""Span reconciliation.

``reconcile_spans`` clusters proto-entities that refer to the same
underlying entity. The algorithm (per ADR §5.1):

1. Two proto-entities co-cluster when their ``(char_start, char_end)``
   ranges overlap by **at least 70 %** of the shorter span's length AND
   their head noun matches (when a dep-parse callback is supplied) OR
   their ranges match byte-exactly.
2. Singletons (no overlap with any other proto) cluster alone.

**C6 binding:** every returned cluster carries ``was_exact_match`` and
``was_partial_match`` flags so the evaluation pipeline can track
exact-vs-partial reconciliation drift over time. The evaluator reads
these via ``cluster_metadata(clusters)``; the per-cluster bookkeeping
is also surfaced as parallel lists when the caller wants flat metrics.

The dep-parse callback is optional in Phase A — Phase B/C will wire in
the real spaCy dep-parse object. When ``None``, the head-noun check
collapses to "exact-range match" only, which is conservative (it never
merges spans that *aren't* a byte-exact match), at the cost of missing
the "Apple Inc." vs "Inc." case the harvester legitimately produces.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

from .types import ProtoEntity


@dataclass
class SpanCluster:
    """One reconciled cluster of proto-entities.

    Per C6, every cluster reports whether the members all shared the
    *byte-exact* same span (``was_exact_match=True``) or whether
    head-noun + 70 %-overlap pulled in differently-ranged members
    (``was_partial_match=True``).
    """

    members: List[ProtoEntity] = field(default_factory=list)
    was_exact_match: bool = False
    was_partial_match: bool = False


# Type alias for the optional dep-parse head-noun callback.
HeadNounLookup = Callable[[str], Optional[str]]


# Overlap floor per ADR §5.1.
_OVERLAP_FRACTION = 0.70


def _has_offsets(p: ProtoEntity) -> bool:
    """Offsets are optional.

    An offset-less proto (the fan-out spine's main-entity coreference / deictic-fallback slugs,
    which carry ``char_offset=None`` by design — no spoofed offsets) has no span to
    overlap with, so it can never co-cluster BY SPAN. It gets its own singleton cluster. That is
    the honest encoding of "this entity has no textual offset", and it preserves the pre-existing
    behaviour (the legacy span-coalescer already skipped them: ``if _slug.char_offset is None:
    continue``).
    """
    return p.char_start is not None and p.char_end is not None


def _overlap_fraction(
    a: ProtoEntity,
    b: ProtoEntity,
) -> float:
    """Return ``overlap / min(len_a, len_b)`` for two proto-entities.

    A return value of 1.0 means one span is a subset of the other or the
    spans match byte-exactly; 0.0 means disjoint. An offset-less proto is
    disjoint from everything, including another offset-less proto.
    """
    if not (_has_offsets(a) and _has_offsets(b)):
        return 0.0
    overlap_start = max(a.char_start, b.char_start)
    overlap_end = min(a.char_end, b.char_end)
    overlap = max(0, overlap_end - overlap_start)
    if overlap == 0:
        return 0.0
    len_a = a.char_end - a.char_start
    len_b = b.char_end - b.char_start
    shortest = min(len_a, len_b)
    if shortest <= 0:
        # Degenerate zero-length span. Treat as disjoint rather than
        # divide-by-zero — Phase B should never produce these but we
        # never silently corrupt the result.
        return 0.0
    return overlap / shortest


def _exact_range_match(a: ProtoEntity, b: ProtoEntity) -> bool:
    # Offset-less protos are NOT "exactly equal" to each other just because both are None —
    # two distinct entities that happen to lack offsets must not silently merge.
    if not (_has_offsets(a) and _has_offsets(b)):
        return False
    return a.char_start == b.char_start and a.char_end == b.char_end


def _head_noun_match(
    a: ProtoEntity,
    b: ProtoEntity,
    head_noun_lookup: Optional[HeadNounLookup],
) -> bool:
    """Return True if head nouns match per the dep-parse callback.

    When the callback is None, falls back to exact-range match — which
    is the conservative behaviour described in the module docstring.
    """
    if head_noun_lookup is None:
        return _exact_range_match(a, b)
    head_a = head_noun_lookup(a.span)
    head_b = head_noun_lookup(b.span)
    if head_a is None or head_b is None:
        return False
    return head_a.lower() == head_b.lower()


def _should_cluster(
    a: ProtoEntity,
    b: ProtoEntity,
    head_noun_lookup: Optional[HeadNounLookup],
) -> bool:
    """Decide whether two proto-entities belong in the same cluster.

    Per ADR §5.1: cluster if (overlap ≥ 70 % of shorter span AND
    head-noun match) OR (byte-exact range match).
    """
    if _exact_range_match(a, b):
        return True
    if _overlap_fraction(a, b) >= _OVERLAP_FRACTION and _head_noun_match(
        a, b, head_noun_lookup
    ):
        return True
    return False


def reconcile_spans(
    protos: Sequence[ProtoEntity],
    head_noun_lookup: Optional[HeadNounLookup] = None,
) -> List[SpanCluster]:
    """Cluster proto-entities that share an entity.

    Returns a list of ``SpanCluster``; each cluster's ``was_exact_match``
    flag is True iff every member shares the same ``(char_start, char_end)``
    range, and ``was_partial_match`` is True iff at least two members
    have different ranges (singleton clusters have BOTH flags False —
    the dichotomy only applies to multi-member clusters).

    Algorithm: greedy single-pass union-find. For each new proto, attach
    to the first existing cluster whose representative co-clusters with
    it; otherwise start a new cluster. This is O(n²) in the worst case
    but fine for the per-chunk / per-window scale the dispatcher hands
    in (typical chunks produce < 200 proto-entities).
    """
    clusters: List[List[ProtoEntity]] = []

    for proto in protos:
        attached = False
        for cluster in clusters:
            # Check against every existing member — using just the first
            # ("representative") member can miss merge opportunities when
            # a new proto overlaps a non-representative member.
            if any(
                _should_cluster(proto, member, head_noun_lookup)
                for member in cluster
            ):
                cluster.append(proto)
                attached = True
                break
        if not attached:
            clusters.append([proto])

    result: List[SpanCluster] = []
    for members in clusters:
        if len(members) <= 1:
            result.append(SpanCluster(members=members))
            continue
        first = members[0]
        all_exact = all(
            (m.char_start == first.char_start and m.char_end == first.char_end)
            for m in members
        )
        result.append(
            SpanCluster(
                members=members,
                was_exact_match=all_exact,
                was_partial_match=not all_exact,
            )
        )
    return result


def cluster_metadata(clusters: Sequence[SpanCluster]) -> dict:
    """C6 accounting helper — exact-vs-partial counts the evaluator reads.

    Returns ``{"exact_match_count": int, "partial_match_count": int,
    "singleton_count": int, "total_clusters": int}``. Wired directly into
    the per-cell-metrics output column the eval pipeline will track
    quarterly per ADR §5.1.
    """
    exact = sum(1 for c in clusters if c.was_exact_match)
    partial = sum(1 for c in clusters if c.was_partial_match)
    singleton = sum(1 for c in clusters if len(c.members) == 1)
    return {
        "exact_match_count": exact,
        "partial_match_count": partial,
        "singleton_count": singleton,
        "total_clusters": len(clusters),
    }


__all__ = [
    "HeadNounLookup",
    "SpanCluster",
    "cluster_metadata",
    "reconcile_spans",
]
