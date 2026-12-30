"""Span-attributed votes — the typing half of positional identity.

Identity is POSITIONAL: overlapping mentions are one cluster, and a
cluster is one object (decomposed to a name core).
It also POOLED every vote in the cluster onto that object — so a vote cast on
the compound "<Maker> <Product>" typed the product, and a vote cast on a nested
"<Maker>" typed the container. Identity by cluster is right; typing by cluster
is not.

THE INVARIANT (an engine rule, not a tunable): a detector vote counts toward an
object only when the span it was CAST ON is that object's own span at that
occurrence, or one of its VARIANT spans. Two spans are variants of one name when
they decompose (``_name_core.decompose``, DECLARED decorations only) to the SAME
name-core span — "Dr. X" / "X, CEO" / "X" are one interval for
typing; "NVIDIA H100" / "H100" and "NMS" / "NMS Vela" are not. Positions only:
no type names, no word lists.

A vote on a span that is NOT a variant of the object it would pool onto is
EXCLUDED with a reason:

* ``span_mismatch`` — a vote on a sub-span (it does not flow UP to the
  container) or on a longer / partially overlapping span (it does not flow
  DOWN);
An excluded vote is KEPT with the span it was cast on (:attr:`AttributionBook.held`):
a vote on a part of a compound name is that part's own evidence when its readings
are judged (``execution/_name_readings``).

Complexity: a vote is PLACED on the mention it overlaps through the positional
interval index (``MentionIndex.overlapping``: bisect, ``O(log n + k)``); the
attribution test on the placed pair is ``O(len(surface))`` (one decomposition
of each side). There is no pairwise scan over mentions.

Pure, stdlib only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

#: ledger mechanism + reason codes (one place, so a reader cannot drift)
VOTE_ATTRIBUTION = "vote_attribution"
COUNTED = "counted"
SPAN_MISMATCH = "span_mismatch"
REASONS = (SPAN_MISMATCH,)

Span = Tuple[int, int]


class CastVote(tuple):
    """A detector vote ``(family, type_name, score, extra)`` that remembers the
    document span it was cast on. Unpacks and indexes exactly like the plain
    4-tuple every reader of the vote pools already takes."""

    cast_span: Optional[Span] = None


def cast_vote(family: str, type_name: str, score: float, extra: Mapping[str, Any],
              cast_span: Optional[Sequence[int]]) -> CastVote:
    v = CastVote((family, type_name, score, extra))
    v.cast_span = (int(cast_span[0]), int(cast_span[1])) if cast_span else None
    return v


def span_of(vote: Any) -> Optional[Span]:
    return getattr(vote, "cast_span", None)


def core_span(surface: str, span: Sequence[int], decl: Any) -> Span:
    """The document span of ``surface``'s NAME CORE, ``surface`` written at ``span``.

    No declared decorations (``decl`` None) → the span itself."""
    a, b = int(span[0]), int(span[1])
    if decl is None or not surface:
        return (a, b)
    from kgspin_core.execution._name_core import decompose
    nc = decompose(surface, decl)
    if nc.end <= nc.start:
        return (a, b)
    return (a + nc.start, a + nc.end)


def is_variant(vote_span: Sequence[int], vote_surface: str,
               target_span: Sequence[int], target_surface: str, decl: Any) -> bool:
    """Is a vote cast on ``vote_span`` a vote on the name written at ``target_span``?
    The same span, or the same name-core span (declared decorations only)."""
    if tuple(vote_span) == tuple(target_span):
        return True
    return core_span(vote_surface, vote_span, decl) == core_span(target_surface, target_span, decl)


class AttributionBook:
    """Per-object record of the votes that counted and the ones excluded.

    Keyed by the caller's object key; the caller emits one ``vote_attribution``
    event per object from :meth:`entry`."""

    def __init__(self) -> None:
        self._excluded: Dict[Any, List[Dict[str, Any]]] = {}
        #: every excluded vote that knows its span, as ``(vote, the surface it was cast on)``
        self.held: List[Tuple[Any, str]] = []
        self.totals: Dict[str, int] = {COUNTED: 0, SPAN_MISMATCH: 0}
        self.by_type: Dict[str, Dict[str, int]] = {}

    def _tally(self, reason: str, type_name: str) -> None:
        self.totals[reason] = self.totals.get(reason, 0) + 1
        row = self.by_type.setdefault(str(type_name), {COUNTED: 0, SPAN_MISMATCH: 0})
        row[reason] = row.get(reason, 0) + 1

    def counted(self, type_name: str, n: int = 1) -> None:
        """Tally a COUNTED span vote. Called once per counted MARKER when the
        object's markers are written (never at placement, so no vote is
        tallied twice); placement calls :meth:`placed` instead."""
        for _ in range(n):
            self._tally(COUNTED, type_name)

    def placed(self, type_name: str) -> None:
        """A vote kept at placement (it will be tallied as a marker)."""

    def exclude(self, key: Any, vote: Any, reason: str, *, surface: str = "") -> None:
        family, type_name, score = vote[0], vote[1], vote[2]
        rec = {"family": family, "type": type_name, "raw_score": round(float(score), 6),
               "cast_span": list(span_of(vote)) if span_of(vote) else None,
               "cast_surface": surface, "reason": reason}
        if span_of(vote):
            self.held.append((vote, surface))
        self._excluded.setdefault(key, []).append(rec)
        self._tally(reason, type_name)

    def excluded(self, key: Any) -> List[Dict[str, Any]]:
        return list(self._excluded.get(key, ()))

    def touched(self, key: Any) -> bool:
        return key in self._excluded

    def entry(self, key: Any, markers: Sequence[Any]) -> Dict[str, Any]:
        """The ``vote_attribution`` inputs for one object: every counted span
        vote by marker id, and every excluded vote with its reason."""
        counted = [m for m in markers if getattr(m, "cast_span", None) is not None]
        excl = self.excluded(key)
        reasons: Dict[str, int] = {}
        for e in excl:
            reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
        return {"counted": len(counted),
                "counted_marker_ids": [m.marker_id for m in counted],
                "excluded": len(excl), "excluded_by_reason": dict(sorted(reasons.items())),
                "excluded_votes": excl}
