"""Offline shadow-replay diff.

Promotion of the harness into reusable
infrastructure. Given a cached ``ExtractionResult`` (the ``kg`` field of
the JSON cache files of an earlier run) and a candidate
bundle mutation, compute a structured diff (Entity Jaccard, Relationship
Jaccard, predicate-set added/removed).

The mutation surface is intentionally *subtractive* — these operators
filter the baseline graph rather than re-running extraction with a
mutated bundle. The Phase A validation experiment established that the
subtractive simulation is a **lower bound** on the diff a full
re-extraction would produce (re-extraction with a mutated bundle can
only add perturbation surface, not subtract). This makes the diff metric
suitable as a tuning mutation-acceptance gate even before Phase B's full
shadow channel is wired.

Public API
----------
- :class:`BundleMutation` — frozen dataclass describing one mutation.
- :class:`ReplayResult`  — frozen dataclass with the diff metrics.
- :func:`load_cache`     — read a kgspin extraction cache file.
- :func:`apply_mutation` — apply a mutation to a baseline graph dict.
- :func:`compute_diff`   — compute :class:`ReplayResult` from two graphs.
- :func:`replay_extraction` — one-shot ``cache_path + mutation -> result``.

Phase B (live-traffic mirror + sanitization + Grafana) is OUT of scope.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Tuple
import json


_DEFAULT_CROSSED_THRESHOLD = 0.05


@dataclass(frozen=True)
class BundleMutation:
    """One subtractive mutation operator.

    Operators:

    - ``drop_entity_type`` — params: ``{"entity_type": str}``. Drops all
      entities of that type and any relationships referencing them.
    - ``raise_entity_confidence_floor`` — params: ``{"delta": float}``.
      Drops entities whose confidence is below ``min(conf) + delta``.
    - ``raise_relationship_confidence_floor`` — params:
      ``{"threshold": float}``. Drops relationships with confidence in
      ``[old_floor, threshold)``.
    - ``drop_extraction_method`` — params: ``{"method": str}``. Drops
      relationships whose subject extraction_method matches.
    - ``drop_last_relationship`` — params: ``{}``. Drops the last
      relationship in list order (the validation harness's M3 proxy for
      "add new relationship anchor keyword", since that mutation cannot
      be additively simulated).
    """

    op: str
    params: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ReplayResult:
    """Structured diff between a baseline graph and a mutated graph."""

    baseline_entity_count: int
    baseline_relationship_count: int
    mutated_entity_count: int
    mutated_relationship_count: int
    entity_jaccard: float
    relationship_jaccard: float
    union_jaccard: float
    predicates_removed: Tuple[str, ...]
    predicates_added: Tuple[str, ...]
    crossed_threshold: bool

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["predicates_removed"] = list(self.predicates_removed)
        d["predicates_added"] = list(self.predicates_added)
        return d


def _norm_text(node: Dict[str, Any]) -> str:
    return (node.get("normalized_text") or node.get("text") or "").lower()


def _entity_key(e: Dict[str, Any]) -> Tuple[str, str]:
    return (_norm_text(e), e.get("entity_type", ""))


def _relationship_key(r: Dict[str, Any]) -> Tuple[str, str, str, str]:
    s = r.get("subject") or {}
    o = r.get("object") or {}
    return (_norm_text(s), r.get("predicate", ""), _norm_text(o), "R")


def _entity_set(kg: Dict[str, Any]) -> FrozenSet[Tuple[str, str]]:
    return frozenset(_entity_key(e) for e in (kg.get("entities") or []))


def _relationship_set(kg: Dict[str, Any]) -> FrozenSet[Tuple[str, str, str, str]]:
    return frozenset(_relationship_key(r) for r in (kg.get("relationships") or []))


def _jaccard_distance(a: FrozenSet, b: FrozenSet) -> float:
    union = a | b
    return 0.0 if not union else 1.0 - len(a & b) / len(union)


def _predicate_multiset(kg: Dict[str, Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for r in kg.get("relationships") or []:
        p = r.get("predicate", "")
        counts[p] = counts.get(p, 0) + 1
    return counts


def load_cache(cache_path: Path) -> Dict[str, Any]:
    """Read a kgspin extraction cache file and return its ``kg`` dict.

    Tolerates two on-disk shapes: a wrapper with a ``kg`` field (the
    standard cached-run shape) or a bare graph dict.
    """
    data = json.loads(Path(cache_path).read_text())
    return data["kg"] if isinstance(data, dict) and "kg" in data else data


def apply_mutation(kg: Dict[str, Any], mutation: BundleMutation) -> Dict[str, Any]:
    """Apply a :class:`BundleMutation` to ``kg`` and return a new graph.

    Pure function — does not mutate ``kg`` in place.
    """
    entities: List[Dict[str, Any]] = list(kg.get("entities") or [])
    relationships: List[Dict[str, Any]] = list(kg.get("relationships") or [])
    op, p = mutation.op, mutation.params

    if op == "drop_entity_type":
        target = p["entity_type"]
        entities = [e for e in entities if e.get("entity_type") != target]
        relationships = [
            r for r in relationships
            if (r.get("subject") or {}).get("entity_type") != target
            and (r.get("object") or {}).get("entity_type") != target
        ]
    elif op == "raise_entity_confidence_floor":
        if entities:
            floor = min(e.get("confidence", 1.0) for e in entities) + float(p["delta"])
            entities = [e for e in entities if e.get("confidence", 1.0) >= floor]
    elif op == "raise_relationship_confidence_floor":
        threshold = float(p["threshold"])
        old_floor = float(p.get("old_floor", 0.0))
        relationships = [
            r for r in relationships
            if not (old_floor <= r.get("confidence", 1.0) < threshold)
        ]
    elif op == "drop_extraction_method":
        method = p["method"]
        relationships = [
            r for r in relationships
            if (r.get("subject") or {}).get("extraction_method") != method
        ]
    elif op == "drop_last_relationship":
        relationships = relationships[:-1]
    else:
        raise ValueError(f"unknown mutation op: {op!r}")

    return {"entities": entities, "relationships": relationships}


def compute_diff(
    baseline: Dict[str, Any],
    mutated: Dict[str, Any],
    threshold: float = _DEFAULT_CROSSED_THRESHOLD,
) -> ReplayResult:
    """Compute a :class:`ReplayResult` between two KG dicts."""
    be, me = _entity_set(baseline), _entity_set(mutated)
    br, mr = _relationship_set(baseline), _relationship_set(mutated)
    ent_j = _jaccard_distance(be, me)
    rel_j = _jaccard_distance(br, mr)
    union_j = _jaccard_distance(be | br, me | mr)
    bp, mp = _predicate_multiset(baseline), _predicate_multiset(mutated)
    removed = tuple(sorted(k for k in bp if bp[k] > mp.get(k, 0)))
    added = tuple(sorted(k for k in mp if mp[k] > bp.get(k, 0)))
    return ReplayResult(
        baseline_entity_count=len(baseline.get("entities") or []),
        baseline_relationship_count=len(baseline.get("relationships") or []),
        mutated_entity_count=len(mutated.get("entities") or []),
        mutated_relationship_count=len(mutated.get("relationships") or []),
        entity_jaccard=round(ent_j, 6),
        relationship_jaccard=round(rel_j, 6),
        union_jaccard=round(union_j, 6),
        predicates_removed=removed,
        predicates_added=added,
        crossed_threshold=union_j >= threshold,
    )


def replay_extraction(
    cache_path: Path,
    mutation: BundleMutation,
    threshold: float = _DEFAULT_CROSSED_THRESHOLD,
) -> ReplayResult:
    """Load a cache, apply ``mutation``, return the diff."""
    baseline = load_cache(cache_path)
    mutated = apply_mutation(baseline, mutation)
    return compute_diff(baseline, mutated, threshold=threshold)
