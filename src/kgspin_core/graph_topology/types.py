"""Public types for graph_topology."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, TypedDict


class KnowledgeGraphDict(TypedDict, total=False):
    """Shape of the extractor output consumed by compute_health.

    Matches the existing dict produced by the extraction pipeline. A typed
    dataclass replacement is tracked separately; we use TypedDict here
    so existing pipelines can pipe their output in unchanged.
    """

    entities: list[dict[str, Any]]
    relationships: list[dict[str, Any]]


Confidence = Literal["LOW", "MEDIUM", "HIGH"]


@dataclass(frozen=True, slots=True)
class DegreeStats:
    """Degree distribution summary."""

    mean: float
    p50: float
    p95: float


@dataclass(frozen=True, slots=True)
class TopologicalHealth:
    """Result of compute_health.

    All raw metrics are exposed alongside the composite score so downstream
    code can re-weight without recomputing. The design notes document the weights
    and confidence-flag thresholds.
    """

    node_count: int
    edge_count: int
    largest_cc_size: int
    largest_cc_ratio: float
    articulation_points: int
    bridge_density: float
    bridge_density_norm: float
    mean_shortest_path_len: float
    mean_shortest_path_norm: float
    degree_stats: DegreeStats
    health_score: float
    confidence: Confidence
    reason: str = ""
