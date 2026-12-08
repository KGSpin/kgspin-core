"""compute_health — composite topological health for a knowledge graph.

Pure function. No I/O, no logging, no module-level mutable state. Safe
for concurrent invocation from multiple threads / FastAPI workers.
"""

from __future__ import annotations

import math
import random
from typing import Any

import networkx as nx

from .node_filter import normalize_entity_text
from .types import (
    Confidence,
    DegreeStats,
    KnowledgeGraphDict,
    TopologicalHealth,
)

# Composite-score weights — module-level so reviewers can critique
# them without reading code, and so a future ridge-regression re-fit
# is a 3-line change.
_W_CONNECTIVITY: float = 0.40
_W_COMPACTNESS: float = 0.30
_W_ROBUSTNESS: float = 0.30

# Mean-shortest-path sampling. Above 100 nodes, the exact O(n^3) APSP
# starts to get expensive on a 10k-node graph. 50 source samples is
# enough to estimate the mean to ±5% on Erdős–Rényi at p > 0.01.
_SAMPLE_THRESHOLD: int = 100
_SAMPLE_K: int = 50
_SAMPLE_SEED: int = 42

# Bridges only become structurally meaningful
# once they exceed ~30% of nodes. Below that, normalize linearly; above,
# saturate at 1.0.
_BRIDGE_DENSITY_CAP: float = 0.3


def _build_graph(
    kg: KnowledgeGraphDict,
    actor_types: frozenset[str],
) -> nx.Graph:
    """Build an undirected nx.Graph from the extractor dict.

    Skips entities whose type is not in actor_types, entities missing
    entity_type or text, and relationships whose endpoints did not
    survive filtering or are missing fields. Never raises on malformed
    input — callers control validation upstream.
    """
    g: nx.Graph = nx.Graph()
    nodes: set[tuple[str, str]] = set()
    for ent in kg.get("entities", []) or []:
        etype = ent.get("entity_type")
        text = ent.get("text")
        if not etype or not text or etype not in actor_types:
            continue
        node_id = (etype, normalize_entity_text(text))
        nodes.add(node_id)
    g.add_nodes_from(nodes)

    for rel in kg.get("relationships", []) or []:
        subj = rel.get("subject") or {}
        obj = rel.get("object") or {}
        predicate = rel.get("predicate")
        s_etype = subj.get("entity_type")
        s_text = subj.get("text")
        o_etype = obj.get("entity_type")
        o_text = obj.get("text")
        if not (s_etype and s_text and o_etype and o_text and predicate):
            continue
        s_id = (s_etype, normalize_entity_text(s_text))
        o_id = (o_etype, normalize_entity_text(o_text))
        if s_id not in nodes or o_id not in nodes:
            continue
        if s_id == o_id:
            # Self-loops contribute nothing structural; skip.
            continue
        g.add_edge(s_id, o_id, predicate=predicate)
    return g


def _mean_shortest_path(largest_cc_subgraph: nx.Graph) -> float:
    n = largest_cc_subgraph.number_of_nodes()
    if n <= 1:
        return 0.0
    if n <= _SAMPLE_THRESHOLD:
        return float(nx.average_shortest_path_length(largest_cc_subgraph))
    rng = random.Random(_SAMPLE_SEED)
    nodes = list(largest_cc_subgraph.nodes())
    sources = rng.sample(nodes, min(_SAMPLE_K, n))
    total_len = 0.0
    total_pairs = 0
    for src in sources:
        lengths = nx.single_source_shortest_path_length(largest_cc_subgraph, src)
        # Exclude self (distance 0) from the average.
        for tgt, d in lengths.items():
            if tgt == src:
                continue
            total_len += d
            total_pairs += 1
    if total_pairs == 0:
        return 0.0
    return total_len / total_pairs


def _path_norm(mspl: float, n: int) -> float:
    """Normalize mean shortest path against log2(n) baseline.

    A graph with mean path ~= log2(n) (small-world baseline) scores 1.0;
    2 * log2(n) scores 0.0; below log2(n) saturates at 1.0.
    """
    if n <= 1:
        return 1.0
    baseline = math.log2(n)
    if baseline <= 0:
        return 1.0
    raw = 1.0 - (mspl - baseline) / baseline
    return max(0.0, min(1.0, raw))


def _degree_stats(g: nx.Graph) -> DegreeStats:
    degrees = [d for _, d in g.degree()]
    if not degrees:
        return DegreeStats(mean=0.0, p50=0.0, p95=0.0)
    degrees_sorted = sorted(degrees)
    n = len(degrees_sorted)
    mean = sum(degrees_sorted) / n
    p50 = float(degrees_sorted[n // 2])
    # p95 index — clamp to last element for tiny lists.
    p95_idx = max(0, min(n - 1, int(round(0.95 * (n - 1)))))
    p95 = float(degrees_sorted[p95_idx])
    return DegreeStats(mean=mean, p50=p50, p95=p95)


def _empty_result(reason: str = "") -> TopologicalHealth:
    return TopologicalHealth(
        node_count=0,
        edge_count=0,
        largest_cc_size=0,
        largest_cc_ratio=0.0,
        articulation_points=0,
        bridge_density=0.0,
        bridge_density_norm=0.0,
        mean_shortest_path_len=0.0,
        mean_shortest_path_norm=0.0,
        degree_stats=DegreeStats(mean=0.0, p50=0.0, p95=0.0),
        health_score=0.0,
        confidence="LOW",
        reason=reason,
    )


def compute_health(
    kg: KnowledgeGraphDict | dict[str, Any],
    *,
    actor_types: frozenset[str],
    min_nodes: int = 20,
) -> TopologicalHealth:
    """Compute the composite topological health of a knowledge graph.

    Args:
        kg: Extractor output dict with ``entities`` and ``relationships``
            keys (both optional). Malformed entries are skipped silently.
        min_nodes: Below this node count the score is forced to 0.0 with
            confidence='LOW'. Bridge density on tiny graphs is noise.
        actor_types: The node types that count — the run's artifact's declared types
            (``node_filter.actor_types_from_artifact``). Required (rule 7: no type name in code, no disk scan).

    Returns:
        ``TopologicalHealth`` with raw metrics, composite score, and a
        confidence flag.

    Never raises on degenerate input: empty or malformed graphs return a
    well-formed ``TopologicalHealth`` with score 0.0.
    """
    if not actor_types:
        raise ValueError("compute_health: actor_types is required and non-empty "
                         "(node_filter.actor_types_from_artifact(compiled))")

    g = _build_graph(kg, actor_types)
    node_count = g.number_of_nodes()
    edge_count = g.number_of_edges()

    if node_count == 0:
        return _empty_result(reason="empty graph")

    if node_count < min_nodes:
        result = _empty_result(reason=f"below min_nodes={min_nodes}")
        # Preserve the raw counts so callers can still log them.
        return TopologicalHealth(
            node_count=node_count,
            edge_count=edge_count,
            largest_cc_size=result.largest_cc_size,
            largest_cc_ratio=result.largest_cc_ratio,
            articulation_points=result.articulation_points,
            bridge_density=result.bridge_density,
            bridge_density_norm=result.bridge_density_norm,
            mean_shortest_path_len=result.mean_shortest_path_len,
            mean_shortest_path_norm=result.mean_shortest_path_norm,
            degree_stats=_degree_stats(g),
            health_score=0.0,
            confidence="LOW",
            reason=result.reason,
        )

    components = list(nx.connected_components(g))
    largest_cc = max(components, key=len) if components else set()
    largest_cc_size = len(largest_cc)
    largest_cc_ratio = largest_cc_size / node_count

    articulation_points = len(list(nx.articulation_points(g)))
    bridge_density = articulation_points / node_count
    bridge_density_norm = min(bridge_density, _BRIDGE_DENSITY_CAP) / _BRIDGE_DENSITY_CAP

    largest_cc_subgraph = g.subgraph(largest_cc)
    mspl = _mean_shortest_path(largest_cc_subgraph)
    mspl_norm = _path_norm(mspl, largest_cc_size)

    health_score = (
        _W_CONNECTIVITY * largest_cc_ratio
        + _W_COMPACTNESS * mspl_norm
        + _W_ROBUSTNESS * (1.0 - bridge_density_norm)
    )
    health_score = max(0.0, min(1.0, health_score))

    confidence: Confidence
    if largest_cc_ratio >= 0.5:
        confidence = "HIGH"
    else:
        confidence = "MEDIUM"

    return TopologicalHealth(
        node_count=node_count,
        edge_count=edge_count,
        largest_cc_size=largest_cc_size,
        largest_cc_ratio=largest_cc_ratio,
        articulation_points=articulation_points,
        bridge_density=bridge_density,
        bridge_density_norm=bridge_density_norm,
        mean_shortest_path_len=mspl,
        mean_shortest_path_norm=mspl_norm,
        degree_stats=_degree_stats(g),
        health_score=health_score,
        confidence=confidence,
        reason="",
    )
