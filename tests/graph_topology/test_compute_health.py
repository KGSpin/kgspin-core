"""Topology tests for compute_health on known graph shapes."""

from __future__ import annotations

import math
import time
from typing import Any

import pytest

from kgspin_core.graph_topology import compute_health, TopologicalHealth
from kgspin_core.graph_topology.compute_health import (
    _W_COMPACTNESS,
    _W_CONNECTIVITY,
    _W_ROBUSTNESS,
)


# -----------------------------------------------------------------------------
# Degenerate / boundary
# -----------------------------------------------------------------------------


def test_empty_kg_returns_low(actor_types: frozenset[str]) -> None:
    r = compute_health({"entities": [], "relationships": []}, actor_types=actor_types)
    assert r.node_count == 0
    assert r.health_score == 0.0
    assert r.confidence == "LOW"
    assert "empty" in r.reason.lower()


def test_missing_keys_no_crash(actor_types: frozenset[str]) -> None:
    """Both top-level keys missing must be treated as empty."""
    r = compute_health({}, actor_types=actor_types)
    assert r.node_count == 0
    assert r.confidence == "LOW"


def test_below_min_nodes(
    below_min_nodes_kg: dict[str, Any], actor_types: frozenset[str]
) -> None:
    r = compute_health(below_min_nodes_kg, actor_types=actor_types)
    assert r.node_count == 19
    assert r.health_score == 0.0
    assert r.confidence == "LOW"
    assert "min_nodes" in r.reason


def test_min_nodes_override(tiny_kg: dict[str, Any], actor_types: frozenset[str]) -> None:
    """Lowering min_nodes lets a small graph score normally."""
    r = compute_health(tiny_kg, min_nodes=3, actor_types=actor_types)
    assert r.confidence != "LOW" or r.node_count >= 3
    assert 0.0 <= r.health_score <= 1.0


# -----------------------------------------------------------------------------
# Known topologies
# -----------------------------------------------------------------------------


def test_fully_connected(
    fully_connected_kg: dict[str, Any], actor_types: frozenset[str]
) -> None:
    r = compute_health(fully_connected_kg, actor_types=actor_types)
    assert r.node_count == 25
    assert r.largest_cc_ratio == 1.0
    assert r.articulation_points == 0
    assert r.bridge_density_norm == 0.0
    assert r.mean_shortest_path_len == pytest.approx(1.0)
    assert r.confidence == "HIGH"
    assert r.health_score > 0.9


def test_star_graph(star_kg: dict[str, Any], actor_types: frozenset[str]) -> None:
    r = compute_health(star_kg, actor_types=actor_types)
    assert r.node_count == 25
    assert r.largest_cc_ratio == 1.0
    assert r.articulation_points == 1  # only the center
    # Bridge density 1/25 = 0.04 -> norm 0.04/0.3 ≈ 0.133
    assert r.bridge_density == pytest.approx(1 / 25)
    assert r.confidence == "HIGH"
    assert r.health_score > 0.7


def test_ring_graph(ring_kg: dict[str, Any], actor_types: frozenset[str]) -> None:
    r = compute_health(ring_kg, actor_types=actor_types)
    assert r.largest_cc_ratio == 1.0
    assert r.articulation_points == 0
    assert r.bridge_density_norm == 0.0
    # Mean shortest path of C_n ≈ n/4 = ~6.25 for n=25, much larger than log2(25)≈4.64
    assert r.mean_shortest_path_len > 4.0
    assert r.confidence == "HIGH"


def test_path_graph_robustness_penalty(
    path_kg: dict[str, Any], actor_types: frozenset[str]
) -> None:
    r = compute_health(path_kg, actor_types=actor_types)
    assert r.node_count == 25
    assert r.largest_cc_ratio == 1.0
    # P_n has n-2 articulation points; bridge_density = 23/25 = 0.92, norm saturates at 1.0.
    assert r.articulation_points == 23
    assert r.bridge_density_norm == 1.0
    # Robustness contribution = _W_ROBUSTNESS * (1-1) = 0; max possible ≈ 0.4 + 0.3 = 0.7
    assert r.health_score < 0.7


def test_two_components(
    two_component_kg: dict[str, Any],
    fully_connected_kg: dict[str, Any],
    actor_types: frozenset[str],
) -> None:
    """Two K_12 cliques get full credit on compactness/robustness but
    only half credit on connectivity — must score strictly lower than a
    single K_25 with the same node count class."""
    split = compute_health(two_component_kg, actor_types=actor_types)
    whole = compute_health(fully_connected_kg, actor_types=actor_types)
    assert split.node_count == 24
    assert split.largest_cc_size == 12
    assert split.largest_cc_ratio == pytest.approx(0.5)
    assert split.confidence == "HIGH"  # exactly at threshold (>= 0.5)
    # Connectivity contribution = 0.4 * 0.5 = 0.2; both cliques contribute
    # 1.0 to compactness (mspl=1) and 1.0 to robustness (no AP).
    assert split.health_score == pytest.approx(0.8)
    # Splitting strictly hurts vs. one connected piece.
    assert split.health_score < whole.health_score


def test_filter_drops_value_typed_entities(actor_types: frozenset[str]) -> None:
    """Entities of type MONEY/DATE are filtered; relationships pointing
    at them are dropped, even if both endpoints are dicts."""
    kg = {
        "entities": [
            {"text": f"p{i}", "entity_type": "PERSON"} for i in range(20)
        ] + [
            {"text": "$1B", "entity_type": "MONEY"},
            {"text": "2026", "entity_type": "DATE"},
        ],
        "relationships": [
            {
                "subject": {"text": "p0", "entity_type": "PERSON"},
                "predicate": "paid",
                "object": {"text": "$1B", "entity_type": "MONEY"},  # filtered
            },
            {
                "subject": {"text": "p0", "entity_type": "PERSON"},
                "predicate": "knows",
                "object": {"text": "p1", "entity_type": "PERSON"},  # kept
            },
        ],
    }
    r = compute_health(kg, actor_types=actor_types)
    assert r.node_count == 20  # not 22
    assert r.edge_count == 1


# -----------------------------------------------------------------------------
# Determinism
# -----------------------------------------------------------------------------


def test_determinism_on_random_graph(actor_types: frozenset[str]) -> None:
    """Two calls on the same input must produce byte-identical TopologicalHealth."""
    import random as _r

    rng = _r.Random(123)
    n = 500
    entities = [{"text": f"n{i}", "entity_type": "PERSON"} for i in range(n)]
    edges_set = set()
    while len(edges_set) < 2000:
        a, b = rng.randrange(n), rng.randrange(n)
        if a != b:
            edges_set.add((min(a, b), max(a, b)))
    relationships = [
        {
            "subject": {"text": f"n{a}", "entity_type": "PERSON"},
            "predicate": "rel",
            "object": {"text": f"n{b}", "entity_type": "PERSON"},
        }
        for a, b in edges_set
    ]
    kg = {"entities": entities, "relationships": relationships}
    r1 = compute_health(kg, actor_types=actor_types)
    r2 = compute_health(kg, actor_types=actor_types)
    assert r1 == r2


# -----------------------------------------------------------------------------
# Malformed input resilience (VP-Eng Missing Item 2)
# -----------------------------------------------------------------------------


def test_entity_missing_entity_type_skipped(actor_types: frozenset[str]) -> None:
    kg = {
        "entities": [{"text": "A"}, {"text": "B", "entity_type": "PERSON"}],
        "relationships": [],
    }
    r = compute_health(kg, min_nodes=1, actor_types=actor_types)
    assert r.node_count == 1


def test_entity_missing_text_skipped(actor_types: frozenset[str]) -> None:
    kg = {
        "entities": [
            {"entity_type": "PERSON"},
            {"text": "B", "entity_type": "PERSON"},
        ],
        "relationships": [],
    }
    r = compute_health(kg, min_nodes=1, actor_types=actor_types)
    assert r.node_count == 1


def test_relationship_missing_object_skipped(actor_types: frozenset[str]) -> None:
    kg = {
        "entities": [
            {"text": "A", "entity_type": "PERSON"},
            {"text": "B", "entity_type": "PERSON"},
        ],
        "relationships": [
            {"subject": {"text": "A", "entity_type": "PERSON"}, "predicate": "p"},
        ],
    }
    r = compute_health(kg, min_nodes=1, actor_types=actor_types)
    assert r.node_count == 2
    assert r.edge_count == 0


def test_relationship_missing_predicate_skipped(actor_types: frozenset[str]) -> None:
    kg = {
        "entities": [
            {"text": "A", "entity_type": "PERSON"},
            {"text": "B", "entity_type": "PERSON"},
        ],
        "relationships": [
            {
                "subject": {"text": "A", "entity_type": "PERSON"},
                "object": {"text": "B", "entity_type": "PERSON"},
            }
        ],
    }
    r = compute_health(kg, min_nodes=1, actor_types=actor_types)
    assert r.edge_count == 0


# -----------------------------------------------------------------------------
# Score-formula sanity
# -----------------------------------------------------------------------------


def test_weights_sum_to_one() -> None:
    assert math.isclose(_W_CONNECTIVITY + _W_COMPACTNESS + _W_ROBUSTNESS, 1.0)


def test_health_score_bounded(
    fully_connected_kg: dict[str, Any],
    star_kg: dict[str, Any],
    ring_kg: dict[str, Any],
    path_kg: dict[str, Any],
    two_component_kg: dict[str, Any],
    actor_types: frozenset[str],
) -> None:
    """Score must be in [0, 1] for all known topologies."""
    for kg in [
        fully_connected_kg,
        star_kg,
        ring_kg,
        path_kg,
        two_component_kg,
    ]:
        r = compute_health(kg, actor_types=actor_types)
        assert 0.0 <= r.health_score <= 1.0


# -----------------------------------------------------------------------------
# Performance budget
# -----------------------------------------------------------------------------


def _sparse_kg(n: int) -> dict[str, Any]:
    """A random sparse graph: n PERSON nodes, about 3n edges, mostly connected."""
    import random as _r

    rng = _r.Random(7)
    entities = [{"text": f"n{i}", "entity_type": "PERSON"} for i in range(n)]
    relationships = []
    for _ in range(n * 3):
        a, b = rng.randrange(n), rng.randrange(n)
        if a == b:
            continue
        relationships.append(
            {
                "subject": {"text": f"n{a}", "entity_type": "PERSON"},
                "predicate": "rel",
                "object": {"text": f"n{b}", "entity_type": "PERSON"},
            }
        )
    return {"entities": entities, "relationships": relationships}


def _best_cpu_seconds(kg: dict[str, Any], actor_types: frozenset[str], repeats: int) -> float:
    """The fastest of ``repeats`` runs, in CPU seconds of this process (not wall-clock)."""
    best = math.inf
    for _ in range(repeats):
        t0 = time.process_time()
        r = compute_health(kg, actor_types=actor_types)
        best = min(best, time.process_time() - t0)
        assert isinstance(r, TopologicalHealth)
        assert r.node_count == len(kg["entities"])
    return best


def test_cost_scales_near_linearly_up_to_10k_nodes(actor_types: frozenset[str]) -> None:
    """compute_health on a sparse graph stays near-linear in the node count, up to 10k nodes.

    The test guards against a complexity regression (for example the mean shortest path computed from every
    node instead of a fixed sample), not against a slow machine: it times the same computation at n and 8n in
    this process and bounds the ratio. Linear cost gives 8; the measured ratio is about 11 to 15 (cache effects
    on the larger graph); a step whose quadratic cost dominates gives up to 64. The bound, 32, sits between the
    two. A small quadratic term that does not yet dominate at 10k nodes can pass. The small run's time has a
    floor, so a very fast machine cannot turn timer noise into a large ratio.
    """
    small_n, large_n = 1_250, 10_000
    small = _best_cpu_seconds(_sparse_kg(small_n), actor_types, repeats=3)
    large = _best_cpu_seconds(_sparse_kg(large_n), actor_types, repeats=2)
    ratio = large / max(small, 0.05)
    assert ratio < 32, (
        f"compute_health cost grew {ratio:.1f}x from {small_n} to {large_n} nodes "
        f"({small:.3f}s to {large:.3f}s CPU); linear is 8x, quadratic 64x"
    )
