"""Smoke tests for the public type surface."""

from __future__ import annotations

import dataclasses

from kgspin_core.graph_topology import (
    DegreeStats,
    KnowledgeGraphDict,
    TopologicalHealth,
)


def test_topological_health_is_frozen_dataclass() -> None:
    fields = {f.name for f in dataclasses.fields(TopologicalHealth)}
    expected = {
        "node_count",
        "edge_count",
        "largest_cc_size",
        "largest_cc_ratio",
        "articulation_points",
        "bridge_density",
        "bridge_density_norm",
        "mean_shortest_path_len",
        "mean_shortest_path_norm",
        "degree_stats",
        "health_score",
        "confidence",
        "reason",
    }
    assert fields == expected


def test_topological_health_immutable() -> None:
    h = TopologicalHealth(
        node_count=0,
        edge_count=0,
        largest_cc_size=0,
        largest_cc_ratio=0.0,
        articulation_points=0,
        bridge_density=0.0,
        bridge_density_norm=0.0,
        mean_shortest_path_len=0.0,
        mean_shortest_path_norm=0.0,
        degree_stats=DegreeStats(0.0, 0.0, 0.0),
        health_score=0.0,
        confidence="LOW",
    )
    try:
        h.health_score = 1.0  # type: ignore[misc]
    except (AttributeError, dataclasses.FrozenInstanceError):
        return
    raise AssertionError("TopologicalHealth should be frozen")


def test_typed_dict_round_trip() -> None:
    """KnowledgeGraphDict accepts the existing extractor shape unchanged."""
    kg: KnowledgeGraphDict = {
        "entities": [{"text": "A", "entity_type": "PERSON"}],
        "relationships": [],
    }
    assert kg["entities"][0]["text"] == "A"
