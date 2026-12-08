"""Synthetic KG fixtures for graph_topology tests.

Each fixture returns a dict matching the extractor schema. All entities
are typed PERSON (an actor type from the spaCy NER fallback set) so they
survive node_filter without needing a bundle on disk. Tests pass a
fixed actor_types frozenset to avoid touching the filesystem.
"""

from __future__ import annotations

from typing import Any

import pytest

ACTOR_TYPES = frozenset({"PERSON", "ORGANIZATION", "LOCATION", "PRODUCT"})


def _ent(name: str, etype: str = "PERSON") -> dict[str, Any]:
    return {"text": name, "entity_type": etype}


def _rel(s: str, p: str, o: str, etype: str = "PERSON") -> dict[str, Any]:
    return {
        "subject": _ent(s, etype),
        "predicate": p,
        "object": _ent(o, etype),
    }


def _make_kg(n: int, edges: list[tuple[int, int]]) -> dict[str, Any]:
    return {
        "entities": [_ent(f"n{i}") for i in range(n)],
        "relationships": [_rel(f"n{a}", "rel", f"n{b}") for a, b in edges],
    }


@pytest.fixture
def actor_types() -> frozenset[str]:
    return ACTOR_TYPES


@pytest.fixture
def tiny_kg() -> dict[str, Any]:
    """5-node graph; below default min_nodes=20."""
    return _make_kg(5, [(0, 1), (1, 2), (2, 3), (3, 4)])


@pytest.fixture
def below_min_nodes_kg() -> dict[str, Any]:
    """19-node graph (min_nodes=20 boundary)."""
    return _make_kg(19, [(i, i + 1) for i in range(18)])


@pytest.fixture
def fully_connected_kg() -> dict[str, Any]:
    """K_25 — every pair connected."""
    n = 25
    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    return _make_kg(n, edges)


@pytest.fixture
def star_kg() -> dict[str, Any]:
    """S_25 — one center, 24 leaves. Center is the only articulation point."""
    return _make_kg(25, [(0, i) for i in range(1, 25)])


@pytest.fixture
def ring_kg() -> dict[str, Any]:
    """C_25 — single cycle. No articulation points."""
    n = 25
    edges = [(i, (i + 1) % n) for i in range(n)]
    return _make_kg(n, edges)


@pytest.fixture
def path_kg() -> dict[str, Any]:
    """P_25 — line. n-2 articulation points (every interior node)."""
    n = 25
    return _make_kg(n, [(i, i + 1) for i in range(n - 1)])


@pytest.fixture
def two_component_kg() -> dict[str, Any]:
    """Two K_12 cliques, disconnected. largest_cc_ratio = 12/24 = 0.5."""
    n = 24
    edges: list[tuple[int, int]] = []
    for i in range(0, 12):
        for j in range(i + 1, 12):
            edges.append((i, j))
    for i in range(12, 24):
        for j in range(i + 1, 24):
            edges.append((i, j))
    return _make_kg(n, edges)


@pytest.fixture
def bridge_heavy_kg() -> dict[str, Any]:
    """Path graph wrapped at one end — many articulation points."""
    n = 30
    edges = [(i, i + 1) for i in range(n - 1)]
    return _make_kg(n, edges)
