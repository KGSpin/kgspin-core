"""Smoke tests for the graph-aware extraction contract (PRD-060 / Wave I).

Minimal coverage — proves:
- Public types import from both `graph_aware` and the re-export on `extractor`.
- HubEntry.from_json matches the admin /registry/hubs wire shape.
- HybridUtilityGate implements the declared formula (cross-hub
  bridges always commit; enrichment caps on budget and on hub_degree).
- HubRelevanceCounter is thread-safe (smoke — increment + top_n under a
  few threads).
- Backward compat: calling an extractor with `extraction_context=None`
  doesn't touch any graph-aware machinery (covered by the broader suite
  still passing, not repeated here).

A proper test suite (12 tests per the sprint plan) is tracked as a
follow-on.
"""

from __future__ import annotations

import threading
from typing import Any

import pytest

from kgspin_core.execution.graph_aware import (
    DEFAULT_TOP_N_HUBS,
    ExtractionContext,
    HubEntry,
    HubRelevanceCounter,
    HybridUtilityGate,
    SourceRef,
    UtilityGate,
    hub_relevance_counter,
)


# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT. Each named below exercised code this sprint deleted; the rest of
# this file is untouched and still runs.
#
# Removed:
#   test_graph_aware_types_are_reexported_from_extractor
# --------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# Public surface
# ---------------------------------------------------------------------------


def test_default_top_n_hubs_is_20() -> None:
    """Per ruling 2026-04-22 + preamble contract."""
    assert DEFAULT_TOP_N_HUBS == 20




# ---------------------------------------------------------------------------
# HubEntry.from_json — admin wire contract
# ---------------------------------------------------------------------------


def test_hub_entry_from_json_matches_admin_wire_shape() -> None:
    """HubEntry.from_json parses the admin /registry/hubs row exactly."""
    payload = {
        "canonical_name": "JOHNSON & JOHNSON",
        "aliases": ["J&J", "JNJ", "Johnson and Johnson"],
        "ticker": "JNJ",
        "cik": "0000200406",
        "entity_type": "COMPANY",
        "source_bundles": ["financial-v2"],
        "domain": "financial",
    }
    hub = HubEntry.from_json(payload)
    assert hub.canonical_name == "JOHNSON & JOHNSON"
    assert hub.aliases == ("J&J", "JNJ", "Johnson and Johnson")  # tuple, not list
    # (FLEET-ADR-088 Rule 1, wave 2):
    # ``ticker`` and ``cik`` were first-class dataclass fields — two columns of
    # one regulator's identifier scheme on every consumer's hub row. They are
    # entries in a generic ``{scheme: value}`` map now, so the SAME wire row
    # parses and an identifier scheme core has never heard of parses too.
    assert hub.identifier_map == {"ticker": "JNJ", "cik": "0000200406"}
    assert hub.entity_type == "COMPANY"
    assert hub.source_bundles == ("financial-v2",)
    assert hub.domain == "financial"


def test_hub_entry_from_json_handles_null_identifiers() -> None:
    """A hub with no identifiers of a given scheme; admin still emits the keys
    as null, and a null carries no identifier (rather than an empty column)."""
    payload = {
        "canonical_name": "NCT03456076",
        "aliases": [],
        "ticker": None,
        "cik": None,
        "entity_type": "TRIAL",
        "source_bundles": ["clinical-v2"],
        "domain": "clinical",
    }
    hub = HubEntry.from_json(payload)
    assert hub.identifier_map == {}
    assert hub.entity_type == "TRIAL"


def test_hub_entry_carries_an_identifier_scheme_core_never_heard_of() -> None:
    """The point of the wave-2 change, stated as a test.

    A clinical registry keys on an NCT id and an ORCID. Under the old
    ``ticker: str | None`` / ``cik: str | None`` shape those had nowhere to go
    — the row parsed, both finance columns came back ``None``, and the
    identifiers were silently dropped.
    """
    hub = HubEntry.from_json({
        "canonical_name": "NCT03456076",
        "aliases": [],
        "nct_id": "NCT03456076",
        "orcid": "0000-0002-1825-0097",
        "entity_type": "TRIAL",
        "source_bundles": ["clinical-v2"],
        "domain": "clinical",
    })
    assert hub.identifier_map == {
        "nct_id": "NCT03456076",
        "orcid": "0000-0002-1825-0097",
    }


def test_hub_entry_is_frozen_and_hashable() -> None:
    """Frozen dataclass with tuple-valued sequence fields → hashable."""
    hub = HubEntry.from_json({
        "canonical_name": "ACME",
        "aliases": [],
        "ticker": None,
        "cik": None,
        "entity_type": "COMPANY",
        "source_bundles": [],
        "domain": "financial",
    })
    with pytest.raises(Exception):
        # Frozen — attribute assignment fails.
        hub.canonical_name = "OTHER"  # type: ignore[misc]

    # Hashable — can be in a set.
    {hub}


# ---------------------------------------------------------------------------
# HybridUtilityGate — the declared formula
# ---------------------------------------------------------------------------


def _edge(*, is_bridge: bool = False, hub_name: str | None = None) -> dict[str, Any]:
    """Minimal candidate-edge shape matching the real gate API.

    Cross-hub bridges carry both subject_hub_ref + object_hub_ref.
    Enrichment edges attach to at most one hub (subject_hub_ref only)
    — the gate's `current_hub_degree` reads from base_kg.relationships
    for that hub's canonical_name.
    """
    if is_bridge:
        return {
            "is_cross_hub_bridge": True,
            "subject_hub_ref": {"canonical_name": "JNJ"},
            "object_hub_ref": {"canonical_name": "MRK"},
        }
    edge: dict[str, Any] = {"is_cross_hub_bridge": False}
    if hub_name:
        edge["subject_hub_ref"] = {"canonical_name": hub_name}
    return edge


def _base_kg_with_rels(hub_name: str, rel_count: int) -> dict[str, Any]:
    """Build a minimal base_kg with `rel_count` relationships touching `hub_name`."""
    return {
        "relationships": [
            {"subject": {"canonical_name": hub_name}, "object": {"canonical_name": f"S{i}"}, "predicate": "owns"}
            for i in range(rel_count)
        ],
    }


def test_hybrid_gate_always_commits_cross_hub_bridges() -> None:
    """Cross-hub bridges commit regardless of enrichment budget."""
    gate = HybridUtilityGate(max_enrichment_edges=0)  # zero budget
    emitted: list[dict] = []
    for _ in range(5):
        assert gate.should_commit(_edge(is_bridge=True), base_kg={}, emitted_so_far=emitted)


def test_hybrid_gate_caps_enrichment_at_budget() -> None:
    """Enrichment edges commit up to max_enrichment_edges, then stop."""
    gate = HybridUtilityGate(max_enrichment_edges=3, hub_degree_cap=200)
    base_kg = _base_kg_with_rels("JNJ", rel_count=10)  # well under cap → gain > 0
    emitted: list[dict] = []
    commits = 0
    for _ in range(10):
        edge = _edge(is_bridge=False, hub_name="JNJ")
        if gate.should_commit(edge, base_kg=base_kg, emitted_so_far=emitted):
            commits += 1
            emitted.append(edge)
    assert commits == 3  # budget cap


def test_hybrid_gate_rejects_at_or_above_hub_degree_cap() -> None:
    """When current_hub_degree >= hub_degree_cap, gain = 0 → reject enrichment."""
    gate = HybridUtilityGate(max_enrichment_edges=100, hub_degree_cap=200)
    # Base KG has 200 edges on JNJ → current_hub_degree=200 → gain=0
    base_kg = _base_kg_with_rels("JNJ", rel_count=200)
    edge = _edge(is_bridge=False, hub_name="JNJ")
    assert not gate.should_commit(edge, base_kg=base_kg, emitted_so_far=[])


def test_hybrid_gate_implements_utility_gate_protocol() -> None:
    """HybridUtilityGate satisfies the UtilityGate Protocol."""
    gate = HybridUtilityGate()
    assert isinstance(gate, UtilityGate)


# ---------------------------------------------------------------------------
# HubRelevanceCounter — thread-safety smoke
# ---------------------------------------------------------------------------


def test_hub_relevance_counter_process_singleton() -> None:
    """`hub_relevance_counter` is the process-level instance."""
    assert isinstance(hub_relevance_counter, HubRelevanceCounter)


def test_hub_relevance_counter_bump_and_top_n() -> None:
    """bump() + top_n() return frequency-ranked (name, count) pairs."""
    counter = HubRelevanceCounter()
    counter.bump("JNJ")
    counter.bump("JNJ")
    counter.bump("MRK")
    top = counter.top_n(2)
    # top is [(name, count), ...]
    names = [entry[0] for entry in top]
    assert "JNJ" in names
    assert "MRK" in names
    assert top[0] == ("JNJ", 2)  # highest freq first


def test_hub_relevance_counter_thread_safe_smoke() -> None:
    """Concurrent bumps don't lose counts (10 threads, 100 ops each)."""
    counter = HubRelevanceCounter()

    def worker():
        for _ in range(100):
            counter.bump("X")

    threads = [threading.Thread(target=worker) for _ in range(10)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 10 threads × 100 bumps = 1000 total
    snapshot = counter.snapshot()
    assert snapshot.get("X") == 1000


# ---------------------------------------------------------------------------
# ExtractionContext shape
# ---------------------------------------------------------------------------


def test_extraction_context_constructs_with_minimal_fields() -> None:
    """ExtractionContext accepts None for optional fields."""
    ctx = ExtractionContext(
        base_kg=None,
        hub_registry=None,
        cross_hub_linking_prompt=None,
        source_ref=None,
    )
    assert ctx.base_kg is None
    assert ctx.hub_registry is None
    assert ctx.cross_hub_linking_prompt is None
    assert ctx.source_ref is None


def test_source_ref_minimal_shape() -> None:
    """SourceRef carries kind / origin / article_id / fetched_at."""
    ref = SourceRef(
        kind="news",
        origin="yahoo_rss",
        article_id="yahoo-12345",
        fetched_at="2026-04-23T19:00:00Z",
    )
    assert ref.kind == "news"
    assert ref.origin == "yahoo_rss"
    assert ref.article_id == "yahoo-12345"
    assert ref.fetched_at == "2026-04-23T19:00:00Z"
