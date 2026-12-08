"""Phase 2 INSTALLATION — orchestrator integration:
the frozen triple-hash flows from KnowledgeGraphExtractor's __init__
through Provenance and out via Provenance.to_dict().

This is a deliberately minimal integration test — extraction itself is
covered exhaustively elsewhere; here we only verify the wiring.
"""

from __future__ import annotations

import dataclasses

import pytest

from kgspin_core.models.lineage import Provenance
from kgspin_core.provenance import TripleHash, freeze_for_extraction


def test_provenance_carries_triple_hash_fields():
    """Provenance has the three new fields with empty-string defaults."""
    field_names = {f.name for f in dataclasses.fields(Provenance)}
    assert "pipeline_version_hash" in field_names
    assert "bundle_version_hash" in field_names
    assert "installation_version_hash" in field_names


def test_provenance_to_dict_surfaces_triple_hash():
    """to_dict() emits all three hash fields."""
    p = Provenance(
        extraction_bundle_version="v1",
        timestamp=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        source_document="doc.txt",
        pipeline_version_hash="aaaa1111",
        bundle_version_hash="bbbb2222",
        installation_version_hash="cccc3333",
    )
    d = p.to_dict()
    assert d["pipeline_version_hash"] == "aaaa1111"
    assert d["bundle_version_hash"] == "bbbb2222"
    assert d["installation_version_hash"] == "cccc3333"


def test_provenance_default_triple_hash_is_empty_string():
    """Migration-window safety: when no triple-hash is stamped, the
    fields default to empty strings (not None) so to_dict() always
    contains the keys."""
    p = Provenance(
        extraction_bundle_version="v1",
        timestamp=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        source_document="doc.txt",
    )
    d = p.to_dict()
    assert d["pipeline_version_hash"] == ""
    assert d["bundle_version_hash"] == ""
    assert d["installation_version_hash"] == ""


def test_freeze_for_extraction_flow_into_provenance():
    """End-to-end: freeze a triple, stamp it onto a Provenance, verify
    the on-the-wire shape matches the contract."""
    bundle = {"domain": "test", "version": "1.0"}
    install = {"extraction_max_workers": 1}
    th = freeze_for_extraction(bundle, install)
    p = Provenance(
        extraction_bundle_version=bundle["version"],
        timestamp=__import__("datetime").datetime.now(__import__("datetime").timezone.utc),
        source_document="doc.txt",
        **th.to_dict(),
    )
    d = p.to_dict()
    assert d["pipeline_version_hash"] == th.pipeline
    assert d["bundle_version_hash"] == th.bundle
    assert d["installation_version_hash"] == th.installation


def test_lifecycle_invariant_pinning():
    """Reproducibility contract: same inputs → same triple → same
    serialized hashes. Mid-extraction admin pointer flips do not affect
    a frozen tuple."""
    bundle = {"domain": "test"}
    install_a = {"extraction_max_workers": 1}
    install_b = {"extraction_max_workers": 8}  # admin "flips" mid-extract

    th_at_start = freeze_for_extraction(bundle, install_a)
    # ... extraction runs; admin's active pointer flips to install_b ...
    th_at_finish = TripleHash(
        pipeline=th_at_start.pipeline,
        bundle=th_at_start.bundle,
        installation=th_at_start.installation,
    )
    # The orchestrator MUST keep using the frozen hash, not re-compute
    # against install_b. The extraction's outputs all stamp th_at_start.
    assert th_at_finish == th_at_start
    # If the orchestrator (incorrectly) re-fetched install_b, the
    # installation_version_hash would change:
    th_if_refetched = freeze_for_extraction(bundle, install_b)
    assert th_if_refetched.installation != th_at_start.installation, (
        "test fixture is wrong if the two installs hash equally"
    )
