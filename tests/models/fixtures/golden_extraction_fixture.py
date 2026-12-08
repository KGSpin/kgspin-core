"""Reusable fixture builder for ExtractionResult byte-identity tests.

Used by tests/models/test_extraction_result_verbosity.py to verify that
the default `verbosity="minimal"` serialization is byte-identical to the
pre-sprint state captured in `extraction_result_golden_pre_sprint.json`.
"""
from __future__ import annotations

from datetime import datetime, timezone

from kgspin_core.models.lineage import (
    DerivedFact,
    Entity,
    Evidence,
    ExtractionMethod,
    ExtractionResult,
    Provenance,
    Relationship,
)


_FIXED_TS = datetime(2026, 4, 29, 12, 0, 0, tzinfo=timezone.utc)


def build_fixture() -> ExtractionResult:
    """Deterministic fixture: 2 entities, 1 relationship, no derived facts."""
    ev_sentence = Evidence(
        source_document="doc-001",
        chunk_id="chunk-0",
        sentence_index=0,
        sentence_text="Acme Corp announced earnings.",
        character_span=(0, 29),
    )
    ev_acme = Evidence(
        source_document="doc-001",
        chunk_id="chunk-0",
        sentence_index=0,
        sentence_text="Acme Corp announced earnings.",
        character_span=(0, 9),
    )
    ev_earnings = Evidence(
        source_document="doc-001",
        chunk_id="chunk-0",
        sentence_index=0,
        sentence_text="Acme Corp announced earnings.",
        character_span=(20, 28),
    )
    e_acme = Entity(
        id="ent-aaaaaaaaaaaa",
        text="Acme Corp",
        normalized_text="acme corp",
        entity_type="ORG",
        confidence=0.95,
        evidence=ev_acme,
        extraction_method=ExtractionMethod.SEMANTIC_FINGERPRINT,
        timestamp=_FIXED_TS,
    )
    e_earnings = Entity(
        id="ent-bbbbbbbbbbbb",
        text="earnings",
        normalized_text="earnings",
        entity_type="EVENT",
        confidence=0.80,
        evidence=ev_earnings,
        extraction_method=ExtractionMethod.SEMANTIC_FINGERPRINT,
        timestamp=_FIXED_TS,
    )
    rel = Relationship(
        id="rel-cccccccccccc",
        subject=e_acme,
        predicate="ANNOUNCED",
        object=e_earnings,
        confidence=0.85,
        evidence=ev_sentence,
        extraction_method=ExtractionMethod.SEMANTIC_FINGERPRINT,
        timestamp=_FIXED_TS,
        rationale_code="SEMANTIC_MATCH_0.85",
    )
    prov = Provenance(
        extraction_bundle_version="bundle-v1.0.0",
        timestamp=_FIXED_TS,
        source_document="doc-001",
        extractor_versions={"h_module": "v1.0.0", "fan_out": "v1.0.0"},
        pipeline_version_hash="deadbeef",
        bundle_version_hash="cafef00d",
        installation_version_hash="feedface",
        # code_sha is now a
        # stored field frozen at extraction start (serialization no longer
        # shells out to git). The fixture stamps a fixed value so the
        # _provenance gate-axis stays deterministic and non-"unknown".
        code_sha="514954af9fb4",
        total_entities=2,
        total_relationships=1,
    )
    return ExtractionResult(
        entities=[e_acme, e_earnings],
        relationships=[rel],
        derived_facts=[],
        provenance=prov,
    )
