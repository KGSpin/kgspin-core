"""tests — fusion policies.

Covers:
- ``"union"`` — dedup by (text, type) / (subj, pred, obj)
- ``"latest_wins"`` — final stage authoritative on collision
- ``"h_l_reconcile"`` — orphan relationships dropped + WARNING log
  with structured ``extra`` fields (VP Eng Sprint-18 MAJOR #1)
- unknown policy → ValueError
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone

import pytest

from kgspin_core.execution.fusion import fuse
from kgspin_core.models.lineage import (
    Entity,
    Evidence,
    ExtractionMethod,
    ExtractionResult,
    Provenance,
    Relationship,
)


# -----------------------------------------------------------------------------
# Fixture builders
# -----------------------------------------------------------------------------


def _evidence() -> Evidence:
    return Evidence(
        source_document="test-doc",
        chunk_id="chunk-0",
        sentence_index=0,
        sentence_text="ctx",
    )


def _ent(text: str, entity_type: str = "COMPANY", conf: float = 0.9) -> Entity:
    return Entity(
        id="",
        text=text,
        normalized_text=text.lower(),
        entity_type=entity_type,
        confidence=conf,
        evidence=_evidence(),
        extraction_method=ExtractionMethod.SEMANTIC_FINGERPRINT,
    )


def _rel(subj: str, pred: str, obj: str, conf: float = 0.9) -> Relationship:
    return Relationship(
        id="",
        subject=_ent(subj),
        predicate=pred,
        object=_ent(obj),
        confidence=conf,
        evidence=_evidence(),
        extraction_method=ExtractionMethod.SEMANTIC_FINGERPRINT,
    )


def _result(entities: list[Entity], relationships: list[Relationship]) -> ExtractionResult:
    return ExtractionResult(
        entities=entities,
        relationships=relationships,
        derived_facts=[],
        provenance=Provenance(
            extraction_bundle_version="v1.0.0",
            timestamp=datetime.now(timezone.utc),
            source_document="test-doc",
            total_entities=len(entities),
            total_relationships=len(relationships),
        ),
    )


# -----------------------------------------------------------------------------
# union
# -----------------------------------------------------------------------------


def test_union_single_stage_passthrough():
    only = _result([_ent("NMS")], [_rel("NMS", "acquired", "Corvix")])
    fused = fuse("union", [only])
    assert fused is only  # identity — no copy needed for single stage


def test_union_deduplicates_entities_by_text_and_type():
    stage_a = _result([_ent("NMS", "COMPANY"), _ent("Corvix", "COMPANY")], [])
    stage_b = _result([_ent("NMS", "COMPANY"), _ent("Intel", "COMPANY")], [])
    fused = fuse("union", [stage_a, stage_b])
    texts = {e.text.lower() for e in fused.entities}
    assert texts == {"nms", "corvix", "intel"}


def test_union_dedup_keys_on_entity_type_mismatch():
    """Same text, different type is treated as two distinct entities."""
    stage_a = _result([_ent("Apple", "COMPANY")], [])
    stage_b = _result([_ent("Apple", "FRUIT")], [])
    fused = fuse("union", [stage_a, stage_b])
    assert len(fused.entities) == 2


def test_union_deduplicates_relationships_by_triple():
    dup = _rel("NMS", "acquired", "Corvix")
    stage_a = _result([_ent("NMS"), _ent("Corvix")], [dup])
    stage_b = _result([_ent("NMS"), _ent("Corvix")], [dup])
    fused = fuse("union", [stage_a, stage_b])
    assert len(fused.relationships) == 1


def test_union_refreshes_provenance_counts():
    stage_a = _result([_ent("A")], [])
    stage_b = _result([_ent("B")], [])
    fused = fuse("union", [stage_a, stage_b])
    assert fused.provenance.total_entities == 2


# -----------------------------------------------------------------------------
# latest_wins
# -----------------------------------------------------------------------------


def test_latest_wins_final_stage_authoritative():
    """On collision, final stage's entity replaces earlier."""
    early = _ent("NMS", conf=0.5)
    late = _ent("NMS", conf=0.95)
    stage_a = _result([early], [])
    stage_b = _result([late], [])
    fused = fuse("latest_wins", [stage_a, stage_b])
    assert len(fused.entities) == 1
    assert fused.entities[0].confidence == 0.95


def test_latest_wins_non_colliding_stays():
    stage_a = _result([_ent("NMS"), _ent("Intel")], [])
    stage_b = _result([_ent("Intel")], [])
    fused = fuse("latest_wins", [stage_a, stage_b])
    texts = {e.text for e in fused.entities}
    assert texts == {"NMS", "Intel"}


# -----------------------------------------------------------------------------
# h_l_reconcile — VP Eng Sprint-18 MAJOR #1
# -----------------------------------------------------------------------------


def test_h_l_reconcile_drops_orphan_relationships_with_warning_extra(caplog):
    """VP Eng Sprint-18 MAJOR #1 — orphan drops logged at WARNING with
    structured ``extra`` fields so operators filter SIEM on policy /
    subject / predicate / object / reason / pipeline_name+version."""
    h_stage = _result(
        [_ent("NMS"), _ent("Corvix")],
        [],  # H doesn't emit rels in the MVP shape
    )
    # L emits two relationships:
    #   (1) NMS -acquired-> Corvix  — both endpoints in H inventory ✓
    #   (2) NMS -partners_with-> Nvidia  — object not in H inventory ✗
    l_stage = _result(
        [_ent("NMS"), _ent("Corvix"), _ent("Nvidia")],
        [
            _rel("NMS", "acquired", "Corvix"),
            _rel("NMS", "partners_with", "Nvidia"),
        ],
    )

    with caplog.at_level(logging.WARNING, logger="kgspin_core.execution.fusion"):
        fused = fuse(
            "h_l_reconcile",
            [h_stage, l_stage],
            pipeline_name="agentic_analyst",
            pipeline_version="1.0.0",
        )

    # Orphan dropped
    assert len(fused.relationships) == 1
    assert fused.relationships[0].predicate == "acquired"

    # Orphan drop logged at WARNING with structured extra fields
    orphan_records = [
        r for r in caplog.records
        if "dropped orphan relationship" in r.getMessage()
    ]
    assert len(orphan_records) == 1
    rec = orphan_records[0]
    assert rec.levelname == "WARNING"
    assert getattr(rec, "policy", None) == "h_l_reconcile"
    assert getattr(rec, "subject", None) == "nms"
    assert getattr(rec, "predicate", None) == "partners_with"
    assert getattr(rec, "object", None) == "nvidia"
    assert getattr(rec, "reason", None) == "object_not_in_h_module"
    assert getattr(rec, "pipeline_name", None) == "agentic_analyst"
    assert getattr(rec, "pipeline_version", None) == "1.0.0"


def test_h_l_reconcile_drops_orphan_subject_with_distinct_reason(caplog):
    """Orphan with subject (not object) missing from H-Module. Verifies
    the ``reason`` field distinguishes the two orphan cases."""
    h_stage = _result([_ent("NMS"), _ent("Corvix")], [])
    # L emits one relationship whose *subject* is orphaned
    l_stage = _result(
        [_ent("NMS"), _ent("Corvix"), _ent("Ghost")],
        [_rel("Ghost", "acquired", "NMS")],
    )

    with caplog.at_level(logging.WARNING, logger="kgspin_core.execution.fusion"):
        fused = fuse(
            "h_l_reconcile",
            [h_stage, l_stage],
            pipeline_name="p",
            pipeline_version="1",
        )

    assert len(fused.relationships) == 0
    orphan = next(
        r for r in caplog.records if "dropped orphan relationship" in r.getMessage()
    )
    assert getattr(orphan, "reason", None) == "subject_not_in_h_module"


def test_h_l_reconcile_keeps_both_endpoints_in_h(caplog):
    """Happy path — all L relationships have both endpoints in H. No drops,
    no WARNING logs."""
    h_stage = _result([_ent("NMS"), _ent("Corvix")], [])
    l_stage = _result(
        [_ent("NMS"), _ent("Corvix")],
        [_rel("NMS", "acquired", "Corvix")],
    )

    with caplog.at_level(logging.WARNING, logger="kgspin_core.execution.fusion"):
        fused = fuse("h_l_reconcile", [h_stage, l_stage],
                     pipeline_name="p", pipeline_version="1")

    assert len(fused.relationships) == 1
    orphan_records = [
        r for r in caplog.records if "dropped orphan" in r.getMessage()
    ]
    assert orphan_records == []


def test_h_l_reconcile_rejects_wrong_stage_count():
    with pytest.raises(ValueError, match="exactly 2 stage outputs"):
        fuse("h_l_reconcile", [_result([], [])],
             pipeline_name="p", pipeline_version="1")


def test_h_l_reconcile_union_of_entity_inventories():
    """Fused entity list = union of H + L inventories (H authoritative
    ordering; L entities appended if not already present)."""
    h_stage = _result([_ent("NMS"), _ent("Corvix")], [])
    l_stage = _result(
        [_ent("NMS"), _ent("NewlyDiscovered")],
        [],
    )
    fused = fuse("h_l_reconcile", [h_stage, l_stage],
                 pipeline_name="p", pipeline_version="1")
    texts = {e.text for e in fused.entities}
    assert texts == {"NMS", "Corvix", "NewlyDiscovered"}


# -----------------------------------------------------------------------------
# Error paths
# -----------------------------------------------------------------------------


def test_fuse_unknown_policy_raises():
    with pytest.raises(ValueError, match="unknown fusion_policy"):
        fuse("wat_policy", [_result([], [])])


def test_fuse_empty_stage_outputs_raises():
    with pytest.raises(ValueError, match="at least one stage output"):
        fuse("union", [])
