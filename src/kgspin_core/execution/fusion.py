"""Fusion policies for multi-stage pipelines.

Three policies per REQ-006 + :class:`~kgspin_interface.PipelineConfig`:

- ``"union"`` — concatenate stage outputs; dedupe entities by
  ``(text, type)`` and relationships by ``(subject, predicate, object)``.
- ``"latest_wins"`` — final stage's output is authoritative on any
  collision; earlier stages contribute only non-colliding items.
- ``"h_l_reconcile"`` — L-Module relationships kept iff both endpoints
  appear in H-Module's entity inventory. Dropped relationships log at
  ``WARNING`` with structured ``extra`` fields so
  operators can attribute drops to prompt misalignment vs
  extraction-quality issues without regex-parsing the message.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from kgspin_core.models.lineage import (
        Entity,
        ExtractionResult,
        Relationship,
    )

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------


def fuse(
    policy: str,
    stage_outputs: list["ExtractionResult"],
    *,
    pipeline_name: str = "",
    pipeline_version: str = "",
) -> "ExtractionResult":
    """Fuse per-stage :class:`ExtractionResult` outputs via ``policy``.

    Raises ``ValueError`` on unknown policy — pydantic already
    constrains the field to ``Literal["union", "latest_wins",
    "h_l_reconcile"]`` at :class:`PipelineConfig` load, so a
    non-matching string here indicates a code-level contract bug
    rather than bad operator input.
    """
    if not stage_outputs:
        raise ValueError("fuse requires at least one stage output")

    if policy == "union":
        return _fuse_union(stage_outputs)
    if policy == "latest_wins":
        return _fuse_latest_wins(stage_outputs)
    if policy == "h_l_reconcile":
        return _fuse_h_l_reconcile(
            stage_outputs,
            pipeline_name=pipeline_name,
            pipeline_version=pipeline_version,
        )

    raise ValueError(
        f"unknown fusion_policy {policy!r}; valid values: "
        f"'union', 'latest_wins', 'h_l_reconcile'. pydantic's "
        f"PipelineConfig should have rejected this at load."
    )


# ---------------------------------------------------------------------------
# Policy: union
# ---------------------------------------------------------------------------


def _fuse_union(stage_outputs: list["ExtractionResult"]) -> "ExtractionResult":
    """Concatenate every stage's entities + relationships, dedupe."""
    if len(stage_outputs) == 1:
        return stage_outputs[0]

    head = stage_outputs[0]
    entities = list(head.entities)
    relationships = list(head.relationships)

    seen_entities: set[tuple[str, str]] = {
        _entity_key(e) for e in entities
    }
    seen_rels: set[tuple[str, str, str]] = {
        _rel_key(r) for r in relationships
    }

    for stage_result in stage_outputs[1:]:
        for ent in stage_result.entities:
            key = _entity_key(ent)
            if key not in seen_entities:
                entities.append(ent)
                seen_entities.add(key)
        for rel in stage_result.relationships:
            key_r = _rel_key(rel)
            if key_r not in seen_rels:
                relationships.append(rel)
                seen_rels.add(key_r)

    return _rebuild_result(head, entities, relationships)


# ---------------------------------------------------------------------------
# Policy: latest_wins
# ---------------------------------------------------------------------------


def _fuse_latest_wins(
    stage_outputs: list["ExtractionResult"],
) -> "ExtractionResult":
    """Final stage is authoritative; earlier stages fill non-colliding gaps."""
    if len(stage_outputs) == 1:
        return stage_outputs[0]

    latest = stage_outputs[-1]
    entities = list(latest.entities)
    relationships = list(latest.relationships)

    seen_entities: set[tuple[str, str]] = {_entity_key(e) for e in entities}
    seen_rels: set[tuple[str, str, str]] = {_rel_key(r) for r in relationships}

    # Walk earlier stages in order, adding items not shadowed by latest.
    for stage_result in stage_outputs[:-1]:
        for ent in stage_result.entities:
            key = _entity_key(ent)
            if key not in seen_entities:
                entities.append(ent)
                seen_entities.add(key)
        for rel in stage_result.relationships:
            key_r = _rel_key(rel)
            if key_r not in seen_rels:
                relationships.append(rel)
                seen_rels.add(key_r)

    return _rebuild_result(latest, entities, relationships)


# ---------------------------------------------------------------------------
# Policy: h_l_reconcile (WARNING on orphan drops)
# ---------------------------------------------------------------------------


def _fuse_h_l_reconcile(
    stage_outputs: list["ExtractionResult"],
    *,
    pipeline_name: str,
    pipeline_version: str,
) -> "ExtractionResult":
    """Keep L-Module relationships iff both endpoints appear in H-Module.

    Contract: exactly 2 stage outputs — ``[h_module_result, l_module_result]``.
    H-Module's entity inventory is authoritative; any L-Module relationship
    whose subject or object is not in that inventory gets dropped and
    logged at WARNING with structured ``extra`` fields.

    The fused result's entities = union of H + L entity inventories; the
    fused relationships = L-Module's relationships minus orphans.
    """
    if len(stage_outputs) != 2:
        raise ValueError(
            f"h_l_reconcile policy requires exactly 2 stage outputs, "
            f"got {len(stage_outputs)}"
        )

    h_result, l_result = stage_outputs

    h_inventory: set[str] = {
        _norm_entity_text(e) for e in h_result.entities
    }

    entities = list(h_result.entities)
    seen = {_entity_key(e) for e in entities}
    for ent in l_result.entities:
        key = _entity_key(ent)
        if key not in seen:
            entities.append(ent)
            seen.add(key)

    kept_relationships: list["Relationship"] = []
    for rel in l_result.relationships:
        subj_txt = _norm_entity_text_from_rel(rel, "subject")
        obj_txt = _norm_entity_text_from_rel(rel, "object")
        subj_ok = subj_txt in h_inventory
        obj_ok = obj_txt in h_inventory
        if subj_ok and obj_ok:
            kept_relationships.append(rel)
            continue

        reason = (
            "subject_not_in_h_module"
            if not subj_ok
            else "object_not_in_h_module"
        )
        # Structured extra so operators
        # filter orphan drops on SIEM without regex parsing.
        logger.warning(
            "h_l_reconcile dropped orphan relationship: subject=%r "
            "predicate=%r object=%r reason=%s pipeline=%s@%s",
            subj_txt, _rel_predicate(rel), obj_txt, reason,
            pipeline_name, pipeline_version,
            extra={
                "policy": "h_l_reconcile",
                "subject": subj_txt,
                "predicate": _rel_predicate(rel),
                "object": obj_txt,
                "reason": reason,
                "pipeline_name": pipeline_name,
                "pipeline_version": pipeline_version,
            },
        )

    return _rebuild_result(l_result, entities, kept_relationships)


# ---------------------------------------------------------------------------
# Keying + normalization helpers
# ---------------------------------------------------------------------------


def _entity_key(ent: "Entity") -> tuple[str, str]:
    return (_norm_entity_text(ent), str(getattr(ent, "entity_type", "")))


def _rel_key(rel: "Relationship") -> tuple[str, str, str]:
    return (
        _norm_entity_text_from_rel(rel, "subject"),
        _rel_predicate(rel),
        _norm_entity_text_from_rel(rel, "object"),
    )


def _norm_entity_text(ent: "Entity") -> str:
    return str(getattr(ent, "text", "")).strip().lower()


def _norm_entity_text_from_rel(rel: "Relationship", side: str) -> str:
    """Pull subject-or-object text from a relationship, accepting both the
    nested-Entity shape and the plain-string shape (legacy ExtractionResult
    variants use both)."""
    val = getattr(rel, side, None)
    if val is None:
        return ""
    if hasattr(val, "text"):
        return str(val.text).strip().lower()
    return str(val).strip().lower()


def _rel_predicate(rel: "Relationship") -> str:
    return str(getattr(rel, "predicate", "")).strip()


def _rebuild_result(
    template: "ExtractionResult",
    entities: list["Entity"],
    relationships: list["Relationship"],
) -> "ExtractionResult":
    """Return a new ExtractionResult with the fused lists, preserving
    every other field on ``template`` (provenance, source_id, etc).

    Lazily imports ``ExtractionResult`` to keep this module importable
    without pulling the lineage dependency chain.
    """
    import copy

    fused = copy.copy(template)
    fused.entities = entities
    fused.relationships = relationships

    # Refresh provenance counters if the result carries them. Each
    # legacy ExtractionResult exposes these via ``provenance``.
    prov = getattr(fused, "provenance", None)
    if prov is not None:
        if hasattr(prov, "total_entities"):
            prov.total_entities = len(entities)
        if hasattr(prov, "total_relationships"):
            prov.total_relationships = len(relationships)

    return fused


__all__ = ["fuse"]
