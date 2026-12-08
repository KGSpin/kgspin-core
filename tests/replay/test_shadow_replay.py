"""Unit tests for ``kgspin_core.shadow_replay`` (PRD-106 Phase A)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kgspin_core.shadow_replay import (
    BundleMutation,
    ReplayResult,
    apply_mutation,
    compute_diff,
    load_cache,
    replay_extraction,
)


def _toy_kg() -> dict:
    return {
        "entities": [
            {"normalized_text": "Acme", "entity_type": "ORG", "confidence": 0.95},
            {"normalized_text": "Beta", "entity_type": "ORG", "confidence": 0.60},
            {"normalized_text": "Alice", "entity_type": "PERSON", "confidence": 0.80},
        ],
        "relationships": [
            {
                "subject": {"normalized_text": "Alice", "entity_type": "PERSON", "extraction_method": "gliner"},
                "predicate": "works_at",
                "object": {"normalized_text": "Acme", "entity_type": "ORG", "extraction_method": "gliner"},
                "confidence": 0.85,
            },
            {
                "subject": {"normalized_text": "Acme", "entity_type": "ORG", "extraction_method": "fingerprint"},
                "predicate": "acquired",
                "object": {"normalized_text": "Beta", "entity_type": "ORG", "extraction_method": "fingerprint"},
                "confidence": 0.50,
            },
        ],
    }


def test_load_cache_handles_wrapped_shape(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({"kg": _toy_kg(), "metadata": {"x": 1}}))
    kg = load_cache(cache_path)
    assert len(kg["entities"]) == 3
    assert "metadata" not in kg


def test_load_cache_handles_bare_shape(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps(_toy_kg()))
    kg = load_cache(cache_path)
    assert len(kg["entities"]) == 3


def test_apply_mutation_drop_entity_type_cascades_to_relationships() -> None:
    kg = _toy_kg()
    mutated = apply_mutation(kg, BundleMutation("drop_entity_type", {"entity_type": "ORG"}))
    assert len(mutated["entities"]) == 1
    assert mutated["entities"][0]["normalized_text"] == "Alice"
    assert mutated["relationships"] == []


def test_apply_mutation_raise_entity_confidence_floor_filters_low() -> None:
    kg = _toy_kg()
    mutated = apply_mutation(kg, BundleMutation("raise_entity_confidence_floor", {"delta": 0.10}))
    types = {e["normalized_text"] for e in mutated["entities"]}
    assert "Beta" not in types
    assert {"Acme", "Alice"} <= types


def test_apply_mutation_raise_relationship_confidence_floor() -> None:
    kg = _toy_kg()
    mutated = apply_mutation(
        kg,
        BundleMutation("raise_relationship_confidence_floor", {"threshold": 0.65, "old_floor": 0.0}),
    )
    preds = {r["predicate"] for r in mutated["relationships"]}
    assert "works_at" in preds
    assert "acquired" not in preds


def test_apply_mutation_drop_extraction_method() -> None:
    kg = _toy_kg()
    mutated = apply_mutation(kg, BundleMutation("drop_extraction_method", {"method": "fingerprint"}))
    assert len(mutated["relationships"]) == 1
    assert mutated["relationships"][0]["predicate"] == "works_at"


def test_apply_mutation_drop_last_relationship() -> None:
    kg = _toy_kg()
    mutated = apply_mutation(kg, BundleMutation("drop_last_relationship", {}))
    assert len(mutated["relationships"]) == 1
    assert mutated["relationships"][0]["predicate"] == "works_at"


def test_apply_mutation_pure_does_not_mutate_input() -> None:
    kg = _toy_kg()
    original_ent_count = len(kg["entities"])
    apply_mutation(kg, BundleMutation("drop_entity_type", {"entity_type": "ORG"}))
    assert len(kg["entities"]) == original_ent_count


def test_apply_mutation_unknown_op_raises() -> None:
    with pytest.raises(ValueError, match="unknown mutation op"):
        apply_mutation(_toy_kg(), BundleMutation("not_a_real_op", {}))


def test_compute_diff_identity_is_zero() -> None:
    kg = _toy_kg()
    r = compute_diff(kg, kg)
    assert r.entity_jaccard == 0.0
    assert r.relationship_jaccard == 0.0
    assert r.union_jaccard == 0.0
    assert r.crossed_threshold is False
    assert r.predicates_added == ()
    assert r.predicates_removed == ()


def test_compute_diff_detects_dropped_predicate() -> None:
    kg = _toy_kg()
    mutated = apply_mutation(kg, BundleMutation("drop_extraction_method", {"method": "fingerprint"}))
    r = compute_diff(kg, mutated)
    assert r.relationship_jaccard > 0.0
    assert "acquired" in r.predicates_removed
    assert r.predicates_added == ()
    assert r.crossed_threshold is True


def test_compute_diff_below_threshold_does_not_cross() -> None:
    kg = _toy_kg()
    big = {
        "entities": kg["entities"] + [
            {"normalized_text": f"e{i}", "entity_type": "ORG", "confidence": 0.9} for i in range(100)
        ],
        "relationships": kg["relationships"],
    }
    mutated = apply_mutation(big, BundleMutation("drop_last_relationship", {}))
    r = compute_diff(big, mutated, threshold=0.5)
    assert r.crossed_threshold is False


def test_replay_extraction_end_to_end(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    cache_path.write_text(json.dumps({"kg": _toy_kg()}))
    result = replay_extraction(
        cache_path,
        BundleMutation("drop_entity_type", {"entity_type": "ORG"}),
    )
    assert isinstance(result, ReplayResult)
    assert result.baseline_entity_count == 3
    assert result.mutated_entity_count == 1
    assert result.entity_jaccard > 0.0
    assert result.crossed_threshold is True


def test_replay_result_to_dict_is_json_serializable() -> None:
    kg = _toy_kg()
    mutated = apply_mutation(kg, BundleMutation("drop_last_relationship", {}))
    r = compute_diff(kg, mutated)
    d = r.to_dict()
    json.dumps(d)
    assert isinstance(d["predicates_removed"], list)


def test_bundle_mutation_is_frozen() -> None:
    m = BundleMutation("drop_last_relationship", {})
    with pytest.raises(Exception):
        m.op = "other"  # type: ignore[misc]
