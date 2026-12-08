"""NormalizationPlugin hub dispatch tests.

Covers:
- Passthrough when plugin list is empty.
- `None` return drops the entity.
- Bundle list order preserved across multiple plugins.
- ERROR-level log + metric on exception (permissive-on-failure).
- Plugin-name-tagged DEBUG log on mutation.
"""

from __future__ import annotations

import logging

import pytest

from kgspin_core.plugin_metrics import (
    plugin_failure_count,
    reset_plugin_failures,
)
from kgspin_core.hub_dispatch import apply_normalization_hooks

from _hub_fixtures import (
    DroppingNormalizer,
    ExplodingNormalizer,
    IdentityNormalizer,
    MutatingNormalizer,
    make_plugin_context,
    wrap,
)


@pytest.fixture(autouse=True)
def _reset():
    reset_plugin_failures()
    yield
    reset_plugin_failures()


def test_no_plugins_passes_inventory_through_unchanged() -> None:
    entities = [{"id": 1}, {"id": 2}]
    result = apply_normalization_hooks([], entities, make_plugin_context())
    assert result == entities


def test_identity_plugin_preserves_inventory() -> None:
    entities = [{"id": 1}, {"id": 2}]
    result = apply_normalization_hooks(
        [wrap(IdentityNormalizer())], entities, make_plugin_context(),
    )
    assert result == entities


def test_normalizer_returns_none_filtered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    entities = [
        {"id": 1, "drop": False},
        {"id": 2, "drop": True},
        {"id": 3, "drop": False},
    ]
    with caplog.at_level(logging.DEBUG, logger="kgspin_core.hub_dispatch"):
        result = apply_normalization_hooks(
            [wrap(DroppingNormalizer())], entities, make_plugin_context(),
        )
    assert [e["id"] for e in result] == [1, 3]
    drop_messages = [
        r.getMessage() for r in caplog.records
        if "action=dropped" in r.getMessage()
    ]
    assert any("plugin=dropper_norm" in m for m in drop_messages)
    assert any("version=1.0.0" in m for m in drop_messages)


def test_normalizer_exception_logs_error_keeps_entity(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """VP Eng BLOCKER Condition 1 rev2 — ERROR log + failure counter.
    Permissive: entity passes through unchanged."""
    entities = [{"id": 1}, {"id": 2}, {"id": 3}]
    with caplog.at_level(logging.ERROR, logger="kgspin_core.hub_dispatch"):
        result = apply_normalization_hooks(
            [wrap(ExplodingNormalizer())], entities, make_plugin_context(),
        )
    assert result == entities
    assert plugin_failure_count("exploding_norm", "normalize_entity") == 3
    assert any(
        "exploding_norm" in r.getMessage() and "RuntimeError" in r.getMessage()
        for r in caplog.records
        if r.levelname == "ERROR"
    )


def test_mutation_emits_plugin_name_tagged_debug_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    entities = [{"id": 1}]
    with caplog.at_level(logging.DEBUG, logger="kgspin_core.hub_dispatch"):
        result = apply_normalization_hooks(
            [wrap(MutatingNormalizer())], entities, make_plugin_context(),
        )
    assert result[0]["normalized_by"] == "mutator_norm"
    assert any(
        "plugin=mutator_norm" in r.getMessage() and "action=mutated" in r.getMessage()
        for r in caplog.records
    )


def test_plugins_dispatched_in_bundle_list_order() -> None:
    """Bundle lists plugins in order; dispatch fires in that exact
    order — no priority sorting (ADR-030 §3.2)."""
    stamps: list[str] = []

    from kgspin_interface.plugin import NormalizationPlugin

    class StampingNorm(NormalizationPlugin):
        def normalize_entity(self, entity, context):
            stamps.append(self.name)
            return entity

    class FirstStamp(StampingNorm):
        name = "first"
        version = "1.0.0"

    class SecondStamp(StampingNorm):
        name = "second"
        version = "1.0.0"

    plugins = [wrap(FirstStamp()), wrap(SecondStamp())]
    apply_normalization_hooks(
        plugins, [{"id": 1}], make_plugin_context(),
    )
    assert stamps == ["first", "second"]
