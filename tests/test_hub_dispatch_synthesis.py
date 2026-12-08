"""SynthesisPlugin hub dispatch tests.

Covers:
- Empty plugin list → passthrough.
- Valid fuse/drop operations preserve the dispatch.
- **No-whole-cloth enforcement (ADR-030 §8)** — a plugin that
  returns a candidate not present in any prior stage raises
  ``PluginContractViolation``.
- ERROR-level log on exception; permissive (previous output forwarded).
- Chain carries output between plugins.
"""

from __future__ import annotations

import logging

import pytest

from kgspin_core.plugin_metrics import (
    plugin_failure_count,
    reset_plugin_failures,
)
from kgspin_core.hub_dispatch import (
    PluginContractViolation,
    apply_synthesis_hooks,
)

from _hub_fixtures import (
    DedupSynthesizer,
    ExplodingSynthesizer,
    FabricatingSynthesizer,
    IdentitySynthesizer,
    make_plugin_context,
    wrap,
)


@pytest.fixture(autouse=True)
def _reset():
    reset_plugin_failures()
    yield
    reset_plugin_failures()


def test_no_plugins_passes_candidates_through() -> None:
    candidates = [{"id": 1}, {"id": 2}]
    result = apply_synthesis_hooks([], candidates, make_plugin_context())
    assert result == candidates


def test_identity_plugin_preserves_candidates() -> None:
    candidates = [{"id": 1}, {"id": 2}]
    result = apply_synthesis_hooks(
        [wrap(IdentitySynthesizer())], candidates, make_plugin_context(),
    )
    assert result == candidates


def test_dedup_synthesizer_fuses_candidates() -> None:
    """Dropping duplicates by id is a valid fuse operation."""
    a = {"id": 1, "text": "Apple"}
    b = {"id": 1, "text": "Apple Inc."}
    c = {"id": 2, "text": "Microsoft"}
    result = apply_synthesis_hooks(
        [wrap(DedupSynthesizer())], [a, b, c], make_plugin_context(),
    )
    assert result == [a, c]


def test_synthesis_plugin_cannot_fabricate_entities_from_whole_cloth() -> None:
    """VP Eng §5 mandate — SynthesisPlugin may fuse, split,
    or drop, but MUST NOT create entities that weren't in any prior
    stage's output. ADR-030 §8."""
    candidates = [{"id": 1}, {"id": 2}]
    with pytest.raises(PluginContractViolation) as exc_info:
        apply_synthesis_hooks(
            [wrap(FabricatingSynthesizer())], candidates, make_plugin_context(),
        )
    assert "fabricator_synth" in str(exc_info.value)
    assert "no-whole-cloth" in str(exc_info.value).lower() or "fabricated" in str(exc_info.value).lower()


def test_synthesizer_exception_logs_error_and_passes_candidates_through(
    caplog: pytest.LogCaptureFixture,
) -> None:
    candidates = [{"id": 1}]
    with caplog.at_level(logging.ERROR, logger="kgspin_core.hub_dispatch"):
        result = apply_synthesis_hooks(
            [wrap(ExplodingSynthesizer())], candidates, make_plugin_context(),
        )
    assert result == candidates
    assert plugin_failure_count("exploding_synth", "synthesize_entities") == 1


def test_synthesis_chain_carries_output_between_plugins() -> None:
    """First plugin dedupes; second plugin receives deduped list."""
    stages: list[list] = []

    from kgspin_interface.plugin import SynthesisPlugin

    class CapturingSynth(SynthesisPlugin):
        name = "capturing"
        version = "1.0.0"

        def synthesize_entities(self, candidates, context):
            stages.append(list(candidates))
            return candidates

    candidates = [{"id": 1}, {"id": 1}, {"id": 2}]
    apply_synthesis_hooks(
        [wrap(DedupSynthesizer()), wrap(CapturingSynth())],
        candidates,
        make_plugin_context(),
    )
    # Second plugin received deduped output from first
    assert len(stages) == 1
    assert len(stages[0]) == 2
