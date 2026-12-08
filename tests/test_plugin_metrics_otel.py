"""OpenTelemetry egress for plugin-failure metrics.

Covers:
- In-memory counter behavior unchanged from (baseline).
- Isolation: importing ``plugin_metrics`` without ``opentelemetry-api``
  installed does NOT load ``opentelemetry`` into ``sys.modules``
  (VP Eng MAJOR T5 rev2).
- When OTel is available, ``increment_plugin_failure`` emits to the
  OTel counter instrument with ``plugin_name`` + ``hook`` attributes.
- OTel export errors are swallowed — metrics is best-effort and must
  never break the extraction path.
"""

from __future__ import annotations

import sys
from typing import Any

import pytest

from kgspin_core import plugin_metrics
from kgspin_core.plugin_metrics import (
    _reset_otel_state_for_tests,
    increment_plugin_failure,
    plugin_failure_count,
    reset_plugin_failures,
)


@pytest.fixture(autouse=True)
def _reset():
    reset_plugin_failures()
    _reset_otel_state_for_tests()
    yield
    reset_plugin_failures()
    _reset_otel_state_for_tests()


# ---------------------------------------------------------------------------
# In-memory counter baseline (contract, preserved)
# ---------------------------------------------------------------------------


def test_in_memory_counter_increments_without_otel() -> None:
    increment_plugin_failure("ixbrl_strip", "preprocess_document")
    assert plugin_failure_count("ixbrl_strip", "preprocess_document") == 1
    increment_plugin_failure("ixbrl_strip", "preprocess_document")
    assert plugin_failure_count("ixbrl_strip", "preprocess_document") == 2


def test_counter_keyed_by_plugin_name_and_hook() -> None:
    increment_plugin_failure("a", "preprocess_document")
    increment_plugin_failure("a", "normalize_entity")
    increment_plugin_failure("b", "preprocess_document")
    assert plugin_failure_count("a", "preprocess_document") == 1
    assert plugin_failure_count("a", "normalize_entity") == 1
    assert plugin_failure_count("b", "preprocess_document") == 1


def test_reset_zeros_in_memory_counter() -> None:
    increment_plugin_failure("a", "normalize_entity")
    reset_plugin_failures()
    assert plugin_failure_count("a", "normalize_entity") == 0


# ---------------------------------------------------------------------------
# Isolation smoke (VP Eng MAJOR T5 rev2)
# ---------------------------------------------------------------------------


def test_importing_plugin_metrics_does_not_import_opentelemetry() -> None:
    """kgspin_core.plugin_metrics MUST NOT eagerly import
    opentelemetry. If it did, environments without the optional
    observability extra would pay the import cost on every extraction."""
    # Drop any previously-loaded otel modules so we observe fresh state.
    otel_mods = [m for m in sys.modules if m.startswith("opentelemetry")]
    for m in otel_mods:
        del sys.modules[m]

    # Reload plugin_metrics after clearing otel.
    import importlib
    importlib.reload(plugin_metrics)

    # After import: no opentelemetry module loaded.
    still_no_otel = not any(
        m == "opentelemetry" or m.startswith("opentelemetry.")
        for m in sys.modules
    )
    assert still_no_otel, (
        "plugin_metrics loaded opentelemetry eagerly — this defeats "
        "the lazy-import isolation contract (VP Eng MAJOR T5 rev2)"
    )


def test_increment_without_otel_does_not_import_opentelemetry() -> None:
    """Calling increment_plugin_failure with OTel not installed must
    NOT drag opentelemetry into the namespace — only attempt import
    once, then cache the False state."""
    # Ensure opentelemetry is not a loaded module.
    monkeypatched = False
    if "opentelemetry" in sys.modules:
        # Otel might be installed in this environment; we simulate
        # "not installed" by setting sys.modules['opentelemetry']
        # to None, which raises ImportError on import.
        sys.modules["opentelemetry"] = None  # type: ignore[assignment]
        monkeypatched = True

    try:
        _reset_otel_state_for_tests()
        increment_plugin_failure("a", "preprocess_document")
        assert plugin_failure_count("a", "preprocess_document") == 1
        # _otel_state is now False (attempted and failed to find it)
        assert plugin_metrics._otel_state is False
    finally:
        if monkeypatched:
            del sys.modules["opentelemetry"]


# ---------------------------------------------------------------------------
# OTel instrumentation (fake module path — no real OTel required in CI)
# ---------------------------------------------------------------------------


class _FakeOtelCounter:
    def __init__(self):
        self.calls: list[tuple[int, dict]] = []

    def add(self, value: int, attributes: dict) -> None:
        self.calls.append((value, attributes))


class _FakeOtelMeter:
    def __init__(self):
        self.counter = _FakeOtelCounter()
        self.name: str | None = None
        self.created = False

    def create_counter(self, name: str, description: str = "") -> _FakeOtelCounter:
        self.name = name
        self.created = True
        return self.counter


class _FakeOtelMetricsModule:
    def __init__(self):
        self.meter = _FakeOtelMeter()

    def get_meter(self, meter_name: str) -> _FakeOtelMeter:
        return self.meter


def _install_fake_otel(monkeypatch) -> _FakeOtelMetricsModule:
    """Inject a fake opentelemetry.metrics surface into sys.modules."""
    import types

    fake_metrics_module = _FakeOtelMetricsModule()
    fake_otel_package = types.ModuleType("opentelemetry")
    fake_otel_package.metrics = fake_metrics_module  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "opentelemetry", fake_otel_package)
    monkeypatch.setitem(sys.modules, "opentelemetry.metrics", fake_metrics_module)
    return fake_metrics_module


def test_increment_with_otel_available_emits_to_counter(monkeypatch) -> None:
    """VP Eng BLOCKER Condition 1 rev2 — when OTel is installed, the
    counter increment also emits via the OTel instrument with the
    standard plugin_name + hook attributes."""
    fake_metrics = _install_fake_otel(monkeypatch)
    _reset_otel_state_for_tests()

    increment_plugin_failure("ixbrl_strip", "preprocess_document")

    # Fake meter was asked for a counter under the kgspin.plugins namespace
    assert fake_metrics.meter.created
    assert fake_metrics.meter.name == "kgspin.plugin.failures"
    # Counter received the add call with the right attributes
    assert fake_metrics.meter.counter.calls == [
        (1, {"plugin_name": "ixbrl_strip", "hook": "preprocess_document"}),
    ]


def test_otel_export_exception_does_not_crash_dispatch(monkeypatch) -> None:
    """VP Eng §5 risk-mitigation — if the OTel counter's add
    raises (broken exporter, partial install, etc.), the dispatch path
    continues. Metrics is best-effort."""
    import types

    class _BrokenOtelCounter:
        def add(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("OTel exporter not configured")

    class _BrokenMeter:
        def create_counter(self, *args: Any, **kwargs: Any):
            return _BrokenOtelCounter()

    class _BrokenMetricsModule:
        def get_meter(self, name: str):
            return _BrokenMeter()

    fake_package = types.ModuleType("opentelemetry")
    fake_package.metrics = _BrokenMetricsModule()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opentelemetry", fake_package)
    monkeypatch.setitem(sys.modules, "opentelemetry.metrics", fake_package.metrics)
    _reset_otel_state_for_tests()

    # Must not raise
    increment_plugin_failure("test", "filter_triple")
    # In-memory counter still incremented
    assert plugin_failure_count("test", "filter_triple") == 1
