"""Wave B Task 5c — GeminiBackend ctor-kwarg + env-var resolution tests.

Pre-Wave-B, the retry cadence and cache-size threshold were hardcoded
method-local constants (``max_retries = 3``, ``base_delay = 2.0``,
``_GEMINI_MIN_CACHEABLE_CHARS = 16_000``). Operators tuning a fleet for
a noisy API quota had no path short of patching source.

Wave B Task 5c promoted them to ctor kwargs with env-var defaults:

- ``max_retries``         / ``KGSPIN_GEMINI_MAX_RETRIES``
- ``base_delay``          / ``KGSPIN_GEMINI_BASE_DELAY``
- ``min_cacheable_chars`` / ``KGSPIN_GEMINI_MIN_CACHEABLE_CHARS``

Resolution order: explicit ctor kwarg → env var → class default.
Malformed env-var values fall back to the class default (logged once)
so ops typos can't brick the backend.
"""

from __future__ import annotations

import logging

import pytest

from kgspin_core.agents.backends.gemini import (
    GeminiBackend,
    _resolve_float,
    _resolve_int,
)


def test_resolve_int_kwarg_wins_over_env(monkeypatch) -> None:
    monkeypatch.setenv("KGSPIN_GEMINI_MAX_RETRIES", "7")
    assert _resolve_int(2, "KGSPIN_GEMINI_MAX_RETRIES", 3) == 2


def test_resolve_int_env_wins_over_default(monkeypatch) -> None:
    monkeypatch.setenv("KGSPIN_GEMINI_MAX_RETRIES", "7")
    assert _resolve_int(None, "KGSPIN_GEMINI_MAX_RETRIES", 3) == 7


def test_resolve_int_default_when_env_unset(monkeypatch) -> None:
    monkeypatch.delenv("KGSPIN_GEMINI_MAX_RETRIES", raising=False)
    assert _resolve_int(None, "KGSPIN_GEMINI_MAX_RETRIES", 3) == 3


def test_resolve_int_falls_back_on_malformed_env(
    monkeypatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("KGSPIN_GEMINI_MAX_RETRIES", "not-an-int")
    with caplog.at_level(
        logging.WARNING, logger="kgspin_core.agents.backends.gemini",
    ):
        assert _resolve_int(None, "KGSPIN_GEMINI_MAX_RETRIES", 3) == 3
    assert any("KGSPIN_GEMINI_MAX_RETRIES" in r.getMessage() for r in caplog.records)


def test_resolve_float_env_roundtrip(monkeypatch) -> None:
    monkeypatch.setenv("KGSPIN_GEMINI_BASE_DELAY", "0.5")
    assert _resolve_float(None, "KGSPIN_GEMINI_BASE_DELAY", 2.0) == 0.5


def test_resolve_float_falls_back_on_malformed_env(
    monkeypatch, caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv("KGSPIN_GEMINI_BASE_DELAY", "oops")
    with caplog.at_level(
        logging.WARNING, logger="kgspin_core.agents.backends.gemini",
    ):
        assert _resolve_float(None, "KGSPIN_GEMINI_BASE_DELAY", 2.0) == 2.0
    assert any("KGSPIN_GEMINI_BASE_DELAY" in r.getMessage() for r in caplog.records)


def _construct_bypassing_sdk(**kwargs) -> GeminiBackend:
    """Construct a ``GeminiBackend`` without the google-genai SDK /
    API-key check — we only want to exercise the resolution logic, not
    the vendor integration. Mirrors the pattern in
    ``tests/test_gemini_cache.py``."""
    backend = GeminiBackend.__new__(GeminiBackend)
    backend.client = object()
    backend.model = "gemini-test"
    backend._cache_registry = {}
    backend._cache_failures = set()
    # Re-use the resolver helpers the real __init__ calls.
    from kgspin_core.agents.backends.gemini import _resolve_float, _resolve_int
    backend.max_retries = _resolve_int(
        kwargs.get("max_retries"),
        "KGSPIN_GEMINI_MAX_RETRIES",
        GeminiBackend._DEFAULT_MAX_RETRIES,
    )
    backend.base_delay = _resolve_float(
        kwargs.get("base_delay"),
        "KGSPIN_GEMINI_BASE_DELAY",
        GeminiBackend._DEFAULT_BASE_DELAY,
    )
    backend.min_cacheable_chars = _resolve_int(
        kwargs.get("min_cacheable_chars"),
        "KGSPIN_GEMINI_MIN_CACHEABLE_CHARS",
        GeminiBackend._DEFAULT_MIN_CACHEABLE_CHARS,
    )
    return backend


def test_backend_defaults_match_pre_wave_b_constants(monkeypatch) -> None:
    """Regression guard: with no kwargs and no env overrides, the three
    knobs match the Wave-A inline values so no behaviour moved for a
    silent consumer."""
    for var in (
        "KGSPIN_GEMINI_MAX_RETRIES",
        "KGSPIN_GEMINI_BASE_DELAY",
        "KGSPIN_GEMINI_MIN_CACHEABLE_CHARS",
    ):
        monkeypatch.delenv(var, raising=False)
    b = _construct_bypassing_sdk()
    assert b.max_retries == 3
    assert b.base_delay == 2.0
    assert b.min_cacheable_chars == 16_000


def test_backend_kwargs_override_env_and_default(monkeypatch) -> None:
    monkeypatch.setenv("KGSPIN_GEMINI_MAX_RETRIES", "9")
    monkeypatch.setenv("KGSPIN_GEMINI_BASE_DELAY", "9.9")
    monkeypatch.setenv("KGSPIN_GEMINI_MIN_CACHEABLE_CHARS", "999")
    b = _construct_bypassing_sdk(
        max_retries=1, base_delay=0.0, min_cacheable_chars=100,
    )
    assert b.max_retries == 1
    assert b.base_delay == 0.0
    assert b.min_cacheable_chars == 100


def test_backend_env_vars_tune_knobs_when_no_kwargs(monkeypatch) -> None:
    monkeypatch.setenv("KGSPIN_GEMINI_MAX_RETRIES", "5")
    monkeypatch.setenv("KGSPIN_GEMINI_BASE_DELAY", "0.25")
    monkeypatch.setenv("KGSPIN_GEMINI_MIN_CACHEABLE_CHARS", "1024")
    b = _construct_bypassing_sdk()
    assert b.max_retries == 5
    assert b.base_delay == 0.25
    assert b.min_cacheable_chars == 1024


def test_retry_loop_consumes_max_retries_value(monkeypatch) -> None:
    """End-to-end: ``_execute_with_retry`` reads ``self.max_retries`` so
    an override actually changes how many attempts the loop makes."""
    b = _construct_bypassing_sdk(max_retries=2, base_delay=0.0)

    attempts: list[int] = []

    def always_429():
        attempts.append(1)
        raise RuntimeError("HTTP 429 rate limited")

    with pytest.raises(RuntimeError):
        b._execute_with_retry(always_429)
    assert len(attempts) == 2
