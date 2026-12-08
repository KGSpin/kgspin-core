"""5.2 — fleet_aliases DeprecationWarning (ADR-002 Phase 4).

fleet_aliases.resolve_backend continues to work (regression guard) but
every call now emits a DeprecationWarning, and the first call in a
process writes a one-shot "DEPRECATION: ..." line to stderr. Verifies
both signals without breaking existing resolution behavior.
"""
from __future__ import annotations

import warnings

import pytest

from kgspin_core.agents import fleet_aliases as fa


@pytest.fixture(autouse=True)
def _reset_stderr_latch(monkeypatch):
    """Every test gets a fresh latch so the "one-shot stderr" semantic
    is observable independently in each test."""
    monkeypatch.setattr(fa, "_DEPRECATION_STDERR_EMITTED", False)


def test_resolve_backend_still_returns_literal():
    """Regression: literal vendor passthrough still works."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert fa.resolve_backend("gliner") == "gliner"


def test_resolve_backend_emits_deprecation_warning():
    """Every call emits DeprecationWarning so pytest / CI filters catch it."""
    with pytest.warns(DeprecationWarning, match="LLM alias registry"):
        fa.resolve_backend("gliner")


def test_stderr_line_one_shot_per_process(monkeypatch, capsys):
    """First call writes ``DEPRECATION: ...`` to stderr; subsequent calls don't."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fa.resolve_backend("gliner")
        first = capsys.readouterr().err
        fa.resolve_backend("gliner")
        second = capsys.readouterr().err

    assert "DEPRECATION: fleet_aliases legacy path" in first
    assert "DEPRECATION" not in second


def test_explicit_aliases_dict_still_resolves():
    """Explicit aliases path still resolves a well-known alias."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        got = fa.resolve_backend(
            "primary_llm",
            aliases={"primary_llm": "gliner"},
        )
    assert got == "gliner"
