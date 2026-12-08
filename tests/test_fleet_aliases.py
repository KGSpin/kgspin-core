"""fleet-alias resolution tests.

Covers the four resolution paths:
    1. literal vendor passthrough
    2. explicit aliases dict
    3. env-var resolution (KGSPIN_PRIMARY_BACKEND etc.)
    4. unknown alias → FleetAliasResolutionError with 3-path recovery
"""
from __future__ import annotations

import os

import pytest

from kgspin_core.agents.fleet_aliases import (
    FleetAliasResolutionError,
    known_aliases,
    resolve_backend,
    supported_vendors,
)


# -----------------------------------------------------------------------------
# Path 1: literal passthrough
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "vendor",
    ["anthropic", "gemini", "ollama", "openai", "mistral", "nexa", "gliner"],
)
def test_literal_vendor_passthrough(vendor):
    """Every supported vendor name must resolve to itself, no env needed."""
    # Blow away any env-var pollution from outer shells so this really
    # exercises the literal-passthrough code path, not env resolution.
    for env_var in ("KGSPIN_PRIMARY_BACKEND", "KGSPIN_FALLBACK_BACKEND", "KGSPIN_FAST_BACKEND"):
        os.environ.pop(env_var, None)
    assert resolve_backend(vendor) == vendor


# -----------------------------------------------------------------------------
# Path 2: explicit aliases dict
# -----------------------------------------------------------------------------


def test_explicit_aliases_dict_resolves():
    aliases = {"primary_llm": "anthropic", "custom_alias": "gemini"}
    assert resolve_backend("primary_llm", aliases=aliases) == "anthropic"
    assert resolve_backend("custom_alias", aliases=aliases) == "gemini"


def test_explicit_aliases_dict_wins_over_env(monkeypatch):
    monkeypatch.setenv("KGSPIN_PRIMARY_BACKEND", "ollama")
    aliases = {"primary_llm": "anthropic"}  # dict beats env
    assert resolve_backend("primary_llm", aliases=aliases) == "anthropic"


def test_explicit_aliases_dict_with_bad_vendor_raises():
    aliases = {"primary_llm": "not-a-real-vendor"}
    with pytest.raises(FleetAliasResolutionError) as exc_info:
        resolve_backend("primary_llm", aliases=aliases)
    msg = str(exc_info.value)
    assert "not a known vendor" in msg
    assert "not-a-real-vendor" in msg


# -----------------------------------------------------------------------------
# Path 3: env-var resolution
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "alias,env_var",
    [
        ("primary_llm", "KGSPIN_PRIMARY_BACKEND"),
        ("fallback_llm", "KGSPIN_FALLBACK_BACKEND"),
        ("fast_llm", "KGSPIN_FAST_BACKEND"),
    ],
)
def test_env_var_resolution_happy_path(alias, env_var, monkeypatch):
    monkeypatch.setenv(env_var, "anthropic")
    assert resolve_backend(alias) == "anthropic"


def test_env_var_resolution_case_insensitive_and_stripped(monkeypatch):
    monkeypatch.setenv("KGSPIN_PRIMARY_BACKEND", "  Anthropic  ")
    assert resolve_backend("primary_llm") == "anthropic"


def test_env_var_points_at_bad_vendor_raises(monkeypatch):
    monkeypatch.setenv("KGSPIN_PRIMARY_BACKEND", "fakevendor")
    with pytest.raises(FleetAliasResolutionError) as exc_info:
        resolve_backend("primary_llm")
    msg = str(exc_info.value)
    assert "KGSPIN_PRIMARY_BACKEND" in msg
    assert "fakevendor" in msg


# -----------------------------------------------------------------------------
# Path 4: unknown alias → 3-path recovery message
# -----------------------------------------------------------------------------


def test_unknown_alias_raises_with_three_path_recovery(monkeypatch):
    """Unknown alias + no env + no explicit dict → fail-fast with the
    3-path recovery message VP Eng mandated (Sprint-17
    AdminServiceUnreachableError pattern)."""
    monkeypatch.delenv("KGSPIN_PRIMARY_BACKEND", raising=False)
    monkeypatch.delenv("KGSPIN_FALLBACK_BACKEND", raising=False)
    monkeypatch.delenv("KGSPIN_FAST_BACKEND", raising=False)

    with pytest.raises(FleetAliasResolutionError) as exc_info:
        resolve_backend("primary_llm", stage_name="h_module_per_chunk")
    msg = str(exc_info.value)
    # Stage context
    assert "'h_module_per_chunk'" in msg
    # Path 1 — env var
    assert "KGSPIN_PRIMARY_BACKEND" in msg
    # Path 2 — explicit dict
    assert "aliases=" in msg
    # Path 3 — literal vendor list
    for vendor in sorted(supported_vendors()):
        assert vendor in msg


def test_unknown_alias_not_in_well_known_set_still_guides(monkeypatch):
    """An alias that is neither literal nor a known alias name should
    still raise with actionable guidance (generic env var hint)."""
    monkeypatch.delenv("KGSPIN_PRIMARY_BACKEND", raising=False)

    with pytest.raises(FleetAliasResolutionError) as exc_info:
        resolve_backend("some_custom_alias", stage_name="stage-x")
    msg = str(exc_info.value)
    assert "some_custom_alias" in msg
    assert "'stage-x'" in msg
    # Generic env-var hint for aliases not in the well-known set
    assert "KGSPIN_PRIMARY_BACKEND" in msg or "KGSPIN_" in msg


def test_alias_object_attributes_populated():
    """Caller may inspect ``.alias`` + ``.stage_name`` for UI rendering
    rather than regexing the message."""
    err = FleetAliasResolutionError(alias="primary_llm", stage_name="stage-42")
    assert err.alias == "primary_llm"
    assert err.stage_name == "stage-42"


# -----------------------------------------------------------------------------
# Helper exports — admin's doctor check pulls these
# -----------------------------------------------------------------------------


def test_supported_vendors_frozen():
    vendors = supported_vendors()
    assert isinstance(vendors, frozenset)
    # Regression guard: vendor list must include the currently-supported
    # set. Adding a new vendor is explicit work in backends/ + here.
    assert "anthropic" in vendors
    assert "gemini" in vendors
    assert "ollama" in vendors
    assert "openai" in vendors
    assert "mistral" in vendors


def test_known_aliases_covers_three_canonical():
    aliases = known_aliases()
    assert {"primary_llm", "fallback_llm", "fast_llm"} <= aliases
