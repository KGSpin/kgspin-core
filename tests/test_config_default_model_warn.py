"""Wave B Task 5d — prod-env WARN on default model names.

The shipped defaults (e.g. ``gpt-4o-mini``,
``gemini-2.5-flash``) are convenient for first-run dev but are almost
always the wrong choice for a production deployment — pricing,
latency, and quality tuning are deployment-specific. Pre-Wave-B the
pipeline would silently pick up whatever the repo happened to ship.

Wave B Task 5d adds a one-time WARN at ``load_settings`` time when
``KGSPIN_ENV=prod`` AND any backend is still on its default model. The
message names both silencing mechanisms (config key + env var) so the
operator can fix it without grepping the source tree.
"""

from __future__ import annotations

import logging

import pytest

from kgspin_core.config import (
    CoreSettings,
    _BACKEND_DEFAULT_MODELS,
    _is_prod_env,
    _warn_on_default_models_in_prod,
)


def test_is_prod_env_accepts_prod_and_production(monkeypatch) -> None:
    for raw in ("prod", "Prod", "PROD", "production", "Production"):
        monkeypatch.setenv("KGSPIN_ENV", raw)
        assert _is_prod_env() is True
    for raw in ("", "dev", "staging", "ci", "test"):
        monkeypatch.setenv("KGSPIN_ENV", raw)
        assert _is_prod_env() is False


def test_no_warn_when_env_is_not_prod(
    monkeypatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Fresh-install dev path must stay silent — the WARN is only
    useful when the operator is actually running against real
    deployments."""
    monkeypatch.setenv("KGSPIN_ENV", "dev")
    settings = CoreSettings()  # All defaults.
    with caplog.at_level(logging.WARNING, logger="kgspin_core.config"):
        _warn_on_default_models_in_prod(settings)
    assert not caplog.records


def test_warn_once_per_default_backend_in_prod(
    monkeypatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """With no overrides, every backend is still on its default — the
    WARN must fire once per backend and the message must name the
    exact env var + config key that silences it."""
    monkeypatch.setenv("KGSPIN_ENV", "prod")
    settings = CoreSettings()
    with caplog.at_level(logging.WARNING, logger="kgspin_core.config"):
        _warn_on_default_models_in_prod(settings)

    warn_messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    # One warning per configured backend.
    assert len(warn_messages) == len(_BACKEND_DEFAULT_MODELS)

    # Every message must mention BOTH the backend name and the env var
    # so the operator can remediate without grepping the source tree.
    for attr, _field, default_value, env_var in _BACKEND_DEFAULT_MODELS:
        matching = [m for m in warn_messages if env_var in m and default_value in m]
        assert matching, (
            f"No WARN mentions both {env_var} and default {default_value!r} "
            f"for backend {attr}"
        )


def test_pinned_model_suppresses_warn_for_that_backend(
    monkeypatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """If the operator pinned ``gemini.model`` away from the default,
    that backend's WARN must not fire — but the OTHER backends (still
    on defaults) must still WARN."""
    monkeypatch.setenv("KGSPIN_ENV", "prod")
    settings = CoreSettings.model_validate(
        {"llm": {"gemini": {"model": "gemini-2.5-pro"}}},
    )
    with caplog.at_level(logging.WARNING, logger="kgspin_core.config"):
        _warn_on_default_models_in_prod(settings)

    warn_messages = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert not any("'gemini'" in m for m in warn_messages)
    assert any("'anthropic'" in m for m in warn_messages)


def test_warn_message_mentions_actionable_knobs(
    monkeypatch, caplog: pytest.LogCaptureFixture,
) -> None:
    """Every WARN must include the config-yaml path AND the env-var
    name so the operator has two explicit ways to silence it."""
    monkeypatch.setenv("KGSPIN_ENV", "prod")
    settings = CoreSettings()
    with caplog.at_level(logging.WARNING, logger="kgspin_core.config"):
        _warn_on_default_models_in_prod(settings)

    for record in caplog.records:
        msg = record.getMessage()
        assert "config.yaml" in msg
        assert "env var" in msg
        assert "llm." in msg  # config-yaml dotted key
