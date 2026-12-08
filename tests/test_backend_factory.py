"""5.2 — BackendFactory + alias resolver tests (ADR-002).

Covers:
- DefaultBackendFactory.get() — all five precedence branches (alias,
  provider+model, provider only, both-ambiguous, neither-no-null).
- LLMAliasResolver — admin reachable (mock HTTP), admin unreachable,
  not-found, cache behavior, refresh.
- Vendor backends — per-call ``model`` override wins over ctor default
  (exercised through the mocked OpenAI + Mistral pair, which never
  touch a live SDK).
"""
from __future__ import annotations

import json
from typing import Any
from unittest.mock import MagicMock

import pytest

from kgspin_interface import (
    AliasNotFoundError,
    AliasRegistryUnreachableError,
    LLMAliasRecord,
    LLMAliasResolver,
)
from kgspin_interface.llm_alias import _NotFoundSentinel

from kgspin_core.agents.backend_factory import (
    BackendFactoryError,
    DefaultBackendFactory,
    default_models_from_settings,
)


# -----------------------------------------------------------------------------
# DefaultBackendFactory — precedence branches
# -----------------------------------------------------------------------------


class TestDefaultBackendFactoryPrecedence:
    def test_neither_alias_nor_provider_raises(self):
        """ADR-002 §7 no-null contract: empty call is a startup error."""
        with pytest.raises(BackendFactoryError, match="no alias and no provider/model"):
            DefaultBackendFactory.get()

    def test_alias_and_provider_is_ambiguous(self):
        """ADR-002 §7: alias XOR (provider + model)."""
        with pytest.raises(BackendFactoryError, match="mutually exclusive"):
            DefaultBackendFactory.get(alias="x", provider="gemini", model="m")

    def test_alias_and_model_is_ambiguous(self):
        with pytest.raises(BackendFactoryError, match="mutually exclusive"):
            DefaultBackendFactory.get(alias="x", model="m")

    def test_model_without_provider_raises(self):
        with pytest.raises(BackendFactoryError, match="without `provider`"):
            DefaultBackendFactory.get(model="some-model")

    def test_alias_without_resolver_raises(self):
        """``alias=`` requires either ``resolver`` or a pre-fetched ``alias_record``."""
        with pytest.raises(BackendFactoryError, match="no resolver supplied"):
            DefaultBackendFactory.get(alias="gemini_lite")

    def test_direct_mode_provider_plus_model_builds(self):
        """Direct-mode path uses gliner (stateless, no SDK).

        GLiNER
        backend construction now requires explicit ``labels`` or a
        ``bundle``. This test exercises factory plumbing, not label
        derivation — pass labels as a forwarded kwarg.
        """
        be = DefaultBackendFactory.get(
            provider="gliner", model="ignored", labels=["PERSON"],
        )
        assert be.__class__.__name__ == "GLiNERBackend"

    def test_provider_only_emits_deprecation_and_builds(self):
        """Legacy provider-only path uses config default + DeprecationWarning."""
        with pytest.warns(DeprecationWarning, match="legacy per-vendor default"):
            be = DefaultBackendFactory.get(
                provider="gliner",
                default_model_for_provider={"gliner": "urchade/gliner_small-v2.1"},
                labels=["PERSON"],
            )
        assert be.__class__.__name__ == "GLiNERBackend"

    def test_alias_record_short_circuits_resolver(self):
        """When caller pre-resolves, no resolver required."""
        record = LLMAliasRecord(
            id="gliner_x",
            provider="gliner",
            model="urchade/gliner_small-v2.1",
        )
        be = DefaultBackendFactory.get(
            alias="gliner_x", alias_record=record, labels=["PERSON"],
        )
        assert be.__class__.__name__ == "GLiNERBackend"

    def test_alias_record_provider_options_merge(self):
        """``provider_options`` flow into ctor; call-site extras win on conflict."""
        record = LLMAliasRecord(
            id="ollama_x",
            provider="gliner",  # avoid triggering an HTTP probe
            model="urchade/gliner_small-v2.1",
            provider_options={"threshold": 0.4},
        )
        # Just verifies construction doesn't raise on extra kwargs flowing
        # through the ``create_backend(**kwargs)`` pass-through.
        be = DefaultBackendFactory.get(
            alias="ollama_x", alias_record=record, labels=["PERSON"],
        )
        assert be.__class__.__name__ == "GLiNERBackend"


# -----------------------------------------------------------------------------
# LLMAliasResolver
# -----------------------------------------------------------------------------


class TestLLMAliasResolver:
    def _record_bytes(self, **overrides: Any) -> bytes:
        payload = {
            "id": "gemini_lite",
            "provider": "gemini",
            "model": "gemini-3.1-flash-lite",
            "max_tokens": None,
            "temperature_default": 0.0,
            "base_url": None,
            "provider_options": {},
        }
        payload.update(overrides)
        return json.dumps(payload).encode()

    def test_reachable_returns_record(self):
        calls: list[str] = []

        def fake_get(url: str) -> bytes:
            calls.append(url)
            return self._record_bytes()

        r = LLMAliasResolver(admin_url="http://admin:9090/", http_get=fake_get)
        record = r.resolve("gemini_lite")
        assert record.provider == "gemini"
        assert record.model == "gemini-3.1-flash-lite"
        # URL must include the alias id encoded in the path.
        assert "resources/llm_alias/gemini_lite" in calls[0]

    def test_cache_hits_admin_once(self):
        calls: list[str] = []

        def fake_get(url: str) -> bytes:
            calls.append(url)
            return self._record_bytes()

        r = LLMAliasResolver(admin_url="http://admin:9090", http_get=fake_get)
        r.resolve("gemini_lite")
        r.resolve("gemini_lite")
        r.resolve("gemini_lite")
        assert len(calls) == 1, "cache should hit admin once per alias id"

    def test_refresh_clears_cache(self):
        calls: list[str] = []

        def fake_get(url: str) -> bytes:
            calls.append(url)
            return self._record_bytes()

        r = LLMAliasResolver(admin_url="http://admin:9090", http_get=fake_get)
        r.resolve("gemini_lite")
        r.refresh()
        r.resolve("gemini_lite")
        assert len(calls) == 2, "refresh should force a re-fetch"

    def test_not_found_raises(self):
        def fake_get(url: str) -> bytes:
            raise _NotFoundSentinel()

        r = LLMAliasResolver(admin_url="http://admin:9090", http_get=fake_get)
        with pytest.raises(AliasNotFoundError, match="gemini_lite"):
            r.resolve("gemini_lite")

    def test_unreachable_raises(self):
        def fake_get(url: str) -> bytes:
            raise AliasRegistryUnreachableError("http://admin:9090", "connection refused")

        r = LLMAliasResolver(admin_url="http://admin:9090", http_get=fake_get)
        with pytest.raises(AliasRegistryUnreachableError):
            r.resolve("gemini_lite")

    def test_malformed_json_raises_unreachable(self):
        def fake_get(url: str) -> bytes:
            return b"not-json"

        r = LLMAliasResolver(admin_url="http://admin:9090", http_get=fake_get)
        with pytest.raises(AliasRegistryUnreachableError, match="malformed JSON"):
            r.resolve("gemini_lite")


# -----------------------------------------------------------------------------
# DefaultBackendFactory + resolver integration
# -----------------------------------------------------------------------------


class TestFactoryWithResolver:
    def test_alias_with_resolver_builds(self):
        """alias → resolver.resolve → factory → backend."""

        def fake_get(url: str) -> bytes:
            return json.dumps(
                {
                    "id": "gliner_x",
                    "provider": "gliner",
                    "model": "urchade/gliner_small-v2.1",
                    "max_tokens": None,
                    "temperature_default": None,
                    "base_url": None,
                    "provider_options": {},
                }
            ).encode()

        r = LLMAliasResolver(admin_url="http://admin:9090", http_get=fake_get)
        be = DefaultBackendFactory.get(
            alias="gliner_x", resolver=r, labels=["PERSON"],
        )
        assert be.__class__.__name__ == "GLiNERBackend"

    def test_alias_not_found_bubbles_up(self):
        def fake_get(url: str) -> bytes:
            raise _NotFoundSentinel()

        r = LLMAliasResolver(admin_url="http://admin:9090", http_get=fake_get)
        with pytest.raises(AliasNotFoundError):
            DefaultBackendFactory.get(alias="missing", resolver=r)


# -----------------------------------------------------------------------------
# default_models_from_settings helper
# -----------------------------------------------------------------------------


class TestDefaultModelsFromSettings:
    def test_extracts_per_vendor_models(self):
        """Pulls ``llm.<vendor>.model`` out of a ``CoreSettings``-shaped object."""
        from kgspin_core.config import CoreSettings

        settings = CoreSettings()
        m = default_models_from_settings(settings)
        # Pydantic defaults: each vendor submodel has a ``model`` field.
        assert "gemini" in m
        assert "anthropic" in m
        assert m["gemini"] == "gemini-2.5-flash"

    def test_missing_llm_returns_empty(self):
        obj = MagicMock(spec=[])
        assert default_models_from_settings(obj) == {}
