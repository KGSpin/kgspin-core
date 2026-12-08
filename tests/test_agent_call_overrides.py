"""5.2 — per-call ``llm_alias`` / ``llm_provider`` / ``llm_model``
overrides on agent classes (ADR-002 §7).

Covers:
- ``HModuleAgent.extract`` + ``extract_async`` — override wins over ctor.
- ``PatternCompilerAgent._generate_positive_examples`` / ``_generate_negative_examples``.
- ``QHeadValidator.validate`` — override vs rules-only path.
- ``HModuleResolver.resolve`` — deprecated but plumbed.

Tests use a MagicMock backend to verify which backend each call routed to
without touching vendor SDKs (memory note: LLM tests skip by default).
"""
from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from kgspin_interface import BackendResult, LLMAliasRecord

from kgspin_core.agents._call_site_overrides import (
    resolve_call_backend,
    validate_call_overrides,
)
from kgspin_core.agents.backend_factory import (
    BackendFactoryError,
    DefaultBackendFactory,
)
from kgspin_core.q_head.validator import (
    QHeadValidator,
    ValidationCandidate,
    ValidationDecision,
)

# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT (pass 2). Each exercised code this sprint deleted; every one was
# confirmed by `pytest --tb=line` to fail on a ModuleNotFoundError naming a
# deleted module, not on an assertion.
#
# Removed:
#   TestHModuleAgentOverrides::test_async_override_routes_through_factory
#   TestHModuleAgentOverrides::test_default_backend_used_when_no_override
#   TestHModuleAgentOverrides::test_override_routes_through_factory
# --------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# _call_site_overrides helper
# -----------------------------------------------------------------------------


class TestValidateCallOverrides:
    def test_neither_is_ok(self):
        # Validation accepts "no overrides"; the caller then falls back
        # to its ctor-set backend.
        validate_call_overrides(
            llm_alias=None, llm_provider=None, llm_model=None, where="test"
        )

    def test_alias_alone_is_ok(self):
        validate_call_overrides(
            llm_alias="x", llm_provider=None, llm_model=None, where="test"
        )

    def test_provider_plus_model_is_ok(self):
        validate_call_overrides(
            llm_alias=None, llm_provider="p", llm_model="m", where="test"
        )

    def test_alias_and_provider_raises(self):
        with pytest.raises(BackendFactoryError, match="mutually exclusive"):
            validate_call_overrides(
                llm_alias="x", llm_provider="p", llm_model="m", where="test"
            )

    def test_provider_without_model_raises(self):
        with pytest.raises(BackendFactoryError, match="requires both"):
            validate_call_overrides(
                llm_alias=None, llm_provider="p", llm_model=None, where="test"
            )

    def test_model_without_provider_raises(self):
        with pytest.raises(BackendFactoryError, match="requires both"):
            validate_call_overrides(
                llm_alias=None, llm_provider=None, llm_model="m", where="test"
            )


class TestResolveCallBackend:
    def test_no_override_uses_default(self):
        default = MagicMock(name="default_backend")
        got = resolve_call_backend(
            default,
            llm_alias=None,
            llm_provider=None,
            llm_model=None,
            where="t",
        )
        assert got is default

    def test_no_override_and_no_default_raises(self):
        with pytest.raises(BackendFactoryError, match="no backend"):
            resolve_call_backend(
                None,
                llm_alias=None,
                llm_provider=None,
                llm_model=None,
                where="t",
            )

    def test_override_builds_via_factory(self):
        """Override routes through factory.get() — test via a stub factory."""
        default = MagicMock(name="default_backend")
        fresh = MagicMock(name="fresh_backend")

        class StubFactory:
            @staticmethod
            def get(**kwargs):
                assert kwargs["provider"] == "gliner"
                assert kwargs["model"] == "override-model"
                return fresh

        got = resolve_call_backend(
            default,
            llm_alias=None,
            llm_provider="gliner",
            llm_model="override-model",
            where="t",
            factory=StubFactory,
        )
        assert got is fresh
        assert got is not default


# -----------------------------------------------------------------------------
# QHeadValidator — call-time override
# -----------------------------------------------------------------------------


class TestQHeadValidatorOverrides:
    def _candidate(self) -> ValidationCandidate:
        return ValidationCandidate(
            subject_text="Alice",
            subject_type="PERSON",
            predicate="is_executive",
            object_text="Acme",
            object_type="ORGANIZATION",
            evidence_sentence="Alice serves as CEO of Acme.",
            fingerprint_similarity=0.5,
            chunk_id="c0",
        )

    def test_rules_only_when_no_backend_and_no_override(self):
        """Preserve pre-Sprint-0.5.2 behavior: no backend → heuristics only."""
        v = QHeadValidator(backend=None)
        result = asyncio.run(v.validate(self._candidate()))
        # rule-based check accepts Alice/is_executive/Acme
        assert result.decision in {ValidationDecision.ACCEPT, ValidationDecision.REJECT}
        # and didn't crash — no LLM call was attempted.

    def test_override_without_backend_uses_factory(self):
        """No ctor backend, but a call-time override arrives → factory resolves."""
        fake_backend = MagicMock()
        fake_backend.complete.return_value = BackendResult(
            text='{"decision": "accept", "confidence": 0.9, "rationale": "ok"}',
            tokens_used=42,
            model="override",
        )

        class StubFactory:
            @staticmethod
            def get(**kwargs):
                assert kwargs["provider"] == "gliner"
                return fake_backend

        v = QHeadValidator(backend=None, factory=StubFactory)
        result = asyncio.run(
            v.validate(
                self._candidate(),
                llm_provider="gliner",
                llm_model="anything",
            )
        )
        assert result.decision == ValidationDecision.ACCEPT
        fake_backend.complete.assert_called_once()

    def test_ambiguous_override_raises(self):
        v = QHeadValidator(backend=None)
        with pytest.raises(BackendFactoryError):
            asyncio.run(
                v.validate(
                    self._candidate(),
                    llm_alias="x",
                    llm_provider="gliner",
                    llm_model="m",
                )
            )


# -----------------------------------------------------------------------------
# HModuleAgent — call-time override (sync + async)
# -----------------------------------------------------------------------------




# -----------------------------------------------------------------------------
# HModuleResolver — deprecated but plumbed
# -----------------------------------------------------------------------------


# TestHModuleResolverOverrides REMOVED: ``HModuleResolver`` is deleted (vocabulary review rule 5, G8).


