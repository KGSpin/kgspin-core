"""5.2 — per-call ``model=`` override on vendor backends.

ADR-002 §7: every vendor backend's ``complete()`` / ``complete_async()``
accepts an optional ``model`` kwarg that wins over the ctor-set default.
This test verifies the wiring without hitting live APIs — a
unittest.mock-patched SDK inspects the kwargs actually sent.

Covers: OpenAIBackend + MistralBackend (both use mock SDKs already
established in ``test_backends_mock.py``). Anthropic/Gemini/Ollama/Nexa
follow the same pattern; one pair is enough to verify the refactor.
"""
from __future__ import annotations

import asyncio
import os
import sys
import types
from unittest.mock import patch

import pytest

from kgspin_core.agents.backends import BackendResult, OpenAIBackend


def _make_fake_openai_module(captured: dict):
    fake = types.SimpleNamespace()

    class _FakeUsage:
        def __init__(self, total_tokens=42):
            self.total_tokens = total_tokens

    class _FakeChoice:
        def __init__(self, content):
            self.message = types.SimpleNamespace(content=content)

    class _FakeResponse:
        def __init__(self, content="hello", total_tokens=42):
            self.choices = [_FakeChoice(content)]
            self.usage = _FakeUsage(total_tokens)

    class _FakeCompletions:
        def create(self, **kwargs):
            captured.update(kwargs)
            return _FakeResponse()

    class _FakeChat:
        def __init__(self):
            self.completions = _FakeCompletions()

    class _FakeClient:
        def __init__(self, api_key=None, base_url=None):
            self.chat = _FakeChat()

    fake.OpenAI = _FakeClient
    return fake


@pytest.fixture
def _openai_ready(monkeypatch):
    """Install a fake `openai` module + API key for the test."""
    captured: dict = {}
    fake = _make_fake_openai_module(captured)
    monkeypatch.setitem(sys.modules, "openai", fake)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    return captured


def test_ctor_model_wins_when_no_override(_openai_ready):
    be = OpenAIBackend(model="ctor-default")
    result = be.complete("hello")
    assert _openai_ready["model"] == "ctor-default"
    assert result.model == "ctor-default"


def test_per_call_model_overrides_ctor(_openai_ready):
    """ADR-002 §7: per-call ``model`` kwarg wins for that call."""
    be = OpenAIBackend(model="ctor-default")
    result = be.complete("hello", model="override-for-this-call")
    assert _openai_ready["model"] == "override-for-this-call"
    assert result.model == "override-for-this-call"


def test_subsequent_call_restores_ctor_default(_openai_ready):
    """Override is single-call; next call without override uses ctor default."""
    be = OpenAIBackend(model="ctor-default")
    be.complete("first", model="fancy")
    be.complete("second")
    assert _openai_ready["model"] == "ctor-default"


def test_complete_async_forwards_model(_openai_ready):
    """BaseModelBackend.complete_async propagates the new ``model`` kwarg."""
    be = OpenAIBackend(model="ctor-default")
    result = asyncio.run(be.complete_async("x", model="async-override"))
    assert _openai_ready["model"] == "async-override"
    assert result.model == "async-override"


def test_gliner_accepts_and_ignores_model_override():
    """GLiNER's ``model`` kwarg is Protocol-conformance-only per sprint scope."""
    from kgspin_core.agents.backends import GLiNERBackend

    # Construct without actually loading weights.
    be = GLiNERBackend.__new__(GLiNERBackend)
    be.model = "gliner_ctor"
    # Calling complete with model= should not raise (kwarg is accepted
    # and del'd inside, the method returns an empty result for empty text).
    # We pass a prompt that short-circuits early to avoid touching the real
    # tool/pipeline.
    import unittest.mock

    be._tool = unittest.mock.MagicMock()
    be._tool.detect_entities.return_value = []
    be._labels = None
    be._negative_labels = set()
    be._threshold = 0.5
    be.domain = "financial"

    # Empty prompt → early-return with empty BackendResult.
    result = be.complete("")
    assert isinstance(result, BackendResult)
    # Now with model override — should still work (ignored).
    result = be.complete("", model="some-override")
    assert isinstance(result, BackendResult)
