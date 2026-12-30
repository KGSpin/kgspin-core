"""
Mock tests for OpenAI and Mistral backends.

Validates the request / response wiring of OpenAIBackend
and MistralBackend without a live API key. The SDK clients are replaced
with a unittest.mock so we exercise:

  - the chosen SDK entry point (openai.OpenAI, mistralai.client.Mistral)
  - the chat-message construction (system_prompt + user prompt)
  - the response parsing (text extraction + token counting)
  - the BackendResult dataclass shape
  - the BaseModelBackend.complete_async wrapper

Graduates these backends from "UNTESTED scaffolding" to "Mock-verified".

Run with:  uv run python -m pytest tests/test_backends_mock.py -v
"""

import asyncio
import os
import sys
import types
from unittest.mock import patch

import pytest

from kgspin_core.agents.backends import (
    BackendResult,
    BaseModelBackend,
    OpenAIBackend,
    MistralBackend,
)


# ---------------------------------------------------------------------------
# OpenAI fixtures
# ---------------------------------------------------------------------------

def _make_fake_openai_module():
    """Build a fake `openai` module just sufficient for OpenAIBackend.__init__."""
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

    class _FakeChat:
        def __init__(self):
            self.completions = self
            self.last_call_kwargs = None

        def create(self, **kwargs):
            self.last_call_kwargs = kwargs
            return _FakeResponse(content='{"ok": true}', total_tokens=123)

    class _FakeOpenAI:
        last_init_kwargs = None

        def __init__(self, **kwargs):
            type(self).last_init_kwargs = kwargs
            self.chat = _FakeChat()

    fake.OpenAI = _FakeOpenAI
    return fake


# ---------------------------------------------------------------------------
# Mistral fixtures
# ---------------------------------------------------------------------------

def _make_fake_mistralai_module_pair():
    """Build fake `mistralai` and `mistralai.client` modules for MistralBackend."""
    pkg = types.ModuleType("mistralai")
    client_mod = types.ModuleType("mistralai.client")

    class _FakeUsage:
        def __init__(self, total_tokens=99):
            self.total_tokens = total_tokens

    class _FakeChoice:
        def __init__(self, content):
            self.message = types.SimpleNamespace(content=content)

    class _FakeResponse:
        def __init__(self, content, total_tokens=99):
            self.choices = [_FakeChoice(content)]
            self.usage = _FakeUsage(total_tokens)

    class _FakeChat:
        def __init__(self):
            self.last_call_kwargs = None

        def complete(self, **kwargs):
            self.last_call_kwargs = kwargs
            return _FakeResponse(content='{"ok": true}', total_tokens=99)

    class _FakeMistral:
        last_init_kwargs = None

        def __init__(self, **kwargs):
            type(self).last_init_kwargs = kwargs
            self.chat = _FakeChat()

    client_mod.Mistral = _FakeMistral
    pkg.client = client_mod
    return pkg, client_mod


# ---------------------------------------------------------------------------
# OpenAI tests
# ---------------------------------------------------------------------------

class TestOpenAIBackendMock:
    def setup_method(self):
        self.fake_openai = _make_fake_openai_module()
        self._patch = patch.dict(sys.modules, {"openai": self.fake_openai})
        self._patch.start()
        os.environ["OPENAI_API_KEY"] = "sk-test-key-for-mocks-only"

    def teardown_method(self):
        self._patch.stop()
        os.environ.pop("OPENAI_API_KEY", None)

    def test_init_uses_openai_OpenAI_entrypoint(self):
        backend = OpenAIBackend(model="m")
        assert backend.client is not None
        assert self.fake_openai.OpenAI.last_init_kwargs == {
            "api_key": "sk-test-key-for-mocks-only"
        }

    def test_init_raises_without_api_key(self):
        os.environ.pop("OPENAI_API_KEY", None)
        with pytest.raises(ValueError, match="OPENAI_API_KEY"):
            OpenAIBackend(model="m")

    def test_complete_builds_user_message_and_returns_BackendResult(self):
        backend = OpenAIBackend(model="gpt-4o-mini")
        result = backend.complete("hello world", max_tokens=512, temperature=0.2)
        assert isinstance(result, BackendResult)
        assert result.text == '{"ok": true}'
        assert result.tokens_used == 123
        assert result.model == "gpt-4o-mini"
        kwargs = backend.client.chat.last_call_kwargs
        assert kwargs["model"] == "gpt-4o-mini"
        assert kwargs["max_tokens"] == 512
        assert kwargs["temperature"] == 0.2
        assert kwargs["messages"] == [{"role": "user", "content": "hello world"}]

    def test_complete_includes_system_prompt_when_provided(self):
        backend = OpenAIBackend(model="m")
        backend.complete("user prompt", system_prompt="you are a kg extractor")
        kwargs = backend.client.chat.last_call_kwargs
        assert kwargs["messages"] == [
            {"role": "system", "content": "you are a kg extractor"},
            {"role": "user", "content": "user prompt"},
        ]

    def test_inherits_BaseModelBackend(self):
        backend = OpenAIBackend(model="m")
        assert isinstance(backend, BaseModelBackend)
        assert hasattr(backend, "complete_async")

    def test_complete_async_returns_BackendResult(self):
        backend = OpenAIBackend(model="m")
        result = asyncio.run(backend.complete_async("hello"))
        assert isinstance(result, BackendResult)
        assert result.text == '{"ok": true}'

    def test_base_url_forwarded_to_openai_client(self):
        # sprint llm-validation-20260523: OpenRouter routing path.
        backend = OpenAIBackend(
            model="deepseek/deepseek-v4-flash",
            base_url="https://openrouter.ai/api/v1",
        )
        init = self.fake_openai.OpenAI.last_init_kwargs
        assert init["base_url"] == "https://openrouter.ai/api/v1"
        assert init["api_key"] == "sk-test-key-for-mocks-only"
        assert backend.base_url == "https://openrouter.ai/api/v1"

    def test_api_key_env_picks_alternate_env_var(self):
        # Remove the OpenAI key so the alternate env var is the only source.
        os.environ.pop("OPENAI_API_KEY", None)
        os.environ["OPENROUTER_API_KEY"] = "or-sk-mock"
        try:
            backend = OpenAIBackend(
                model="deepseek/deepseek-v4-flash",
                base_url="https://openrouter.ai/api/v1",
                api_key_env="OPENROUTER_API_KEY",
            )
            init = self.fake_openai.OpenAI.last_init_kwargs
            assert init["api_key"] == "or-sk-mock"
            assert init["base_url"] == "https://openrouter.ai/api/v1"
            assert backend.api_key_env == "OPENROUTER_API_KEY"
        finally:
            os.environ.pop("OPENROUTER_API_KEY", None)

    def test_missing_alternate_env_var_raises_with_var_name(self):
        os.environ.pop("OPENAI_API_KEY", None)
        os.environ.pop("OPENROUTER_API_KEY", None)
        with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
            OpenAIBackend(model="m", api_key_env="OPENROUTER_API_KEY")

    def test_timeout_forwarded_to_openai_client(self):
        # Phase-3 curation: socket-level timeout replaces the SIGALRM
        # no-op guard. The OpenAI SDK raises APITimeoutError after the
        # deadline; bounds the wedge to N seconds, not 28+ min.
        backend = OpenAIBackend(model="m", timeout=120.0)
        assert self.fake_openai.OpenAI.last_init_kwargs["timeout"] == 120.0
        assert backend.timeout == 120.0

    def test_no_timeout_omits_kwarg(self):
        # Don't pass timeout=None to the SDK — leave the SDK default in
        # place when the caller does not opt in.
        OpenAIBackend(model="m")
        assert "timeout" not in self.fake_openai.OpenAI.last_init_kwargs

    def test_provider_routing_forwarded_via_extra_body(self):
        # OpenRouter routing pin: { "provider": { "order": [...], "allow_fallbacks": False } }
        # rides on the chat completion's extra_body field. Required to
        # reduce the 340-vs-304 non-determinism observed in validation.
        routing = {
            "provider": {"order": ["deepseek"], "allow_fallbacks": False},
        }
        backend = OpenAIBackend(model="m", provider_routing=routing)
        backend.complete("hello")
        call_kwargs = backend.client.chat.last_call_kwargs
        assert call_kwargs["extra_body"] == routing

    def test_no_provider_routing_omits_extra_body(self):
        # Default OpenAI cloud path: no extra_body sent.
        backend = OpenAIBackend(model="m")
        backend.complete("hello")
        call_kwargs = backend.client.chat.last_call_kwargs
        assert "extra_body" not in call_kwargs

    # -- D-2 token accounting.
    # 29 OpenRouter/deepseek calls reported 0 tokens: some OpenAI-compatible
    # upstreams omit ``total_tokens`` (or the whole usage block). The
    # backend now falls back to prompt+completion and warns when usage is
    # absent instead of silently masking cost.

    def _respond_with(self, backend, usage):
        response = types.SimpleNamespace(
            choices=[types.SimpleNamespace(
                message=types.SimpleNamespace(content='{"ok": true}'),
            )],
            usage=usage,
        )
        backend.client.chat.completions.create = lambda **kwargs: response

    def test_tokens_fall_back_to_prompt_plus_completion(self):
        backend = OpenAIBackend(model="deepseek/deepseek-v4-flash")
        self._respond_with(backend, types.SimpleNamespace(
            total_tokens=None, prompt_tokens=1200, completion_tokens=345,
        ))
        result = backend.complete("hello")
        assert result.tokens_used == 1545

    def test_missing_usage_block_reads_zero_and_warns(self, caplog):
        import logging as _logging

        from kgspin_core.agents.backends import openai as openai_mod

        openai_mod._USAGE_WARNED.clear()
        backend = OpenAIBackend(
            model="deepseek/deepseek-v4-flash",
            base_url="https://openrouter.ai/api/v1",
        )
        self._respond_with(backend, None)
        with caplog.at_level(_logging.WARNING, logger="kgspin_core.agents.backends.openai"):
            first = backend.complete("hello")
            second = backend.complete("hello again")
        assert first.tokens_used == 0
        assert second.tokens_used == 0
        warnings = [r for r in caplog.records if "no usable usage block" in r.message]
        assert len(warnings) == 1  # once per (base_url, model), not per call

    def test_total_tokens_still_wins_when_present(self):
        backend = OpenAIBackend(model="m")
        self._respond_with(backend, types.SimpleNamespace(
            total_tokens=777, prompt_tokens=1, completion_tokens=1,
        ))
        assert backend.complete("hello").tokens_used == 777


# ---------------------------------------------------------------------------
# Mistral tests
# ---------------------------------------------------------------------------

class TestMistralBackendMock:
    def setup_method(self):
        self.pkg, self.client_mod = _make_fake_mistralai_module_pair()
        self._patch = patch.dict(
            sys.modules,
            {"mistralai": self.pkg, "mistralai.client": self.client_mod},
        )
        self._patch.start()
        os.environ["MISTRAL_API_KEY"] = "test-mistral-key"

    def teardown_method(self):
        self._patch.stop()
        os.environ.pop("MISTRAL_API_KEY", None)

    def test_init_uses_mistralai_client_Mistral_entrypoint(self):
        backend = MistralBackend(model="m")
        assert backend.client is not None
        assert self.client_mod.Mistral.last_init_kwargs == {
            "api_key": "test-mistral-key"
        }

    def test_init_raises_without_api_key(self):
        os.environ.pop("MISTRAL_API_KEY", None)
        with pytest.raises(ValueError, match="MISTRAL_API_KEY"):
            MistralBackend(model="m")

    def test_complete_builds_messages_and_returns_BackendResult(self):
        backend = MistralBackend(model="mistral-large-latest")
        result = backend.complete("hello", max_tokens=256, temperature=0.1)
        assert isinstance(result, BackendResult)
        assert result.text == '{"ok": true}'
        assert result.tokens_used == 99
        assert result.model == "mistral-large-latest"
        kwargs = backend.client.chat.last_call_kwargs
        assert kwargs["model"] == "mistral-large-latest"
        assert kwargs["max_tokens"] == 256
        assert kwargs["temperature"] == 0.1
        assert kwargs["messages"] == [{"role": "user", "content": "hello"}]

    def test_complete_includes_system_prompt_when_provided(self):
        backend = MistralBackend(model="m")
        backend.complete("user", system_prompt="you are a kg extractor")
        kwargs = backend.client.chat.last_call_kwargs
        assert kwargs["messages"] == [
            {"role": "system", "content": "you are a kg extractor"},
            {"role": "user", "content": "user"},
        ]

    def test_inherits_BaseModelBackend(self):
        backend = MistralBackend(model="m")
        assert isinstance(backend, BaseModelBackend)
        assert hasattr(backend, "complete_async")

    def test_complete_async_returns_BackendResult(self):
        backend = MistralBackend(model="m")
        result = asyncio.run(backend.complete_async("hello"))
        assert isinstance(result, BackendResult)
        assert result.tokens_used == 99
