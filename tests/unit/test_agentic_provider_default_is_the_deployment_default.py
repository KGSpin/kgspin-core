"""``--provider default`` is the deployment default at run time too (the pre-check already read it so): the first
provider whose key is set, never a provider named "default". Model-free: the backend constructor is replaced."""
import types

from kgspin_core.agents.backends import openai as openai_backend
from kgspin_core.flow import agentic_bindings as ab

KEYS = ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


def _ctx(provider):
    return types.SimpleNamespace(services={"llm_provider": provider})


def test_default_with_a_key_runs_that_provider(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.setattr(openai_backend, "OpenAIBackend", lambda *a, **k: types.SimpleNamespace(model="m"))
    assert ab.provider_refusal("default") is None
    backend, ran, _model, _why = ab.resolve_backend(_ctx("default"))
    assert backend is not None and ran == "openrouter"


def test_default_with_no_key_is_the_unbound_default(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    backend, _ran, _model, why = ab.resolve_backend(_ctx("default"))
    assert backend is None and "no LLM key" in why


def test_default_is_labelled_the_deployment_default_not_a_run_request(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.setattr(openai_backend, "OpenAIBackend", lambda *a, **k: types.SimpleNamespace(model="m"))
    for request in ("default", "env"):
        _backend, _ran, _model, why = ab.resolve_backend(_ctx(request))
        assert why.startswith("deployment default"), why
    _backend, _ran, _model, why = ab.resolve_backend(_ctx("openrouter"))
    assert why.startswith("run request"), why
