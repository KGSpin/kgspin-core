"""An agentic run with no usable LLM provider is refused before it starts, for every provider, in one line.

Before: with no key, the default provider, openrouter, and the unknown names openai and local finished with exit 0
and an empty graph; anthropic built a client with no key and every call failed with a TypeError that was ledgered
per chunk (exit 0, empty graph); gemini printed a traceback before its refusal line. Now the runner checks the
provider before any model loads (exit 2, one line naming the environment variable, nothing written); a provider
error that rejects the credentials refuses the run instead of finishing it empty; and a ``ProviderUnbuildable``
that does reach the runner is reported without a traceback.

No key, no network, no model: providers are checked by name, environment and installed client package only.
"""
from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

from kgspin_core.flow import agentic_bindings as ab

REPO = Path(__file__).resolve().parents[2]
KEYS = ("OPENROUTER_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")


@pytest.fixture
def no_keys(monkeypatch):
    for k in KEYS:
        monkeypatch.delenv(k, raising=False)


@pytest.fixture
def all_sdks(monkeypatch):
    """Every provider's client package reads as installed, so the check reaches the key."""
    monkeypatch.setattr(ab, "_sdk_present", lambda _module: True)


def _runner():
    spec = importlib.util.spec_from_file_location("_runner_provider_test", REPO / "scripts/spec/run_extract.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RUNNER = _runner()


def _args(provider="", slots=(), model="m", upstream=""):
    return types.SimpleNamespace(flow="agentic_flash", provider=provider, model=model, upstream=upstream,
                                 reasoning="", model_slot=list(slots))


def _flow(*names):
    return types.SimpleNamespace(steps=[types.SimpleNamespace(name=n, knobs={}) for n in names])


AGENTIC = _flow("agentic_extract", "enforce_schema", "admit")

# provider request -> a fragment the refusal must carry (the environment variable, or the supported list)
EXPECTED = {
    "": "no LLM provider is named (the run must name both; there is no default)",
    "default": "use openrouter (OPENROUTER_API_KEY), gemini (GEMINI_API_KEY) or anthropic (ANTHROPIC_API_KEY)",
    "env": "use openrouter (OPENROUTER_API_KEY), gemini (GEMINI_API_KEY) or anthropic (ANTHROPIC_API_KEY)",
    "openrouter": "OPENROUTER_API_KEY is not set",
    "anthropic": "ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN is not set",
    "gemini": "GEMINI_API_KEY or GOOGLE_GENAI_API_KEY is not set",
    "openai": "use openrouter (OPENROUTER_API_KEY), gemini (GEMINI_API_KEY) or anthropic (ANTHROPIC_API_KEY)",
    "local": "use openrouter (OPENROUTER_API_KEY), gemini (GEMINI_API_KEY) or anthropic (ANTHROPIC_API_KEY)",
}


@pytest.mark.usefixtures("no_keys", "all_sdks")
@pytest.mark.parametrize("provider", list(EXPECTED))
def test_every_provider_with_no_key_is_refused_in_one_line_naming_the_variable(provider):
    line = RUNNER._llm_provider_refusal(_args(provider), AGENTIC, None)
    assert line is not None and "\n" not in line
    assert line.startswith("REFUSED: --flow agentic_flash calls an LLM (agentic_extract); ")
    assert EXPECTED[provider] in line
    assert line.endswith("No LLM call was made and nothing was written.")
    assert RUNNER.PROVIDER_REFUSED_RC != 0


@pytest.mark.usefixtures("no_keys")
@pytest.mark.parametrize(("provider", "key", "extra"), [
    ("openrouter", "OPENROUTER_API_KEY", "openai"),
    ("gemini", "GEMINI_API_KEY", "gemini"),
    ("anthropic", "ANTHROPIC_API_KEY", "anthropic"),
])
def test_a_key_without_its_client_package_names_the_extra(monkeypatch, provider, key, extra):
    monkeypatch.setenv(key, "dummy")
    monkeypatch.setattr(ab, "_sdk_present", lambda _module: False)
    assert ab.provider_refusal(provider, "m").endswith(f"pip install 'kgspin-core[{extra}]'")


@pytest.mark.usefixtures("no_keys", "all_sdks")
def test_a_key_and_a_client_package_pass(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    assert ab.provider_refusal("gemini", "m") is None
    assert RUNNER._llm_provider_refusal(_args("gemini"), AGENTIC, None) is None


@pytest.mark.usefixtures("no_keys", "all_sdks")
def test_a_named_model_slot_is_checked_too(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    line = RUNNER._llm_provider_refusal(_args("openrouter", ["judge=anthropic:m"]), AGENTIC, None)
    assert "model_slot 'judge': provider anthropic: ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN is not set" in line


@pytest.mark.usefixtures("no_keys", "all_sdks")
def test_no_check_when_no_llm_is_called_or_the_replies_are_saved_ones():
    assert RUNNER._llm_provider_refusal(_args("anthropic"), _flow("admit"), None) is None
    replay = RUNNER.ReplayBackend({}, "saved.json", "lorem", "lorem-1")
    assert RUNNER._llm_provider_refusal(_args("anthropic"), AGENTIC, replay) is None  # --replay needs no key


@pytest.mark.usefixtures("all_sdks")
@pytest.mark.parametrize(("provider", "model", "missing"), [
    ("openrouter", "", "no LLM model is named"), ("", "m", "no LLM provider is named"),
    ("", "", "no LLM provider and model is named")])
def test_a_key_that_is_set_picks_no_provider_and_no_model(monkeypatch, provider, model, missing):
    """Every key is present; the run still has to name both, and the step is never reached."""
    for k in KEYS:
        monkeypatch.setenv(k, "dummy")
    assert ab.provider_refusal(provider, model).startswith(missing)
    assert missing in RUNNER._llm_provider_refusal(_args(provider, model=model), AGENTIC, None)
    with pytest.raises(ab.ProviderUnbuildable, match=missing):
        ab.resolve_backend(types.SimpleNamespace(services={"llm_provider": provider, "llm_model": model}))


def _saved(tmp_path, **named):
    import json
    path = tmp_path / "replies.json"
    path.write_text(json.dumps({"responses": {}, **named}), encoding="utf-8")
    return path


def test_a_replay_records_the_provider_and_model_saved_with_the_replies(tmp_path):
    path = _saved(tmp_path, provider="lorem", model="lorem-1")
    replay = RUNNER.ReplayBackend.from_file(path)
    assert (replay.provider, replay.model, replay.from_saved_record) == ("lorem", "lorem-1", True)
    with pytest.raises(SystemExit, match="is not what the replies in"):
        RUNNER.ReplayBackend.from_file(path, model="lorem-2")


def test_a_replay_of_replies_that_name_no_model_asks_for_it(tmp_path):
    path = _saved(tmp_path)
    line = RUNNER._llm_provider_refusal(_args(model=""), AGENTIC, RUNNER.ReplayBackend.from_file(path))
    assert "do not name the provider and model they were saved with; pass --provider and --model" in line
    named = RUNNER.ReplayBackend.from_file(path, provider="lorem", model="lorem-1")
    assert (named.provider, named.model) == ("lorem", "lorem-1")
    assert RUNNER._llm_provider_refusal(_args("lorem", model="lorem-1"), AGENTIC, named) is None


@pytest.mark.usefixtures("no_keys", "all_sdks")
def test_the_engine_refuses_an_agentic_flow_before_its_first_step(monkeypatch):
    """A library caller is refused as the runner's is: no step runs, so nothing is read and nothing is called."""
    import yaml

    from kgspin_core.flow.compiler import compile_flow
    from kgspin_core.flow.executor import Bindings, Executor
    path = REPO / "tests" / "fixtures" / "flows" / "agentic_flash.FLOW.yaml"
    flow = compile_flow(yaml.safe_load(path.read_text(encoding="utf-8")))
    ran = []

    def handler(_state, step, _ctx):
        ran.append(step.name)
        return {}
    bindings = Bindings({s.name: handler for s in flow.steps})
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    for services, why in (({}, "no LLM provider and model is named"),
                          ({"llm_provider": "openrouter"}, "no LLM model is named"),
                          ({"llm_provider": "gemini", "llm_model": "m"}, "GEMINI_API_KEY")):
        with pytest.raises(ab.ProviderUnbuildable, match=why):
            Executor(bindings).run(flow, "Some text.", services=services)
    assert ran == []


# --- the engine: a chosen provider that cannot be used raises; it never returns an unbound step -------------

def _ctx(provider, model="m/x"):
    return types.SimpleNamespace(services={"llm_provider": provider, "llm_model": model})


@pytest.mark.usefixtures("no_keys")
def test_a_chosen_openrouter_with_no_key_raises_naming_the_variable():
    with pytest.raises(ab.ProviderUnbuildable, match="provider openrouter: OPENROUTER_API_KEY is not set"):
        ab.resolve_backend(_ctx("openrouter"))


@pytest.mark.usefixtures("no_keys")
@pytest.mark.parametrize("provider", ["openai", "local"])
def test_a_provider_the_agentic_steps_do_not_build_raises(provider):
    with pytest.raises(ab.ProviderUnbuildable, match=f"provider '{provider}' is not one the agentic steps can use"):
        ab.resolve_backend(_ctx(provider))


@pytest.mark.usefixtures("no_keys")
def test_the_anthropic_backend_refuses_to_build_without_a_key(monkeypatch):
    fake = types.ModuleType("anthropic")
    fake.Anthropic = lambda **_k: pytest.fail("the client must not be built without a key")
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    from kgspin_core.agents.backends.anthropic import AnthropicBackend
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY"):
        AnthropicBackend(model="m")
    with pytest.raises(ab.ProviderUnbuildable, match="provider anthropic: ANTHROPIC_API_KEY"):
        ab.resolve_backend(_ctx("anthropic", "model-x"))


@pytest.mark.usefixtures("no_keys")
def test_the_gemini_backend_refuses_to_build_without_a_key(monkeypatch):
    google = types.ModuleType("google")
    genai = types.ModuleType("google.genai")
    genai.Client = lambda **_k: pytest.fail("the client must not be built without a key")
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    with pytest.raises(ab.ProviderUnbuildable, match="provider gemini: GEMINI_API_KEY"):
        ab.resolve_backend(_ctx("gemini", "gemini-x"))


# --- a provider that rejects the credentials at call time refuses the run --------------------------------

class AuthenticationError(Exception):
    """Named like the anthropic and openai SDKs' 401 error."""


class _Status(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.status_code = code


@pytest.mark.parametrize("exc", [
    TypeError('"Could not resolve authentication method. Expected either api_key or auth_token to be set."'),
    AuthenticationError("invalid x-api-key"),
    _Status(401),
    _Status(403),
])
def test_a_credentials_error_is_an_auth_failure(exc):
    assert ab._is_auth_failure(exc)


@pytest.mark.parametrize("exc", [RuntimeError("upstream 500"), TimeoutError("timed out"), TypeError("bad arg"),
                                 _Status(429)])
def test_other_call_errors_are_not(exc):
    assert not ab._is_auth_failure(exc)


def _pass(backend, provider="anthropic"):
    prompt = types.SimpleNamespace(name="agentic@3", self_reference_type=None, toggles={},
                                   render=lambda **_k: "prompt")
    window = types.SimpleNamespace(id="w0", start=0, text="Some text.")
    return ab._run_pass(prompt=prompt, windows=[window, window], backend=backend, provider_ran=provider,
                        model_ran="m", prior=[], stamp={}, answers=[], mark=lambda *_a, **_k: None)


def test_the_anthropic_no_key_type_error_refuses_the_run_instead_of_an_empty_graph():
    calls = []

    class NoKey:
        def complete(self, *_a, **_k):
            calls.append(1)
            raise TypeError('"Could not resolve authentication method. Expected either api_key or auth_token '
                            'to be set."')

    with pytest.raises(ab.ProviderUnbuildable) as info:
        _pass(NoKey())
    msg = str(info.value)
    assert "provider=anthropic" in msg and "check ANTHROPIC_API_KEY" in msg and "the run is refused" in msg
    assert isinstance(info.value.__cause__, TypeError)
    assert calls == [1]  # refused at the first call, not after every window


# --- the runner reports a ProviderUnbuildable in one line, without a traceback ---------------------------

def test_the_runner_prints_no_traceback_for_a_provider_refusal(capsys, tmp_path):
    exc = ab.ProviderUnbuildable("provider=gemini: backend could not be constructed (ValueError: Gemini API key "
                                 "not found. Set GEMINI_API_KEY or GOOGLE_GENAI_API_KEY environment variable.)")
    RUNNER._report_run_raised("DOC", exc, tmp_path / "doc-output.json")
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert err.count("\n") == 1 and err.startswith("[REFUSED] DOC: the run raised ProviderUnbuildable")
    assert "GEMINI_API_KEY" in err


def test_the_runner_still_prints_the_traceback_for_any_other_error(capsys, tmp_path):
    try:
        raise KeyError("boom")
    except KeyError as exc:
        RUNNER._report_run_raised("DOC", exc, tmp_path / "doc-output.json")
    err = capsys.readouterr().err
    assert "Traceback" in err and "[REFUSED] DOC: the run raised KeyError" in err
