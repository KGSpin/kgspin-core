"""An agentic run in which every LLM call fails stops with a clear error, never with an empty graph.

Before, only a credentials failure refused the run; any other provider error (a wrong model id, no credits, rate
limits, a dead endpoint) was ledgered per chunk and the run finished with an empty graph that read as "the document
has no entities". The Ollama backend went further and turned a timeout, a refused connection or an HTTP error into an
empty reply. Now a pass whose every call failed raises ``ProviderCallsFailed`` (a ``ProviderUnbuildable``, so the
runner ends the document with its non-zero raised-run exit and one refusal line), and Ollama raises instead of
replying "". A pass where some calls worked is unchanged: the failures are ledgered and the run goes on. Model-free.
"""
from __future__ import annotations

import types

import pytest
import requests

from kgspin_core.agents.backends import ollama as ollama_backend
from kgspin_core.flow import agentic_bindings as ab


def _pass(backend, windows=2, events=None):
    prompt = types.SimpleNamespace(name="agentic@3", self_reference_type=None, toggles={}, check_schema=False,
                                   render=lambda **_k: "prompt")
    window = types.SimpleNamespace(id="w0", start=0, text="Some text.")
    mark = (lambda *a, **k: events.append((a, k))) if events is not None else (lambda *_a, **_k: None)
    return ab._run_pass(prompt=prompt, windows=[window] * windows, backend=backend, provider_ran="openrouter",
                        model_ran="vendor/typo-model", prior=[], stamp={}, answers=[], mark=mark)


class _NotFound(Exception):
    def __init__(self):
        super().__init__("HTTP 404: model vendor/typo-model does not exist")
        self.status_code = 404


class _Always:
    def __init__(self, exc):
        self.exc, self.calls = exc, 0

    def complete(self, *_a, **_k):
        self.calls += 1
        raise self.exc


@pytest.mark.parametrize("exc", [_NotFound(), TimeoutError("timed out"), ConnectionError("network down"),
                                 RuntimeError("HTTP 402: no credits")])
def test_a_pass_whose_every_call_failed_is_refused(exc):
    backend = _Always(exc)
    events = []
    with pytest.raises(ab.ProviderCallsFailed) as info:
        _pass(backend, events=events)
    msg = str(info.value)
    assert "provider=openrouter" in msg and "vendor/typo-model" in msg and "every one of the 2 call(s)" in msg
    assert type(exc).__name__ in msg and "the run is refused" in msg
    assert isinstance(info.value, ab.ProviderUnbuildable)      # the runner's refusal path applies
    assert backend.calls == 2                                  # every window was tried, each failure ledgered
    assert [a[1] for a, _k in events if a[0] == "agentic_call"] == ["refused", "refused", "refused"]


def test_a_pass_where_some_calls_worked_is_unchanged():
    class Flaky:
        n = 0

        def complete(self, *_a, **_k):
            self.n += 1
            if self.n == 1:
                raise TimeoutError("timed out")
            return types.SimpleNamespace(text='{"entities": [], "relationships": []}', tokens_used=3)

    payloads = _pass(Flaky())
    assert [bool(p["error"]) for p in payloads] == [True, False]


def test_a_pass_over_no_windows_makes_no_call_and_is_not_refused():
    assert _pass(_Always(RuntimeError("x")), windows=0) == []


def test_a_consensus_shot_that_failed_alone_does_not_refuse_inside_the_pass():
    prompt = types.SimpleNamespace(name="agentic@3", self_reference_type=None, toggles={}, check_schema=False,
                                   render=lambda **_k: "prompt")
    window = types.SimpleNamespace(id="w0", start=0, text="Some text.")
    payloads = ab._run_pass(prompt=prompt, windows=[window], backend=_Always(RuntimeError("x")),
                            provider_ran="openrouter", model_ran="m", prior=[], stamp={}, answers=[],
                            mark=lambda *_a, **_k: None, refuse_if_all_failed=False)
    assert len(payloads) == 1 and payloads[0]["error"]


def test_the_runner_reports_it_as_a_refusal_with_a_non_zero_exit(tmp_path):
    import importlib.util
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / "spec" / "run_extract.py"
    spec = importlib.util.spec_from_file_location("_runner_every_call_failed", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    exc = ab.ProviderCallsFailed("provider=openrouter model=m: every one of the 2 call(s) failed; the last error: "
                                 "_NotFound: HTTP 404; the run is refused")
    line = runner._run_raised_line("DOC", exc, tmp_path / "doc-output.json")
    assert runner.RUN_RAISED_RC != 0
    assert line.startswith("[REFUSED] DOC: the run raised ProviderCallsFailed: provider=openrouter")


# --- Ollama: no reply is an error, not an empty reply ---------------------------------------------------------

def _ollama(monkeypatch, raise_exc):
    backend = ollama_backend.OllamaBackend.__new__(ollama_backend.OllamaBackend)
    backend.base_url, backend.model = "http://127.0.0.1:11434", "some-model"

    def post(*_a, **_k):
        raise raise_exc

    monkeypatch.setattr(ollama_backend.requests, "post", post)
    return backend


@pytest.mark.parametrize("exc,said", [
    (requests.exceptions.Timeout("read timed out"), "timed out"),
    (requests.exceptions.ConnectionError("refused"), "cannot connect to Ollama"),
    (requests.exceptions.HTTPError("500 Server Error"), "Ollama HTTP error"),
])
def test_ollama_raises_on_a_transport_failure(monkeypatch, exc, said):
    backend = _ollama(monkeypatch, exc)
    with pytest.raises(ollama_backend.OllamaRequestError, match=said):
        backend.complete("prompt")


def test_an_agentic_pass_on_a_dead_ollama_is_refused(monkeypatch):
    backend = _ollama(monkeypatch, requests.exceptions.ConnectionError("refused"))
    with pytest.raises(ab.ProviderCallsFailed, match="cannot connect to Ollama"):
        _pass(backend)
