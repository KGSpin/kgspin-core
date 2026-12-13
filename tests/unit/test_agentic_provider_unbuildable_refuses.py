"""An agentic run whose chosen provider cannot be built is refused, not finished empty.

Before: ``resolve_backend`` caught the build error and returned no backend, every agentic step emitted
nothing, and the runner exited 0 with an empty graph and no LLM call made. Now the build error is raised
as ``ProviderUnbuildable`` naming the provider and the error, and the runner ends that document with its
raised-run exit code and one refusal line on stderr. Model-free: the backend constructor is replaced.
"""
from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import pytest

from kgspin_core.agents.backends import openai as openai_backend
from kgspin_core.flow import agentic_bindings as ab

REPO = Path(__file__).resolve().parents[2]


def _broken(*_a, **_k):
    raise ModuleNotFoundError("No module named 'openai.types'")


def _ctx(**services):
    return types.SimpleNamespace(services={"llm_provider": "openrouter", "llm_model": "m/x", **services})


def test_a_backend_that_cannot_be_built_raises_naming_provider_and_error(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.setattr(openai_backend, "OpenAIBackend", _broken)
    with pytest.raises(ab.ProviderUnbuildable) as info:
        ab.resolve_backend(_ctx())
    msg = str(info.value)
    assert "provider=openrouter" in msg and "ModuleNotFoundError" in msg and "openai.types" in msg
    assert "no LLM call was made" in msg
    assert isinstance(info.value.__cause__, ModuleNotFoundError)


def test_a_named_slot_with_an_unbuildable_provider_is_refused_too(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    monkeypatch.setattr(openai_backend, "OpenAIBackend", _broken)
    ctx = types.SimpleNamespace(services={ab.LLM_MODEL_SLOTS: {"second": {"provider": "openrouter", "model": "m/y"}}})
    with pytest.raises(ab.ProviderUnbuildable, match="provider=openrouter"):
        ab.resolve_slot(ctx, "second")


def test_a_chosen_provider_with_no_key_is_refused_too(monkeypatch):
    # A chosen provider with no key refuses the run like one that cannot be built (it used to return an unbound
    # step, and the run finished with an empty graph and exit 0). Only the deployment default with no key at all
    # stays an unbound step in the engine; the runner refuses that case before it starts.
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ab.ProviderUnbuildable, match="provider=openrouter.*OPENROUTER_API_KEY is not set"):
        ab.resolve_backend(_ctx())


def test_a_buildable_backend_is_unchanged(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy")
    backend, ran, model, _why = ab.resolve_backend(_ctx())
    assert backend is not None and (ran, model) == ("openrouter", "m/x")


def test_the_runner_turns_the_refusal_into_a_non_zero_exit_and_one_stderr_line(tmp_path):
    spec = importlib.util.spec_from_file_location("_runner_for_test", REPO / "scripts" / "spec" / "run_v63_extract.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    exc = ab.ProviderUnbuildable("provider=openrouter: backend could not be constructed "
                                 "(ModuleNotFoundError: No module named 'openai.types'); the run is refused, "
                                 "no LLM call was made")
    line = runner._run_raised_line("DOC", exc, tmp_path / "doc-output.json")
    assert runner.RUN_RAISED_RC != 0
    assert line.startswith("[REFUSED] DOC: the run raised ProviderUnbuildable: provider=openrouter")
    assert "openai.types" in line and "no doc-output.json was written" in line
