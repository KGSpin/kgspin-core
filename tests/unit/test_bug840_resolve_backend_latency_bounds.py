"""BUG-840: the agentic retry count set without a timeout (or the reverse) binds the openrouter backend.

``resolve_backend`` formatted the timeout with ``:g`` whenever EITHER bound was set, so
``KGSPIN_AGENTIC_MAX_RETRIES`` alone raised a TypeError inside the provider construction; the swallow
returned no backend and every agentic step of the run was unbound (32 of 32 gut-check document-runs failed).
"""
from __future__ import annotations

import types

import pytest

from kgspin_core.flow import agentic_bindings as ab


@pytest.mark.parametrize("timeout, retries, clause", [
    (None, "6", "; per-call timeout SDK-default, 6 retries"),
    ("600", None, "; per-call timeout 600s, SDK-default retries"),
    ("600", "1", "; per-call timeout 600s, 1 retry"),
    (None, None, None),
])
def test_each_latency_bound_binds_the_backend_alone_or_together(monkeypatch, timeout, retries, clause):
    monkeypatch.setenv("OPENROUTER_API_KEY", "x")
    for env, val in ((ab.ENV_TIMEOUT_S, timeout), (ab.ENV_MAX_RETRIES, retries)):
        if val is None:
            monkeypatch.delenv(env, raising=False)
        else:
            monkeypatch.setenv(env, val)
    ctx = types.SimpleNamespace(services={"llm_provider": "openrouter", "llm_model": "m/x", "llm_upstream": "up"})
    backend, ran, model, why = ab.resolve_backend(ctx)
    assert backend is not None and (ran, model) == ("openrouter", "m/x"), why
    if clause is None:
        assert "per-call timeout" not in why
    else:
        assert clause in why
