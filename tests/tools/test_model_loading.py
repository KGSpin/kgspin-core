"""BUG-318 — offline-first model loading; a rate-limited hub cannot fake an empty document.

The C4 RCA found a GLiNER load throttled by the model hub (HTTP 429), swallowed
into ``[]``, read by the gate as five empty bed fixtures. 8db25b5 made that
ledgered; these pins make it PREVENTED: a cached model never touches the
network, a miss is a named error, a failed load is remembered rather than
retried into the same throttle, and the harness refuses to start.
"""
from __future__ import annotations

import os

import pytest

from kgspin_core.tools import model_loading as ml


# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT. Each named below exercised code this sprint deleted; the rest of
# this file is untouched and still runs.
#
# Removed:
#   test_the_harness_asks_for_exactly_the_models_a_flow_will_load
# --------------------------------------------------------------------------



@pytest.fixture(autouse=True)
def _clean_state():
    ml.reset_load_state()
    yield
    ml.reset_load_state()


def test_a_cached_model_loads_with_the_hub_offline_so_no_network_call_is_possible(monkeypatch):
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name: "/cache/" + name)
    for var in ml._OFFLINE_ENV:
        monkeypatch.delenv(var, raising=False)
    seen = {}

    def loader():
        seen.update({v: os.environ.get(v) for v in ml._OFFLINE_ENV})
        return "MODEL"

    assert ml.load_offline_first("acme/model", loader, kind="gliner") == "MODEL"
    assert seen == {v: "1" for v in ml._OFFLINE_ENV}, "the load ran with the hub forced offline"
    assert all(os.environ.get(v) is None for v in ml._OFFLINE_ENV), "the flags are restored afterwards"
    attempt = ml.load_attempts()[-1]
    assert attempt["ok"] and attempt["cached"] and attempt["network"] is False
    assert attempt["attempts_allowed"] == 1, "a local read needs no retry policy"


def test_an_uncached_load_is_allowed_to_reach_the_network(monkeypatch):
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name: None)  # noqa: ARG005
    for var in ml._OFFLINE_ENV:
        monkeypatch.delenv(var, raising=False)
    seen = {}
    ml.load_offline_first("acme/model", lambda: seen.update({v: os.environ.get(v) for v in ml._OFFLINE_ENV}) or "M", kind="gliner")
    assert seen == {v: None for v in ml._OFFLINE_ENV}, "a first-time machine may still fetch"
    assert ml.load_attempts()[-1]["network"] is True


def test_a_rate_limited_load_raises_a_named_error_after_bounded_retries(monkeypatch):
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name: None)  # noqa: ARG005
    monkeypatch.setenv(ml.ATTEMPTS_ENV, "3")
    monkeypatch.setenv(ml.BASE_DELAY_ENV, "0.001")
    slept, calls = [], []
    monkeypatch.setattr(ml.time, "sleep", slept.append)
    # BUG-479/484/565: two jittered draws overlap ([0.5, 1.5) x 1 vs x 2), so an order
    # assertion over real draws failed 1 run in 8. Pin the jitter to its midpoint.
    monkeypatch.setattr(ml.random, "random", lambda: 0.5)

    def throttled():
        calls.append(1)
        raise RuntimeError("429 Client Error: Too Many Requests for url: https://huggingface.co/api/models/x")

    with pytest.raises(ml.ModelUnavailable) as exc:
        ml.load_offline_first("urchade/gliner_medium-v2.1", throttled, kind="gliner")
    assert len(calls) == 3, "bounded: three attempts, not an unbounded loop"
    assert len(slept) == 2, "a sleep between attempts, none after the last"
    for k, s in enumerate(slept):
        assert 0.001 * 2 ** k * 0.5 <= s < 0.001 * 2 ** k * 1.5, "exponential backoff, jittered"
    assert all(s > 0 for s in slept), "jittered, never zero"
    message = str(exc.value)
    assert "urchade/gliner_medium-v2.1" in message and "429" in message
    assert "MISS" in message and "not evidence that the document holds nothing" in message
    recorded = [a for a in ml.load_attempts() if not a["ok"]]
    assert len(recorded) == 3 and recorded[0]["backoff_s"] > 0, "every attempt is ledgered"


def test_a_failed_load_is_remembered_and_never_retried_against_the_hub(monkeypatch):
    """The defect behind the storm: a failed load left the model unset, so every
    later sentence re-hit the hub that had just throttled the run."""
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name: None)  # noqa: ARG005
    monkeypatch.setenv(ml.ATTEMPTS_ENV, "1")
    calls = []

    def throttled():
        calls.append(1)
        raise RuntimeError("429 Client Error: Too Many Requests")

    for _ in range(5):
        with pytest.raises(ml.ModelUnavailable):
            ml.load_offline_first("acme/model", throttled, kind="gliner")
    assert len(calls) == 1, f"one load per process, including a failed one — got {len(calls)}"


def test_preflight_names_what_is_missing(monkeypatch):
    monkeypatch.setattr(ml, "snapshot_if_cached", lambda name: None if "missing" in name else "/cache/" + name)
    rows = ml.preflight_models([{"name": "acme/present", "kind": "gliner"},
                                {"name": "acme/missing", "kind": "glirel"}])
    assert [r["cached"] for r in rows] == [True, False]
    assert rows[1]["name"] == "acme/missing"


def test_snapshot_if_cached_accepts_a_local_directory(tmp_path):
    assert ml.snapshot_if_cached(str(tmp_path)) == str(tmp_path)


