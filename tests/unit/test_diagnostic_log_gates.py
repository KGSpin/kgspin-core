"""Sprint — diagnostic gates.

Proves the env-var-gated diagnostic logging in
:mod:`kgspin_core.execution._diagnostic_log` is a NO-OP when its
controlling env var is unset, and emits exactly one log line per
``diag_log`` call when the env var is set.

The sprint's VP-Eng condition #2 (baseline validation) implicitly
requires this: instrumentation must not change behavior when not
requested. We assert that on the gate predicates directly so a future
refactor cannot regress the contract without failing this test.
"""

from __future__ import annotations

import logging

import pytest

from kgspin_core.execution import _diagnostic_log as diag


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test starts with all KGSPIN_DIAG_* env vars unset."""
    for var in (
        "KGSPIN_DIAG_SEGMENTATION",
        "KGSPIN_DIAG_RELATIONSHIP_RULE",
        "KGSPIN_DIAG_DISCOVERY_FUNNEL",
    ):
        monkeypatch.delenv(var, raising=False)


def test_all_gates_default_to_disabled(clean_env: None) -> None:
    """With no env vars set, every gate predicate returns False."""
    assert diag.segmentation_enabled() is False
    assert diag.relationship_rule_enabled() is False
    assert diag.discovery_funnel_enabled() is False


@pytest.mark.parametrize("env_value,expected", [
    ("1", True),
    ("true", True),
    ("TRUE", True),
    ("yes", True),
    ("on", True),
    ("0", False),
    ("false", False),
    ("no", False),
    ("off", False),
    ("", False),
    (" ", False),
])
def test_segmentation_gate_recognizes_enable_values(
    monkeypatch: pytest.MonkeyPatch, env_value: str, expected: bool,
) -> None:
    """The segmentation gate accepts the documented enable values only.

    A typo'd value (e.g. ``KGSPIN_DIAG_SEGMENTATION=ture``) should leave
    the diagnostic OFF — the alternative is a half-on state where the
    operator thinks they've enabled the logging but get no output.
    """
    monkeypatch.setenv("KGSPIN_DIAG_SEGMENTATION", env_value)
    assert diag.segmentation_enabled() is expected


def test_gates_are_independent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Setting one diagnostic env var does NOT activate the others.

    A regression here would mean the gates are sharing global state —
    which would let one Thread's instrumentation accidentally enable
    another's.
    """
    monkeypatch.setenv("KGSPIN_DIAG_SEGMENTATION", "1")
    monkeypatch.delenv("KGSPIN_DIAG_RELATIONSHIP_RULE", raising=False)
    monkeypatch.delenv("KGSPIN_DIAG_DISCOVERY_FUNNEL", raising=False)
    assert diag.segmentation_enabled() is True
    assert diag.relationship_rule_enabled() is False
    assert diag.discovery_funnel_enabled() is False


def test_diag_log_emits_when_called(caplog: pytest.LogCaptureFixture) -> None:
    """``diag_log`` always emits — the gate is the caller's job.

    Callers MUST early-return on ``*_enabled() is False`` before calling
    ``diag_log``; if they don't, ``diag_log`` will dutifully emit. This
    test pins that contract.
    """
    caplog.set_level(logging.INFO, logger="kgspin_core.diagnostic")
    diag.diag_log("seg", {"foo": "bar"})
    matching = [r for r in caplog.records if "[DIAG:SEG]" in r.message]
    assert len(matching) == 1, (
        f"expected 1 [DIAG:SEG] line, got "
        f"{[r.message for r in caplog.records]}"
    )
    # The JSON payload appears verbatim in the message tail.
    assert '"foo": "bar"' in matching[0].message


def test_diag_log_serialization_failure_is_swallowed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A non-serializable payload must NOT raise — falls back to repr().

    Logging helpers in extraction paths cannot be allowed to crash the
    extractor on a diagnostic payload type the operator didn't anticipate.
    The repr() fallback keeps a grep-able line in the log.
    """
    caplog.set_level(logging.INFO, logger="kgspin_core.diagnostic")

    class _NoJSON:
        def __repr__(self) -> str:
            return "<NoJSON instance>"

    # Pass an object whose only fallback IS ``repr`` via the _json_safe path.
    # Functions and classes with no .value attr fall through.
    diag.diag_log("rel", {"obj": _NoJSON()})

    matching = [r for r in caplog.records if "[DIAG:REL]" in r.message]
    assert len(matching) == 1
    # repr fallback should appear
    assert "NoJSON" in matching[0].message
