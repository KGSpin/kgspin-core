"""BUG-286 — the shared S3 client carries an explicit botocore ``Config``.

Before this, ``_s3.client()`` was ``boto3.client("s3")``: no connect timeout, no
read timeout, and botocore's ``legacy`` retry policy — an unstated network
policy in the one code path every ``object_store`` consumer in the fleet reaches.
BUG-284 is what that costs when an endpoint stops answering: a worker thread
parked in ``sock_recv`` for 70+ minutes, holding its pool slot, raising nothing,
so the per-document quarantine built for exactly "one document goes wrong"
never fired.

These tests pin three separate things, because a regression can happen at any
one of them independently:

1. the **documented defaults** are what :func:`client_config` produces;
2. the **env overrides** are read, validated, and applied;
3. the Config actually **reaches the constructor** — a helper that builds a
   perfect Config nobody passes to ``boto3.client`` fixes nothing.

Everything here runs against the in-memory fake (see ``_fake_s3``) in a venv
with no boto3 in it, per ADR-079. The fake's ``Config`` mirrors the real one's
attribute surface, and the opt-in moto test asserts the same attributes against
real botocore so the fake cannot drift into agreeing only with itself.
"""

from __future__ import annotations

from typing import Any

import pytest
from _fake_s3 import FakeS3Client

from kgspin_core.storage.errors import ObjectStoreError


def _backend(fake_s3: FakeS3Client) -> Any:
    """The freshly-imported ``_s3`` module bound to the fake.

    Imported inside the test body, never at module scope — the import-locality
    gate (ADR-079) requires it, and at module scope this would import against
    real boto3, which is not installed.
    """
    from kgspin_core.storage import _s3

    return _s3


# ---------------------------------------------------------------------------
# 1. Defaults
# ---------------------------------------------------------------------------


def test_default_config_has_bounded_connect_and_read_timeouts(
    fake_s3: FakeS3Client,
) -> None:
    """The documented defaults, asserted by value.

    10 s connect is deliberately tighter than botocore's 60 s: an endpoint that
    will not complete a handshake is a cheap failure and there is nothing to
    gain by waiting a minute to hear it.
    """
    s3 = _backend(fake_s3)

    config = s3.client_config()

    assert config.connect_timeout == 10.0
    assert config.read_timeout == 60.0


def test_default_config_bounds_retries_in_standard_mode(
    fake_s3: FakeS3Client,
) -> None:
    """``total_max_attempts``, not ``max_attempts``.

    botocore reads ``max_attempts`` as *retries after the first try* and
    ``total_max_attempts`` as *including it*. The distinction is load-bearing:
    the worst-case wall clock of a request is roughly
    ``attempts × (connect + read)``, so an off-by-one here is an off-by-70-
    seconds in the bound this whole change exists to establish.
    """
    s3 = _backend(fake_s3)

    retries = s3.client_config().retries

    assert retries["total_max_attempts"] == 3
    assert retries["mode"] == "standard"
    assert "max_attempts" not in retries, (
        "max_attempts means RETRIES-after-the-first to botocore; mixing the two "
        "keys makes the attempt bound ambiguous"
    )


def test_module_constants_match_the_documented_defaults(
    fake_s3: FakeS3Client,
) -> None:
    """The constants are the documented interface — the dev report, the module
    docstring and any runbook quote these names. Pin them so a value change has
    to be a deliberate edit to a test, not a silent drift."""
    s3 = _backend(fake_s3)

    assert s3.DEFAULT_CONNECT_TIMEOUT == 10.0
    assert s3.DEFAULT_READ_TIMEOUT == 60.0
    assert s3.DEFAULT_MAX_ATTEMPTS == 3
    assert s3.RETRY_MODE == "standard"
    assert s3.ENV_CONNECT_TIMEOUT == "KGSPIN_S3_CONNECT_TIMEOUT"
    assert s3.ENV_READ_TIMEOUT == "KGSPIN_S3_READ_TIMEOUT"
    assert s3.ENV_MAX_ATTEMPTS == "KGSPIN_S3_MAX_ATTEMPTS"


# ---------------------------------------------------------------------------
# 2. Env overrides
# ---------------------------------------------------------------------------


def test_env_overrides_every_tunable(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deployment on a slow substrate tunes without a code change."""
    s3 = _backend(fake_s3)
    monkeypatch.setenv("KGSPIN_S3_CONNECT_TIMEOUT", "2.5")
    monkeypatch.setenv("KGSPIN_S3_READ_TIMEOUT", "180")
    monkeypatch.setenv("KGSPIN_S3_MAX_ATTEMPTS", "1")

    config = s3.client_config()

    assert config.connect_timeout == 2.5
    assert config.read_timeout == 180.0
    assert config.retries["total_max_attempts"] == 1


def test_max_attempts_of_one_means_no_retries(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1 total attempt is the legal floor — "try once, then fail" is a valid
    policy for a caller that does its own retrying. It must not be rejected by
    the positivity check, which is there for ``0`` (meaning "unbounded" to
    botocore's timeouts) and negatives."""
    s3 = _backend(fake_s3)
    monkeypatch.setenv("KGSPIN_S3_MAX_ATTEMPTS", "1")

    assert s3.client_config().retries["total_max_attempts"] == 1


def test_blank_and_whitespace_env_fall_back_to_defaults(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``KGSPIN_S3_READ_TIMEOUT=`` in a docker-compose file (or a k8s env with an
    empty value) is the shape "unset" actually arrives in. It must mean the
    default, not a crash — and not an empty-string cast attempt."""
    s3 = _backend(fake_s3)
    monkeypatch.setenv("KGSPIN_S3_CONNECT_TIMEOUT", "")
    monkeypatch.setenv("KGSPIN_S3_READ_TIMEOUT", "   ")

    config = s3.client_config()

    assert config.connect_timeout == 10.0
    assert config.read_timeout == 60.0


def test_surrounding_whitespace_is_tolerated(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A value pasted with a trailing space from a YAML block is a tuning
    attempt, not a typo — honor it rather than failing the process."""
    s3 = _backend(fake_s3)
    monkeypatch.setenv("KGSPIN_S3_READ_TIMEOUT", " 45 ")

    assert s3.client_config().read_timeout == 45.0


@pytest.mark.parametrize(
    "value",
    ["60s", "abc", "1e", "10,5"],
    ids=["unit-suffix", "words", "truncated-exponent", "comma-decimal"],
)
def test_malformed_env_fails_loudly(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    """Fail-loud, not fall-back.

    ``KGSPIN_S3_READ_TIMEOUT=60s`` is the single most likely way to get this
    wrong. Silently using the default would leave an operator convinced they
    had tuned a bound they had not — the same false-confidence failure mode as
    the missing Config itself.
    """
    s3 = _backend(fake_s3)
    monkeypatch.setenv("KGSPIN_S3_READ_TIMEOUT", value)

    with pytest.raises(ObjectStoreError) as excinfo:
        s3.client_config()

    assert "KGSPIN_S3_READ_TIMEOUT" in str(excinfo.value), (
        "the message must name the variable the operator has to go fix"
    )


@pytest.mark.parametrize(
    "env_var", ["KGSPIN_S3_CONNECT_TIMEOUT", "KGSPIN_S3_READ_TIMEOUT"]
)
@pytest.mark.parametrize("value", ["0", "-1", "0.0"])
def test_non_positive_timeout_is_rejected(
    fake_s3: FakeS3Client,
    monkeypatch: pytest.MonkeyPatch,
    env_var: str,
    value: str,
) -> None:
    """Zero is worse than a typo here: botocore treats a falsy timeout as *no*
    timeout, so accepting ``0`` would hand back the exact unbounded client
    BUG-286 is about — via the very knob added to prevent it."""
    s3 = _backend(fake_s3)
    monkeypatch.setenv(env_var, value)

    with pytest.raises(ObjectStoreError):
        s3.client_config()


def test_zero_attempts_is_rejected(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """0 total attempts is not "no retries", it is "never send the request" —
    a config that cannot succeed. Reject it at construction rather than let
    botocore interpret it."""
    s3 = _backend(fake_s3)
    monkeypatch.setenv("KGSPIN_S3_MAX_ATTEMPTS", "0")

    with pytest.raises(ObjectStoreError):
        s3.client_config()


def test_fractional_attempt_count_is_rejected(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``2.5`` attempts is meaningless; ``int("2.5")`` raises, and that is the
    behavior wanted — not a silent truncation to 2."""
    s3 = _backend(fake_s3)
    monkeypatch.setenv("KGSPIN_S3_MAX_ATTEMPTS", "2.5")

    with pytest.raises(ObjectStoreError):
        s3.client_config()


# ---------------------------------------------------------------------------
# 3. The Config reaches the constructor
# ---------------------------------------------------------------------------


def test_the_config_is_passed_to_the_boto3_constructor(
    fake_s3: FakeS3Client,
) -> None:
    """The wiring assertion, and the one that would actually have caught
    BUG-286: a Config that is built but not passed bounds nothing."""
    s3 = _backend(fake_s3)

    s3.client()

    assert fake_s3.constructed_with is not None, "boto3.client was never called"
    assert fake_s3.constructed_with["service"] == "s3"
    config = fake_s3.constructed_with["config"]
    assert config is not None, "the client was constructed with NO botocore Config"
    assert config.connect_timeout == 10.0
    assert config.read_timeout == 60.0
    assert config.retries["total_max_attempts"] == 3


def test_env_overrides_reach_the_constructed_client(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end through the cached constructor, not just the helper."""
    s3 = _backend(fake_s3)
    monkeypatch.setenv("KGSPIN_S3_CONNECT_TIMEOUT", "3")
    monkeypatch.setenv("KGSPIN_S3_MAX_ATTEMPTS", "5")

    s3.client()

    config = fake_s3.constructed_with["config"]
    assert config.connect_timeout == 3.0
    assert config.retries["total_max_attempts"] == 5


def test_the_client_is_still_cached_across_calls(fake_s3: FakeS3Client) -> None:
    """Zero behavior change on the happy path: the client is still built once.

    Client construction parses botocore's JSON service model — doing it per call
    would be a real regression, and reading three env vars per call would make
    it a tempting one to introduce.
    """
    s3 = _backend(fake_s3)

    first = s3.client()
    fake_s3.constructed_with = None
    second = s3.client()

    assert first is second
    assert fake_s3.constructed_with is None, "the client was rebuilt on the 2nd call"


def test_env_change_takes_effect_after_reset_client_cache(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The documented caching semantics, pinned in both directions: a live env
    change is NOT picked up until the cache is dropped, and IS picked up after.
    Operators need to know a tuning change requires a process bounce."""
    s3 = _backend(fake_s3)
    s3.client()
    assert fake_s3.constructed_with["config"].read_timeout == 60.0

    monkeypatch.setenv("KGSPIN_S3_READ_TIMEOUT", "120")
    s3.client()
    assert fake_s3.constructed_with["config"].read_timeout == 60.0, (
        "the cached client must not be silently rebuilt"
    )

    s3.reset_client_cache()
    s3.client()

    assert fake_s3.constructed_with["config"].read_timeout == 120.0


def test_a_malformed_tunable_does_not_leave_a_half_built_client(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The validation error surfaces from ``client()`` itself, and nothing is
    cached — so fixing the env var and retrying works, rather than the process
    being stuck with (or without) a client until it restarts."""
    s3 = _backend(fake_s3)
    monkeypatch.setenv("KGSPIN_S3_CONNECT_TIMEOUT", "banana")

    with pytest.raises(ObjectStoreError):
        s3.client()
    assert fake_s3.constructed_with is None

    monkeypatch.setenv("KGSPIN_S3_CONNECT_TIMEOUT", "7")

    assert s3.client() is fake_s3
    assert fake_s3.constructed_with["config"].connect_timeout == 7.0


def test_reads_still_work_through_the_configured_client(
    fake_s3: FakeS3Client,
) -> None:
    """Happy-path regression guard: the Config is additive. A read through the
    public object-store surface behaves exactly as before."""
    from kgspin_core.storage import object_store as store

    store.put_bytes("s3://bucket/key.txt", b"payload")

    assert store.get_bytes("s3://bucket/key.txt") == b"payload"
