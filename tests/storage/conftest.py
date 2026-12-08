"""Fixtures for the ADR-079 storage suite.

``fake_s3`` injects the in-memory client from ``_fake_s3`` into ``sys.modules``
as boto3 + botocore, so ``kgspin_core.storage._s3`` imports against it — which
is how the s3 backend gets tested in a venv that deliberately has no boto3 in
it. See ``_fake_s3`` for why that trade is worth making.
"""

from __future__ import annotations

import os
import sys
import types
from collections.abc import Iterator
from typing import Any

import pytest
from _fake_s3 import (
    FakeClientError,
    FakeConfig,
    FakeS3Client,
    FakeS3UploadFailedError,
)


@pytest.fixture
def fake_s3(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeS3Client]:
    """Install a fake boto3 + botocore, then hand back the in-memory client.

    ``kgspin_core.storage._s3`` is evicted from ``sys.modules`` on both sides of
    the test so it re-imports against the fake here, and so no other test in the
    session (notably the import-locality gate) can observe a module that only
    exists because this fixture faked its dependency.
    """
    client = FakeS3Client()

    def _construct(service: str, *, config: Any = None) -> FakeS3Client:
        """Stands in for ``boto3.client`` — and records the call.

        The signature is deliberately keyword-only for ``config``, exactly like
        the real one: a backend that regressed to a positional or missing config
        (BUG-286) fails here rather than being quietly accepted by a fake that
        swallows ``**kwargs``.
        """
        client.constructed_with = {"service": service, "config": config}
        return client

    boto3_mod = types.ModuleType("boto3")
    boto3_mod.client = _construct  # type: ignore[attr-defined]

    # boto3.exceptions — where the MANAGED TRANSFER's failure class lives. It is
    # a separate hierarchy from botocore's ClientError, which is the whole point
    # of the exception the s3 backend has to catch alongside it.
    boto3_exceptions_mod = types.ModuleType("boto3.exceptions")
    boto3_exceptions_mod.S3UploadFailedError = FakeS3UploadFailedError  # type: ignore[attr-defined]
    boto3_mod.exceptions = boto3_exceptions_mod  # type: ignore[attr-defined]

    botocore_mod = types.ModuleType("botocore")
    exceptions_mod = types.ModuleType("botocore.exceptions")
    exceptions_mod.ClientError = FakeClientError  # type: ignore[attr-defined]
    botocore_mod.exceptions = exceptions_mod  # type: ignore[attr-defined]

    # botocore.config — where the timeout/retry Config lives (BUG-286).
    config_mod = types.ModuleType("botocore.config")
    config_mod.Config = FakeConfig  # type: ignore[attr-defined]
    botocore_mod.config = config_mod  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "boto3", boto3_mod)
    monkeypatch.setitem(sys.modules, "boto3.exceptions", boto3_exceptions_mod)
    monkeypatch.setitem(sys.modules, "botocore", botocore_mod)
    monkeypatch.setitem(sys.modules, "botocore.exceptions", exceptions_mod)
    monkeypatch.setitem(sys.modules, "botocore.config", config_mod)

    _evict_s3_backend()
    try:
        yield client
    finally:
        _evict_s3_backend()


def _evict_s3_backend() -> None:
    """Fully unload ``kgspin_core.storage._s3``.

    Popping ``sys.modules`` is not enough: ``from . import _s3`` also binds
    ``_s3`` as an ATTRIBUTE of the ``kgspin_core.storage`` package, and that
    binding outlives the sys.modules entry. Leave it in place and the next test
    re-uses the previous test's module object — still holding the previous
    test's fake client in its ``lru_cache`` — so writes land in a client nobody
    is asserting on. (Found the hard way: these tests passed individually and
    failed in sequence.)
    """
    import kgspin_core.storage as storage_pkg

    sys.modules.pop("kgspin_core.storage._s3", None)
    if hasattr(storage_pkg, "_s3"):
        delattr(storage_pkg, "_s3")


@pytest.fixture(autouse=True)
def _clear_cache_root_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No ``KGSPIN_CACHE_ROOT_*`` var leaks in from the developer's shell.

    The registry's whole contract is env-driven precedence; a stray export in
    the ambient environment would silently invalidate every assertion about the
    unset-default case.
    """
    for name in list(os.environ):
        if name.startswith("KGSPIN_CACHE_ROOT_"):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _clear_s3_tunable_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """No ``KGSPIN_S3_*`` timeout tunable leaks in from the developer's shell.

    Same reasoning as the cache-root fixture above: every assertion about the
    *documented default* Config is only meaningful in an environment where the
    override is genuinely unset (BUG-286).

    Named one by one rather than cleared by ``KGSPIN_S3_`` prefix: that prefix
    is shared with the moto suite's opt-in switches (``KGSPIN_S3_TEST``,
    ``KGSPIN_S3_LIVE_BUCKET``), and un-setting an operator's opt-in from a
    fixture would be a nasty way to make a test silently not run.
    """
    for name in (
        "KGSPIN_S3_CONNECT_TIMEOUT",
        "KGSPIN_S3_READ_TIMEOUT",
        "KGSPIN_S3_MAX_ATTEMPTS",
    ):
        monkeypatch.delenv(name, raising=False)
