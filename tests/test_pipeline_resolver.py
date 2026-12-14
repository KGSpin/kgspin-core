"""Wave 1-B (ADR-003 §5) — PipelineResolver tests.

Covers the resolver contract:

* Happy path: fetch + cache alias-style (two calls, one HTTP round trip).
* 404 → ``PipelineNotFoundError`` with actionable recovery guidance.
* Connection failure → ``AdminUnreachableError`` (aliased to
  ``AdminServiceUnreachableError``).
* ``refresh()`` clears the cache; next ``resolve()`` re-fetches.

Tests inject an ``http_get`` callable rather than stand up a real HTTP
server — the resolver's contract is "something byte-returning on this
URL", independent of transport. This matches the LLM alias resolver
test style from ADR-002 Phase 4.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.error import HTTPError, URLError

import pytest

from kgspin_core.exceptions import PipelineNotFoundError
from kgspin_core.execution.pipeline_resolver import (
    AdminUnreachableError,
    PipelineResolver,
)


_PIPELINE_ID = "pipeline_config:agentic_flash:1.0.0"
_ADMIN_URL = "http://127.0.0.1:8750"


def _yaml_bytes(config: dict) -> bytes:
    import yaml

    return yaml.safe_dump(config).encode("utf-8")


def _resource_envelope(pointer: dict) -> bytes:
    """Shape of admin's ``GET /resources/{id}`` response — metadata +
    pointer. The resolver follows the pointer to get YAML bytes."""
    return json.dumps(
        {
            "id": _PIPELINE_ID,
            "kind": "pipeline_config",
            "metadata": {
                "name": "agentic_flash",
                "version": "1.0.0",
                "schema_version": 1,
                "description": "fan-out",
                "stages_count": 3,
                "backends_used": ["primary_llm"],
                "fusion_policy": "union",
            },
            "pointer": pointer,
            "provenance": {
                "registered_at": "2026-04-21T00:00:00Z",
                "registered_by": "test",
            },
        }
    ).encode("utf-8")


# ---------------------------------------------------------------------------
# Happy path + caching
# ---------------------------------------------------------------------------


def test_resolve_happy_path_file_pointer_returns_dict(tmp_path: Path) -> None:
    """file:// pointer — resolver reads bytes from disk + parses YAML."""
    yaml_path = tmp_path / "agentic_flash.yaml"
    pipeline_cfg = {
        "name": "agentic_flash",
        "version": "1.0.0",
        "stages": [{"name": "stage_1", "backend": "primary_llm"}],
    }
    yaml_path.write_bytes(_yaml_bytes(pipeline_cfg))

    calls: list[str] = []

    def fake_http_get(url: str) -> bytes:
        calls.append(url)
        return _resource_envelope({"type": "file", "value": str(yaml_path)})

    resolver = PipelineResolver(_ADMIN_URL, http_get=fake_http_get)
    got = resolver.resolve(_PIPELINE_ID)

    assert got == pipeline_cfg
    assert len(calls) == 1
    assert calls[0] == f"{_ADMIN_URL}/resources/{_PIPELINE_ID}"


def test_resolve_caches_alias_style(tmp_path: Path) -> None:
    """Second ``resolve()`` call hits the cache — no second HTTP round."""
    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_bytes(_yaml_bytes({"name": "p", "stages": []}))

    calls: list[str] = []

    def fake_http_get(url: str) -> bytes:
        calls.append(url)
        return _resource_envelope({"type": "file", "value": str(yaml_path)})

    resolver = PipelineResolver(_ADMIN_URL, http_get=fake_http_get)
    first = resolver.resolve(_PIPELINE_ID)
    second = resolver.resolve(_PIPELINE_ID)

    assert first is second  # same cached object
    assert len(calls) == 1  # one HTTP call for two resolves


def test_resolve_https_pointer_follows_url(tmp_path: Path) -> None:
    """https:// pointer — resolver fetches YAML via the same http_get."""
    yaml_url = "https://example.invalid/pipelines/p.yaml"
    yaml_bytes_val = _yaml_bytes({"name": "p", "stages": []})

    def fake_http_get(url: str) -> bytes:
        if url.endswith(_PIPELINE_ID):
            return _resource_envelope({"type": "https", "value": yaml_url})
        if url == yaml_url:
            return yaml_bytes_val
        raise AssertionError(f"unexpected url: {url}")

    resolver = PipelineResolver(_ADMIN_URL, http_get=fake_http_get)
    got = resolver.resolve(_PIPELINE_ID)

    assert got == {"name": "p", "stages": []}


# ---------------------------------------------------------------------------
# Not found
# ---------------------------------------------------------------------------


def test_resolve_404_raises_pipeline_not_found() -> None:
    """Admin 404 → ``PipelineNotFoundError`` with recovery guidance."""

    def fake_http_get(url: str) -> bytes:
        raise HTTPError(url, 404, "Not Found", hdrs=None, fp=None)  # type: ignore[arg-type]

    resolver = PipelineResolver(_ADMIN_URL, http_get=fake_http_get)

    with pytest.raises(PipelineNotFoundError) as exc_info:
        resolver.resolve(_PIPELINE_ID)

    msg = str(exc_info.value)
    assert _PIPELINE_ID in msg
    assert _ADMIN_URL in msg
    # Recovery paths: register, list
    assert "sync pipelines" in msg.lower() or "register" in msg.lower()


def test_resolve_non_404_http_error_propagates() -> None:
    """HTTPError with non-404 status is NOT swallowed — operators see
    the real status (e.g., 500) instead of a misleading not-found."""

    def fake_http_get(url: str) -> bytes:
        raise HTTPError(url, 503, "Service Unavailable", hdrs=None, fp=None)  # type: ignore[arg-type]

    resolver = PipelineResolver(_ADMIN_URL, http_get=fake_http_get)

    with pytest.raises(HTTPError) as exc_info:
        resolver.resolve(_PIPELINE_ID)
    assert exc_info.value.code == 503


# ---------------------------------------------------------------------------
# Admin unreachable
# ---------------------------------------------------------------------------


def test_resolve_connection_failure_raises_admin_unreachable() -> None:
    """URLError from stdlib urllib → ``AdminUnreachableError`` with
    structured recovery paths. No silent fallback to filesystem."""
    resolver = PipelineResolver(
        # Port 1 — no server. Real URLError on default http_get.
        admin_url="http://127.0.0.1:1",
    )

    with pytest.raises(AdminUnreachableError) as exc_info:
        resolver.resolve(_PIPELINE_ID)

    err = exc_info.value
    assert err.admin_url == "http://127.0.0.1:1"
    assert "unreachable" in str(err).lower()
    # Structured recovery paths per registry_client.py contract
    assert err.recovery_paths
    labels = [p.label for p in err.recovery_paths]
    assert any("admin" in lbl.lower() for lbl in labels)


def test_resolve_injected_url_error_raises_admin_unreachable() -> None:
    """Injected http_get may raise URLError directly — resolver's
    ``_default_http_get`` converts it, but injected callables can too by
    raising ``AdminUnreachableError.for_operation(...)`` themselves.
    This test covers the injected-raise contract."""
    from kgspin_core.execution.pipeline_resolver import AdminUnreachableError as AUE

    def fake_http_get(url: str) -> bytes:
        raise AUE.for_operation(
            operation=f"GET {url}",
            admin_url=_ADMIN_URL,
            cause=URLError("connection refused"),
        )

    resolver = PipelineResolver(_ADMIN_URL, http_get=fake_http_get)
    with pytest.raises(AdminUnreachableError):
        resolver.resolve(_PIPELINE_ID)


# ---------------------------------------------------------------------------
# Cache invalidation
# ---------------------------------------------------------------------------


def test_refresh_clears_cache(tmp_path: Path) -> None:
    """``refresh()`` drops cached entries; next ``resolve()`` re-fetches."""
    yaml_path = tmp_path / "p.yaml"
    yaml_path.write_bytes(_yaml_bytes({"name": "p", "stages": []}))

    calls: list[str] = []

    def fake_http_get(url: str) -> bytes:
        calls.append(url)
        return _resource_envelope({"type": "file", "value": str(yaml_path)})

    resolver = PipelineResolver(_ADMIN_URL, http_get=fake_http_get)
    resolver.resolve(_PIPELINE_ID)
    resolver.resolve(_PIPELINE_ID)  # cache hit
    assert len(calls) == 1

    resolver.refresh()
    resolver.resolve(_PIPELINE_ID)  # cache miss after refresh
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# Constructor wiring
# ---------------------------------------------------------------------------


def test_admin_url_from_env_var(monkeypatch) -> None:
    """``KGSPIN_ADMIN_URL`` is the default when no explicit arg is passed."""
    monkeypatch.setenv("KGSPIN_ADMIN_URL", "http://admin.example:9000")
    resolver = PipelineResolver()
    assert resolver.admin_url == "http://admin.example:9000"


def test_admin_url_is_required_when_env_unset(monkeypatch) -> None:
    """There is no built-in registry address: without admin_url or KGSPIN_ADMIN_URL the resolver refuses."""
    monkeypatch.delenv("KGSPIN_ADMIN_URL", raising=False)
    with pytest.raises(ValueError, match="KGSPIN_ADMIN_URL"):
        PipelineResolver()


def test_admin_unreachable_alias_is_admin_service_unreachable() -> None:
    """``AdminUnreachableError`` is the admin-client class (alias), not a
    parallel error hierarchy. Callers can catch either name."""
    from kgspin_core.registry_client import AdminServiceUnreachableError

    assert AdminUnreachableError is AdminServiceUnreachableError


# ---------------------------------------------------------------------------
# Malformed admin responses
# ---------------------------------------------------------------------------


def test_resolve_resource_without_pointer_raises() -> None:
    """Defensive — if admin ships a response without a pointer,
    resolver surfaces a clear PipelineNotFoundError rather than
    ``KeyError`` / ``AttributeError``."""

    def fake_http_get(url: str) -> bytes:
        return json.dumps({"id": _PIPELINE_ID, "metadata": {}}).encode()

    resolver = PipelineResolver(_ADMIN_URL, http_get=fake_http_get)
    with pytest.raises(PipelineNotFoundError) as exc_info:
        resolver.resolve(_PIPELINE_ID)
    assert "no pointer" in str(exc_info.value).lower()


def test_resolve_unsupported_pointer_scheme_raises() -> None:
    """s3:// / custom:// pointers are not wired in Wave 1 — explicit
    PipelineNotFoundError instead of ``KeyError``."""

    def fake_http_get(url: str) -> bytes:
        return _resource_envelope({"type": "s3", "value": "s3://b/k"})

    resolver = PipelineResolver(_ADMIN_URL, http_get=fake_http_get)
    with pytest.raises(PipelineNotFoundError) as exc_info:
        resolver.resolve(_PIPELINE_ID)
    assert "s3" in str(exc_info.value) or "unsupported" in str(exc_info.value).lower()


def test_resolve_file_pointer_missing_on_disk_raises() -> None:
    """Admin might hold a stale FilePointer — resolver returns a
    product-error explaining the sync mismatch."""

    def fake_http_get(url: str) -> bytes:
        return _resource_envelope({"type": "file", "value": "/no/such/file.yaml"})

    resolver = PipelineResolver(_ADMIN_URL, http_get=fake_http_get)
    with pytest.raises(PipelineNotFoundError) as exc_info:
        resolver.resolve(_PIPELINE_ID)
    assert "does not exist" in str(exc_info.value).lower()
