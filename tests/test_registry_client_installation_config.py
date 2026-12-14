"""Phase 2 INSTALLATION — admin client tests for
``get_active_installation_config`` / ``get_installation_config``.

Mirrors the fake-admin pattern from ``test_registry_client_http.py``.
Uses tempfile FilePointers for body resolution.
"""

from __future__ import annotations

import json
import tempfile
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from kgspin_core.registry_client import (
    AdminResourceRegistryClient,
    AdminServiceUnreachableError,
    InstallationConfigInvalid,
    InstallationConfigNotFound,
)
from kgspin_interface.installation import InstallationConfig


# ---------------------------------------------------------------------------
# Fake admin (re-uses the pattern from test_registry_client_http.py)
# ---------------------------------------------------------------------------


@pytest.fixture
def admin_state():
    return {"get_responses": {}}


@pytest.fixture
def fake_admin(admin_state):
    state = admin_state

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            path = self.path.split("?")[0]
            status, body = state["get_responses"].get(
                path, (404, {"detail": "not found"})
            )
            payload = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header(
                "Content-Type",
                "application/json" if status < 400 else "application/problem+json",
            )
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args, **kwargs):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    host, port = srv.server_address
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://{host}:{port}"
    finally:
        srv.shutdown()
        srv.server_close()


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _valid_install_body() -> dict[str, Any]:
    return {
        "nli_max_candidates_per_sentence": 64,
        "chunking_method": "macro_chunk",
        "chunking_max_chars": 40000,
        "chunking_overlap": 0.15,
        "extraction_max_workers": 1,
        "fan_out_window_tokens": None,
        "fan_out_sentence_size_estimate": None,
        "heuristic_distance_max_chars": 1500,
    }


def _resource_with_filepointer(body_path: Path, body_hash: str) -> dict[str, Any]:
    return {
        "id": f"installation_config:{body_hash}",
        "kind": "installation_config",
        "pointer": {"type": "file", "value": str(body_path)},
        "metadata": {
            "installation_version_hash": body_hash,
            "commit_id": body_hash[:12],
            "comment": "test fixture",
            "display_name": "test",
            "parent_version_hash": None,
            "authored_by": "tester",
            "authored_at": datetime.now(timezone.utc).isoformat(),
            "schema_version": 1,
        },
        "provenance": {
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "registered_by": "tester",
        },
        "status": "active",
    }


@pytest.fixture
def install_body_file(tmp_path: Path):
    body = _valid_install_body()
    body_bytes = json.dumps(body).encode("utf-8")
    body_path = tmp_path / "installation_config.json"
    body_path.write_bytes(body_bytes)
    body_hash = "a" * 64  # placeholder; admin would hash the bytes
    return body_path, body_hash, body


# ---------------------------------------------------------------------------
# Happy path: get_active_installation_config
# ---------------------------------------------------------------------------


def test_get_active_returns_validated_installation_config(
    fake_admin: str, admin_state, install_body_file,
) -> None:
    body_path, body_hash, body = install_body_file
    admin_state["get_responses"]["/resources/installation_config/active"] = (
        200,
        _resource_with_filepointer(body_path, body_hash),
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    cfg = client.get_active_installation_config()
    assert isinstance(cfg, InstallationConfig)
    assert cfg.extraction_max_workers == 1
    assert cfg.chunking_max_chars == 40000


def test_get_active_returns_extraction_max_workers_value(
    fake_admin: str, admin_state, tmp_path: Path,
) -> None:
    body = _valid_install_body()
    body["extraction_max_workers"] = 8
    body_path = tmp_path / "cfg.json"
    body_path.write_bytes(json.dumps(body).encode("utf-8"))
    admin_state["get_responses"]["/resources/installation_config/active"] = (
        200,
        _resource_with_filepointer(body_path, "b" * 64),
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    cfg = client.get_active_installation_config()
    assert cfg.extraction_max_workers == 8


# ---------------------------------------------------------------------------
# 404 / no active config
# ---------------------------------------------------------------------------


def test_get_active_raises_not_found_on_404(
    fake_admin: str, admin_state,
) -> None:
    admin_state["get_responses"]["/resources/installation_config/active"] = (
        404,
        {
            "type": "https://kgspin/errors/installation-config/no-active",
            "title": "No active installation_config",
            "status": 404,
            "detail": "Seed an installation config on the admin service",
        },
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    with pytest.raises(InstallationConfigNotFound):
        client.get_active_installation_config()


def test_get_specific_version_raises_not_found_on_404(
    fake_admin: str, admin_state,
) -> None:
    # No entry → fake admin returns 404
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    with pytest.raises(InstallationConfigNotFound):
        client.get_installation_config("nonexistent_hash")


# ---------------------------------------------------------------------------
# Invalid body
# ---------------------------------------------------------------------------


def test_malformed_json_raises_invalid(
    fake_admin: str, admin_state, tmp_path: Path,
) -> None:
    body_path = tmp_path / "bad.json"
    body_path.write_bytes(b"{not valid json")
    admin_state["get_responses"]["/resources/installation_config/active"] = (
        200,
        _resource_with_filepointer(body_path, "c" * 64),
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    with pytest.raises(InstallationConfigInvalid, match="not valid JSON"):
        client.get_active_installation_config()


def test_schema_violation_raises_invalid_with_cause(
    fake_admin: str, admin_state, tmp_path: Path,
) -> None:
    body = _valid_install_body()
    body["chunking_overlap"] = 999.0  # > le=0.5 constraint
    body_path = tmp_path / "bad.json"
    body_path.write_bytes(json.dumps(body).encode("utf-8"))
    admin_state["get_responses"]["/resources/installation_config/active"] = (
        200,
        _resource_with_filepointer(body_path, "d" * 64),
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    with pytest.raises(InstallationConfigInvalid) as exc_info:
        client.get_active_installation_config()
    # Underlying ValidationError preserved as .cause
    assert exc_info.value.cause is not None


def test_missing_pointer_file_raises_invalid(
    fake_admin: str, admin_state, tmp_path: Path,
) -> None:
    nonexistent = tmp_path / "does_not_exist.json"
    admin_state["get_responses"]["/resources/installation_config/active"] = (
        200,
        _resource_with_filepointer(nonexistent, "e" * 64),
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    with pytest.raises(InstallationConfigInvalid, match="failed to read"):
        client.get_active_installation_config()


# ---------------------------------------------------------------------------
# Admin unreachable — fail fast (provenance integrity contract)
# ---------------------------------------------------------------------------


def test_admin_unreachable_raises_unreachable() -> None:
    """No silent fallback to 'last known good' — provenance integrity."""
    client = AdminResourceRegistryClient(
        admin_url="http://127.0.0.1:1",  # nothing listening
    )
    with pytest.raises(AdminServiceUnreachableError):
        client.get_active_installation_config()


# ---------------------------------------------------------------------------
# get_installation_config(hash) — pinned-version path
# ---------------------------------------------------------------------------


def test_get_specific_version_accepts_raw_hash(
    fake_admin: str, admin_state, install_body_file,
) -> None:
    body_path, body_hash, _ = install_body_file
    admin_state["get_responses"][f"/resources/installation_config:{body_hash}"] = (
        200,
        _resource_with_filepointer(body_path, body_hash),
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    cfg = client.get_installation_config(body_hash)
    assert isinstance(cfg, InstallationConfig)


def test_get_specific_version_accepts_prefixed_id(
    fake_admin: str, admin_state, install_body_file,
) -> None:
    body_path, body_hash, _ = install_body_file
    rid = f"installation_config:{body_hash}"
    admin_state["get_responses"][f"/resources/{rid}"] = (
        200,
        _resource_with_filepointer(body_path, body_hash),
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    cfg = client.get_installation_config(rid)
    assert isinstance(cfg, InstallationConfig)
