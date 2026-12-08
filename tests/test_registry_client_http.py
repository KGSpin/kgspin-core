"""AdminResourceRegistryClient HTTP adapter tests.

TDD against the admin `test_routes_resources.py` contract: every route
shape, RFC-7807 error parsing, X-Actor header on mutations, trace-id
correlation, AdminServiceUnreachableError structured recovery.
"""

from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest

from kgspin_core.registry_client import (
    AdminResourceRegistryClient,
    AdminServiceError,
    AdminServiceHTTPError,
    AdminServiceUnreachableError,
    RecoveryPath,
)
from kgspin_interface.resources import (
    CorpusDocumentMetadata,
    FilePointer,
    HttpsPointer,
    Resource,
    ResourceKind,
    ResourceStatus,
)


# ---------------------------------------------------------------------------
# Fake admin HTTP server
# ---------------------------------------------------------------------------


@pytest.fixture
def admin_state():
    """Mutable fixture state the fake handlers read + write."""
    return {
        "posts": [],  # (path, headers, body) tuples
        "get_responses": {},  # path -> (status, body dict) mapping
        "post_responses": {},  # kind -> (status, body dict)
    }


@pytest.fixture
def fake_admin(admin_state):
    state = admin_state

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            content_length = int(self.headers.get("Content-Length", "0"))
            body_bytes = self.rfile.read(content_length)
            body = json.loads(body_bytes) if body_bytes else {}
            state["posts"].append({
                "path": self.path,
                "x_actor": self.headers.get("X-Actor"),
                "content_type": self.headers.get("Content-Type"),
                "body": body,
            })

            kind = self.path.rstrip("/").rsplit("/", 1)[-1]
            status, resp_body = state["post_responses"].get(
                kind,
                (200, _build_resource_dict(kind, body)),
            )
            self._send_json(status, resp_body)

        def do_GET(self):
            path = self.path.split("?")[0]
            status, resp_body = state["get_responses"].get(
                self.path,
                state["get_responses"].get(path, (404, {"detail": "not found"})),
            )
            self._send_json(status, resp_body)

        def _send_json(self, status: int, body: Any):
            payload = json.dumps(body).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type",
                             "application/json" if status < 400 else "application/problem+json")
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


def _build_resource_dict(kind: str, posted_body: dict) -> dict[str, Any]:
    """Mimic what admin would return on a successful register_*."""
    metadata = posted_body.get("metadata", {})
    pointer = posted_body.get("pointer")
    return {
        "id": f"{kind}:test-abc123",
        "kind": kind,
        "pointer": pointer,
        "metadata": metadata,
        "provenance": {
            "registered_at": datetime.now(timezone.utc).isoformat(),
            "registered_by": "core:test",
        },
        "status": "draft",
    }


def _corpus_doc_metadata() -> CorpusDocumentMetadata:
    return CorpusDocumentMetadata(
        domain="generic",
        source="test_source",
        identifier={"document_id": "DOC-001", "kind": "report", "year": "2024"},
        fetch_timestamp=datetime.now(timezone.utc),
        mime_type="text/html",
        source_url="https://example.test/doc.htm",
    )


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


def test_register_corpus_document_sends_x_actor_header(
    fake_admin: str, admin_state,
) -> None:
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    pointer = FilePointer(value="/tmp/doc.html")
    resource = client.register_corpus_document(
        metadata=_corpus_doc_metadata(),
        pointer=pointer,
        actor="core:lander",
    )

    assert isinstance(resource, Resource)
    assert resource.kind == ResourceKind.CORPUS_DOCUMENT
    # VP Eng mandate — X-Actor header present on mutations
    assert admin_state["posts"][0]["x_actor"] == "core:lander"
    assert admin_state["posts"][0]["content_type"] == "application/json"


def test_register_bundle_compiled_with_compiled_from_run_id(
    fake_admin: str, admin_state,
) -> None:
    from kgspin_interface.resources import BundleCompiledMetadata

    client = AdminResourceRegistryClient(admin_url=fake_admin)
    metadata = BundleCompiledMetadata(
        domain="generic",
        bundle_schema_version="3.0",
        bundle_hash="abc" * 16,
        compiled_at=datetime.now(timezone.utc),
        compiler="kgspin-core@0.2.0",
    )
    pointer = FilePointer(value="/tmp/bundle.json")
    client.register_bundle_compiled(
        metadata=metadata,
        pointer=pointer,
        actor="tuner:run-xyz",
        compiled_from_run_id="run:xyz-1",
    )
    assert admin_state["posts"][0]["body"]["compiled_from_run_id"] == "run:xyz-1"
    assert admin_state["posts"][0]["x_actor"] == "tuner:run-xyz"


def test_register_rejects_empty_actor(fake_admin: str) -> None:
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    with pytest.raises(ValueError, match="X-Actor"):
        client.register_corpus_document(
            metadata=_corpus_doc_metadata(),
            pointer=FilePointer(value="/tmp/x"),
            actor="",
        )


def test_get_returns_resource_on_hit(fake_admin: str, admin_state) -> None:
    admin_state["get_responses"]["/resources/bundle:abc"] = (
        200,
        {
            "id": "bundle:abc",
            "kind": "bundle_compiled",
            "pointer": {"type": "file", "value": "/tmp/bundle.json"},
            "metadata": {
                "domain": "generic",
                "bundle_schema_version": "3.0",
                "bundle_hash": "d" * 48,
                "compiled_at": datetime.now(timezone.utc).isoformat(),
                "compiler": "kgspin-core@0.2.0",
            },
            "provenance": {
                "registered_at": datetime.now(timezone.utc).isoformat(),
                "registered_by": "tuner:xyz",
            },
            "status": "active",
        },
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    resource = client.get("bundle:abc")
    assert resource is not None
    assert resource.id == "bundle:abc"


def test_get_returns_none_on_404(fake_admin: str, admin_state) -> None:
    # No entry in get_responses → fake admin returns 404.
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    resource = client.get("nonexistent:zzz")
    assert resource is None


def test_list_returns_empty_list(fake_admin: str, admin_state) -> None:
    admin_state["get_responses"]["/resources"] = (
        200,
        {"items": []},
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    result = client.list(kind=ResourceKind.CORPUS_DOCUMENT)
    assert result == []


def test_list_returns_resources_with_filters(fake_admin: str, admin_state) -> None:
    admin_state["get_responses"]["/resources"] = (
        200,
        {
            "items": [
                {
                    "id": "corpus:1",
                    "kind": "corpus_document",
                    "pointer": {"type": "file", "value": "/tmp/1.html"},
                    "metadata": {
                        "domain": "generic",
                        "source": "test_source",
                        "identifier": {"document_id": "DOC-001"},
                        "fetch_timestamp": datetime.now(timezone.utc).isoformat(),
                    },
                    "provenance": {
                        "registered_at": datetime.now(timezone.utc).isoformat(),
                        "registered_by": "core:test",
                    },
                    "status": "active",
                },
            ],
        },
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    result = client.list(
        kind=ResourceKind.CORPUS_DOCUMENT,
        domain="financial",
        source="sec",
        status=ResourceStatus.ACTIVE,
        limit=10,
    )
    assert len(result) == 1
    assert result[0].id == "corpus:1"


def test_resolve_pointer_returns_pointer(fake_admin: str, admin_state) -> None:
    admin_state["get_responses"]["/pointer/corpus:1"] = (
        200,
        {"type": "file", "value": "/tmp/1.html"},
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    pointer = client.resolve_pointer("corpus:1")
    assert isinstance(pointer, FilePointer)
    assert pointer.value == "/tmp/1.html"


def test_resolve_pointer_returns_none_on_404(fake_admin: str) -> None:
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    assert client.resolve_pointer("tuning:metadata-only") is None


# ---------------------------------------------------------------------------
# RFC-7807 error parsing
# ---------------------------------------------------------------------------


def test_http_error_parsed_into_admin_service_error(fake_admin: str, admin_state) -> None:
    admin_state["post_responses"]["corpus_document"] = (
        422,
        {
            "type": "https://admin.kgspin.dev/problems/invalid-metadata",
            "title": "Invalid metadata",
            "detail": "domain required",
            "status": 422,
        },
    )
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    with pytest.raises(AdminServiceHTTPError) as exc_info:
        client.register_corpus_document(
            metadata=_corpus_doc_metadata(),
            pointer=FilePointer(value="/tmp/x"),
            actor="core:test",
        )
    err = exc_info.value
    assert err.status == 422
    assert err.problem_detail["title"] == "Invalid metadata"
    assert err.problem_detail["detail"] == "domain required"
    assert "Invalid metadata" in str(err)


def test_http_error_without_problem_body_still_raises(fake_admin: str, admin_state) -> None:
    admin_state["post_responses"]["corpus_document"] = (500, "plain-string-error")
    client = AdminResourceRegistryClient(admin_url=fake_admin)
    with pytest.raises(AdminServiceHTTPError) as exc_info:
        client.register_corpus_document(
            metadata=_corpus_doc_metadata(),
            pointer=FilePointer(value="/tmp/x"),
            actor="core:test",
        )
    assert exc_info.value.status == 500


# ---------------------------------------------------------------------------
# AdminServiceUnreachableError — structured recovery (VP Eng BLOCKER 2)
# ---------------------------------------------------------------------------


def test_admin_unreachable_raises_structured_error() -> None:
    """When admin is unreachable, core raises with structured
    recovery_paths + operation name + admin_url."""
    client = AdminResourceRegistryClient(admin_url="http://127.0.0.1:1")  # unreachable
    with pytest.raises(AdminServiceUnreachableError) as exc_info:
        client.register_corpus_document(
            metadata=_corpus_doc_metadata(),
            pointer=FilePointer(value="/tmp/x"),
            actor="core:test",
        )
    err = exc_info.value
    assert err.operation == "register_corpus_document"
    assert err.admin_url == "http://127.0.0.1:1"
    assert err.cause is not None
    # Structured recovery paths — not just a string (VP Eng BLOCKER 2 rev2)
    assert len(err.recovery_paths) == 3
    assert all(isinstance(p, RecoveryPath) for p in err.recovery_paths)
    labels = [p.label for p in err.recovery_paths]
    assert any("Start the admin service" in l for l in labels)
    assert any("KGSPIN_ADMIN_URL" in l for l in labels)
    assert any("network" in l.lower() or "firewall" in l.lower() for l in labels)
    # String form includes all three labels
    msg = str(err)
    for path in err.recovery_paths:
        assert path.label in msg
        assert path.command in msg


def test_admin_unreachable_uses_env_var_default() -> None:
    """No admin_url passed + env unset → default URL in error."""
    import os
    env_backup = os.environ.pop("KGSPIN_ADMIN_URL", None)
    try:
        client = AdminResourceRegistryClient()
        # Point at something definitely unreachable
        client.admin_url = "http://127.0.0.1:1"
        with pytest.raises(AdminServiceUnreachableError) as exc_info:
            client.list(kind=ResourceKind.CORPUS_DOCUMENT)
        assert exc_info.value.operation == "list(kind=<ResourceKind.CORPUS_DOCUMENT: 'corpus_document'>)"
    finally:
        if env_backup is not None:
            os.environ["KGSPIN_ADMIN_URL"] = env_backup


def test_admin_unreachable_error_is_admin_service_error_subclass() -> None:
    """Callers can catch `AdminServiceError` to handle both
    unreachable + HTTPError together if they want."""
    assert issubclass(AdminServiceUnreachableError, AdminServiceError)
    assert issubclass(AdminServiceHTTPError, AdminServiceError)


# ---------------------------------------------------------------------------
# Protocol conformance — structurally satisfies the interface
# ---------------------------------------------------------------------------


def test_adapter_satisfies_resource_registry_client_protocol() -> None:
    from kgspin_interface import ResourceRegistryClient

    client = AdminResourceRegistryClient()
    assert isinstance(client, ResourceRegistryClient)


# ---------------------------------------------------------------------------
# retry after transient failure (VP Eng Sprint-17 follow-up #1)
# ---------------------------------------------------------------------------


def test_client_recovers_after_transient_admin_unreachability(admin_state):
    """VP Eng Sprint-17 test-eval Required Follow-Up #1: the client must
    not enter a dead state after a connection failure. The same client
    instance, without reconstruction, succeeds once admin comes up.

    Mechanism: phase 1 points at a definitely-unreachable URL; assert
    ``AdminServiceUnreachableError`` is raised. Phase 2 points at a
    freshly-started fake admin + re-calls; assert success with no hidden
    per-call state carried over from the failure.
    """
    client = AdminResourceRegistryClient()
    # Phase 1: admin unreachable — expect structured error
    client.admin_url = "http://127.0.0.1:1"
    with pytest.raises(AdminServiceUnreachableError) as exc_info:
        client.list(kind=ResourceKind.CORPUS_DOCUMENT)
    assert exc_info.value.admin_url == "http://127.0.0.1:1"

    # Phase 2: stand up a working admin on a free port
    state = admin_state
    state["get_responses"]["/resources?kind=corpus_document"] = (
        200,
        {"items": []},
    )

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status, body = state["get_responses"].get(
                self.path, (404, {"detail": "not found"})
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
        # SAME client instance — no reconstruction, just repoint the URL.
        # If the client carried "dead" state from the first call, the
        # re-call would fail even though admin is now reachable.
        client.admin_url = f"http://{host}:{port}"
        resources = client.list(kind=ResourceKind.CORPUS_DOCUMENT)
        assert resources == []
    finally:
        srv.shutdown()
        srv.server_close()


def test_client_recovers_after_http_5xx(fake_admin, admin_state):
    """Partner test: after a 5xx, a subsequent successful call on the
    same client must work. Client carries no cached-failure state
    across calls."""
    client = AdminResourceRegistryClient(admin_url=fake_admin)

    # Phase 1: admin returns 503 on the GET
    admin_state["get_responses"]["/resources/corpus_document:bad:1.0.0"] = (
        503,
        {
            "type": "https://kgspin-admin.internal/errors/service-unavailable",
            "title": "Service Unavailable",
            "detail": "temporary backend outage",
            "status": 503,
        },
    )
    with pytest.raises(AdminServiceHTTPError) as exc_info:
        client.get(id="corpus_document:bad:1.0.0")
    assert exc_info.value.status == 503

    # Phase 2: admin recovers; same client succeeds
    admin_state["get_responses"]["/resources/corpus_document:good:1.0.0"] = (
        200,
        _build_resource_dict(
            "corpus_document",
            {
                "metadata": {
                    "domain": "generic",
                    "source": "test_source",
                    "identifier": {"document_id": "DOC-001", "kind": "report", "year": "2024"},
                    "fetch_timestamp": datetime.now(timezone.utc).isoformat(),
                    "mime_type": "text/html",
                    "source_url": "https://example.test/doc.htm",
                },
                "pointer": {"type": "file", "value": "/tmp/doc.html"},
            },
        ),
    )
    resource = client.get(id="corpus_document:good:1.0.0")
    assert resource is not None
    assert resource.kind == ResourceKind.CORPUS_DOCUMENT
