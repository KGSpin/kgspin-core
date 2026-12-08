"""AdminPluginFetcher tests.

Uses a ``pytest.httpserver`` fixture to stand in for kgspin-admin.
Integration against the real admin server happens in Task 9.
"""

from __future__ import annotations

import multiprocessing
import os
from pathlib import Path
from typing import Any

import pytest

from kgspin_core.plugin_fetcher import (
    AdminPluginFetcher,
    PluginFetchError,
    PluginVersionMismatchError,
)


_VALID_PLUGIN_SRC = '''
"""Fake plugin for fetcher tests."""
__version__ = "1.2.3"
from kgspin_interface import DocumentPlugin

class Plugin(DocumentPlugin):
    name = "fake_ixbrl"
    version = "1.2.3"

    def preprocess_document(self, raw_content, context):
        return raw_content.decode("utf-8")
'''

_WRONG_VERSION_SRC = '''
"""Stale or corrupt plugin body — declares a different __version__."""
__version__ = "0.9.0"
from kgspin_interface import DocumentPlugin

class Plugin(DocumentPlugin):
    name = "fake_ixbrl"
    version = "0.9.0"
    def preprocess_document(self, raw_content, context):
        return ""
'''


@pytest.fixture
def tmp_cache(tmp_path: Path) -> Path:
    return tmp_path / "plugin_cache"


@pytest.fixture
def admin_responses() -> dict[tuple[str, str], dict[str, Any]]:
    """Mutable registry of plugin responses the fake admin will serve."""
    return {
        ("fake_ixbrl", "1.2.3"): {
            "name": "fake_ixbrl",
            "version": "1.2.3",
            "code": _VALID_PLUGIN_SRC,
        },
    }


@pytest.fixture
def fake_admin(admin_responses: dict[tuple[str, str], dict[str, Any]]):
    """Minimal in-process HTTP server that mimics the admin API
    contract. No external pytest-httpserver dependency — pure stdlib."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json as _json
    import threading

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parts = self.path.strip("/").split("/")
            if len(parts) == 3 and parts[0] == "plugins":
                name, version = parts[1], parts[2]
                payload = admin_responses.get((name, version))
                if payload is None:
                    self.send_error(404, "plugin not found")
                    return
                body = _json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_error(404, "bad path")

        def log_message(self, *args, **kwargs):  # silence stderr spam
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
# Happy path
# ---------------------------------------------------------------------------


def test_fetch_writes_to_cache_on_miss(
    fake_admin: str, tmp_cache: Path,
) -> None:
    fetcher = AdminPluginFetcher(admin_url=fake_admin, cache_dir=tmp_cache)
    path = fetcher.fetch("fake_ixbrl", "1.2.3")
    assert path.exists()
    assert path == tmp_cache / "fake_ixbrl" / "1.2.3" / "plugin.py"
    assert "__version__ = \"1.2.3\"" in path.read_text()


def test_fetch_uses_cache_on_hit(
    fake_admin: str, tmp_cache: Path, admin_responses,
) -> None:
    fetcher = AdminPluginFetcher(admin_url=fake_admin, cache_dir=tmp_cache)
    # Prime the cache
    path1 = fetcher.fetch("fake_ixbrl", "1.2.3")
    # Remove from admin; cache-hit path should still succeed
    admin_responses.clear()
    path2 = fetcher.fetch("fake_ixbrl", "1.2.3")
    assert path1 == path2
    assert path2.exists()


def test_fetch_reads_env_vars_when_args_omitted(
    fake_admin: str, tmp_cache: Path, monkeypatch,
) -> None:
    monkeypatch.setenv("KGSPIN_ADMIN_URL", fake_admin)
    monkeypatch.setenv("KGSPIN_PLUGIN_CACHE_DIR", str(tmp_cache))
    fetcher = AdminPluginFetcher()
    path = fetcher.fetch("fake_ixbrl", "1.2.3")
    assert path.exists()


# ---------------------------------------------------------------------------
# Error paths
# ---------------------------------------------------------------------------


def test_fetch_without_admin_url_raises_actionable_error(
    tmp_cache: Path, monkeypatch,
) -> None:
    """no admin URL AND no cache = PipelineNotFoundError
    (subclass of Exception, not PluginFetchError) with install
    instructions. PluginFetchError is reserved for admin-side
    protocol errors that have a cache to fall back on."""
    from kgspin_core.exceptions import PipelineNotFoundError
    monkeypatch.delenv("KGSPIN_ADMIN_URL", raising=False)
    fetcher = AdminPluginFetcher(cache_dir=tmp_cache)
    with pytest.raises(PipelineNotFoundError) as exc_info:
        fetcher.fetch("fake_ixbrl", "1.2.3")
    message = str(exc_info.value)
    assert "KGSPIN_ADMIN_URL" in message
    assert "localhost:8000" in message  # example URL in the message


def test_fetch_404_from_admin_raises_fetch_error(
    fake_admin: str, tmp_cache: Path,
) -> None:
    fetcher = AdminPluginFetcher(admin_url=fake_admin, cache_dir=tmp_cache)
    with pytest.raises(PluginFetchError) as exc_info:
        fetcher.fetch("nonexistent_plugin", "1.0.0")
    assert "404" in str(exc_info.value)


def test_fetch_admin_returning_wrong_version_refuses_to_cache(
    fake_admin: str, tmp_cache: Path, admin_responses,
) -> None:
    """If the admin server returns a different version than requested,
    core refuses to write it to cache (avoids silent version drift)."""
    admin_responses[("fake_ixbrl", "1.2.3")] = {
        "name": "fake_ixbrl",
        "version": "9.9.9",  # WRONG
        "code": _VALID_PLUGIN_SRC,
    }
    fetcher = AdminPluginFetcher(admin_url=fake_admin, cache_dir=tmp_cache)
    with pytest.raises(PluginVersionMismatchError) as exc_info:
        fetcher.fetch("fake_ixbrl", "1.2.3")
    assert "9.9.9" in str(exc_info.value)
    assert "1.2.3" in str(exc_info.value)


def test_fetch_cached_version_mismatch_triggers_refetch(
    fake_admin: str, tmp_cache: Path,
) -> None:
    """If a cached file's __version__ doesn't match the request, the
    cache is evicted and a fresh fetch happens."""
    fetcher = AdminPluginFetcher(admin_url=fake_admin, cache_dir=tmp_cache)
    # Prime cache with correct version
    fetcher.fetch("fake_ixbrl", "1.2.3")
    # Corrupt the cached file to declare a different __version__
    cache_path = tmp_cache / "fake_ixbrl" / "1.2.3" / "plugin.py"
    cache_path.write_text(_WRONG_VERSION_SRC)
    # Re-fetch — should detect mismatch, evict, and re-fetch from admin
    fresh = fetcher.fetch("fake_ixbrl", "1.2.3")
    assert fresh.read_text() == _VALID_PLUGIN_SRC


def test_cached_plugin_missing_dunder_version_is_evicted(
    fake_admin: str, tmp_cache: Path,
) -> None:
    fetcher = AdminPluginFetcher(admin_url=fake_admin, cache_dir=tmp_cache)
    fetcher.fetch("fake_ixbrl", "1.2.3")
    # Remove the __version__ line entirely
    cache_path = tmp_cache / "fake_ixbrl" / "1.2.3" / "plugin.py"
    cache_path.write_text("# no __version__ here\nprint('hi')\n")
    # Re-fetch should repopulate
    fresh = fetcher.fetch("fake_ixbrl", "1.2.3")
    assert "__version__" in fresh.read_text()


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_name",
    ["evil/name", "..", "../evil", "plugins/../etc/passwd"],
)
def test_fetch_rejects_unsafe_plugin_names(tmp_cache: Path, bad_name: str) -> None:
    fetcher = AdminPluginFetcher(
        admin_url="http://localhost:1", cache_dir=tmp_cache,
    )
    with pytest.raises(ValueError, match="unsafe plugin name"):
        fetcher.fetch(bad_name, "1.0.0")


@pytest.mark.parametrize("bad_version", ["../evil", "1.2.3/..", ".."])
def test_fetch_rejects_unsafe_plugin_versions(tmp_cache: Path, bad_version: str) -> None:
    fetcher = AdminPluginFetcher(
        admin_url="http://localhost:1", cache_dir=tmp_cache,
    )
    with pytest.raises(ValueError, match="unsafe plugin version"):
        fetcher.fetch("fake_ixbrl", bad_version)


# ---------------------------------------------------------------------------
# Concurrency (VP Eng MAJOR Condition 2 rev2)
# ---------------------------------------------------------------------------


def _concurrent_fetch_worker(
    admin_url: str, cache_dir: str, name: str, version: str,
) -> str:
    """Target for multiprocessing.Process — fetches in a subprocess."""
    fetcher = AdminPluginFetcher(
        admin_url=admin_url, cache_dir=Path(cache_dir),
    )
    path = fetcher.fetch(name, version)
    return str(path)


@pytest.mark.skipif(
    os.environ.get("CI") == "true",
    reason=(
        "skipped: multiprocess concurrency test is flaky on shared CI "
        "runners; to enable locally: `unset CI` before `uv run pytest`"
    ),
)
def test_fetcher_concurrent_write_no_corruption(
    fake_admin: str, tmp_cache: Path,
) -> None:
    """Spawn two subprocess workers both asking for the same cold-cache
    (name, version) simultaneously. Both must exit cleanly with a
    cache file whose content equals admin's payload byte-for-byte."""
    ctx = multiprocessing.get_context("spawn")
    with ctx.Pool(processes=2) as pool:
        results = pool.starmap(
            _concurrent_fetch_worker,
            [
                (fake_admin, str(tmp_cache), "fake_ixbrl", "1.2.3"),
                (fake_admin, str(tmp_cache), "fake_ixbrl", "1.2.3"),
            ],
        )
    # Both workers must report the same cache path and it must exist.
    assert results[0] == results[1]
    cache_path = Path(results[0])
    assert cache_path.exists()
    # Content is exactly what admin served.
    assert cache_path.read_text() == _VALID_PLUGIN_SRC
