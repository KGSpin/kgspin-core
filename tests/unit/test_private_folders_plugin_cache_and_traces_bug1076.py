"""The plugin cache and the two debug traces leave the shared temp folder.

Before: the plugin cache was created when ``plugin_fetcher`` was imported and fell back to one fixed, shared
folder name under ``<tmp>``, and the two traces wrote document text to fixed files in ``/tmp``. Now each default is
a folder of the user's own under the data root (``~/kgspin-data/...`` by default, or ``<tmp>/kgspin-<uid>/...`` when the
default cannot be written), created 0700
on first use, files 0600, and nothing is created at import.
"""
from __future__ import annotations

import importlib
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from kgspin_core import private_dirs


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


@pytest.fixture()
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.delenv("KGSPIN_PLUGIN_CACHE_DIR", raising=False)
    return h


def test_importing_the_plugin_fetcher_creates_nothing(home):
    # a fresh interpreter, so the import really runs; building a fetcher creates nothing either
    src = Path(__file__).resolve().parents[2] / "src"
    env = {**os.environ, "HOME": str(home), "PYTHONPATH": str(src)}
    subprocess.run([sys.executable, "-c", "from kgspin_core import plugin_fetcher; plugin_fetcher.AdminPluginFetcher()"],
                   env=env, check=True)
    assert list(home.iterdir()) == []


def test_the_default_plugin_cache_is_the_users_own_and_owner_only(home):
    from kgspin_core import plugin_fetcher
    fetcher = plugin_fetcher.AdminPluginFetcher()
    assert fetcher.cache_dir == home / "kgspin-data" / "shared" / "cache" / "plugins"
    with pytest.raises(Exception):   # no admin configured: the fetch fails, after the folder is made private
        fetcher.fetch("a_plugin", "1.0.0")
    assert _mode(fetcher.cache_dir) == 0o700


def test_with_no_writable_home_the_fallback_is_named_for_the_user(tmp_path, monkeypatch):
    h = tmp_path / "ro-home"
    h.mkdir(mode=0o500)
    monkeypatch.setenv("HOME", str(h))
    try:
        root = private_dirs.default_root()
    finally:
        h.chmod(0o700)
    assert root == Path(tempfile.gettempdir()) / f"kgspin-{os.getuid()}"


def test_an_existing_folder_of_this_user_is_closed_and_a_link_is_refused(tmp_path):
    open_dir = tmp_path / "open"
    open_dir.mkdir(mode=0o777)
    open_dir.chmod(0o777)
    private_dirs.ensure_private_dir(open_dir)
    assert _mode(open_dir) == 0o700
    link = tmp_path / "link"
    link.symlink_to(open_dir)
    with pytest.raises(private_dirs.UnsafeFolder, match="link"):
        private_dirs.ensure_private_dir(link)


@pytest.mark.parametrize("module, flag, name", [
    ("kgspin_core.execution._diagnostic_logger", "KGSPIN_FANOUT_DIAGNOSTIC", "kgspin-fanout-diagnostic-trace.jsonl"),
    ("kgspin_core.execution._candidate_trace", "KGSPIN_CANDIDATE_TRACE", "kgspin-candidate-trace.jsonl"),
])
def test_a_trace_with_no_path_writes_to_the_users_folder_owner_only(home, monkeypatch, module, flag, name):
    mod = importlib.import_module(module)
    monkeypatch.setenv(flag, "1")
    monkeypatch.delenv(mod._ENV_PATH, raising=False)
    monkeypatch.setattr(mod, "_handle", None)
    monkeypatch.setattr(mod, "_enabled_cache", None)
    handle = mod._open_handle()
    try:
        handle.write("{}\n")
    finally:
        handle.close()
        monkeypatch.setattr(mod, "_handle", None)
    target = home / "kgspin-data" / "kgspin-core" / "main" / "logs" / "traces" / name
    assert target.is_file() and _mode(target) == 0o600 and _mode(target.parent) == 0o700
