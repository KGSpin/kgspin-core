"""The extract-slot pool lives outside the data folder (one pool for every process of the user, whatever data
folder each was given), so the data folder's 0700 rule does not reach it: the pool creates its own folders 0700,
whatever the umask, and leaves an existing folder as it is."""
from __future__ import annotations

import os
import stat

import pytest

from kgspin_core.tools import extract_slots as es


def _mode(p) -> int:
    return stat.S_IMODE(p.stat().st_mode)


@pytest.fixture
def umask_002():
    old = os.umask(0o002)
    try:
        yield
    finally:
        os.umask(old)


@pytest.mark.usefixtures("umask_002")
def test_the_default_pool_and_a_missing_cache_folder_are_created_owner_only(tmp_path, monkeypatch):
    monkeypatch.delenv(es.ENV_DIR, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(es, "DEFAULT_SLOT_DIR", es.Path("~/.cache/kgspin-extract-slots"))
    d = es.slot_dir()
    assert d == tmp_path / ".cache" / "kgspin-extract-slots"
    assert _mode(d) == 0o700 and _mode(d.parent) == 0o700


@pytest.mark.usefixtures("umask_002")
def test_acquire_creates_the_queue_folder_owner_only(tmp_path, monkeypatch):
    pool = tmp_path / "pool"
    monkeypatch.setenv(es.ENV_DIR, str(pool))
    fh = es.acquire_extract_slot("test")
    try:
        assert _mode(pool) == 0o700 and _mode(pool / "queue") == 0o700
    finally:
        es.release_extract_slot(fh)


@pytest.mark.usefixtures("umask_002")
def test_an_existing_pool_folder_is_left_as_it_is(tmp_path, monkeypatch):
    pool = tmp_path / "shared-pool"
    pool.mkdir()
    os.chmod(pool, 0o770)
    monkeypatch.setenv(es.ENV_DIR, str(pool))
    assert es.slot_dir() == pool and _mode(pool) == 0o770
