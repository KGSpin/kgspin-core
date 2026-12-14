"""The data root kgspin creates is owner-only whatever the umask, and a root behind a dead link is named as such.

Under umask 002 (the default for regular users on Debian, Ubuntu, Fedora and RHEL) a plain ``mkdir(parents=True)``
made the root group-writable, and the next run refused the root it had made itself. Every folder kgspin creates at or
under the root is now mode 0700 (``data_root.make_dir`` / ``data_root.prepare``), so the first and the second run use
the same folder. A root that is a link to a disk that is not mounted gets the "not mounted" message, not a raw
FileNotFoundError at the first write.
"""
from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from kgspin_core import data_root as dr


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    dr.reset_cache()
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    for var in (dr.ENV_ROOT, dr.ENV_NAMESPACE, dr.ENV_SOURCE):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "home").mkdir()
    old = os.umask(0o002)
    yield
    os.umask(old)
    dr.reset_cache()


def _mode(p: Path) -> int:
    return stat.S_IMODE(p.stat().st_mode)


def test_prepare_creates_the_root_and_its_folders_0700_under_umask_002(tmp_path):
    root = tmp_path / "data"
    res = dr.prepare(dr.resolve(str(root), cwd=tmp_path))
    made = [root, root / "shared", root / dr.REPO_DIR, root / dr.REPO_DIR / "main",
            *(root / "shared" / k for k in dr.SHARED_KINDS)]
    for p in made:
        assert p.is_dir() and _mode(p) == 0o700, (p, oct(_mode(p)))
    assert res.root == root


def test_the_second_run_accepts_the_root_the_first_run_made(tmp_path):
    root = tmp_path / "data"
    first = dr.prepare(dr.resolve(str(root), cwd=tmp_path))
    dr.make_dir(dr.own_dir("outputs", first), first)
    dr.reset_cache()
    second = dr.resolve(str(root), cwd=tmp_path)          # used to raise "can be written by group or others"
    assert second.root == first.root and not second.temp_fallback


def test_the_built_in_default_is_kept_on_the_second_run(tmp_path):
    first = dr.prepare(dr.resolve(cwd=tmp_path))
    dr.reset_cache()
    second = dr.resolve(cwd=tmp_path)
    assert second.root == first.root == tmp_path / "home" / dr.DEFAULT_ROOT_NAME
    assert not second.temp_fallback


def test_make_dir_creates_a_missing_root_owner_only_from_a_deep_path(tmp_path):
    root = tmp_path / "data"
    res = dr.resolve(str(root), cwd=tmp_path)
    leaf = dr.make_dir(dr.own_dir("outputs", res) / "a" / "b", res)
    p = leaf
    while True:
        assert _mode(p) == 0o700, (p, oct(_mode(p)))
        if p == root:
            break
        p = p.parent


def test_make_dir_leaves_folders_outside_the_root_to_the_umask(tmp_path):
    res = dr.resolve(str(tmp_path / "data"), cwd=tmp_path)
    out = dr.make_dir(tmp_path / "elsewhere" / "out", res)
    assert _mode(out) == 0o775 and not (tmp_path / "data").exists()


def test_make_dir_does_not_change_an_existing_folder(tmp_path):
    root = tmp_path / "data"
    root.mkdir(mode=0o755)
    os.chmod(root, 0o755)
    res = dr.resolve(str(root), cwd=tmp_path)
    dr.make_dir(root / "shared", res)
    assert _mode(root) == 0o755 and _mode(root / "shared") == 0o700


def test_a_group_writable_root_from_an_earlier_version_names_the_fix(tmp_path):
    root = tmp_path / "data"
    root.mkdir()
    os.chmod(root, 0o775)
    with pytest.raises(dr.DataRootError, match=r"chmod 700"):
        dr.resolve(str(root), cwd=tmp_path)


def test_an_explicit_root_that_is_a_dead_link_says_the_disk_may_not_be_mounted(tmp_path):
    link = tmp_path / "data"
    link.symlink_to(tmp_path / "unmounted-volume" / "kgspin-data")
    with pytest.raises(dr.DataRootError, match="not mounted") as info:
        dr.resolve(str(link), cwd=tmp_path)
    assert str(link) in str(info.value)
    assert not (tmp_path / "unmounted-volume").exists()


def test_an_explicit_root_below_a_dead_link_is_refused_too(tmp_path):
    (tmp_path / "ext").symlink_to(tmp_path / "unmounted-volume")
    with pytest.raises(dr.DataRootError, match="not mounted"):
        dr.resolve(str(tmp_path / "ext" / "kgspin-data"), cwd=tmp_path)


def test_a_default_root_that_is_a_dead_link_falls_back_with_a_warning(tmp_path):
    (tmp_path / "home" / dr.DEFAULT_ROOT_NAME).symlink_to(tmp_path / "unmounted-volume" / "kgspin-data")
    res = dr.resolve(cwd=tmp_path)
    assert res.temp_fallback
    assert any("not mounted" in w for w in res.warnings)


def test_prepare_refuses_a_temp_fallback_folder_that_is_a_link(tmp_path, monkeypatch):
    planted = tmp_path / "planted"
    planted.mkdir()
    temp_root = tmp_path / "tmp" / f"kgspin-{os.getuid()}"
    temp_root.parent.mkdir()
    temp_root.symlink_to(planted)
    monkeypatch.setattr(dr, "_temp_root", lambda: temp_root)
    monkeypatch.setattr(dr, "_writable", lambda _root: False)    # the built-in default cannot be written
    res = dr.resolve(cwd=tmp_path)
    assert res.temp_fallback and res.root == temp_root
    with pytest.raises(dr.DataRootError, match="fallback data root"):
        dr.prepare(res)
