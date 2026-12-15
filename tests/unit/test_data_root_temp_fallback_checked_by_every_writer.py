"""The temp fallback data root is checked before anything is created under it by every writer (``make_dir``), not
only by ``prepare()``: a link at its name is refused."""
import pytest

from kgspin_core import data_root as dr


def _res(root, temp_fallback=True):
    return dr.Resolution(root=root, root_source="default", namespace="main", namespace_source="default",
                         explicit=False, temp_fallback=temp_fallback)


def test_a_linked_temp_root_is_refused_by_make_dir(tmp_path):
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    root = tmp_path / "kgspin-fallback"
    root.symlink_to(elsewhere)
    with pytest.raises(dr.DataRootError, match="fallback data root"):
        dr.make_dir(root / "shared" / "cache", _res(root))
    assert not (elsewhere / "shared").exists()


def test_an_own_temp_root_works(tmp_path):
    root = tmp_path / "kgspin-fallback"
    made = dr.make_dir(root / "shared" / "cache", _res(root))
    assert made.is_dir() and (root.stat().st_mode & 0o777) == 0o700
