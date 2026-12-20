"""A `file://` URI carries its path verbatim, never percent-encoded: `to_uri`, `join_uri` and `list_uris` build it
that way and `local_path` (so `exists`) reads it that way, so a name with a space, `#`, `%41` or non-ASCII letters
means the same file in every direction."""
from __future__ import annotations

import pytest

from kgspin_core.storage.object_store import exists, join_uri, list_uris, local_path, to_uri

NAMES = ["a b.json", "c#1.json", "50% d.json", "x%41.json", "café ü.json", "plain.json"]


@pytest.mark.parametrize("name", NAMES)
def test_a_local_path_round_trips_through_its_uri(tmp_path, name):
    p = (tmp_path / "sub dir" / name).resolve()
    assert local_path(to_uri(p)) == p
    assert to_uri(p) == join_uri(to_uri(p.parent), name)


@pytest.mark.parametrize("name", NAMES)
def test_every_listed_uri_exists(tmp_path, name):
    root = (tmp_path / "sub dir").resolve()
    root.mkdir()
    (root / name).write_bytes(b"{}")
    listed = list_uris(to_uri(root))
    assert listed == [to_uri(root / name)]
    assert exists(listed[0])
    assert local_path(listed[0]) == root / name


def test_a_bare_path_is_taken_as_written(tmp_path):
    assert local_path(str(tmp_path / "x%20y")) == tmp_path / "x%20y"
