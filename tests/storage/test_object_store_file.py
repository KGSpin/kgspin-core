"""ADR-079 T1 — the ``file://`` backend and the scheme-routing seam."""

from __future__ import annotations

from pathlib import Path

import pytest

from kgspin_core.storage import object_store as store
from kgspin_core.storage.errors import (
    ObjectNotFoundError,
    ObjectStoreWriteError,
    UnsupportedSchemeError,
)

# ---------------------------------------------------------------------------
# Routing seam
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("uri", "expected"),
    [
        ("file:///var/cache/x", "file"),
        ("file://~/.cache/kgspin", "file"),
        ("/var/cache/x", "file"),  # bare absolute path
        ("./relative/x", "file"),  # bare relative path
        ("~/x", "file"),
        ("s3://bucket/key", "s3"),
        ("s3://bucket", "s3"),
    ],
)
def test_scheme_routing(uri: str, expected: str) -> None:
    assert store.scheme_of(uri) == expected


@pytest.mark.parametrize("uri", ["gs://bucket/key", "https://host/x", "s4://typo/x"])
def test_unsupported_scheme_rejected_eagerly(uri: str) -> None:
    """A scheme we do not route must raise, NOT be misread as a local dir.

    The failure mode this forbids: ``s4://bucket`` (a typo) silently becoming a
    relative directory literally named ``s4:``, so a cache "works" locally and
    writes nothing to the object store anyone is watching.
    """
    with pytest.raises(UnsupportedSchemeError):
        store.scheme_of(uri)


def test_is_remote() -> None:
    assert store.is_remote("s3://bucket/key")
    assert not store.is_remote("file:///tmp/x")
    assert not store.is_remote("/tmp/x")


@pytest.mark.parametrize(
    ("root", "parts", "expected"),
    [
        ("s3://bucket/prefix", ("a", "b"), "s3://bucket/prefix/a/b"),
        ("s3://bucket/prefix/", ("a",), "s3://bucket/prefix/a"),
        ("file:///var/cache", ("a/b", "c"), "file:///var/cache/a/b/c"),
        ("file:///var/cache", (), "file:///var/cache"),
        ("file:///var/cache", ("", "a"), "file:///var/cache/a"),
        ("file:///var/cache", ("/a/",), "file:///var/cache/a"),
    ],
)
def test_join_uri(root: str, parts: tuple[str, ...], expected: str) -> None:
    assert store.join_uri(root, *parts) == expected


def test_local_path_expands_user(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``file://~/x`` — the form ADR-079 writes into the env — must expand."""
    monkeypatch.setenv("HOME", str(tmp_path))
    assert store.local_path("file://~/.cache/kgspin") == tmp_path / ".cache/kgspin"


def test_local_path_rejects_remote_uri() -> None:
    with pytest.raises(UnsupportedSchemeError):
        store.local_path("s3://bucket/key")


# ---------------------------------------------------------------------------
# Round trips
# ---------------------------------------------------------------------------


def test_put_get_round_trip(tmp_path: Path) -> None:
    uri = store.join_uri(store.to_uri(tmp_path), "a/b/blob.bin")
    payload = b"\x00\x01binary\xff payload"

    store.put_bytes(uri, payload)

    assert store.exists(uri)
    assert store.get_bytes(uri) == payload


def test_put_creates_parent_directories(tmp_path: Path) -> None:
    uri = store.join_uri(store.to_uri(tmp_path), "deep/nested/tree/blob.bin")
    store.put_bytes(uri, b"x")
    assert (tmp_path / "deep/nested/tree/blob.bin").read_bytes() == b"x"


def test_get_missing_raises_object_not_found(tmp_path: Path) -> None:
    with pytest.raises(ObjectNotFoundError):
        store.get_bytes(store.join_uri(store.to_uri(tmp_path), "nope.bin"))


def test_get_on_a_directory_raises_not_found(tmp_path: Path) -> None:
    (tmp_path / "adir").mkdir()
    with pytest.raises(ObjectNotFoundError):
        store.get_bytes(store.join_uri(store.to_uri(tmp_path), "adir"))


def test_exists_is_false_for_a_directory(tmp_path: Path) -> None:
    """A directory is not an object. Otherwise a partition DIRECTORY would
    answer ``exists()`` for the OBJECT the hot tier is looking for."""
    (tmp_path / "adir").mkdir()
    assert not store.exists(store.join_uri(store.to_uri(tmp_path), "adir"))


def test_delete(tmp_path: Path) -> None:
    uri = store.join_uri(store.to_uri(tmp_path), "blob.bin")
    store.put_bytes(uri, b"x")

    assert store.delete(uri) is True
    assert not store.exists(uri)
    assert store.delete(uri) is False  # idempotent by default


def test_delete_missing_ok_false_raises(tmp_path: Path) -> None:
    with pytest.raises(ObjectNotFoundError):
        store.delete(store.join_uri(store.to_uri(tmp_path), "nope"), missing_ok=False)


def test_bare_path_round_trip(tmp_path: Path) -> None:
    """A bare path — no scheme — is the "today's behavior" ergonomic default."""
    bare = str(tmp_path / "bare.bin")
    store.put_bytes(bare, b"bare")
    assert store.get_bytes(bare) == b"bare"


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------


def test_list_uris_is_recursive_and_sorted(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    for key in ["b/2.txt", "a/1.txt", "top.txt", "a/nested/3.txt"]:
        store.put_bytes(store.join_uri(root, key), b"x")

    assert store.list_uris(root) == [
        store.join_uri(root, "a/1.txt"),
        store.join_uri(root, "a/nested/3.txt"),
        store.join_uri(root, "b/2.txt"),
        store.join_uri(root, "top.txt"),
    ]


def test_list_uris_on_missing_root_is_empty(tmp_path: Path) -> None:
    """Cold start is not an error — a cache root that does not exist yet lists
    empty, so a first-run reconciler sees "0 of 90" rather than a crash."""
    assert store.list_uris(store.join_uri(store.to_uri(tmp_path), "never-created")) == []


def test_list_children_returns_both_dirs_and_objects(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    store.put_bytes(store.join_uri(root, "2026-07-01/part-0.parquet"), b"x")
    store.put_bytes(store.join_uri(root, "2026-07-02/part-0.parquet"), b"x")
    store.put_bytes(store.join_uri(root, "2026-07-03.parquet"), b"x")

    assert store.list_children(root) == [
        "2026-07-01",
        "2026-07-02",
        "2026-07-03.parquet",
    ]


def test_list_children_is_not_recursive(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    store.put_bytes(store.join_uri(root, "a/b/c.txt"), b"x")
    assert store.list_children(root) == ["a"]


# ---------------------------------------------------------------------------
# Streaming + atomicity
# ---------------------------------------------------------------------------


def test_open_write_then_open_read_streams(tmp_path: Path) -> None:
    uri = store.join_uri(store.to_uri(tmp_path), "stream.bin")
    payload = b"chunk" * 100_000  # ~500KB, written in pieces

    with store.open_write(uri) as out:
        for _ in range(10):
            out.write(payload)

    with store.open_read(uri) as handle:
        assert handle.read() == payload * 10


def test_open_read_missing_raises_not_found(tmp_path: Path) -> None:
    with pytest.raises(ObjectNotFoundError):
        with store.open_read(store.join_uri(store.to_uri(tmp_path), "nope")):
            pass  # pragma: no cover — open_read raises before the body runs


def test_open_write_publishes_atomically(tmp_path: Path) -> None:
    """Mid-write, the destination must not exist — no reader can see a partial
    object. This is the guarantee the hot-tier mirror leans on."""
    uri = store.join_uri(store.to_uri(tmp_path), "atomic.bin")
    dest = tmp_path / "atomic.bin"

    with store.open_write(uri) as out:
        out.write(b"half")
        out.flush()
        assert not dest.exists(), "destination appeared before the writer closed"

    assert dest.read_bytes() == b"half"


def test_open_write_failure_leaves_no_object(tmp_path: Path) -> None:
    """An exception inside the writer must publish NOTHING — a failed gap-fill
    cannot leave a truncated partition that a later manifest counts as present.
    """
    uri = store.join_uri(store.to_uri(tmp_path), "doomed.bin")

    with pytest.raises(RuntimeError):
        with store.open_write(uri) as out:
            out.write(b"partial")
            raise RuntimeError("fill blew up")

    assert not store.exists(uri)
    assert list(tmp_path.iterdir()) == [], "a temp file was left behind"


def test_put_bytes_overwrite_is_atomic(tmp_path: Path) -> None:
    uri = store.join_uri(store.to_uri(tmp_path), "blob.bin")
    store.put_bytes(uri, b"old")
    store.put_bytes(uri, b"new")

    assert store.get_bytes(uri) == b"new"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["blob.bin"]


def test_put_bytes_on_unwritable_parent_raises_write_error(tmp_path: Path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_bytes(b"i am a file, not a directory")

    with pytest.raises(ObjectStoreWriteError):
        store.put_bytes(store.join_uri(store.to_uri(tmp_path), "blocker/child.bin"), b"x")


def test_download_to_and_upload_from(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path / "root")
    src = tmp_path / "source.bin"
    src.write_bytes(b"payload" * 1000)

    store.upload_from(src, store.join_uri(root, "up.bin"))
    dest = store.download_to(store.join_uri(root, "up.bin"), tmp_path / "down.bin")

    assert dest.read_bytes() == b"payload" * 1000


def test_upload_from_missing_source_raises(tmp_path: Path) -> None:
    with pytest.raises(ObjectNotFoundError):
        store.upload_from(tmp_path / "nope.bin", store.to_uri(tmp_path / "x.bin"))
