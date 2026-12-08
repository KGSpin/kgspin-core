"""ADR-079 T3 — hot tier: read-through, population, atomicity, window math."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from kgspin_core.storage import object_store as store
from kgspin_core.storage.errors import ObjectNotFoundError, ObjectStoreError
from kgspin_core.storage.hot_tier import HotTier, HotWindow

_TODAY = date(2026, 7, 12)


@pytest.fixture
def roots(tmp_path: Path) -> tuple[str, str]:
    """A remote root and a local mirror. Both local: the read-through logic is
    scheme-agnostic, and asserting on it should not need a cloud. The same
    stack over real S3 is covered by the opt-in moto test."""
    return store.to_uri(tmp_path / "remote"), store.to_uri(tmp_path / "mirror")


def _tier(roots: tuple[str, str], window: HotWindow, **kw: object) -> HotTier:
    remote, local = roots
    return HotTier(
        remote_root=remote, local_root=local, window=window, today=_TODAY, **kw
    )  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Window math
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("partition", "hot"),
    [
        ("2026-07-12", True),  # today
        ("2026-07-06", True),  # 7th day back — the inclusive edge
        ("2026-07-05", False),  # one day past the edge
        # A future-dated partition is hot, not cold: it is the freshest data
        # there is, and a future date is what timezone skew between a
        # publisher and this process's UTC clock looks like.
        ("2026-08-01", True),
        ("not-a-date", False),
    ],
)
def test_trailing_day_window(partition: str, hot: bool) -> None:
    assert HotWindow(days=7).contains(partition, today=_TODAY) is hot


def test_explicit_partition_window() -> None:
    window = HotWindow(partitions=("2026-01-01", "2026-06-15"))

    assert window.contains("2026-01-01", today=_TODAY)
    assert not window.contains("2026-07-12", today=_TODAY)  # today, but not pinned


def test_window_requires_exactly_one_mode() -> None:
    """days= and partitions= answer different questions; silently combining
    them would produce a window nobody asked for."""
    with pytest.raises(ObjectStoreError):
        HotWindow()
    with pytest.raises(ObjectStoreError):
        HotWindow(days=7, partitions=("2026-07-01",))


def test_window_rejects_nonsense_day_counts() -> None:
    with pytest.raises(ObjectStoreError):
        HotWindow(days=0)


# ---------------------------------------------------------------------------
# Key → partition
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("2026-07-10/part-0.parquet", "2026-07-10"),
        ("2026-07-10/nested/part-0.parquet", "2026-07-10"),
        ("2026-07-10.parquet", "2026-07-10.parquet"),
    ],
)
def test_partition_of(roots: tuple[str, str], key: str, expected: str) -> None:
    assert _tier(roots, HotWindow(days=7)).partition_of(key) == expected


def test_is_hot_handles_both_layouts(roots: tuple[str, str]) -> None:
    """Directory-per-day AND object-per-day must both be classifiable — the
    mechanism does not get to dictate the binding's layout."""
    tier = _tier(roots, HotWindow(days=7))

    assert tier.is_hot("2026-07-10/part-0.parquet")
    assert tier.is_hot("2026-07-10.parquet")
    assert not tier.is_hot("2026-01-01/part-0.parquet")
    assert not tier.is_hot("2026-01-01.parquet")


# ---------------------------------------------------------------------------
# Read-through
# ---------------------------------------------------------------------------


def test_read_falls_back_to_remote_and_populates(
    roots: tuple[str, str], tmp_path: Path
) -> None:
    remote, _ = roots
    tier = _tier(roots, HotWindow(days=7))
    key = "2026-07-10/part-0.parquet"
    store.put_bytes(store.join_uri(remote, key), b"remote-bytes")

    assert tier.get_bytes(key) == b"remote-bytes"

    assert (tmp_path / "mirror" / key).read_bytes() == b"remote-bytes", "not mirrored"


def test_second_read_is_served_from_local(roots: tuple[str, str]) -> None:
    """Local wins. Proven by deleting the remote after the warming read: if the
    second read still succeeds, it cannot have come from the remote."""
    remote, _ = roots
    tier = _tier(roots, HotWindow(days=7))
    key = "2026-07-10/part-0.parquet"
    store.put_bytes(store.join_uri(remote, key), b"remote-bytes")

    tier.get_bytes(key)
    store.delete(store.join_uri(remote, key))

    assert tier.get_bytes(key) == b"remote-bytes"


def test_cold_partition_reads_but_is_not_mirrored(
    roots: tuple[str, str], tmp_path: Path
) -> None:
    """Outside the window means "don't KEEP it", not "can't HAVE it"."""
    remote, _ = roots
    tier = _tier(roots, HotWindow(days=7))
    key = "2020-01-01/part-0.parquet"
    store.put_bytes(store.join_uri(remote, key), b"archive-bytes")

    assert tier.get_bytes(key) == b"archive-bytes"
    assert not (tmp_path / "mirror" / key).exists()


def test_populate_false_never_mirrors(roots: tuple[str, str], tmp_path: Path) -> None:
    remote, _ = roots
    tier = _tier(roots, HotWindow(days=7), populate=False)
    key = "2026-07-10/part-0.parquet"
    store.put_bytes(store.join_uri(remote, key), b"x")

    assert tier.get_bytes(key) == b"x"
    assert not (tmp_path / "mirror").exists()


def test_missing_everywhere_raises(roots: tuple[str, str]) -> None:
    with pytest.raises(ObjectNotFoundError):
        _tier(roots, HotWindow(days=7)).get_bytes("2026-07-10/gone.parquet")


def test_exists_checks_both_tiers(roots: tuple[str, str]) -> None:
    remote, _ = roots
    tier = _tier(roots, HotWindow(days=7))
    store.put_bytes(store.join_uri(remote, "2026-07-10/p.parquet"), b"x")

    assert tier.exists("2026-07-10/p.parquet")
    assert not tier.exists("2026-07-10/absent.parquet")


def test_a_populate_failure_does_not_fail_the_read(
    roots: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A full disk degrades the hot tier to a pass-through. It must NOT turn a
    successful remote read into an exception — the caller is owed bytes we are
    already holding."""
    remote, _ = roots
    tier = _tier(roots, HotWindow(days=7))
    key = "2026-07-10/part-0.parquet"
    store.put_bytes(store.join_uri(remote, key), b"remote-bytes")

    def _boom(*_: object, **__: object) -> None:
        raise ObjectStoreError("disk full")

    monkeypatch.setattr(store, "put_bytes", _boom)

    assert tier.get_bytes(key) == b"remote-bytes"


# ---------------------------------------------------------------------------
# Streaming, warm, evict
# ---------------------------------------------------------------------------


def test_open_read_prefers_local(roots: tuple[str, str]) -> None:
    remote, local = roots
    tier = _tier(roots, HotWindow(days=7))
    key = "2026-07-10/p.parquet"
    store.put_bytes(store.join_uri(remote, key), b"remote")
    store.put_bytes(store.join_uri(local, key), b"local")

    with tier.open_read(key) as handle:
        assert handle.read() == b"local"


def test_open_read_falls_back_to_remote(roots: tuple[str, str]) -> None:
    remote, _ = roots
    tier = _tier(roots, HotWindow(days=7))
    key = "2026-07-10/p.parquet"
    store.put_bytes(store.join_uri(remote, key), b"remote")

    with tier.open_read(key) as handle:
        assert handle.read() == b"remote"


def test_warm_streams_remote_into_the_mirror(
    roots: tuple[str, str], tmp_path: Path
) -> None:
    remote, _ = roots
    tier = _tier(roots, HotWindow(days=7))
    key = "2026-07-10/big.parquet"
    payload = b"x" * (4 * 1024 * 1024)  # 4MB — chunked, never held whole
    store.put_bytes(store.join_uri(remote, key), payload)

    assert tier.warm(key) is True
    assert tier.warm(key) is False  # already mirrored

    assert (tmp_path / "mirror" / key).read_bytes() == payload


def test_evict_drops_local_and_leaves_remote(roots: tuple[str, str]) -> None:
    remote, _ = roots
    tier = _tier(roots, HotWindow(days=7))
    key = "2026-07-10/p.parquet"
    store.put_bytes(store.join_uri(remote, key), b"remote")
    tier.warm(key)

    assert tier.evict(key) is True
    assert tier.evict(key) is False

    assert tier.get_bytes(key) == b"remote", "eviction must not touch the remote"


def test_local_root_must_be_local(tmp_path: Path) -> None:
    with pytest.raises(ObjectStoreError):
        HotTier(
            remote_root="s3://bucket/archive",
            local_root="s3://bucket/mirror",
            window=HotWindow(days=7),
        )
