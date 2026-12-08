"""ADR-079 T4 — freshness reconciler: contract, coverage, gaps, async fill, loop.

Every test here pins the clock. Gap math against ``datetime.now()`` would make
the suite's meaning depend on the day it runs — a class of test that passes for
months and then fails at a month boundary for no reason anyone can reconstruct.
"""

from __future__ import annotations

import asyncio
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from kgspin_core.storage import object_store as store
from kgspin_core.storage.errors import ObjectStoreError
from kgspin_core.storage.freshness import (
    DatasetContract,
    PartitionScheme,
    Reconciler,
    RefreshLoop,
    build_manifest,
    compute_gaps,
)

_NOW = datetime(2026, 7, 12, 9, 30, tzinfo=timezone.utc)
_TODAY = _NOW.date()


def _clock(now: datetime = _NOW):  # type: ignore[no-untyped-def]
    return lambda: now


def _contract(**kw: object) -> DatasetContract:
    base: dict[str, object] = {"name": "widgets", "window": 5}
    base.update(kw)
    return DatasetContract(**base)  # type: ignore[arg-type]


def _write_partitions(root: str, partitions: list[str], layout: str = "{partition}") -> None:
    for pid in partitions:
        child = layout.format(partition=pid)
        key = child if "." in child else f"{child}/part-0.parquet"
        store.put_bytes(store.join_uri(root, key), b"data")


# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------


def test_expected_partitions_is_a_trailing_window_inclusive_of_today() -> None:
    assert _contract(window=3).expected_partitions(today=_TODAY) == (
        "2026-07-10",
        "2026-07-11",
        "2026-07-12",
    )


def test_expected_partitions_crosses_a_month_boundary() -> None:
    assert _contract(window=3).expected_partitions(today=date(2026, 3, 1)) == (
        "2026-02-27",
        "2026-02-28",
        "2026-03-01",
    )


def test_explicit_partition_list_overrides_the_window() -> None:
    contract = _contract(window=90, partitions=("2026-01-02", "2026-01-01"))

    assert contract.expected_partitions(today=_TODAY) == ("2026-01-01", "2026-01-02")


@pytest.mark.parametrize(
    ("layout", "partition", "child"),
    [
        ("{partition}", "2026-07-10", "2026-07-10"),
        ("{partition}.parquet", "2026-07-10", "2026-07-10.parquet"),
        ("date={partition}", "2026-07-10", "date=2026-07-10"),
    ],
)
def test_layout_round_trips(layout: str, partition: str, child: str) -> None:
    contract = _contract(layout=layout)

    assert contract.child_name(partition) == child
    assert contract.partition_of(child) == partition


@pytest.mark.parametrize(
    "child",
    ["_SUCCESS", "README.md", "not-a-date", "2026-13-45", "2026-02-31"],
)
def test_non_partition_children_are_not_coverage(child: str) -> None:
    """Stray objects at the dataset root must not be counted as partitions.
    ``2026-02-31`` is the sharp one: well-shaped, but not a real day."""
    assert _contract().partition_of(child) is None


def test_contract_validation() -> None:
    with pytest.raises(ObjectStoreError):
        _contract(layout="no-placeholder")
    with pytest.raises(ObjectStoreError):
        _contract(window=0)
    with pytest.raises(ObjectStoreError):
        _contract(partitions=("07/10/2026",))


def test_partition_scheme_enum_is_the_only_supported_one() -> None:
    assert _contract(partition_scheme=PartitionScheme.DATE).partition_scheme is (
        PartitionScheme.DATE
    )


# ---------------------------------------------------------------------------
# Manifest + gap math
# ---------------------------------------------------------------------------


def test_manifest_is_derived_by_listing(tmp_path: Path) -> None:
    """Coverage comes from LISTING, never from a written index — so a partition
    dropped in by another process, host, or hand-run backfill counts."""
    root = store.to_uri(tmp_path)
    _write_partitions(root, ["2026-07-10", "2026-07-12"])

    manifest = build_manifest(_contract(), root, now=_clock())

    assert manifest.present == ("2026-07-10", "2026-07-12")
    assert manifest.newest == "2026-07-12"
    assert manifest.built_at == _NOW


def test_manifest_ignores_stray_objects(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    _write_partitions(root, ["2026-07-12"])
    store.put_bytes(store.join_uri(root, "_SUCCESS"), b"")
    store.put_bytes(store.join_uri(root, "notes.txt"), b"hand-dropped")

    assert build_manifest(_contract(), root, now=_clock()).present == ("2026-07-12",)


def test_manifest_on_a_cold_root_is_empty(tmp_path: Path) -> None:
    manifest = build_manifest(_contract(), store.to_uri(tmp_path / "never"), now=_clock())

    assert manifest.present == ()
    assert manifest.newest is None


def test_manifest_reads_an_object_per_day_layout(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    contract = _contract(layout="{partition}.parquet")
    _write_partitions(root, ["2026-07-11", "2026-07-12"], layout="{partition}.parquet")

    assert build_manifest(contract, root, now=_clock()).present == (
        "2026-07-11",
        "2026-07-12",
    )


def test_gaps_are_oldest_first(tmp_path: Path) -> None:
    """Order is load-bearing: a bounded sweep closes the deepest part of the
    window first, and the status line's "oldest gap" walks forward."""
    root = store.to_uri(tmp_path)
    _write_partitions(root, ["2026-07-10", "2026-07-12"])
    contract = _contract(window=5)

    gaps = compute_gaps(contract, build_manifest(contract, root, now=_clock()), today=_TODAY)

    assert gaps == ("2026-07-08", "2026-07-09", "2026-07-11")


def test_partitions_outside_the_window_are_not_gaps(tmp_path: Path) -> None:
    """A dataset holding MORE history than the contract asks for is not
    incomplete — and its extra partitions must not inflate the "present" count
    past the window either."""
    root = store.to_uri(tmp_path)
    contract = _contract(window=2)
    _write_partitions(root, ["2020-01-01", "2026-07-11", "2026-07-12"])

    reconciler = Reconciler(contract, root_uri=root, now=_clock())
    status = reconciler.status()

    assert reconciler.gaps() == ()
    assert (status.present, status.expected) == (2, 2)


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


def test_status_while_warming(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    contract = _contract(window=5)
    _write_partitions(root, ["2026-07-11", "2026-07-12"])

    status = Reconciler(contract, root_uri=root, now=_clock()).status()

    assert (status.present, status.expected) == (2, 5)
    assert status.oldest_gap == "2026-07-08"
    assert status.newest_partition == "2026-07-12"
    assert status.is_complete is False
    assert status.is_fresh is False
    assert "warming: 2/5 partitions" in status.summary()
    assert "oldest gap 2026-07-08" in status.summary()


def test_status_when_fresh(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    contract = _contract(window=3, max_staleness=timedelta(days=1))
    _write_partitions(root, ["2026-07-10", "2026-07-11", "2026-07-12"])

    status = Reconciler(contract, root_uri=root, now=_clock()).status()

    assert status.is_complete and not status.is_stale and status.is_fresh
    assert status.staleness == timedelta(0)
    assert status.summary() == "widgets: 3/3 partitions"


def test_a_gapless_dataset_can_still_be_stale(tmp_path: Path) -> None:
    """Completeness and freshness are different questions. A dataset with every
    partition it is contracted to hold can still have missed today's — which is
    exactly the "sub-hour staleness while the demo runs" case."""
    root = store.to_uri(tmp_path)
    contract = _contract(
        window=2, partitions=("2026-07-10", "2026-07-11"), max_staleness=timedelta(hours=1)
    )
    _write_partitions(root, ["2026-07-10", "2026-07-11"])

    status = Reconciler(contract, root_uri=root, now=_clock()).status()

    assert status.is_complete is True
    assert status.is_stale is True  # newest is a day old; contract allows an hour
    assert status.is_fresh is False
    assert status.staleness == timedelta(days=1)
    assert "stale by" in status.summary()


def test_status_on_an_empty_dataset_is_stale_not_crashed(tmp_path: Path) -> None:
    status = Reconciler(_contract(), root_uri=store.to_uri(tmp_path), now=_clock()).status()

    assert (status.present, status.expected) == (0, 5)
    assert status.newest_partition is None
    assert status.staleness is None
    assert status.is_stale and not status.is_fresh


# ---------------------------------------------------------------------------
# Manifest caching
# ---------------------------------------------------------------------------


def test_manifest_is_cached_within_its_ttl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A status endpoint polled per request must not become a LIST per request
    against a paid object store."""
    root = store.to_uri(tmp_path)
    calls: list[str] = []
    real_list = store.list_children

    def _counting(uri: str) -> list[str]:
        calls.append(uri)
        return real_list(uri)

    monkeypatch.setattr(store, "list_children", _counting)
    reconciler = Reconciler(_contract(), root_uri=root, now=_clock())

    reconciler.status()
    reconciler.status()
    reconciler.gaps()

    assert len(calls) == 1, "the manifest re-listed inside its TTL"


def test_refresh_forces_a_relist(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    reconciler = Reconciler(_contract(), root_uri=root, now=_clock())

    assert reconciler.status().present == 0

    _write_partitions(root, ["2026-07-12"])

    assert reconciler.status().present == 0, "cached manifest should still be cold"
    assert reconciler.status(refresh=True).present == 1


def test_an_expired_manifest_relists(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    clock = {"now": _NOW}
    reconciler = Reconciler(
        _contract(),
        root_uri=root,
        manifest_ttl=timedelta(minutes=5),
        now=lambda: clock["now"],
    )

    assert reconciler.status().present == 0

    _write_partitions(root, ["2026-07-12"])
    clock["now"] = _NOW + timedelta(minutes=6)

    assert reconciler.status().present == 1


# ---------------------------------------------------------------------------
# Async gap fill
# ---------------------------------------------------------------------------


def test_reconcile_calls_fill_for_every_gap(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    contract = _contract(window=3)
    _write_partitions(root, ["2026-07-12"])
    filled: list[str] = []

    def fill(partition: str) -> None:
        filled.append(partition)
        _write_partitions(root, [partition])  # the BINDING writes the bytes

    reconciler = Reconciler(contract, root_uri=root, fill=fill, now=_clock())
    report = asyncio.run(reconciler.reconcile())

    assert sorted(filled) == ["2026-07-10", "2026-07-11"]
    assert report.filled == ("2026-07-10", "2026-07-11")
    assert report.ok
    assert reconciler.gaps() == (), "the manifest must see what the fill wrote"


def test_reconcile_is_a_no_op_when_complete(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    contract = _contract(window=1)
    _write_partitions(root, ["2026-07-12"])
    calls: list[str] = []

    report = asyncio.run(
        Reconciler(contract, root_uri=root, fill=calls.append, now=_clock()).reconcile()
    )

    assert calls == []
    assert report.attempted == ()


def test_an_async_fill_callback_is_awaited(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    contract = _contract(window=2)
    filled: list[str] = []

    async def fill(partition: str) -> None:
        await asyncio.sleep(0)
        filled.append(partition)
        _write_partitions(root, [partition])

    report = asyncio.run(
        Reconciler(contract, root_uri=root, fill=fill, now=_clock()).reconcile()
    )

    assert sorted(filled) == ["2026-07-11", "2026-07-12"]
    assert report.ok


def test_a_blocking_fill_does_not_serialize_the_sweep(tmp_path: Path) -> None:
    """A sync callback must run in a worker thread. If it ran inline on the
    event loop, ``concurrency`` would be a lie and a binding that blocks on
    network I/O would fill partitions strictly one at a time."""
    root = store.to_uri(tmp_path)
    contract = _contract(window=4)
    threads: set[int] = set()
    barrier = threading.Barrier(3, timeout=10)

    def fill(partition: str) -> None:
        threads.add(threading.get_ident())
        barrier.wait()  # deadlocks unless 3 fills are genuinely concurrent
        _write_partitions(root, [partition])

    _write_partitions(root, ["2026-07-12"])
    reconciler = Reconciler(contract, root_uri=root, fill=fill, concurrency=3, now=_clock())
    report = asyncio.run(reconciler.reconcile())

    assert report.ok
    assert len(threads) == 3, "fills did not run concurrently on separate threads"


def test_concurrency_is_bounded(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    contract = _contract(window=6)
    live = 0
    peak = 0
    lock = threading.Lock()

    def fill(partition: str) -> None:
        nonlocal live, peak
        with lock:
            live += 1
            peak = max(peak, live)
        time.sleep(0.02)
        with lock:
            live -= 1
        _write_partitions(root, [partition])

    asyncio.run(
        Reconciler(contract, root_uri=root, fill=fill, concurrency=2, now=_clock()).reconcile()
    )

    assert peak <= 2, f"concurrency cap breached: {peak} fills in flight"


def test_one_failing_partition_does_not_abandon_the_others(tmp_path: Path) -> None:
    """A single bad day's fetch must not abort the sweep — the other 89 days
    still matter, and the failed one stays a gap for the next pass."""
    root = store.to_uri(tmp_path)
    contract = _contract(window=3)

    def fill(partition: str) -> None:
        if partition == "2026-07-11":
            raise RuntimeError("upstream 503")
        _write_partitions(root, [partition])

    reconciler = Reconciler(contract, root_uri=root, fill=fill, now=_clock())
    report = asyncio.run(reconciler.reconcile())

    assert report.filled == ("2026-07-10", "2026-07-12")
    assert report.failed == (("2026-07-11", "upstream 503"),)
    assert not report.ok
    assert reconciler.gaps() == ("2026-07-11",), "the failed partition must stay a gap"


def test_a_fill_that_writes_nothing_stays_a_gap(tmp_path: Path) -> None:
    """The reconciler trusts the LISTING, not the callback's word. A fill that
    returns cleanly without publishing bytes has not filled anything, and the
    manifest says so."""
    root = store.to_uri(tmp_path)
    contract = _contract(window=2)

    reconciler = Reconciler(
        contract, root_uri=root, fill=lambda partition: None, now=_clock()
    )
    report = asyncio.run(reconciler.reconcile())

    assert report.filled == ("2026-07-11", "2026-07-12")  # the callback did not raise
    assert reconciler.gaps() == ("2026-07-11", "2026-07-12")  # but nothing landed


def test_limit_bounds_a_sweep_oldest_first(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    contract = _contract(window=5)

    def fill(partition: str) -> None:
        _write_partitions(root, [partition])

    reconciler = Reconciler(contract, root_uri=root, fill=fill, now=_clock())
    report = asyncio.run(reconciler.reconcile(limit=2))

    assert report.attempted == ("2026-07-08", "2026-07-09")
    assert report.skipped == ("2026-07-10", "2026-07-11", "2026-07-12")


def test_reconcile_without_a_callback_raises(tmp_path: Path) -> None:
    reconciler = Reconciler(_contract(), root_uri=store.to_uri(tmp_path), now=_clock())

    with pytest.raises(ObjectStoreError, match="fill callback"):
        asyncio.run(reconciler.reconcile())


def test_the_root_is_resolved_through_the_registry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """No root_uri= ⇒ the dataset's logical name resolves through the cache-root
    registry. This is what makes the same reconciler drive a local directory in
    dev and object storage in prod with no code difference."""
    monkeypatch.setenv("KGSPIN_CACHE_ROOT_WIDGETS", store.to_uri(tmp_path / "widgets"))

    reconciler = Reconciler(_contract(), now=_clock())

    assert reconciler.root_uri == store.to_uri(tmp_path / "widgets")


def test_bad_concurrency_rejected(tmp_path: Path) -> None:
    with pytest.raises(ObjectStoreError):
        Reconciler(_contract(), root_uri=store.to_uri(tmp_path), concurrency=0)


# ---------------------------------------------------------------------------
# In-process refresh loop
# ---------------------------------------------------------------------------


def test_refresh_loop_fills_in_the_background(tmp_path: Path) -> None:
    """start() must return immediately — the first sweep runs on the loop's own
    thread, never on the caller's startup path."""
    root = store.to_uri(tmp_path)
    contract = _contract(window=2)
    done = threading.Event()

    def fill(partition: str) -> None:
        _write_partitions(root, [partition])
        if partition == "2026-07-12":
            done.set()

    reconciler = Reconciler(contract, root_uri=root, fill=fill, now=_clock())
    loop = RefreshLoop(reconciler, interval=timedelta(milliseconds=10))

    loop.start()
    try:
        assert done.wait(timeout=10), "the loop never filled the gaps"
    finally:
        loop.stop(timeout=10)

    assert not loop.is_running
    assert reconciler.gaps(refresh=True) == ()
    assert loop.last_report is not None and loop.last_report.ok


def test_refresh_loop_keeps_cycling(tmp_path: Path) -> None:
    root = store.to_uri(tmp_path)
    reconciler = Reconciler(
        _contract(window=1), root_uri=root, fill=lambda p: None, now=_clock()
    )
    loop = RefreshLoop(reconciler, interval=timedelta(milliseconds=5))

    loop.start()
    try:
        deadline = time.monotonic() + 10
        while loop.cycles < 3 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        loop.stop(timeout=10)

    assert loop.cycles >= 3


def test_refresh_loop_survives_a_failing_sweep(tmp_path: Path) -> None:
    """A sweep that blows up entirely must not kill the loop — the next
    interval tries again, and the error is visible rather than silent."""
    root = store.to_uri(tmp_path)
    reconciler = Reconciler(_contract(window=1), root_uri=root, now=_clock())  # no fill
    loop = RefreshLoop(reconciler, interval=timedelta(milliseconds=5))

    loop.start()
    try:
        deadline = time.monotonic() + 10
        while loop.cycles < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        loop.stop(timeout=10)

    assert loop.cycles >= 2, "the loop died on the first failure"
    assert loop.last_error is not None and "fill callback" in loop.last_error


def test_stop_interrupts_a_long_idle_interval(tmp_path: Path) -> None:
    """stop() must not have to wait out the interval. With an hour-long refresh
    cadence, a shutdown that joined on sleep() would hang the process."""
    root = store.to_uri(tmp_path)
    reconciler = Reconciler(
        _contract(window=1), root_uri=root, fill=lambda p: None, now=_clock()
    )
    loop = RefreshLoop(reconciler, interval=timedelta(hours=1))

    loop.start()
    while loop.cycles < 1:
        time.sleep(0.01)

    started = time.monotonic()
    loop.stop(timeout=10)
    elapsed = time.monotonic() - started

    assert elapsed < 5, f"stop() waited on the idle interval ({elapsed:.1f}s)"
    assert not loop.is_running


def test_start_is_idempotent(tmp_path: Path) -> None:
    reconciler = Reconciler(
        _contract(window=1),
        root_uri=store.to_uri(tmp_path),
        fill=lambda p: None,
        now=_clock(),
    )
    loop = RefreshLoop(reconciler, interval=timedelta(milliseconds=50))

    loop.start()
    first = loop._thread
    loop.start()
    try:
        assert loop._thread is first, "a second thread was spawned"
    finally:
        loop.stop(timeout=10)


def test_nonpositive_interval_rejected(tmp_path: Path) -> None:
    reconciler = Reconciler(_contract(), root_uri=store.to_uri(tmp_path), now=_clock())

    with pytest.raises(ObjectStoreError):
        RefreshLoop(reconciler, interval=timedelta(0))
