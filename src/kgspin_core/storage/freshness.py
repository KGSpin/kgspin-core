"""Freshness reconciler — contract, coverage, gaps, async fill.

A dataset declares a CONTRACT: how it is partitioned, how far back it must
reach, and how stale its newest partition may get. The reconciler compares that
contract against the partitions actually present in the object store and does
three things with the difference:

  * **reports** it — :meth:`Reconciler.status` is the "warming: 34/90 days"
    surface an app can show while it backfills;
  * **fills** it — :meth:`Reconciler.reconcile` walks the gaps and calls the
    caller-supplied ``fill(partition)`` callback for each, concurrently, in the
    background;
  * **re-checks** it — :class:`RefreshLoop` runs that sweep on an interval,
    in-process, from a daemon thread.

**The mechanism never knows how to fetch anything.** It computes WHICH
partitions are missing and hands each id to a callback. What a partition
contains, where its bytes come from, how they are parsed, and what schema they
land in are the BINDING's business, and live outside core. Everything
here is driven by opaque caller strings: a logical dataset name, a partition-id
format, and a child-name layout.

Startup is never blocked. ``reconcile()`` is a coroutine and ``RefreshLoop``
owns its own thread — an app that boots with 34 of 90 partitions serves
immediately from the 34 and warms the rest behind itself.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import re
import threading
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from enum import Enum
from typing import Any

from . import cache_roots, object_store
from .errors import ObjectStoreError

logger = logging.getLogger(__name__)

#: A partition-fill callback. Receives one partition id; returns nothing (or a
#: coroutine — both are supported). Raising marks that partition failed; the
#: sweep continues to the next one.
FillCallback = Callable[[str], Any] | Callable[[str], Awaitable[Any]]

#: Injectable clock. Defaults to UTC-now; tests pass a frozen one so gap math
#: is deterministic rather than a function of the day the suite happens to run.
Clock = Callable[[], datetime]

_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PartitionScheme(str, Enum):
    """How a dataset's partitions are keyed.

    ``DATE`` — one partition per calendar day, id ``YYYY-MM-DD``. The only
    scheme this sprint implements; the enum exists so adding HOUR later is an
    additive change to the id arithmetic, not a new parameter on every call.
    """

    DATE = "date"


@dataclass(frozen=True)
class DatasetContract:
    """What a dataset promises about its own coverage.

    ``name``
        The logical cache name. Opaque here; it is also the key the cache-root
        registry resolves, so ``Reconciler`` can find the dataset's root with
        no further configuration.
    ``window``
        How many partitions back from today the dataset must cover, inclusive
        of today (``window=90`` ⇒ a 90-day trailing window).
    ``partitions``
        An explicit partition list, for datasets whose coverage is not a
        trailing window. Overrides ``window`` when set.
    ``max_staleness``
        How old the NEWEST partition may be before the dataset counts as stale.
        Distinct from a gap: a dataset can be gapless up to yesterday and still
        be stale if the contract demands sub-hour freshness.
    ``layout``
        The child-name template under the root, e.g. ``"{partition}"`` (a
        directory per day) or ``"{partition}.parquet"`` (an object per day).
        Must contain ``{partition}``; it is the ONLY thing that couples the
        mechanism to a binding's on-disk shape, and it arrives as a string.
    """

    name: str
    partition_scheme: PartitionScheme = PartitionScheme.DATE
    window: int = 30
    max_staleness: timedelta = timedelta(days=1)
    layout: str = "{partition}"
    partitions: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.partition_scheme is not PartitionScheme.DATE:
            raise ObjectStoreError(
                f"unsupported partition scheme: {self.partition_scheme}",
                context={"name": self.name},
            )
        if "{partition}" not in self.layout:
            raise ObjectStoreError(
                f"layout must contain '{{partition}}': {self.layout!r}",
                context={"name": self.name},
            )
        if self.partitions is None and self.window < 1:
            raise ObjectStoreError(
                f"window must be >= 1, got {self.window}", context={"name": self.name}
            )
        if self.partitions is not None:
            for pid in self.partitions:
                if not _ISO_DATE.match(pid):
                    raise ObjectStoreError(
                        f"partition id {pid!r} is not an ISO date (YYYY-MM-DD)",
                        context={"name": self.name},
                    )

    def expected_partitions(self, *, today: date) -> tuple[str, ...]:
        """The partition ids the contract requires, oldest first."""
        if self.partitions is not None:
            return tuple(sorted(self.partitions))
        days = [today - timedelta(days=offset) for offset in range(self.window)]
        return tuple(d.isoformat() for d in sorted(days))

    def child_name(self, partition: str) -> str:
        """The child name a partition occupies under the dataset root."""
        return self.layout.format(partition=partition)

    def partition_of(self, child_name: str) -> str | None:
        """Inverse of :meth:`child_name` — the partition id a child encodes.

        ``None`` when the child does not match the layout at all. That is the
        filter that keeps stray objects at the dataset root (a ``_SUCCESS``
        marker, a hand-dropped note) from being counted as coverage.
        """
        prefix, _, suffix = self.layout.partition("{partition}")
        if not child_name.startswith(prefix) or not child_name.endswith(suffix):
            return None
        end = len(child_name) - len(suffix) if suffix else len(child_name)
        candidate = child_name[len(prefix) : end]
        if not _ISO_DATE.match(candidate):
            return None
        try:
            date.fromisoformat(candidate)
        except ValueError:
            return None  # e.g. "2026-02-31" — well-shaped, not a real day
        return candidate


@dataclass(frozen=True)
class CoverageManifest:
    """The partitions actually present under a dataset root, as of ``built_at``.

    Derived by LISTING through ``object_store`` — never by trusting a written
    index — so it is correct even when a partition was written by another
    process, another host, or a hand-run backfill.
    """

    root_uri: str
    present: tuple[str, ...]
    built_at: datetime

    def contains(self, partition: str) -> bool:
        return partition in self.present

    @property
    def newest(self) -> str | None:
        return self.present[-1] if self.present else None


@dataclass(frozen=True)
class FreshnessStatus:
    """The status surface: how much of the contract is actually on hand."""

    name: str
    expected: int
    present: int
    missing: tuple[str, ...]
    oldest_gap: str | None
    newest_partition: str | None
    staleness: timedelta | None
    max_staleness: timedelta
    is_stale: bool
    is_complete: bool

    @property
    def is_fresh(self) -> bool:
        """Contract fully met: no gaps AND the newest partition is in time."""
        return self.is_complete and not self.is_stale

    def summary(self) -> str:
        """One line, suitable for a health endpoint or a startup log."""
        head = (
            f"{self.name}: {self.present}/{self.expected} partitions"
            if self.is_complete
            else f"{self.name}: warming: {self.present}/{self.expected} partitions"
        )
        parts = [head]
        if self.oldest_gap:
            parts.append(f"oldest gap {self.oldest_gap}")
        if self.is_stale and self.staleness is not None:
            parts.append(f"stale by {self.staleness}")
        return ", ".join(parts)


@dataclass(frozen=True)
class FillReport:
    """The outcome of one reconcile sweep."""

    attempted: tuple[str, ...] = ()
    filled: tuple[str, ...] = ()
    failed: tuple[tuple[str, str], ...] = ()
    skipped: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return not self.failed


@dataclass
class _ManifestCache:
    manifest: CoverageManifest | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)


def build_manifest(
    contract: DatasetContract,
    root_uri: str,
    *,
    now: Clock = _utc_now,
) -> CoverageManifest:
    """List ``root_uri`` and map its children back to partition ids."""
    children = object_store.list_children(root_uri)
    present = sorted(
        {
            pid
            for pid in (contract.partition_of(child) for child in children)
            if pid is not None
        }
    )
    return CoverageManifest(
        root_uri=root_uri, present=tuple(present), built_at=now()
    )


def compute_gaps(
    contract: DatasetContract,
    manifest: CoverageManifest,
    *,
    today: date,
) -> tuple[str, ...]:
    """Partitions the contract requires that the manifest does not have.

    Oldest first — so a bounded sweep (``reconcile(limit=N)``) closes the
    deepest part of the window first and the status line's "oldest gap" walks
    monotonically forward.
    """
    expected = contract.expected_partitions(today=today)
    return tuple(pid for pid in expected if not manifest.contains(pid))


class Reconciler:
    """Coverage + gap-fill for one dataset.

    Construction resolves the dataset root through the cache-root registry
    (logical name → URI), so the SAME reconciler drives a local directory in
    dev and object storage in prod with no code difference — only env.
    """

    def __init__(
        self,
        contract: DatasetContract,
        *,
        root_uri: str | None = None,
        fill: FillCallback | None = None,
        concurrency: int = 4,
        manifest_ttl: timedelta = timedelta(minutes=5),
        now: Clock = _utc_now,
    ) -> None:
        if concurrency < 1:
            raise ObjectStoreError(
                f"concurrency must be >= 1, got {concurrency}",
                context={"name": contract.name},
            )
        self.contract = contract
        self.root_uri = root_uri or cache_roots.cache_root(contract.name)
        self.fill = fill
        self.concurrency = concurrency
        self.manifest_ttl = manifest_ttl
        self._now = now
        self._cache = _ManifestCache()

    # -- coverage ----------------------------------------------------------

    def manifest(self, *, refresh: bool = False) -> CoverageManifest:
        """The coverage manifest, cached for ``manifest_ttl``.

        Cached because a status endpoint polled per request must not turn into
        a LIST per request against a paid object store.
        """
        with self._cache.lock:
            cached = self._cache.manifest
            if not refresh and cached is not None and not self._expired(cached):
                return cached
            fresh = build_manifest(self.contract, self.root_uri, now=self._now)
            self._cache.manifest = fresh
            return fresh

    def invalidate(self) -> None:
        """Drop the cached manifest — the next read re-lists."""
        with self._cache.lock:
            self._cache.manifest = None

    def gaps(self, *, refresh: bool = False) -> tuple[str, ...]:
        """Missing partitions, oldest first."""
        return compute_gaps(
            self.contract, self.manifest(refresh=refresh), today=self._today()
        )

    def status(self, *, refresh: bool = False) -> FreshnessStatus:
        """The "34/90 partitions, oldest gap X" surface."""
        manifest = self.manifest(refresh=refresh)
        today = self._today()
        expected = self.contract.expected_partitions(today=today)
        missing = compute_gaps(self.contract, manifest, today=today)
        in_window = tuple(pid for pid in expected if manifest.contains(pid))
        newest = in_window[-1] if in_window else None

        staleness: timedelta | None = None
        if newest is not None:
            staleness = timedelta(days=(today - date.fromisoformat(newest)).days)
        is_stale = staleness is None or staleness > self.contract.max_staleness

        return FreshnessStatus(
            name=self.contract.name,
            expected=len(expected),
            present=len(in_window),
            missing=missing,
            oldest_gap=missing[0] if missing else None,
            newest_partition=newest,
            staleness=staleness,
            max_staleness=self.contract.max_staleness,
            is_stale=is_stale,
            is_complete=not missing,
        )

    # -- gap fill ----------------------------------------------------------

    async def reconcile(self, *, limit: int | None = None) -> FillReport:
        """Fill the open gaps by calling ``fill(partition)`` on each.

        Concurrent up to ``concurrency``. A sync callback is dispatched to a
        worker thread, so a binding that blocks on network I/O cannot stall the
        event loop of the app hosting this.

        Never raises for a failing partition: one bad day's fetch must not
        abandon the other 89. Failures land in the report (and the log) and the
        partition stays in the gap set for the next sweep.
        """
        if self.fill is None:
            raise ObjectStoreError(
                "reconcile() needs a fill callback: Reconciler(..., fill=...)",
                context={"name": self.contract.name},
            )
        gaps = self.gaps(refresh=True)
        if limit is not None:
            from kgspin_core.surface.refusal import record_cap
            record_cap('storage.freshness.reconcile', limit=limit, observed=len(gaps), unit='gaps')
        targets = gaps[:limit] if limit is not None else gaps
        skipped = gaps[len(targets) :]
        if not targets:
            return FillReport(skipped=skipped)

        semaphore = asyncio.Semaphore(self.concurrency)

        async def _one(partition: str) -> tuple[str, str | None]:
            async with semaphore:
                try:
                    await self._invoke_fill(partition)
                except Exception as exc:  # noqa: BLE001 — a per-partition boundary
                    logger.warning(
                        "gap fill failed for %s partition %s: %s",
                        self.contract.name,
                        partition,
                        exc,
                    )
                    return partition, str(exc)
                return partition, None

        results = await asyncio.gather(*(_one(p) for p in targets))
        filled = tuple(p for p, err in results if err is None)
        failed = tuple((p, err) for p, err in results if err is not None)

        if filled:
            # The next manifest read must SEE what we just wrote — and must see
            # it by listing, not by us asserting it. A fill that "succeeded"
            # without publishing bytes stays a gap, which is the honest answer.
            self.invalidate()

        return FillReport(
            attempted=tuple(targets), filled=filled, failed=failed, skipped=skipped
        )

    async def _invoke_fill(self, partition: str) -> None:
        """Call the binding's callback, async or sync, without stalling the loop.

        A sync callback goes to a worker thread: bindings fill partitions by
        fetching over the network, and a blocking fetch run inline would
        serialize the whole sweep behind one partition — turning ``concurrency``
        into a lie.
        """
        fill = self.fill
        assert fill is not None  # guarded by reconcile()
        if inspect.iscoroutinefunction(fill):
            await fill(partition)
            return
        result = await asyncio.to_thread(fill, partition)
        if inspect.isawaitable(result):
            await result  # a sync callable that handed back a coroutine

    # -- internals ---------------------------------------------------------

    def _today(self) -> date:
        return self._now().date()

    def _expired(self, manifest: CoverageManifest) -> bool:
        return self._now() - manifest.built_at >= self.manifest_ttl


class RefreshLoop:
    """In-process background refresh — start/stop, one interval, no cron.

    Owns a daemon thread running its own event loop, so it drives the async
    reconciler from a plain sync app (a CLI, a worker) and from an async one
    (a server) identically, without touching the host's event loop. Steady
    state is the consuming app's business: core installs no cron,
    no launchd unit, no systemd timer.

    ``start()`` returns immediately — the first sweep runs on the thread, not
    on the caller's startup path.
    """

    def __init__(
        self,
        reconciler: Reconciler,
        *,
        interval: timedelta,
        limit: int | None = None,
    ) -> None:
        if interval.total_seconds() <= 0:
            raise ObjectStoreError(
                f"interval must be positive, got {interval}",
                context={"name": reconciler.contract.name},
            )
        self.reconciler = reconciler
        self.interval = interval
        self.limit = limit
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_report: FillReport | None = None
        self._last_error: str | None = None
        self._cycles = 0
        self._lock = threading.Lock()

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def last_report(self) -> FillReport | None:
        with self._lock:
            return self._last_report

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    @property
    def cycles(self) -> int:
        with self._lock:
            return self._cycles

    def start(self) -> None:
        """Spawn the refresh thread. Idempotent while already running."""
        if self.is_running:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name=f"kgspin-refresh-{self.reconciler.contract.name}",
            daemon=True,
        )
        self._thread.start()

    def stop(self, *, timeout: float = 30.0) -> None:
        """Signal the thread and wait for the in-flight sweep to finish."""
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=timeout)
        self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                report = asyncio.run(self.reconciler.reconcile(limit=self.limit))
                with self._lock:
                    self._last_report = report
                    self._last_error = None
                    self._cycles += 1
            except Exception as exc:  # noqa: BLE001 — the loop must outlive a bad sweep
                logger.warning(
                    "refresh cycle failed for %s: %s", self.reconciler.contract.name, exc
                )
                with self._lock:
                    self._last_error = str(exc)
                    self._cycles += 1
            # Event.wait, not sleep: stop() interrupts the idle period instead
            # of waiting out a (possibly hour-long) interval.
            self._stop.wait(self.interval.total_seconds())
