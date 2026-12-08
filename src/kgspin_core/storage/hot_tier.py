"""Hot tier — a local read-through mirror of a remote root.

The shape: a small hot window of partitions on local disk, the
full archive in object storage. Reads check local first, fall back to remote,
and (for partitions inside the hot window) populate local on the way back so
the next read is a disk read.

    hot = HotTier(
        remote_root=cache_roots.cache_root("<logical-name>"),
        local_root=...,
        window=HotWindow(days=7),
    )
    blob = hot.get_bytes("2026-07-10/part-0.parquet")   # remote once, local after

Correctness rules this module holds to:

* **Atomic population.** Mirror writes go through ``object_store.open_write``,
  which lands a temp file and renames. A reader hitting the mirror mid-populate
  sees either no local object (and falls through to remote) or the complete
  one. It cannot see a truncated parquet.
* **Local is a cache, never a source of truth.** Nothing here writes to the
  mirror except as a copy of bytes that already exist remotely, so a wiped
  mirror costs latency and nothing else.
* **Cold partitions still read.** A key outside the hot window is served from
  remote and simply not mirrored — outside-the-window means "don't keep it",
  not "can't have it".

The window is generic: N most-recent days, or an explicit partition list. Which
partitions matter, and what a partition holds, stays with the binding.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import IO

from . import object_store
from .errors import ObjectStoreError

logger = logging.getLogger(__name__)


def _utc_today() -> date:
    return datetime.now(timezone.utc).date()


@dataclass(frozen=True)
class HotWindow:
    """Which partitions are worth keeping on local disk.

    ``days``
        The N most recent days, inclusive of today (``days=7`` ⇒ today and the
        six before it).
    ``partitions``
        An explicit set of partition ids, for a window that is not a trailing
        range (a pinned demo corpus, a replay set).

    Exactly one must be set. ``partitions`` and ``days`` answer different
    questions and silently combining them would give a window nobody asked for.
    """

    days: int | None = None
    partitions: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if (self.days is None) == (self.partitions is None):
            raise ObjectStoreError(
                "HotWindow takes exactly one of days= or partitions=",
                context={"days": self.days, "partitions": self.partitions},
            )
        if self.days is not None and self.days < 1:
            raise ObjectStoreError(
                f"HotWindow(days=) must be >= 1, got {self.days}",
                context={"days": self.days},
            )

    def contains(self, partition: str, *, today: date) -> bool:
        """Is ``partition`` inside the window as of ``today``?"""
        if self.partitions is not None:
            return partition in self.partitions
        assert self.days is not None  # __post_init__ guarantees one or the other
        try:
            pid = date.fromisoformat(partition)
        except ValueError:
            return False  # not a date partition ⇒ not in a trailing-day window
        # Lower bound only. A partition dated in the FUTURE is hot, not cold:
        # it is the freshest data there is, and a future date is what a
        # timezone skew between the binding's publisher and this process's UTC
        # clock actually looks like. An upper bound would classify it cold and
        # refuse to mirror the one partition most likely to be read.
        return pid >= today - timedelta(days=self.days - 1)


class HotTier:
    """A local read-through mirror in front of a (usually remote) root.

    ``local_root`` and ``remote_root`` are both plain root URIs, so a HotTier
    over two local roots is legal and is exactly what the tests exercise: the
    read-through logic is identical, and asserting on it does not need a
    network or a mock cloud.
    """

    def __init__(
        self,
        *,
        remote_root: str,
        local_root: str,
        window: HotWindow,
        populate: bool = True,
        today: date | None = None,
    ) -> None:
        self.remote_root = remote_root.rstrip("/")
        self.local_root = local_root.rstrip("/")
        if object_store.is_remote(self.local_root):
            raise ObjectStoreError(
                f"local_root must be a local URI, got {local_root!r}",
                context={"local_root": local_root},
            )
        self.window = window
        self.populate = populate
        self._today = today  # pinned for tests; None ⇒ read the clock per call

    # -- addressing --------------------------------------------------------

    def local_uri(self, key: str) -> str:
        return object_store.join_uri(self.local_root, key)

    def remote_uri(self, key: str) -> str:
        return object_store.join_uri(self.remote_root, key)

    def partition_of(self, key: str) -> str:
        """The partition a relative key belongs to: its leading path segment.

        ``"2026-07-10/part-0.parquet"`` → ``"2026-07-10"``, and a bare
        ``"2026-07-10.parquet"`` → ``"2026-07-10.parquet"`` (the whole name),
        which :meth:`HotWindow.contains` then rejects or accepts on its own
        terms. The hot tier does not need to know the binding's layout to
        decide what to keep — only to compare like with like.
        """
        head, sep, _ = key.strip("/").partition("/")
        return head if sep else key.strip("/")

    def is_hot(self, key: str) -> bool:
        """Should a fetch of ``key`` be mirrored locally?"""
        today = self._today or _utc_today()
        partition = self.partition_of(key)
        if self.window.contains(partition, today=today):
            return True
        # A single-object-per-day layout ("2026-07-10.parquet") has no leading
        # directory to read the partition from, so retry on the stem.
        stem, dot, _ = partition.partition(".")
        return bool(dot) and self.window.contains(stem, today=today)

    # -- reads -------------------------------------------------------------

    def exists(self, key: str) -> bool:
        return object_store.exists(self.local_uri(key)) or object_store.exists(
            self.remote_uri(key)
        )

    def get_bytes(self, key: str) -> bytes:
        """Read ``key``: local if present, else remote (mirroring if hot).

        Raises ``ObjectNotFoundError`` when neither tier has it.
        """
        local = self.local_uri(key)
        if object_store.exists(local):
            return object_store.get_bytes(local)

        data = object_store.get_bytes(self.remote_uri(key))
        if self.populate and self.is_hot(key):
            self._mirror_bytes(local, data)
        return data

    @contextmanager
    def open_read(self, key: str) -> Iterator[IO[bytes]]:
        """Stream ``key`` — local if present, else remote.

        A remote streaming read does NOT populate the mirror: teeing a stream
        to disk while the caller consumes it would have to either buffer the
        whole object (defeating the point of streaming a multi-MB parquet) or
        risk publishing a partial file if the caller abandons the iterator
        early. Callers that want the object mirrored ask for it explicitly with
        :meth:`warm`.
        """
        local = self.local_uri(key)
        source = local if object_store.exists(local) else self.remote_uri(key)
        with object_store.open_read(source) as handle:
            yield handle

    def warm(self, key: str) -> bool:
        """Force ``key`` into the mirror. Returns False if it was already there.

        Streams remote → local, so warming a large partition is memory-bounded.
        """
        local = self.local_uri(key)
        if object_store.exists(local):
            return False
        with object_store.open_read(self.remote_uri(key)) as src, object_store.open_write(
            local
        ) as dest:
            _copy(src, dest)
        return True

    def evict(self, key: str) -> bool:
        """Drop ``key`` from the mirror. Never touches the remote."""
        return object_store.delete(self.local_uri(key))

    def _mirror_bytes(self, local_uri: str, data: bytes) -> None:
        """Populate the mirror, but never fail a read because the mirror failed.

        The remote bytes are already in hand and the caller is owed them. A
        full disk or a read-only mount degrades the hot tier to a pass-through
        — it does not turn a successful read into an exception.
        """
        try:
            object_store.put_bytes(local_uri, data)
        except ObjectStoreError as exc:
            logger.warning("hot-tier populate failed for %s: %s", local_uri, exc)


def _copy(src: IO[bytes], dest: IO[bytes], *, chunk: int = 1 << 20) -> None:
    while True:
        block = src.read(chunk)
        if not block:
            return
        dest.write(block)
