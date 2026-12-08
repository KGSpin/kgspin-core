"""Storage mechanisms — object store, cache-root registry, hot tier, freshness.

Three mechanisms, all vendor-, source-, and domain-free:

* :mod:`~kgspin_core.storage.object_store` — get/put/list/exists/delete routed
  by URI scheme (``file://`` and ``s3://``).
* :mod:`~kgspin_core.storage.cache_roots` — logical cache name → root URI.
* :mod:`~kgspin_core.storage.hot_tier` — local read-through mirror of a remote
  root.
* :mod:`~kgspin_core.storage.freshness` — dataset contract, coverage manifest,
  gap computation, async gap-fill, status surface, in-process refresh loop.

What this package does NOT contain, and must never learn: any
provider, endpoint, bucket, dataset, schema, or domain. Datasets arrive as
opaque logical names; how to FETCH one is a callback the binding supplies.

Importing this package does not import boto3. The ``s3://`` backend lives
behind the optional ``[s3]`` extra and is imported lazily, only when an
``s3://`` URI is actually routed.
"""

from __future__ import annotations

from . import cache_roots, freshness, hot_tier, object_store
from .errors import (
    ObjectNotFoundError,
    ObjectStoreError,
    ObjectStoreWriteError,
    UnsupportedSchemeError,
)
from .freshness import (
    CoverageManifest,
    DatasetContract,
    FillReport,
    FreshnessStatus,
    PartitionScheme,
    Reconciler,
    RefreshLoop,
)
from .hot_tier import HotTier, HotWindow

__all__ = [
    # modules
    "cache_roots",
    "freshness",
    "hot_tier",
    "object_store",
    # errors
    "ObjectNotFoundError",
    "ObjectStoreError",
    "ObjectStoreWriteError",
    "UnsupportedSchemeError",
    # freshness
    "CoverageManifest",
    "DatasetContract",
    "FillReport",
    "FreshnessStatus",
    "PartitionScheme",
    "Reconciler",
    "RefreshLoop",
    # hot tier
    "HotTier",
    "HotWindow",
]
