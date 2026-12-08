"""The idempotency key, with the master axis (PUBLISHED SEAM).

The key composer of record lives outside core (the application's
``kg_provenance/model.py::build_idempotency_key``):
``sha256(doc | bundle | pipeline | code | content)[:32]`` over labelled segments
joined by ``|``. Core publishes the same composer here so that a key built under a
named master snapshot is a DIFFERENT key: a stoplist-candidate replay is never
served the baseline's cached record.

BACKWARD-COMPATIBILITY FREEZE (review required to change)
---------------------------------------------------------
With ``master_version=None`` this function is BYTE-EQUAL to the application's
``build_idempotency_key`` on the fixed test vectors in
``tests/unit/test_idempotency_key_master.py``, permanently, so every existing key
stays valid. Any change to that path needs review. With a master version the
preimage gains one further labelled segment, ``master=<snapshot id>``.
"""

from __future__ import annotations

import hashlib
from typing import Any, Optional

__all__ = ["idempotency_key"]


def idempotency_key(doc_id: str, triple: Any, *, content_digest: str = "",
                    master_version: Optional[str] = None) -> str:
    """``sha256(doc | bundle | pipeline | code | content [| master])[:32]``.

    ``triple`` is any object with ``bundle_version``, ``pipeline_version`` and
    ``code_sha`` (the interface's ``ProvenanceTriple``). The ``None`` path is frozen
    (module doc)."""
    segments = [
        f"doc={doc_id}",
        f"bundle={triple.bundle_version}",
        f"pipeline={triple.pipeline_version}",
        f"code={triple.code_sha}",
        f"content={content_digest}",
    ]
    if master_version is not None:
        segments.append(f"master={master_version}")
    return hashlib.sha256("|".join(segments).encode("utf-8")).hexdigest()[:32]
