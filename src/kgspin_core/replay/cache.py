"""The KEY of a per-document stage cache (a state-export cut).

A cut is valid for exactly one engine (``engine_src_digest``), one document
(``doc_digest``) and one set of bundle values: the values of every bundle field a
step BEFORE the cut reads. Those fields are found with the field -> step map
(:mod:`kgspin_core.replay.fields`): a leaf belongs to the cut's upstream when a
value change to it touches a step with an index below the cut. The digest of those
leaves' values is the cut's ``bundle_upstream_digest``; a candidate bundle whose
upstream digest is the same at that cut may resume from it, and that is the whole
validity test — whatever the candidate changed is read only at or after the cut.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Mapping, Optional, Sequence

from kgspin_core.replay import fields as F

__all__ = ["upstream_leaves", "upstream_digest", "cut_key", "MASTER_READER_MECHANISM",
           "master_reader_index", "master_identity"]

#: A step READS the master records exactly when its capability
#: declares the stoplist's mechanism (every master read site carries the view)
MASTER_READER_MECHANISM = "master_stoplist"


def upstream_leaves(compiled: Mapping[str, Any], flow_steps: Sequence[str], cut_index: int,
                    fmap: Mapping[str, Any]) -> List[str]:
    """The YAML leaf paths a step before ``cut_index`` reads (sorted)."""
    leaves = F.yaml_leaves(compiled)
    tiers = F.tiers_of(compiled)
    out: List[str] = []
    for path in sorted(leaves):
        segs = tuple(F.canonical(path, tiers=tiers))
        tier_leaf = path.startswith("ontology.") and len(path.split(".")) == 2 \
            and path.split(".")[1] in tiers
        kind = F.STRUCTURAL if tier_leaf else F.VALUE
        first = F.earliest_index(F.touched_steps([F.Delta(path, kind, segs)], fmap), flow_steps)
        if first is not None and first < cut_index:
            out.append(path)
    return out


def upstream_digest(compiled: Mapping[str, Any], flow_steps: Sequence[str], cut_index: int,
                    fmap: Mapping[str, Any]) -> Dict[str, Any]:
    leaves = F.yaml_leaves(compiled)
    paths = upstream_leaves(compiled, flow_steps, cut_index, fmap)
    blob = json.dumps([[p, leaves[p]] for p in paths], sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=repr)
    return {"bundle_upstream_digest": hashlib.sha256(blob.encode("utf-8")).hexdigest(),
            "upstream_leaves": len(paths), "bundle_leaves": len(leaves)}


def _map_digest(fmap: Mapping[str, Any]) -> str:
    blob = json.dumps({"fields": fmap.get("fields"), "source_narrowings": fmap.get("source_narrowings")},
                      sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def master_reader_index(flow_steps: Sequence[str]) -> Optional[int]:
    """The index of the FIRST step that reads the master records (its capability declares
    :data:`MASTER_READER_MECHANISM`), or None when the flow reads none."""
    from kgspin_core.capabilities import registry as R
    for i, name in enumerate(flow_steps):
        if R.has(name) and MASTER_READER_MECHANISM in (R.get(name).mechanisms or ()):
            return i
    return None


def master_identity(services: Optional[Mapping[str, Any]]) -> Dict[str, Optional[str]]:
    """The run's master as a cache key reads it: the snapshot id and the stoplist sha256
    in force. Both None = a run on an unversioned master."""
    services = services or {}
    stoplist = services.get(MASTER_READER_MECHANISM)
    mv = services.get("master_version")
    return {"version": str(mv) if mv else None,
            "stoplist_sha256": getattr(stoplist, "sha256", None) if stoplist is not None else None}


def cut_key(*, engine_src_digest: str, doc_digest: Optional[str], compiled: Mapping[str, Any],
            flow_steps: Sequence[str], cut_index: int, fmap: Mapping[str, Any],
            master: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """``(engine, bundle-upstream, document)`` — the key every
    stage cache carries — plus the field map's own digest (a map regenerated with a
    different classification is a different key).

    ``master`` (:func:`master_identity`) is FOLDED into the key of a
    cut taken after the first master reader has run (``cut_index`` greater than
    :func:`master_reader_index`): that state was computed from the master, so a cut under
    one master version is never served under another. A cut at or before the first
    reader holds no master read and is keyed as before; ``master=None`` is byte-equal to
    the key without the fold."""
    key = {"engine_src_digest": engine_src_digest, "doc_digest": doc_digest,
           **upstream_digest(compiled, flow_steps, cut_index, fmap),
           "field_step_map_digest": _map_digest(fmap)}
    if master is not None:
        reader = master_reader_index(flow_steps)
        if reader is not None and cut_index > reader:
            key["master"] = {"version": master.get("version"),
                             "stoplist_sha256": master.get("stoplist_sha256")}
    return key
