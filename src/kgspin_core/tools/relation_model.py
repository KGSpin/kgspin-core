"""The relation model behind ``_relation_model_propose``: chosen by the bundle, built once per process per model.

The bundle field ``relation_model`` (schema PENDING in kgspin-blueprint; see ``RELATION_MODEL_DEFAULTS``) names the
backend and its knobs::

    relation_model:
      backend: relex            # relex (the default and only backend)
      model: <hub id>           # absent = the backend's default checkpoint below
      revision: <hub revision>  # absent = the default checkpoint's pinned revision, only with the default model;
                                # a bundle naming another model writes it (null = latest at download)
      entity_threshold: 0.3     # relex only: the model's own entity score floor, in [0, 1]
      relation_threshold: null  # relex only: in [0, 1]; null = the proposer step's threshold knob
      labels_per_pair: null     # relex only: integer >= 1; null = the step's top_k (1, or 3 per anchor)

The backend answers ``predict_relations_batch`` with the records the proposer, the producer ledger
(``model_proposal``) and every step after it read. The former ``glirel`` backend was removed; a bundle that still
names it is refused at load, by name, with the fix. The relation labels are the
artifact's ``relationships.<REL>.model_label`` (read by the proposer, unchanged).

The backend NAMES are the schema's enum values; the model ids live in this one table of defaults (an instance
overrides them), never in the code that chooses. When blueprint's schema declares these rows, the defaults move
into ``flow/_schema_defaults.py`` (generated) and this table reads them from there.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

#: Defaults per backend, applied when the instance writes no ``relation_model`` (or omits a key). PENDING SCHEMA:
#: every read records ``basis`` = "engine default, schema row pending" until blueprint's schema carries the row.
RELATION_MODEL_DEFAULTS: Mapping[str, Mapping[str, Any]] = {
    "relex": {"model": "knowledgator/gliner-relex-large-v1.0",
              "revision": "4aedc9226a5ac9e2f6b5ea3e91c1ee577c88a290",
              "entity_threshold": 0.3, "relation_threshold": None, "labels_per_pair": None},
}
#: Backends that were removed: the name is refused at load with the fix, never accepted and then failed at run time
REMOVED_BACKENDS: Mapping[str, str] = {
    "glirel": "relation_model.backend 'glirel' was removed; use 'relex' (the default: delete the backend line)",
}
DEFAULT_BACKEND = "relex"
#: The keys each backend reads; a key a backend does not read is REFUSED at load (an unread lever is no lever).
BACKEND_KEYS: Mapping[str, Tuple[str, ...]] = {
    "relex": ("backend", "model", "revision", "entity_threshold", "relation_threshold", "labels_per_pair"),
}
DEFAULT_BASIS = "engine default (tools/relation_model.py RELATION_MODEL_DEFAULTS); schema row pending in blueprint"


class RelationModelRefused(ValueError):
    """A ``relation_model`` block the engine cannot honour, named at load."""


def resolve(block: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The effective relation-model configuration of a bundle's ``relation_model`` block (``None`` = absent).

    Returns ``{backend, model, revision, entity_threshold, relation_threshold, labels_per_pair, basis}`` with every
    key the backend reads; ``basis`` maps each key to ``"instance"`` or ``DEFAULT_BASIS``. The default revision goes
    with the default model only: a block naming another model and no ``revision`` is refused (``revision: null`` =
    the hub's latest). Raises :class:`RelationModelRefused` naming the offending key."""
    # a compiled TUNABLE is a cell ``{value, lineage}``; its value is what is read
    block = {k: (v["value"] if isinstance(v, Mapping) and "value" in v else v) for k, v in dict(block or {}).items()}
    backend = block.get("backend", DEFAULT_BACKEND)
    if isinstance(backend, str) and backend in REMOVED_BACKENDS:
        raise RelationModelRefused(REMOVED_BACKENDS[backend])
    if backend not in RELATION_MODEL_DEFAULTS:
        raise RelationModelRefused(f"relation_model.backend is {backend!r}, not one of "
                                   f"{sorted(RELATION_MODEL_DEFAULTS)}")
    unread = sorted(set(block) - set(BACKEND_KEYS[backend]))
    if unread:
        raise RelationModelRefused(f"relation_model.{unread[0]} is not read by backend {backend!r} "
                                   f"(it reads {list(BACKEND_KEYS[backend])})")
    out: Dict[str, Any] = {"backend": backend}
    basis: Dict[str, str] = {"backend": "instance" if "backend" in block else DEFAULT_BASIS}
    for key, default in RELATION_MODEL_DEFAULTS[backend].items():
        if key in block:
            out[key], basis[key] = block[key], "instance"
        else:
            out[key], basis[key] = default, DEFAULT_BASIS
    if not isinstance(out["model"], str) or not out["model"]:
        raise RelationModelRefused(f"relation_model.model is {out['model']!r}, not a model id")
    default_model = RELATION_MODEL_DEFAULTS[backend]["model"]
    if "revision" not in block and out["model"] != default_model:
        # the default revision is a commit of the default model's repository; it says nothing about another model
        raise RelationModelRefused(
            f"relation_model.model is {out['model']!r} and relation_model.revision is absent: the default revision "
            f"belongs to {default_model!r} only. Write the revision to load {out['model']!r} at (a commit id), or "
            f"`revision: null` for the hub's current revision")
    if out["revision"] is not None and not isinstance(out["revision"], str):
        raise RelationModelRefused(f"relation_model.revision is {out['revision']!r}, not a revision string")
    for key in ("entity_threshold", "relation_threshold"):
        if key not in out or (key == "relation_threshold" and out[key] is None):
            continue
        v = out[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
            raise RelationModelRefused(f"relation_model.{key} is {v!r}, not a number in [0, 1]")
        out[key] = float(v)
    if "labels_per_pair" in out and out["labels_per_pair"] is not None:
        v = out["labels_per_pair"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise RelationModelRefused(f"relation_model.labels_per_pair is {v!r}, not an integer >= 1")
    out["basis"] = basis
    return out


def identity(cfg: Mapping[str, Any]) -> str:
    """One string naming the model a result came from (the relation memo keys on it)."""
    return json.dumps({k: cfg.get(k) for k in sorted(cfg) if k != "basis"}, sort_keys=True)


def _build_relex(cfg: Mapping[str, Any], entity_labels: Any) -> Any:
    from kgspin_core.tools.relex_tool import get_relex_tool
    return get_relex_tool(cfg["model"], cfg["revision"], entity_threshold=cfg["entity_threshold"],
                          relation_threshold=cfg["relation_threshold"], labels_per_pair=cfg["labels_per_pair"],
                          entity_labels=tuple(entity_labels or ()))


#: backend -> builder(cfg, entity_labels). The one place a backend becomes a tool.
BUILDERS: Mapping[str, Callable[[Mapping[str, Any], Any], Any]] = {"relex": _build_relex}

def get_relation_tool(cfg: Mapping[str, Any], entity_labels: Any = ()) -> Any:
    """The relation tool for ``cfg`` (from :func:`resolve`). Each backend's own factory holds its process-wide
    instance (``get_relex_tool``), so nothing is cached here."""
    return BUILDERS[cfg["backend"]](cfg, entity_labels)
