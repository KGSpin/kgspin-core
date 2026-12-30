"""The relation model behind ``_relation_model_propose``: named by the step, tuned by the bundle, built once per
process per model.

The step names the checkpoint (``model: name@revision`` on ``extract_relationships_hmodule`` and
``enrich_relation_model``). The bundle's ``relation_model`` holds what is true of its own types::

    relation_model:
      entity_threshold: 0.3     # the model's own entity score floor, in [0, 1]
      relation_threshold: null  # in [0, 1]; null = the step's own (``NativeBundle.relation_score_cutoff``)
      labels_per_pair: {typed_pair: 1, anchor: 3}    # an integer >= 1, or one for each kind of question

The model answers ``predict_relations_batch`` with the records the proposer, the producer ledger
(``model_proposal``) and every step after it read. The relation labels are the artifact's
``relationships.<REL>.model_label`` (read by the proposer).
"""
from __future__ import annotations

import json
from typing import Any, Dict, Mapping

from kgspin_core.capabilities.model_ref import ModelRef

#: The keys every bundle writes; there is no default for one.
WRITTEN_KEYS = ("entity_threshold", "relation_threshold", "labels_per_pair")
#: The two questions a step may put to the model: about a pair of typed names, or about an anchor's own predicate.
LABEL_COUNTS = ("typed_pair", "anchor")
#: Keys that would choose a model: the step does that.
FLOW_KEYS = ("backend", "model", "revision")


class RelationModelRefused(ValueError):
    """A ``relation_model`` block the engine cannot honour, named at load."""


def resolve(block: Mapping[str, Any]) -> Dict[str, Any]:
    """The knobs of a bundle's ``relation_model`` block: ``{entity_threshold, relation_threshold, labels_per_pair}``.

    Raises :class:`RelationModelRefused` naming the offending key."""
    # a compiled TUNABLE is a cell ``{value, lineage}``; its value is what is read
    block = {k: (v["value"] if k != "labels_per_pair" and isinstance(v, Mapping) and "value" in v else v) for k, v in dict(block or {}).items()}
    named = [k for k in FLOW_KEYS if k in block]
    if named:
        raise RelationModelRefused(f"relation_model.{named[0]} is not a bundle setting: the flow names the relation "
                                   f"model on the step that uses it (`model: name@revision`)")
    unread = sorted(set(block) - set(WRITTEN_KEYS))
    if unread:
        raise RelationModelRefused(f"relation_model.{unread[0]} is not read (the engine reads {list(WRITTEN_KEYS)})")
    out: Dict[str, Any] = {}
    for key in WRITTEN_KEYS:
        if key not in block:
            raise RelationModelRefused(f"relation_model.{key} is not written")
        out[key] = block[key]
    for key in ("entity_threshold", "relation_threshold"):
        if key == "relation_threshold" and out[key] is None:
            continue
        v = out[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= float(v) <= 1.0:
            raise RelationModelRefused(f"relation_model.{key} is {v!r}, not a number in [0, 1]")
        out[key] = float(v)
    v = out["labels_per_pair"]
    counts = dict(v) if isinstance(v, Mapping) else dict.fromkeys(LABEL_COUNTS, v)
    if set(counts) != set(LABEL_COUNTS) or any(isinstance(n, bool) or not isinstance(n, int) or n < 1
                                               for n in counts.values()):
        raise RelationModelRefused(f"relation_model.labels_per_pair is {v!r}, not an integer >= 1 or one for each of "
                                   f"{' and '.join(LABEL_COUNTS)}")
    out["labels_per_pair"] = counts
    return out


def configured(knobs: Mapping[str, Any], model: ModelRef) -> Dict[str, Any]:
    """The step's named model with the bundle's knobs: what a tool is built from and a result is keyed on."""
    return {**{k: knobs[k] for k in WRITTEN_KEYS}, "model": model.name, "revision": model.revision}


def identity(cfg: Mapping[str, Any]) -> str:
    """One string naming the model and knobs a result came from (the relation memo keys on it)."""
    return json.dumps(dict(cfg), sort_keys=True)


def get_relation_tool(cfg: Mapping[str, Any], entity_labels: Any = ()) -> Any:
    """The relation tool for ``cfg`` (:func:`configured`). ``get_relex_tool`` holds the process-wide instance, so
    nothing is cached here."""
    from kgspin_core.tools.relex_tool import get_relex_tool
    return get_relex_tool(cfg["model"], cfg["revision"], entity_threshold=cfg["entity_threshold"],
                          relation_threshold=cfg["relation_threshold"], entity_labels=tuple(entity_labels or ()))
