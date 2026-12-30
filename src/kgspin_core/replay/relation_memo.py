"""The RELATION-MODEL MEMO (part of cut 2).

GLiREL is most of a discovery_deep run after the pretyping cut. Its output for one
window is a pure function of the window's input — the sentence text, the entities
offered (surface and presented type, in order), the labels, the threshold and
``top_k`` — so a run can RECORD every window it scored, and a replay that resumes
before the relation-model step can SERVE each window whose input it sees again,
calling the model only for a window whose input changed (a typing change can
change which candidates a window offers, and then the model must run).

A served window returns exactly the recorded result; nothing is approximated. The
memo is a service (``relation_model_memo``): absent, ``_relation_model_propose`` calls the
tool as it always did. The model is loaded only on the first MISS.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

__all__ = ["RELATION_MODEL_MEMO", "RelationModelMemo", "window_key"]

#: the service name ``_relation_model_propose`` reads
RELATION_MODEL_MEMO = "relation_model_memo"


def window_key(window: Mapping[str, Any], labels: Sequence[str], threshold: float, top_k: int,
               model: Optional[str] = None) -> str:
    """The input of one model window, digested. ``model`` names the relation model for every backend but the
    original one (``None``: the key is byte-identical to every memo recorded before the model became a choice).
    A named model's key also carries each entity's window offsets (``spans``): relex places a candidate by
    them, so two windows that differ only in where a candidate is written are two inputs. GLiREL (``None``) reads
    entities by surface, and its key is unchanged."""
    head = [] if model is None else [str(model)]

    def _ent(e: Mapping[str, Any]) -> List[Any]:
        row: List[Any] = [str(e.get("text")), str(e.get("entity_type", "ENTITY"))]
        if model is not None and e.get("spans") is not None:
            row.append([[int(a), int(b)] for a, b in e.get("spans") or ()])
        return row

    blob = json.dumps(head + [str(window.get("text") or ""),
                       [_ent(e) for e in window.get("entities") or ()],
                       [str(x) for x in labels], float(threshold), int(top_k)],
                      ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class RelationModelMemo:
    """Records every window a relation model scores; serves recorded windows."""

    def __init__(self, entries: Optional[Mapping[str, Any]] = None) -> None:
        self.entries: Dict[str, List[Dict[str, Any]]] = {
            k: [dict(h) for h in v] for k, v in (entries or {}).items()}
        self.hits = 0
        self.misses = 0

    def to_json(self) -> Dict[str, Any]:
        return {"version": 1, "entries": {k: self.entries[k] for k in sorted(self.entries)}}

    @classmethod
    def from_json(cls, data: Optional[Mapping[str, Any]]) -> "RelationModelMemo":
        return cls((data or {}).get("entries") or {})

    def wrap(self, factory: Callable[[], Any], model: Optional[str] = None,
             served: Optional[Callable[[], None]] = None) -> "_MemoTool":
        """``served`` is called when a recorded window is served."""
        return _MemoTool(self, factory, model, served)


class _MemoTool:
    """The relation tool's batch call, through the memo. The real tool is built by
    ``factory`` on the first window not in the memo."""

    def __init__(self, memo: RelationModelMemo, factory: Callable[[], Any], model: Optional[str] = None,
                 served: Optional[Callable[[], None]] = None) -> None:
        self._memo = memo
        self._factory = factory
        self._model = model
        self._served = served
        self._tool: Any = None

    def predict_relations_batch(self, windows: List[Dict[str, Any]], relation_labels: List[str],
                                threshold: float, top_k: int) -> List[List[Dict[str, Any]]]:
        if not windows or not relation_labels:
            return []
        keys = [window_key(w, relation_labels, threshold, top_k, self._model) for w in windows]
        missing = [i for i, k in enumerate(keys) if k not in self._memo.entries]
        if missing:
            if self._tool is None:
                self._tool = self._factory()
            found = self._tool.predict_relations_batch(
                [windows[i] for i in missing], relation_labels, threshold=threshold, top_k=top_k)
            for i, res in zip(missing, list(found or []) + [[]] * (len(missing) - len(found or []))):
                self._memo.entries[keys[i]] = [dict(h) for h in (res or ())]
        self._memo.misses += len(missing)
        self._memo.hits += len(keys) - len(missing)
        if self._served is not None and len(missing) < len(keys):
            self._served()
        return [[dict(h) for h in self._memo.entries[k]] for k in keys]
