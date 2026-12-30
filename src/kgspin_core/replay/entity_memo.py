"""The CHUNK-LEVEL ENTITY-MODEL MEMO ("cut 0").

The entity models (spaCy, GLiNER) read one CHUNK at a time in ``detect_entities``, and
their output for a chunk is a pure function of the chunk's text and the label plan. Under
content-defined chunking an edit far away leaves a chunk's bytes as they were, so a run can
RECORD every chunk it detected over and a ``text_delta`` replay can SERVE every chunk whose
input it sees again, calling the model only for a chunk whose bytes changed.

THE KEY is the full tuple, sha256 of

    (engine_src_digest, genre_digest, flow_fields_digest, component, model_input_digest,
     sha256(the chunk text handed to the model))

* ``flow_fields_digest`` — the knobs of every flow step up to and including the detecting
  step (a chunking or detection knob change invalidates every chunk);
* ``model_input_digest`` — the bundle-derived inputs of the call (spaCy's label map,
  GLiNER's label plan).

A replay RECOMPUTES the key for every chunk and serves only an exact match: a genre or flow
change invalidates every chunk, an engine change every chunk, a text edit only the chunks
whose bytes changed. Nothing is approximated: a served chunk returns exactly what was
recorded — hits and the GLiNER window counts — and a call that DEGRADED (wrote the
detection-error ledger) or raised is never recorded, so it runs again.

The memo is a service (``entity_model_memo``): absent, ``detect_entities`` calls the models
exactly as before. Domain-agnostic: digests only.

EVERY ENTITY-MODEL CAPABILITY CONSULTS IT:
``evidence_model_ner`` (the fan-out flows' entity-model step) goes through the same memo
with the same key tuple; its call unit is the call as it makes it (one sentence per spaCy
call, or the step's sentence list for a batched call, :func:`unit_text`).
``tests/unit/test_entity_memo_capabilities.py`` asserts every capability in
``ENTITY_MODEL_CAPABILITIES`` reads the memo.
"""
from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

__all__ = ["ENTITY_MODEL_MEMO", "EntityModelMemo", "context_digest", "input_digest", "unit_text"]

#: the service name ``detect_entities`` reads
ENTITY_MODEL_MEMO = "entity_model_memo"


def _digest(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      default=repr)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def input_digest(value: Any) -> str:
    """The digest of a call's bundle-derived inputs (a label map, a label plan)."""
    return _digest(value)


def unit_text(texts: Sequence[str]) -> str:
    """The text of a call whose unit is a LIST of texts (a batched model call over a
    step's sentences): their canonical JSON, so the key's text sha covers every
    text handed to the model, in order. A one-text call keys on the text itself."""
    return json.dumps(list(texts), ensure_ascii=False, separators=(",", ":"))


def context_digest(engine_src_digest: str, genre_digest: Optional[str],
                   flow_steps: Sequence[Any], upto_index: int) -> Dict[str, str]:
    """The run-level part of the key: engine, genre and the flow fields read up to and
    including ``flow_steps[upto_index]`` (each step's capability name and knobs)."""
    fields = [[s.capability.name, dict(s.knobs)] for s in list(flow_steps)[:upto_index + 1]]
    flow_fields = _digest(fields)
    return {"engine_src_digest": str(engine_src_digest), "genre_digest": str(genre_digest),
            "flow_fields_digest": flow_fields,
            "context": _digest([str(engine_src_digest), str(genre_digest), flow_fields])}


def _jsonable(hits: List[Any]) -> List[Any]:
    return json.loads(json.dumps(hits, default=repr))


class EntityModelMemo:
    """Records every chunk an entity model reads; serves recorded chunks."""

    def __init__(self, entries: Optional[Mapping[str, Any]] = None) -> None:
        self.entries: Dict[str, Dict[str, Any]] = {k: copy.deepcopy(dict(v))
                                                   for k, v in (entries or {}).items()}
        self.hits = 0
        self.misses = 0
        #: per component, the keys this run asked for (served or recorded), in order
        self.asked: List[str] = []

    @staticmethod
    def key(context: str, component: str, model_input: str, text: str) -> str:
        return _digest([context, component, model_input,
                        hashlib.sha256(text.encode("utf-8")).hexdigest()])

    def to_json(self) -> Dict[str, Any]:
        return {"version": 1, "entries": {k: self.entries[k] for k in sorted(self.entries)}}

    @classmethod
    def from_json(cls, data: Optional[Mapping[str, Any]]) -> "EntityModelMemo":
        return cls((data or {}).get("entries") or {})

    def call(self, key: str, fn: Callable[[], Any], *, ledger: Any = None,
             stats: Optional[Dict[str, int]] = None, bind_stats: Any = None,
             served: Optional[Callable[[], None]] = None) -> List[Any]:
        """``fn()``'s hits for this chunk, through the memo.

        ``stats`` receives the GLiNER window counts (served from the entry on a hit; counted
        under ``bind_stats`` on a miss). ``ledger`` is the step's detection-error ledger: a
        call that grew it is a degraded call and is not recorded. ``served`` is called on a hit."""
        self.asked.append(key)
        entry = self.entries.get(key)
        if entry is not None:
            self.hits += 1
            if served is not None:
                served()
            if stats is not None:
                for k, v in (entry.get("stats") or {}).items():
                    stats[k] = stats.get(k, 0) + int(v)
            return copy.deepcopy(entry["hits"])
        self.misses += 1
        before = len(ledger) if ledger is not None else 0
        local: Dict[str, int] = {}
        if bind_stats is not None:
            with bind_stats(local):
                out = list(fn())
        else:
            out = list(fn())
        if stats is not None:
            for k, v in local.items():
                stats[k] = stats.get(k, 0) + int(v)
        if ledger is None or len(ledger) == before:
            # recorded as an export reads it back; the RECORDING run returns the model's own
            # hits, so a run with the memo bound is the run without it
            self.entries[key] = {"hits": _jsonable(out), "stats": dict(local)}
        return out
