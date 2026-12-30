"""The store's chunk map of one document, emitted by core.

The chunk map of the ingest contract IS this map: the store's partition of the PREPARED INPUT text, with no
overlap. It is not the window plan the extraction ran (``chunk_text`` cuts the layout text, with the flow's
overlap), and nothing here changes that plan.

The world store keeps one chunk row per chunk of a document's prepared text. Until phase 2 the storage adapter
cut that text itself, by running core's chunker in a subprocess
(the adapter's chunker shim). Phase 2 moves the cut into core's extract
output, like for like. This
module is that cut, rule for rule:

* sentences from :func:`~kgspin_core.nlp.segmentation.segment_sentences` over the text, with exact source
  offsets;
* :func:`~kgspin_core.execution._cdc_chunks.plan_chunks` over them, with overlap 0, and the hash window and list
  bound read from the ``chunk_text`` capability's engine constants;
* each planned chunk widened to a PARTITION of the text: chunk *i* runs from its first sentence's start to the
  next chunk's first start (the first chunk from 0, the last to the end), so the whitespace between sentences
  belongs to exactly one chunk.

The fingerprint is the CHUNKER's identity: the rule, the knobs and the digest of the two source files that
decide the cut. It does not name the engine commit, so a core commit that leaves the chunker alone re-keys no
chunk (the adapter's recomputation drops its ``:core<sha>`` suffix to match).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional, Tuple

from kgspin_interface.ingest import ChunkMap, text_digest

from kgspin_core.capabilities import registry
from kgspin_core.execution import _cdc_chunks
from kgspin_core.nlp import segmentation

__all__ = ["chunker_fingerprint", "store_chunk_map", "store_chunk_spans"]

#: The capability whose declarations the cut reads.
_CAPABILITY = "chunk_text"


def _declared(name: str):
    cap = registry.get(_CAPABILITY)
    if name in cap.engine_constants:
        return cap.engine_constants[name].value
    return cap.knobs[name].bootstrap  # the store's own partition, not a flow setting: no flow is read here


def chunker_fingerprint(*, max_chars: int, min_chars: Optional[int] = None) -> str:
    """The chunker fingerprint the store keys chunk rows by: rule, knobs and chunker source digest."""
    min_chars = _declared("min_chars") if min_chars is None else min_chars
    src = hashlib.sha256()
    for module in (_cdc_chunks, segmentation):
        src.update(Path(module.__file__).read_bytes())
    return (f"cdc:{_cdc_chunks.CUT_RULE}:max{max_chars}:min{min_chars}:ov0:"
            f"hb{_declared('cdc_hash_bytes')}:lr{_declared('colon_list_max_rows')}:"
            f"src{src.hexdigest()[:12]}")


def store_chunk_spans(text: str, *, max_chars: int,
                      min_chars: Optional[int] = None) -> List[Tuple[int, int]]:
    """The ``[start, end)`` partition of ``text`` into the store's chunks, in order."""
    min_chars = _declared("min_chars") if min_chars is None else min_chars
    sents = [{"index": i, "text": s.text, "start": s.start, "end": s.end}
             for i, s in enumerate(segmentation.segment_sentences(text))]
    plan = _cdc_chunks.plan_chunks(
        sents, text, max_chars=max_chars, min_chars=min_chars, overlap=0,
        hash_bytes=_declared("cdc_hash_bytes"), list_max_rows=_declared("colon_list_max_rows"))
    starts = [int(p.sents[0]["start"]) for p in plan if p.sents]
    if starts:
        starts[0] = 0
    bounds = [*starts, len(text)]
    return [(bounds[i], bounds[i + 1]) for i in range(len(starts))]


def store_chunk_map(text: str, *, max_chars: int, min_chars: Optional[int] = None) -> ChunkMap:
    """The interface :class:`~kgspin_interface.ingest.ChunkMap` of ``text``: fingerprint, text
    digest and partition, self-checked by the model."""
    return ChunkMap.of(chunker_fingerprint(max_chars=max_chars, min_chars=min_chars),
                       text_digest(text),
                       store_chunk_spans(text, max_chars=max_chars, min_chars=min_chars))
