"""The prose selector behind ``select_prose`` (arm M3).

It keeps the sentences of a document that carry a relationship signal or at least
``min_candidate_mentions`` candidate mentions, plus ``context_sentences`` sentences on each side
(clipped at the document's edges), in document order. The inputs are another run's OWN output
(lock-free, no local NLP head): a state export (``kgspin.state_export``) cut
at the ``post_typing`` boundary, where every candidate the NLP layer found is born with all its
mention spans. The selector reads offsets only; no type name and no vocabulary appears here.

THE RULE COUNTS CANDIDATES, NOT TYPED ONES (option C). M3 is "the extract fires
the anchoring and nlp work that identifies the prose of note": the prose of note is what the NLP
layer found. On the A0 flow of record the ``post_typing`` cut (the first step emitting
``relationship_candidate``) precedes ``observe_type``, so no candidate carries a verdict there; a
verdict, when present, is ignored.

Guards, each a refusal by name (:class:`SelectionRefused`):

* the export is not at the ``post_typing`` boundary (the cut the experiment of record reads);
* the export's engine identity is not the engine reading it (offsets belong to the pin);
* the export's layout text is not the text this run laid out (offsets would not line up).

Both knobs are declared by the flow (the cell), never defaulted here.
"""
from __future__ import annotations

import bisect
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = ["SelectionRefused", "SourceSignals", "load_source", "select_sentences", "selection_record",
           "SELECTION_SOURCE", "SELECTION_ENGINE"]

#: Run service: the path of the state export the selection is read from.
SELECTION_SOURCE = "prose_selection_source"
#: Run service (tests only, optional): the engine digest the export must carry; absent = this engine's.
SELECTION_ENGINE = "prose_selection_engine"
_BOUNDARY = "post_typing"


class SelectionRefused(ValueError):
    """The selection cannot be made honestly; the message names why."""


@dataclass(frozen=True)
class SourceSignals:
    """What the selector reads from one export."""

    path: str
    sha256: str
    engine_src_digest: str
    layout_sha256: str
    #: [start, end) of every mention of every candidate in the export (verdict or not)
    candidate_mentions: Tuple[Tuple[int, int], ...]
    #: the sentence indices the export's relationship-signal scan hit
    rel_signal_sentences: Tuple[int, ...]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _get(item: Any, key: str) -> Any:
    return item.get(key) if isinstance(item, Mapping) else getattr(item, key, None)


def load_source(path: Path, *, layout_text: str, engine_src_digest: Optional[str] = None) -> SourceSignals:
    """Read a ``post_typing`` state export through core's own decoder and check the guards."""
    from kgspin_core.flow.state_export import engine_identity, read_state, rehydrate

    path = Path(path)
    if not path.is_file():
        raise SelectionRefused(f"the selection source {str(path)!r} is not a file")
    raw = path.read_bytes()
    doc = read_state(path)
    boundary = str((doc.get("boundary") or {}).get("name") or "")
    if boundary != _BOUNDARY:
        raise SelectionRefused(f"{path.name}: cut at boundary {boundary!r}; the selector reads the "
                               f"{_BOUNDARY!r} cut")
    exported = str(((doc.get("identity") or {}).get("engine") or {}).get("engine_src_digest") or "")
    want = engine_src_digest or engine_identity()["engine_src_digest"]
    if exported != want:
        raise SelectionRefused(f"{path.name}: exported by engine {exported[:12] or '?'}, read by {want[:12]}; "
                               f"a selection is read only at the engine that exported it")
    state = rehydrate(doc)
    layouts = state.wire.get("layout_document") or []
    their = str(_get(layouts[0], "text") or "") if layouts else ""
    if _sha(their) != _sha(layout_text):
        raise SelectionRefused(f"{path.name}: its layout text (sha {_sha(their)[:12]}) is not this run's "
                               f"(sha {_sha(layout_text)[:12]}); offsets would not line up")
    mentions: List[Tuple[int, int]] = []
    for obj in state.objects.values():
        attrs = obj.attributes or {}
        spans = attrs.get("all_spans") or ([attrs["span"]] if attrs.get("span") else [])
        for span in spans:
            if span is not None and len(span) == 2:
                mentions.append((int(span[0]), int(span[1])))
    hits = sorted({int(_get(r, "sentence_index")) for r in state.wire.get("rel_signal") or ()
                   if _get(r, "sentence_index") is not None})
    return SourceSignals(path=str(path), sha256=hashlib.sha256(raw).hexdigest(), engine_src_digest=exported,
                         layout_sha256=_sha(layout_text), candidate_mentions=tuple(sorted(set(mentions))),
                         rel_signal_sentences=tuple(hits))


def select_sentences(sentences: Sequence[Tuple[int, int]], *, candidate_mentions: Iterable[Tuple[int, int]],
                     rel_signal_sentences: Iterable[int], min_candidate_mentions: int,
                     context_sentences: int) -> Dict[str, Any]:
    """The kept sentence indices and why. ``sentences`` are ``(start, end)`` in document order.

    A mention counts for the sentence its start falls in. Empty, zero-length or overlapping
    sentence spans are tolerated: a mention is placed by the last sentence starting at or before
    it, and the kept set is de-duplicated and sorted."""
    if not isinstance(min_candidate_mentions, int) or min_candidate_mentions < 1:
        raise SelectionRefused(f"min_candidate_mentions must be an integer >= 1 (got {min_candidate_mentions!r})")
    if not isinstance(context_sentences, int) or context_sentences < 0:
        raise SelectionRefused(f"context_sentences must be an integer >= 0 (got {context_sentences!r})")
    n = len(sentences)
    starts = [int(s) for s, _e in sentences]
    counts: Dict[int, int] = {}
    for start, _end in candidate_mentions:
        i = bisect.bisect_right(starts, int(start)) - 1
        if 0 <= i < n:
            counts[i] = counts.get(i, 0) + 1
    signal = sorted({int(i) for i in rel_signal_sentences if 0 <= int(i) < n})
    by_mentions = sorted(i for i, c in counts.items() if c >= min_candidate_mentions)
    seeds = sorted(set(signal) | set(by_mentions))
    kept = sorted({j for i in seeds for j in range(i - context_sentences, i + context_sentences + 1) if 0 <= j < n})
    return {"kept": kept, "seeds_rel_signal": signal, "seeds_candidate_mentions": by_mentions, "total": n,
            "kept_share": round(len(kept) / n, 6) if n else 0.0}


def selection_record(sentences: Sequence[Any], chosen: Mapping[str, Any], source: SourceSignals, *,
                     min_candidate_mentions: int, context_sentences: int) -> Dict[str, Any]:
    """The ``prose_selection`` record: the kept sentences with their spans, the knobs, the source."""
    by_index = {int(s.index): s for s in sentences}
    return {
        "sentences": [[i, int(by_index[i].start), int(by_index[i].end)] for i in chosen["kept"]],
        "total_sentences": chosen["total"], "kept_share": chosen["kept_share"],
        "seeds_rel_signal": chosen["seeds_rel_signal"], "seeds_candidate_mentions": chosen["seeds_candidate_mentions"],
        "min_candidate_mentions": min_candidate_mentions, "context_sentences": context_sentences,
        "source_path": source.path, "source_sha256": source.sha256,
        "source_engine_src_digest": source.engine_src_digest, "layout_sha256": source.layout_sha256,
        "candidate_mentions": len(source.candidate_mentions), "rel_signal_hits": len(source.rel_signal_sentences),
    }
