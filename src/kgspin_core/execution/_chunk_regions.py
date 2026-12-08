"""Batch 3.5 item 0 — chunk boundaries are independent of named regions.

**Chunk boundaries are
computed on the normalized text BEFORE region naming and heading consumption, exactly
as genre 6.3.1 saw it; named regions ANNOTATE chunks; heading consumption applies to
detector input inside a chunk, never to boundary computation.**

Measured in batch 3: genre 6.3.2's ~40 numbered-Item heading patterns opened a named
region at every Item heading, and E8's "a chunk never straddles two named sections"
turned each into a chunk break (a held-out filing 116 → 117 chunks, JPM 352 → 335). The detectors
read different windows and 21 TRUE-labelled edges moved with no engine change.

What still breaks a chunk is the document's LAYOUT, which 6.3.1 already broke at:

* a structural shape the engine recognises from the text itself (a signature block, a
  key-value block) — the ``layout_region`` a sentence carries is the section that SHAPE
  names when exactly one genre section declares it, "" otherwise. A heading-opened
  region never sets it;
* the genre's ``extraction_start_signal`` (front matter vs body).

A heading-opened region is recorded on the chunk (``sections``: every section name its
sentences carry, in order) and nothing more. Because a chunk may now straddle two named
sections, a domain's ``sections.<name>.features`` exclusion is applied PER SENTENCE:
the excluded sentences are blanked, SAME LENGTH, in the detector's copy of the chunk
(the chunk's offset map and every span stay valid), and a chunk is skipped whole only
when every sentence in it is excluded.

Heading consumption (batch 3 item 6) blanks a heading line same-length in the sentences
holding it, so it never changed a sentence's length and never moved a boundary; the
``_stamp_sections`` blanking now walks an index instead of every sentence per line
(:class:`SentenceSpanIndex`).
"""
from __future__ import annotations

import bisect
from typing import Any, Dict, Iterable, List, Mapping, Sequence

#: ``chunk_exclusion`` verdicts
EXCLUDED_NONE = "none"
EXCLUDED_SOME = "some"
EXCLUDED_ALL = "all"


class SentenceSpanIndex:
    """The sentences overlapping a document span, without a scan per query.

    Built once over the non-synthetic sentences sorted by ``start``. When their spans
    are non-overlapping (the splitter's output always is) a query bisects to the last
    sentence starting before the span's end and walks back while sentences still end
    after the span's start — visiting only the sentences it returns plus one. If the
    spans overlap (a hand-built fixture), the index falls back to a full scan: correct
    first, fast when it can be.

    ``visits`` counts sentences examined across all queries (the perf test's handle).
    """

    def __init__(self, sentences: Iterable[Dict[str, Any]]) -> None:
        rows = sorted((s for s in sentences if not s.get("synthetic")),
                      key=lambda s: (int(s["start"]), int(s["end"])))
        self._rows: List[Dict[str, Any]] = rows
        self._starts = [int(s["start"]) for s in rows]
        self.monotone = all(int(rows[i]["end"]) <= int(rows[i + 1]["start"])
                            for i in range(len(rows) - 1))
        self.visits = 0

    def overlapping(self, lo: int, hi: int) -> List[Dict[str, Any]]:
        """Sentences with ``start < hi`` and ``end > lo``, in document order."""
        if not self.monotone:
            self.visits += len(self._rows)
            return [s for s in self._rows if int(s["start"]) < hi and int(s["end"]) > lo]
        out: List[Dict[str, Any]] = []
        i = bisect.bisect_left(self._starts, hi) - 1
        while i >= 0:
            s = self._rows[i]
            self.visits += 1
            if int(s["end"]) <= lo:
                break
            out.append(s)
            i -= 1
        out.reverse()
        return out


def chunk_sections(sents: Sequence[Mapping[str, Any]]) -> List[str]:
    """Every section name the chunk's sentences carry, first-seen order ("" skipped)."""
    seen: List[str] = []
    for s in sents:
        name = str(s.get("section_name") or "")
        if name and name not in seen:
            seen.append(name)
    return seen


def chunk_exclusion(chunk: Mapping[str, Any], excluded: set) -> str:
    """``all`` / ``some`` / ``none`` of the chunk's sentences lie in an excluded section.

    A chunk built without ``sentence_sections`` (a probe's hand-built chunk) is read by
    its single ``section_name``, as before item 0.
    """
    if not excluded:
        return EXCLUDED_NONE
    per = chunk.get("sentence_sections")
    if per is None:
        name = chunk.get("section_name")
        return EXCLUDED_ALL if (name and name in excluded) else EXCLUDED_NONE
    hit = [bool(n) and n in excluded for n in per]
    if hit and all(hit):
        return EXCLUDED_ALL
    return EXCLUDED_SOME if any(hit) else EXCLUDED_NONE


def blank_excluded(chunk: Mapping[str, Any], excluded: set) -> Dict[str, Any]:
    """A copy of ``chunk`` whose excluded sentences are blanked SAME LENGTH.

    Offsets (``offsets``: chunk-relative start, document start, length per sentence)
    are untouched, so every span a detector records on the copy maps back to the
    document exactly as on the original.
    """
    out = dict(chunk)
    per = chunk.get("sentence_sections") or []
    offsets = chunk.get("offsets") or []
    text = str(chunk["text"])
    for name, (rel, _doc, length) in zip(per, offsets):
        if name and name in excluded:
            text = text[:rel] + " " * length + text[rel + length:]
    out["text"] = text
    out["blanked_sections"] = sorted({n for n in per if n and n in excluded})
    return out
