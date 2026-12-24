"""Evidence carries its document offsets in the text core was given.

The engine quotes a sentence for every edge. Before this module that quote had no
location: a consumer had to search the document for it afterwards, and a search
cannot tell two occurrences of one sentence apart. Only the engine knows where it
read the sentence, so the engine says.

THE OFFSET BASIS is the run's INPUT text — the ``document`` the flow was handed,
whose sha256 is the ledger header's ``doc_digest``. It is NOT the layout text:
``preprocess_layout`` splices synthetic sentences into the input (signature and
officer-table clauses), and every offset after the first splice is shifted. A
layout offset emitted as a document offset would point at the wrong characters
and look right. :class:`LayoutOffsetMap` removes the splices; anything inside a
splice has no input offset at all.

THE MATCH PREDICATE: two strings are equal "up to
whitespace" when, after every run of Unicode whitespace (U+00A0 included) is
replaced by one ASCII space and both ends are stripped, they compare equal.
Every emitted pair satisfies ``normalise(input[char_start:char_end]) ==
normalise(evidence)``; a location that does not is never emitted.

ABSENT, NOT ZERO. A quote the engine cannot place carries no offsets. A ``0``
would read as "the first character of the document".

Domain-agnostic: no vocabulary, no language rule — offsets and whitespace only.
"""
from __future__ import annotations

import bisect
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ._word_edges import search_whole, whole_word_pattern

#: The run-level event (one per run, emitted by ``admit``).
EVIDENCE_OFFSETS_MECHANISM = "evidence_offsets"
#: The key an admitted relationship (and an admitted entity's attributes) carries.
EVIDENCE_OFFSETS_KEY = "evidence_offsets"

#: Outcomes per quote, counted on the event.
MAPPED = "mapped"
UNMAPPED = "unmapped"
MULTIPLE = "multiple"

#: How a mapped quote was placed — the engine's own record first.
METHOD_LAYOUT_SENTENCE = "layout_sentence"
METHOD_SYNTHETIC_SOURCE = "synthetic_source"
METHOD_INPUT_SEARCH = "input_search"
METHOD_ENTITY_SPAN = "entity_span"

_WS = re.compile(r"[\s ]+")


def normalise_ws(value: str) -> str:
    """The B1 predicate's normal form: whitespace runs -> one space, stripped."""
    return _WS.sub(" ", str(value or "")).strip()


def equal_up_to_whitespace(a: str, b: str) -> bool:
    return normalise_ws(a) == normalise_ws(b)


class LayoutOffsetMap:
    """Layout-text offsets -> input-text offsets.

    ``blocks`` are the layout ranges the layout pass ADDED (frame included),
    ascending and disjoint. Removing them yields the input character for
    character, so a layout span that touches no block maps by subtracting the
    lengths of the blocks before it. A span that touches a block is text the
    engine wrote and maps to nothing.
    """

    def __init__(self, blocks: Iterable[Sequence[int]] = ()) -> None:
        self._blocks = sorted((int(a), int(b)) for a, b in blocks)
        self._ends = [b for _a, b in self._blocks]
        self._shift: List[int] = []
        total = 0
        for a, b in self._blocks:
            total += b - a
            self._shift.append(total)

    def to_input(self, start: int, end: int) -> Optional[Tuple[int, int]]:
        if start < 0 or end < start:
            return None
        # Blocks ending at or before `start` lie wholly before the span.
        k = bisect.bisect_right(self._ends, start)
        if k < len(self._blocks) and self._blocks[k][0] < end:
            return None          # the span touches text the engine inserted
        if k < len(self._blocks) and self._blocks[k][0] <= start < self._blocks[k][1]:
            return None
        shift = self._shift[k - 1] if k else 0
        return start - shift, end - shift

    def covered(self, start: int, end: int) -> Optional[Tuple[int, int]]:
        """The input text a layout span covers, whatever was inserted inside it; None where it covers none."""
        a, b = (p - sum(min(p, hi) - lo for lo, hi in self._blocks if lo < p) for p in (start, end))
        return (a, b) if a < b else None


def document_span(span: Any, offset_map: LayoutOffsetMap) -> Optional[Tuple[int, int]]:
    """An emitted span in INPUT offsets (the document handed to core).

    ``span`` (layout offsets) mapped through ``offset_map``. ``None`` when it
    lies in text the layout pass inserted — absent, never 0, and never another
    occurrence of the same words (the span names
    the mention that made the record or nothing).
    """
    if span is None:
        return None
    try:
        a, b = int(span[0]), int(span[1])
    except (TypeError, ValueError, IndexError):
        return None
    if b < a:
        return None
    return offset_map.to_input(a, b)


class RecordPlaces:
    """Where a formation record's spans stand in the document, sentences the layout pass wrote included.

    A written sentence says what a table row or a signature block says, and carries that block's own place
    (``source_span``). So a span with no place of its own is placed through the block: a supporting text by the block,
    a name or a word by the same words in it. Words the block does not hold, or holds more than once, have no place.
    """

    def __init__(self, layout: Mapping[str, Any]) -> None:
        self._map = LayoutOffsetMap(layout.get("inserted_blocks") or ())
        self._text, self._record = str(layout.get("text") or ""), str(layout.get("record") or "")
        self._written = [s for s in layout.get("sentences") or () if s.get("synthetic") and s.get("source_span")]

    def _blocks(self, span: Sequence[int]) -> List[Tuple[int, int]]:
        return [(int(s["source_span"][0]), int(s["source_span"][1])) for s in self._written
                if int(s["start"]) < int(span[1]) and int(span[0]) < int(s["end"])]

    def words(self, span: Sequence[int]) -> Optional[Tuple[int, int]]:
        own = document_span(span, self._map)
        if own is not None:
            return own
        said = self._text[int(span[0]):int(span[1])]
        found = {(a + m.start(), a + m.end()) for a, b in self._blocks(span) if said
                 for m in re.finditer(whole_word_pattern(re.escape(said), said[0], said[-1]), self._record[a:b])}
        return found.pop() if len(found) == 1 else None

    def support(self, span: Sequence[int]) -> Optional[Tuple[int, int]]:
        own = document_span(span, self._map)
        if own is not None:
            return own
        parts = [p for p in (self._map.covered(int(span[0]), int(span[1])), *self._blocks(span)) if p]
        return (min(a for a, _ in parts), max(b for _, b in parts)) if parts else None


class InputLocator:
    """Whitespace-tolerant search of the input text, built once per run.

    The normalised input carries, for every character, the input offset it came
    from, so an occurrence found in the normalised text maps back to the exact
    input characters — from the first non-space character of the match to the
    last.
    """

    def __init__(self, text: str) -> None:
        self.text = text
        self._norm: Optional[str] = None
        self._origin: List[int] = []

    def _build(self) -> None:
        out: List[str] = []
        origin: List[int] = []
        pos = 0
        for m in _WS.finditer(self.text):
            for i in range(pos, m.start()):
                out.append(self.text[i])
                origin.append(i)
            out.append(" ")
            origin.append(m.start())
            pos = m.end()
        for i in range(pos, len(self.text)):
            out.append(self.text[i])
            origin.append(i)
        self._norm = "".join(out)
        self._origin = origin

    def find_all(self, quote: str, limit: int = 2) -> List[Tuple[int, int]]:
        """Up to ``limit`` distinct input spans whose text equals ``quote`` up to
        whitespace. Two is enough to know a quote is not unique."""
        needle = normalise_ws(quote)
        if not needle:
            return []
        if self._norm is None:
            self._build()
        assert self._norm is not None
        found: List[Tuple[int, int]] = []
        at = self._norm.find(needle)
        while at >= 0 and len(found) < limit:
            start = self._origin[at]
            end = self._origin[at + len(needle) - 1] + 1
            found.append((start, end))
            at = self._norm.find(needle, at + 1)
        return found


def _distinct(spans: Iterable[Tuple[int, int]]) -> List[Tuple[int, int]]:
    return sorted(set(spans))


def locate_quote(quote: str, *, input_text: str, layout_spans: Sequence[Tuple[int, int]],
                 method: str, locator: InputLocator,
                 ) -> Tuple[str, Optional[Tuple[int, int]], str]:
    """Place one quote: ``(outcome, (char_start, char_end) or None, method)``.

    ``layout_spans`` are the input spans the ENGINE's own record names for this
    quote (the layout sentences it was cut from, or a synthetic clause's source
    block), already mapped to input offsets. Only when the record names none is
    the input searched — and then only a unique occurrence is placed. Several
    distinct candidates are reported as ``multiple`` and placed nowhere: the
    engine does not pick one.
    """
    if not normalise_ws(quote):
        return UNMAPPED, None, ""
    candidates = [s for s in _distinct(layout_spans)
                  if equal_up_to_whitespace(input_text[s[0]:s[1]], quote)]
    if not candidates:
        method = METHOD_INPUT_SEARCH
        candidates = _distinct(locator.find_all(quote))
    if len(candidates) == 1:
        return MAPPED, candidates[0], method
    if len(candidates) > 1:
        return MULTIPLE, None, method
    return UNMAPPED, None, ""


_SURFACE_WS = re.compile(r"(?:[\s ]+)")


def surface_cover(sentence: str, surfaces: Iterable[str]) -> Optional[Tuple[int, int]]:
    """The smallest ``(start, end)`` inside ``sentence`` covering every surface
    that occurs in it (exact first, then whitespace-tolerant). ``None`` when
    none occurs. Offsets are relative to ``sentence``."""
    lo: Optional[int] = None
    hi: Optional[int] = None
    for surface in surfaces:
        s = str(surface or "").strip()
        if not s:
            continue
        # a whole-word occurrence only: "Intel" is not inside "Intelligent" (word edges as _word_edges states)
        m = search_whole(sentence, s)
        if m is None:
            parts = [re.escape(p) for p in _SURFACE_WS.split(s) if p]
            if not parts:
                continue
            m = re.search(whole_word_pattern(r"[\s ]+".join(parts), s[0], s[-1]), sentence)
            if m is None:
                continue
        i, j = m.start(), m.end()
        lo = i if lo is None else min(lo, i)
        hi = j if hi is None else max(hi, j)
    if lo is None or hi is None:
        return None
    return lo, hi


def offsets_record(span: Tuple[int, int], cover: Optional[Tuple[int, int]]) -> Dict[str, Any]:
    """The additive record: ``char_start``/``char_end`` (input offsets of the
    quote) and, when located, ``surface_start``/``surface_end`` (relative to
    ``char_start``). How it was placed is counted on the run event, not here."""
    rec: Dict[str, Any] = {"char_start": int(span[0]), "char_end": int(span[1])}
    if cover is not None:
        rec["surface_start"], rec["surface_end"] = int(cover[0]), int(cover[1])
    return rec


class SentenceIndex:
    """The layout's sentences, keyed for the two lookups emission needs.

    * by quote: a producer writes ``sentence["text"][:N]`` as its evidence, so a
      quote names the sentences whose text starts with it — the span emitted is
      the QUOTE's (``start .. start + len(quote)``), so a truncated quote is
      placed as what it says, never as the whole sentence;
    * by layout offset: an entity's ``span`` names the sentence that holds it.

    Synthetic sentences never place a quote by their own text (the engine wrote
    them); their SOURCE BLOCK does, through ``source_span``.
    """

    def __init__(self, sentences: Sequence[Dict[str, Any]], offset_map: LayoutOffsetMap) -> None:
        self._map = offset_map
        self._real: List[Dict[str, Any]] = []
        self._by_text: Dict[str, List[int]] = {}
        self._by_source: Dict[str, List[Tuple[int, int]]] = {}
        for sent in sentences:
            if sent.get("synthetic"):
                src = str(sent.get("source_text") or "")
                span = sent.get("source_span")
                if src and span:
                    self._by_source.setdefault(src, []).append((int(span[0]), int(span[1])))
                continue
            self._real.append(sent)
        self._starts = [int(s.get("start", 0)) for s in self._real]
        self._texts = [str(s.get("text") or "") for s in self._real]

    def quote_spans(self, quote: str, *, synthetic_source: bool) -> Tuple[List[Tuple[int, int]], str]:
        if synthetic_source:
            return list(self._by_source.get(quote, ())), METHOD_SYNTHETIC_SOURCE
        if not quote:
            return [], METHOD_LAYOUT_SENTENCE
        spans: List[Tuple[int, int]] = []
        for start, text in zip(self._starts, self._texts):
            if text.startswith(quote):
                mapped = self._map.to_input(start, start + len(quote))
                if mapped is not None:
                    spans.append(mapped)
        return spans, METHOD_LAYOUT_SENTENCE

    def sentence_at(self, layout_start: int, layout_end: int) -> Optional[Tuple[int, int]]:
        """The INPUT span of the real sentence holding a layout span, or None."""
        k = bisect.bisect_right(self._starts, layout_start) - 1
        if k < 0:
            return None
        sent = self._real[k]
        s, e = int(sent.get("start", 0)), int(sent.get("end", 0))
        if not (s <= layout_start and layout_end <= e):
            return None
        return self._map.to_input(s, e)


__all__ = [
    "EVIDENCE_OFFSETS_KEY", "EVIDENCE_OFFSETS_MECHANISM",
    "MAPPED", "UNMAPPED", "MULTIPLE",
    "METHOD_LAYOUT_SENTENCE", "METHOD_SYNTHETIC_SOURCE", "METHOD_INPUT_SEARCH",
    "METHOD_ENTITY_SPAN",
    "normalise_ws", "equal_up_to_whitespace",
    "LayoutOffsetMap", "RecordPlaces", "InputLocator", "SentenceIndex", "document_span",
    "locate_quote", "surface_cover", "offsets_record",
]
