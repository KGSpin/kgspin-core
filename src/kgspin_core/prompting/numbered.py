"""The ``numbered_sentences`` chunk layout (shape (c)).

Under ``chunk_layout:
numbered_sentences`` the chunk slot shows the DOCUMENT's sentences that start
inside the window, one per line, each prefixed with its document-level number:

    [12] <the sentence, its own line breaks shown as spaces>

* The sentences are the engine's (:func:`kgspin_core.nlp.segmentation.segment_sentences`
  over the whole layout text, with the pack's abbreviations, as the evidence
  validator splits them), so a number names one span of the layout text however
  the window was cut.
* A returned ``{sentence_index, char_start, char_end}`` (offsets inside the
  sentence AS SHOWN) maps to layout offsets by :func:`sentence_positions` —
  arithmetic through the shown-to-raw map, never a search.

Deciding whether evidence holds is the validator's (``kgspin_core.evidence``),
not this module's. Nothing here names a domain or a genre.
"""
from __future__ import annotations

import bisect
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from kgspin_core.nlp.segmentation import segment_sentences

__all__ = ["NumberedSentence", "NumberedView", "SentenceIndex", "numbered_lookup", "sentence_positions",
           "shown_line", "sparse_view"]

_TOKEN = re.compile(r"\S+")


@dataclass(frozen=True)
class NumberedSentence:
    index: int
    start: int
    end: int


@dataclass(frozen=True)
class NumberedView:
    """What one window shows: the numbered block, its sentences, and the layout
    span ``[first.start, last.end)`` they cover (``None`` when none is shown)."""

    text: str
    sentences: Tuple[NumberedSentence, ...]
    span: Optional[Tuple[int, int]]
    #: The view shows an explicit sentence SET (a
    #: prose selection), not every sentence in ``span``; a located quote must sit inside one of
    #: ``sentences``, not merely inside ``span``.
    sparse: bool = False


def shown_line(raw: str) -> str:
    """A sentence as its line shows it: every whitespace run one space, no edge space."""
    return " ".join(raw.split())


class SentenceIndex:
    """The layout text's sentences, numbered from 0 over the WHOLE text. Built once
    per document; :meth:`view` is a bisect per window."""

    def __init__(self, text: str, *, dotless_abbreviations: frozenset = frozenset(),
                 dotted_abbreviations: frozenset = frozenset()) -> None:
        self.text = text
        self.sentences: List[NumberedSentence] = [
            NumberedSentence(i, s.start, s.end) for i, s in enumerate(segment_sentences(
                text, dotless_abbreviations=dotless_abbreviations, dotted_abbreviations=dotted_abbreviations))]
        self._starts = [s.start for s in self.sentences]

    def view(self, lo: int, hi: int) -> NumberedView:
        """The sentences that START in ``[lo, hi)``. A window no sentence starts in
        (one long sentence began before it) shows the sentences that overlap it, so
        a window with text never shows nothing."""
        shown = self.sentences[bisect.bisect_left(self._starts, lo):bisect.bisect_left(self._starts, hi)]
        if not shown:
            shown = [s for s in self.sentences if s.start < hi and s.end > lo]
        text = "\n".join(f"[{s.index}] {shown_line(self.text[s.start:s.end])}" for s in shown)
        return NumberedView(text=text, sentences=tuple(shown),
                            span=(shown[0].start, shown[-1].end) if shown else None)


def sparse_view(index: "SentenceIndex", indices: Sequence[int]) -> NumberedView:
    """The view over an explicit sentence set, in document order, keeping document-level numbers.
    An index the document does not have REFUSES."""
    n = len(index.sentences)
    chosen = sorted(set(int(i) for i in indices))
    bad = [i for i in chosen if not 0 <= i < n]
    if bad:
        raise ValueError(f"sentence index(es) {bad[:5]} outside the document's {n} sentences")
    shown = [index.sentences[i] for i in chosen]
    text = "\n".join(f"[{s.index}] {shown_line(index.text[s.start:s.end])}" for s in shown)
    return NumberedView(text=text, sentences=tuple(shown),
                        span=(shown[0].start, shown[-1].end) if shown else None, sparse=True)


def _shown_to_raw(raw: str) -> List[int]:
    """For each character of :func:`shown_line` (``raw``), its offset in ``raw``; a
    joining space maps to the first whitespace character it replaced."""
    out: List[int] = []
    for m in _TOKEN.finditer(raw):
        if out:
            out.append(out[-1] + 1)
        out.extend(range(m.start(), m.end()))
    return out


def _int(value) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def sentence_positions(raw_sentence: str, sentence_start: int, char_start, char_end
                       ) -> Optional[Tuple[int, int]]:
    """Offsets inside a sentence AS SHOWN -> layout ``(start, end)``; ``None`` when
    they are not integers with ``0 <= start < end <= len(shown line)``."""
    a, b = _int(char_start), _int(char_end)
    idx = _shown_to_raw(raw_sentence)
    if a is None or b is None or not (0 <= a < b <= len(idx)):
        return None
    return sentence_start + idx[a], sentence_start + idx[b - 1] + 1


def numbered_lookup(sentences: Sequence[Sequence[int]]) -> dict:
    """``{index: (start, end)}`` of a payload's recorded ``shown_sentences``."""
    return {int(i): (int(s), int(e)) for i, s, e in sentences}
