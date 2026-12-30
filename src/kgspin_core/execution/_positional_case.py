"""Mid-sentence capitalisation as a CORROBORATING signal.

The anchor-object adornment ``case: positional`` (declared in the schema since 6.3, built here): capitalisation
counts EXCEPT where English or layout forces it. One occurrence of a candidate is classified:

* ``CAPITALISED`` -- the occurrence stands MID-SENTENCE and its first letter is upper-case;
* ``LOWERCASE``   -- it stands mid-sentence and its first letter is lower-case (the generic use);
* ``UNINFORMATIVE`` -- capitalisation says nothing there: the sentence's first word, a line's first word (a
  heading, a table cell, a list row), or a Title-Case line (every content word capitalised).

Orthography plus the pack's function words; no token of any filing. A signal, never a birth: callers use it to
let a stoplisted word through to the pool, to qualify an anchor / keyword match, or to cast a weighted vote.
"""

from __future__ import annotations

import bisect
import re
from typing import Any, Collection, Iterable, Mapping, Optional, Sequence, Tuple

__all__ = ["CAPITALISED", "LOWERCASE", "UNINFORMATIVE", "SentenceIndex", "classify", "any_capitalised",
           "opening_words"]

CAPITALISED = "capitalised"
LOWERCASE = "lowercase"
UNINFORMATIVE = "uninformative"

#: a line of at most this many words with every content word capitalised is a Title-Case line (a headline, a
#: heading, a table header) -- capitalisation there is the line's style, not a name
_TITLE_LINE_MAX_WORDS = 14
_WORD = re.compile(r"[^\W_]+")


class SentenceIndex:
    """The layout's sentences, sorted, for an offset -> sentence lookup."""

    def __init__(self, sentences: Iterable[Mapping[str, Any]]):
        rows = sorted(((int(s.get("start", 0)), int(s.get("end", 0))) for s in sentences or ()
                       if s.get("end") is not None), key=lambda t: t[0])
        self.starts = [a for a, _ in rows]
        self.rows = rows

    def at(self, pos: int) -> Optional[Tuple[int, int]]:
        i = bisect.bisect_right(self.starts, pos) - 1
        if i >= 0 and self.rows[i][0] <= pos < self.rows[i][1]:
            return self.rows[i]
        return None


def _line(text: str, pos: int) -> Tuple[int, int]:
    lo = text.rfind("\n", 0, pos) + 1
    hi = text.find("\n", pos)
    return lo, (len(text) if hi < 0 else hi)


def _title_line(line: str, function_words: Collection[str]) -> bool:
    words = [w.strip("()[]{}\"'.,;:!?") for w in line.split()]
    words = [w for w in words if w and any(c.isalpha() for c in w)]
    if not words or len(words) > _TITLE_LINE_MAX_WORDS:
        return False
    content = [w for w in words if w.casefold() not in function_words]
    return bool(content) and all(w[0].isupper() for w in content if w[0].isalpha())


def classify(text: str, index: SentenceIndex, start: int, end: int,
             function_words: Collection[str] = ()) -> str:
    """The class of the occurrence ``text[start:end]`` (document offsets)."""
    if not text or not (0 <= start < end <= len(text)):
        return UNINFORMATIVE
    first = next((i for i in range(start, end) if text[i].isalpha()), None)
    if first is None:
        return UNINFORMATIVE
    lo, hi = _line(text, start)
    before_on_line = text[lo:start]
    if not any(c.isalnum() for c in before_on_line):
        return UNINFORMATIVE                                   # a line's first word: heading, cell, row
    sent = index.at(start)
    if sent is not None and not any(c.isalnum() for c in text[sent[0]:start]):
        return UNINFORMATIVE                                   # the sentence's first word
    if _title_line(text[lo:hi], function_words):
        return UNINFORMATIVE                                   # a Title-Case line
    return CAPITALISED if text[first].isupper() else LOWERCASE


def opening_words(text: str, index: SentenceIndex, spans: Sequence[Sequence[int]], *,
                  function_words: Collection[str] = ()) -> Tuple[str, ...]:
    """The first word of each written occurrence that is its sentence's first word and is capitalised, as written: its
    first run of letters and digits ("Orbit" of "Orbit's"). An occurrence on a Title-Case line says nothing, there as
    elsewhere."""
    out = []
    for sp in spans or ():
        a, b = int(sp[0]), int(sp[1])
        sent = index.at(a)
        if sent is None or any(c.isalnum() for c in text[sent[0]:a]) or _title_line(text[slice(*_line(text, a))],
                                                                                   function_words):
            continue
        word = _WORD.search(text, a, b)
        if word is not None and word[0][0].isupper():
            out.append(word[0])
    return tuple(out)


def any_capitalised(text: str, index: SentenceIndex, spans: Sequence[Sequence[int]], *,
                    function_words: Collection[str] = (), token: Optional[str] = None) -> bool:
    """Does ANY written occurrence count as a capitalised mid-sentence one?

    ``token`` given (an anchor / keyword entry): the matched token, inside the occurrence, must
    itself be written capitalised (and the occurrence must be mid-sentence)."""
    for sp in spans or ():
        a, b = int(sp[0]), int(sp[1])
        if classify(text, index, a, b, function_words) == UNINFORMATIVE:
            continue
        if token:
            seg = text[a:b]
            at = seg.casefold().find(token.casefold())
            if at < 0 or not seg[at:at + 1].isupper():
                continue
        elif not next((c for c in text[a:b] if c.isalpha()), "").isupper():
            continue
        return True
    return False
