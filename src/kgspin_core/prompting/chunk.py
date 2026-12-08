"""ONE chunker for prompt windows: paragraph, then line, then sentence.

The tuning harness's ``_macro_chunk`` behaviour, with size and overlap as settings and one
difference that matters to the engine: every window is an EXACT substring of the
document (``text[start:end]``), so a surface found in a window has a document
offset that points at it. (The sentence-joining chunker the deterministic spine
uses re-joins sentences with one space and stays untouched: it is
that spine's, and its 10-K floor is byte-equal before and after this module.)

Units, coarsest first:

1. paragraphs — runs separated by a blank line;
2. a paragraph longer than a window is split on single newlines (a text of
   record that uses no blank lines, as some filings do);
3. a line still longer is split on sentence ends (``.``, ``!``, ``?`` then
   whitespace);
4. a sentence still longer is cut hard at the window size.

Windows are packed from whole units. The document's length decides how many
windows there are (``ceil(len / max_chars)``) and each closes near an equal
share, never past ``max_chars``. ``overlap`` carries the previous window's
trailing whole units whose span fits in it; a unit larger than the overlap is
never carried, so a window always advances.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Tuple

from kgspin_core.prompting.slots import PromptRefused

__all__ = ["Window", "chunk_windows"]

_PARAGRAPH = re.compile(r"\n[ \t\r\f\v]*\n\s*")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class Window:
    index: int
    start: int
    end: int
    text: str

    @property
    def id(self) -> str:
        return f"window-{self.index}"


def _split(text: str, a: int, b: int, pattern: re.Pattern) -> List[Tuple[int, int]]:
    """Non-blank spans of ``text[a:b]`` separated by ``pattern``."""
    out, at = [], a
    for m in pattern.finditer(text, a, b):
        if m.start() > at and text[at:m.start()].strip():
            out.append(_trim(text, at, m.start()))
        at = m.end()
    if b > at and text[at:b].strip():
        out.append(_trim(text, at, b))
    return out


def _trim(text: str, a: int, b: int) -> Tuple[int, int]:
    while a < b and text[a].isspace():
        a += 1
    while b > a and text[b - 1].isspace():
        b -= 1
    return a, b


def _units(text: str, max_chars: int) -> List[Tuple[int, int]]:
    units: List[Tuple[int, int]] = []
    for a, b in _split(text, 0, len(text), _PARAGRAPH):
        if b - a <= max_chars:
            units.append((a, b)); continue
        for la, lb in _split(text, a, b, re.compile(r"\n")):
            if lb - la <= max_chars:
                units.append((la, lb)); continue
            for sa, sb in _split(text, la, lb, _SENTENCE_END):
                while sb - sa > max_chars:
                    units.append((sa, sa + max_chars)); sa += max_chars
                if sb > sa:
                    units.append((sa, sb))
    return units


def chunk_windows(text: str, *, max_chars: int, overlap: int) -> List[Window]:
    if max_chars < 1 or overlap < 0:
        raise PromptRefused(f"chunker settings must be max_chars >= 1 and overlap >= 0 "
                            f"(got {max_chars}, {overlap})")
    units = _units(text, max_chars)
    if not units:
        return []
    total = units[-1][1] - units[0][0]
    target = total / max(1, math.ceil(total / max_chars))
    windows: List[Tuple[int, int]] = []
    cur: List[Tuple[int, int]] = []
    for unit in units:
        if cur and unit[1] - cur[0][0] > max_chars:
            windows.append((cur[0][0], cur[-1][1]))
            carried: List[Tuple[int, int]] = []
            for prev in reversed(cur):
                span = cur[-1][1] - prev[0]
                if span > overlap or len(carried) + 1 == len(cur) or unit[1] - prev[0] > max_chars:
                    break
                carried.insert(0, prev)
            cur = carried
        cur.append(unit)
        if cur[-1][1] - cur[0][0] >= target:
            windows.append((cur[0][0], cur[-1][1]))
            carried = []
            for prev in reversed(cur):
                if cur[-1][1] - prev[0] > overlap or len(carried) + 1 == len(cur):
                    break
                carried.insert(0, prev)
            cur = carried
    if cur and (not windows or cur[-1][1] > windows[-1][1]):
        windows.append((cur[0][0], cur[-1][1]))
    return [Window(index=i, start=a, end=b, text=text[a:b]) for i, (a, b) in enumerate(windows)]
