"""BUG-979: a declared self-reference honours ``case: sensitive``.

The readers of ``protagonist.self_reference`` search running text that they case-fold first
(``self_re.search(text.lower())``), so a token declared ``case: sensitive`` ("the Company", the defined
term) could never be told from "the company". This module is the one construction the readers share
when an artifact declares a sensitive token:

* INSENSITIVE tokens (the default) keep today's reading exactly: one word-bounded alternation over
  the case-folded text.
* SENSITIVE tokens match only as written, in the WRITTEN text the caller passes beside the folded
  one. Offsets are the written text's, which index the folded text whenever folding kept its length;
  where it did not (rare Unicode), a sensitive token is not matched there, because its offsets would
  not index the text the caller reads.

An artifact that declares no sensitive token gets the plain compiled pattern it always got, so every
reader is byte-identical to before. The helpers below take either form.
"""
from __future__ import annotations

import re
from typing import Any, Iterator, List, Optional, Sequence, Tuple


def _alternation(tokens: Sequence[str]) -> str:
    return r"(?<!\w)(?:" + "|".join(re.escape(t) for t in tokens) + r")(?!\w)"


class _Hit:
    """A match over the FOLDED text at the offsets one of the two patterns found."""

    __slots__ = ("_low", "_a", "_b")

    def __init__(self, low: str, a: int, b: int) -> None:
        self._low, self._a, self._b = low, a, b

    def start(self) -> int:
        return self._a

    def end(self) -> int:
        return self._b

    def span(self) -> Tuple[int, int]:
        return (self._a, self._b)

    def group(self, *_: Any) -> str:
        return self._low[self._a:self._b]


class SelfReferenceRe:
    """Insensitive tokens over the folded text, sensitive tokens over the written text."""

    def __init__(self, folded: Sequence[str], sensitive: Sequence[str]) -> None:
        self.folded = re.compile(_alternation(folded)) if folded else None
        self.exact = re.compile(_alternation(sensitive))
        #: The insensitive alternation, for a caller that re-reads it case-insensitively.
        self.pattern = self.folded.pattern if self.folded is not None else r"(?!x)x"

    def _spans(self, low: str, written: Optional[str]) -> List[Tuple[int, int]]:
        hits = [m.span() for m in self.folded.finditer(low)] if self.folded is not None else []
        if written is not None and len(written) == len(low):
            hits += [m.span() for m in self.exact.finditer(written)]
        hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
        out: List[Tuple[int, int]] = []
        for a, b in hits:                     # leftmost, then longest — an alternation's own order
            if b > a and (not out or a >= out[-1][1]):
                out.append((a, b))
        return out

    def finditer(self, low: str, written: Optional[str] = None) -> Iterator[_Hit]:
        return iter([_Hit(low, a, b) for a, b in self._spans(low, written)])

    def search(self, low: str, written: Optional[str] = None) -> Optional[_Hit]:
        spans = self._spans(low, written)
        return _Hit(low, *spans[0]) if spans else None

    def fullmatch(self, low: str, written: Optional[str] = None) -> Optional[_Hit]:
        if self.folded is not None and self.folded.fullmatch(low):
            return _Hit(low, 0, len(low))
        if written is not None and len(written) == len(low) and self.exact.fullmatch(written):
            return _Hit(low, 0, len(low))
        return None

    def finditer_written(self, written: str) -> Iterator[Any]:
        """Over the WRITTEN text alone (offsets index it): insensitive tokens case-insensitively."""
        spans: List[Tuple[int, int]] = []
        if self.folded is not None:
            spans += [m.span() for m in re.compile(self.folded.pattern, re.IGNORECASE).finditer(written)]
        spans += [m.span() for m in self.exact.finditer(written)]
        spans.sort(key=lambda h: (h[0], -(h[1] - h[0])))
        out: List[Tuple[int, int]] = []
        for a, b in spans:
            if b > a and (not out or a >= out[-1][1]):
                out.append((a, b))
        return iter([_Hit(written, a, b) for a, b in out])


def build(tokens: Sequence[str], sensitive: Sequence[str]) -> Any:
    """The readers' one construction: a plain pattern when nothing is sensitive (today's), else the pair."""
    sens = sorted({str(t).strip() for t in sensitive if str(t).strip()}, key=len, reverse=True)
    sens_low = {t.lower() for t in sens}
    folded = sorted({str(x).strip().lower() for x in tokens if str(x).strip() and str(x).strip().lower() not in sens_low},
                    key=len, reverse=True)
    if not sens:
        return re.compile(_alternation(folded)) if folded else None
    return SelfReferenceRe(folded, sens)


def search(self_re: Any, low: str, written: str) -> Any:
    return self_re.search(low, written) if isinstance(self_re, SelfReferenceRe) else self_re.search(low)


def finditer(self_re: Any, low: str, written: str) -> Iterator[Any]:
    return self_re.finditer(low, written) if isinstance(self_re, SelfReferenceRe) else self_re.finditer(low)


def fullmatch(self_re: Any, low: str, written: str) -> Any:
    return self_re.fullmatch(low, written) if isinstance(self_re, SelfReferenceRe) else self_re.fullmatch(low)


def written_agrees(surface: str, token: str) -> bool:
    """Whether ``surface`` carries ``token`` AS WRITTEN: the token's letters and digits, case kept, run inside the
    surface's letters and digits. A caller that already matched the two by a FOLDED key (``_self_ref_key``,
    ``_normalize``) asks this for a ``case: sensitive`` token; it is what the folded comparison cannot say."""
    t = "".join(c for c in str(token) if c.isalnum())
    return bool(t) and t in "".join(c for c in str(surface) if c.isalnum())


def declared_test(tokens: Sequence[str], sensitive: Sequence[str], norm: Any) -> Any:
    """``surface -> bool``: whether a surface IS a declared self-reference under ``norm`` (the caller's key
    function). Insensitive tokens compare by ``norm`` alone, as before; a sensitive token also needs
    :func:`written_agrees`. With no sensitive token this is exactly ``norm(surface) in {norm(t)}``."""
    sens = {str(t).strip() for t in sensitive if str(t).strip()}
    sens_low = {t.lower() for t in sens}
    loose = {norm(t) for t in tokens if str(t).strip() and str(t).strip().lower() not in sens_low}
    strict: dict = {}
    for t in sens:
        strict.setdefault(norm(t), []).append(t)
    loose.discard("")
    strict.pop("", None)

    def test(surface: str) -> bool:
        k = norm(surface)
        if k in loose:
            return True
        return any(written_agrees(surface, t) for t in strict.get(k, ()))
    return test


class _WrittenFinder:
    """``finditer(written)`` over the written text alone, for a birth sweep that searches it case-insensitively."""

    def __init__(self, r: "SelfReferenceRe") -> None:
        self._r = r

    def finditer(self, written: str) -> Iterator[Any]:
        return self._r.finditer_written(written)


def written_finder(tokens: Sequence[str], sensitive: Sequence[str]) -> Optional[_WrittenFinder]:
    """The birth sweeps' finder when a sensitive token is declared (insensitive tokens case-insensitively,
    sensitive ones as written); ``None`` when none is, and the caller keeps its own pattern unchanged."""
    r = build(tokens, sensitive)
    return _WrittenFinder(r) if isinstance(r, SelfReferenceRe) else None
