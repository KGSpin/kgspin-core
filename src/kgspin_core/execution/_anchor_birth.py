"""ANCHOR BIRTH: a declared anchor entry births a candidate from the capitalised run beside it.

A name only an anchor token marks (``Glasp Inc``) must still be detected, and the rule belongs to the anchor
fields. So this is a property of an `anchors` entry
(`use: assert`), never a mark or suffix rule: core holds no glyph and no legal form. The bundle or pack declares the
tokens; `birth: true` lets an occurrence of one that NO candidate covers birth a
candidate.

THE RUN — orthography only:

* the side is the entry's own `position`: `trailing` (the anchor ends the name) reads the run BEFORE the anchor,
  `leading` (the anchor opens the name) the run AFTER it;
* the anchor joins the run with no gap (a glyph written onto the name: ``Zynq®``) or one space (``Glasp Inc``);
* the run is tokens separated by single spaces, each starting with an upper-case letter, at most
  ``birth_max_tokens``; it stops at anything else: a lower-case word, punctuation glued to a token's outer edge
  (a comma before ``Inc`` breaks the run), a line break or a wider gap;
* THE GUARD (the positional rules, no key): the run's first token must be written CAPITALISED mid-sentence —
  never a sentence start, a line start (heading, cell, list row) or a Title-Case line.

The function below is pure: text in, proposed runs out. ``evidence_anchors`` decides coverage, scope (only the
sentences the flow reads; a skipped region is blank in them) and typing (the type whose list carries the entry).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Collection, Iterator, List, Optional, Tuple

from kgspin_core.execution._positional_case import CAPITALISED, SentenceIndex, classify

__all__ = ["DEFAULT_MAX_TOKENS", "BirthRun", "anchor_occurrences", "birth_run"]

#: the schema default of `birth_max_tokens` (6.3.37)
DEFAULT_MAX_TOKENS = 4

_TRAIL_PUNCT = ",;:)]}\"'”’"
_LEAD_PUNCT = "([{\"'“‘"


@dataclass(frozen=True)
class BirthRun:
    """One proposed birth: the run's span, the anchor's span and the guard's verdict."""
    run: Tuple[int, int]
    anchor: Tuple[int, int]
    tokens: int
    guard: str          # the run's first token's occurrence class (CAPITALISED births)
    cut: bool = False   # the run went on past `max_tokens` and was cut there


def anchor_occurrences(text: str, token: str, *, case_sensitive: bool) -> Iterator[Tuple[int, int]]:
    """Where ``token`` is written in ``text``: never inside a word on either side, so ``Inc`` does not match in
    ``Incident`` and ``Co`` not in ``Corp`` or ``Co-op`` (a hyphen joins a word). A trailing period written after a word token (``Inc.``) is not part
    of the match."""
    if not token:
        return
    lead = r"(?<![A-Za-z0-9\-])" if token[0].isalnum() else ""
    tail = r"(?![A-Za-z0-9\-])" if token[-1].isalnum() else ""
    rx = re.compile(lead + re.escape(token) + tail, 0 if case_sensitive else re.IGNORECASE)
    for m in rx.finditer(text):
        yield m.start(), m.end()


def _is_name_token(tok: str) -> bool:
    return bool(tok) and tok[0].isupper()


def birth_run(text: str, index: SentenceIndex, anchor: Tuple[int, int], *, position: str,
              max_tokens: int, function_words: Collection[str], floor: int = 0,
              ceiling: Optional[int] = None) -> Optional[BirthRun]:
    """The capitalised run beside ``anchor`` on the side ``position`` names, or None.

    ``floor`` / ``ceiling`` bound the scan to the sentence being read. The run is returned whatever its guard
    class; the caller births only a CAPITALISED one and ledgers the rest."""
    ceiling = len(text) if ceiling is None else ceiling
    a, b = anchor
    limit = max_tokens
    max_tokens = limit + 1              # read one token past the bound, to know whether the bound cut the run
    toks: List[Tuple[int, int]] = []
    if position == "trailing":
        k = a
        if k > floor and text[k - 1] == " ":
            k -= 1
        if k == floor or text[k - 1].isspace():
            return None
        while len(toks) < max_tokens:
            end = k
            s = end
            while s > floor and not text[s - 1].isspace():
                s -= 1
            tok = text[s:end]
            if not tok or tok[-1] in _TRAIL_PUNCT or not _is_name_token(tok.lstrip(_LEAD_PUNCT)):
                break
            if tok[0] in _LEAD_PUNCT:          # "(Acme" opens the run here and stops it
                toks.append((s + 1, end))
                break
            toks.append((s, end))
            if s - 1 <= floor or text[s - 1] != " " or text[s - 2].isspace():
                break
            k = s - 1
        toks.reverse()
    elif position == "leading":
        k = b
        if k < ceiling and text[k] == " ":
            k += 1
        if k >= ceiling or text[k].isspace():
            return None
        while len(toks) < max_tokens:
            s = k
            e = s
            while e < ceiling and not text[e].isspace():
                e += 1
            tok = text[s:e].rstrip(".")
            if not tok or tok[0] in _LEAD_PUNCT or not _is_name_token(tok):
                break
            if tok[-1] in _TRAIL_PUNCT:        # "Acme," closes the run here
                toks.append((s, s + len(tok) - 1))
                break
            toks.append((s, s + len(tok)))
            if e + 1 >= ceiling or text[e] != " " or text[e + 1].isspace() or len(tok) != e - s:
                break
            k = e + 1
    else:
        return None
    if not toks:
        return None
    cut = len(toks) > limit
    if cut:                             # keep the `limit` tokens nearest the anchor
        toks = toks[1:] if position == "trailing" else toks[:-1]
    run = (toks[0][0], toks[-1][1])
    first = toks[0]
    guard = classify(text, index, first[0], first[1], frozenset(w.casefold() for w in function_words))
    return BirthRun(run=run, anchor=(a, b), tokens=len(toks), guard=guard, cut=cut)


def births(run: Optional[BirthRun]) -> bool:
    """Does this run birth? Only when the guard reads its first token CAPITALISED mid-sentence."""
    return run is not None and run.guard == CAPITALISED
