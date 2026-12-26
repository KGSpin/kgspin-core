"""Which readings a contradictor speaks against, read from the parse.

A relationship's ``contradictors`` are words that speak against it ("certain assets" against a purchase). One in the
sentence is not enough: a sentence can state several things. Join a reading's two names, and the word it rests on, by
the parse (:func:`chain`). A contradictor counts against the reading where it is a word of that chain, or hangs on one
that is not a name:

* "Orvik Corporation acquired certain assets of Pellam Corporation": "assets" joins the two names;
* "... acquired Harvell Corporation, though only certain assets changed hands": it hangs on "acquired".

It does not count where it says something else:

* of a name: "Pellam Corporation, a neighbour, sells the Marrow Engine", or "our neighbour Pellam Corporation sells
  ...", where the word and the name are one thing said twice;
* of what the reading only stands inside: in "Pellam Corporation reports noise by our products, including the
  Quellor Suite", "noise" joins Pellam to the suite, and stands above "our products, including the Quellor Suite";
* in a statement joined on by "and": "Orvik Corporation sells the Quellor Suite and argues with Pellam Corporation".

A reading that rests on several words is read with the one that frees it: one such word is enough, as for a licence.
"""

from __future__ import annotations

import re
from typing import Any, List, NamedTuple, Optional, Sequence, Set, Tuple

Span = Tuple[int, int]


class Found(NamedTuple):
    """A declared contradictor and where the text writes it."""

    token: str
    at: Span


def _dep(group: str) -> Any:
    from kgspin_core.surface.parser_facts import active
    return active(reader="flow._contradictors").dep[group]


def written(text: str, tokens: Sequence[str]) -> List[Found]:
    """Every declared token standing word-bounded in ``text`` (case-insensitive), in the declared order."""
    return [Found(tok, m.span()) for tok in tokens if tok.strip()
            for m in re.finditer(r"(?<!\w)" + re.escape(tok.strip()) + r"(?!\w)", text, re.IGNORECASE)]


def _joined_statement(token: Any) -> bool:
    """Is it the verb of a statement joined by "and" to the one before it?"""
    return token.dep_ in _dep("conjunct") and token.pos_ in _dep("verb_tags") | _dep("auxiliary_tags")


def _within(doc: Any, span: Sequence[int]) -> List[Any]:
    return [t for t in doc if span[0] <= t.idx < span[1]]


def _top(tokens: Sequence[Any]) -> Any:
    """The word of a stretch the others hang on."""
    inside = {t.i for t in tokens}
    return next(t for t in tokens if t.head.i == t.i or t.head.i not in inside)


def _up(token: Any) -> List[Any]:
    out = [token]
    while out[-1].head.i != out[-1].i:
        out.append(out[-1].head)
    return out


def chain(doc: Any, parts: Sequence[Sequence[int]]) -> Optional[Set[int]]:
    """The words that join ``parts`` (spans of the text) in the parse, the parts among them; None where fewer than two
    of them stand in it, or nothing joins them. A verb that only lends its subject to the statement joined to it is no
    word of that statement's chain."""
    tops = [_top(held) for held in (_within(doc, p) for p in parts) if held]
    if len(tops) < 2:
        return None
    ups = [_up(t) for t in tops]
    common = set.intersection(*({t.i for t in up} for up in ups))
    if not common:
        return None
    words: Set[int] = set()
    lent: Set[int] = set()
    for up in ups:
        for below, t in zip([None, *up], up):
            words.add(t.i)
            if below is not None and _joined_statement(below):
                lent.add(t.i)
            if t.i in common:
                break
    return words - (lent - {t.i for t in tops})


def _named(doc: Any, names: Sequence[Sequence[int]]) -> Set[int]:
    """The words of the names, and the word a name stands in apposition to."""
    out: Set[int] = set()
    for held in (_within(doc, n) for n in names):
        out |= {t.i for t in held}
        if held and _top(held).dep_ in _dep("apposition"):
            out.add(_top(held).head.i)
    return out


def _hangs_on(doc: Any, at: Span, words: Set[int], names: Set[int]) -> bool:
    """Is the contradictor a word of the chain, or does what it hangs on lead to one that is not a name?"""
    own = _within(doc, at)
    if not own or {t.i for t in own} <= names:
        return False
    if any(t.i in words - names for t in own):
        return True
    for t in _up(_top(own)):
        if t.i in words | names:
            return t.i not in names
        if _joined_statement(t):
            return False
    return False


def against(doc: Any, text: str, tokens: Sequence[str], names: Sequence[Sequence[int]], words: Sequence[Sequence[int]]
            ) -> Optional[Found]:
    """The first contradictor in ``text`` that counts against a reading of ``names`` resting on ``words`` (spans of the
    text), or None. With no parse, or no chain to read, every contradictor in the text counts."""
    here = written(text, tokens)
    if not here or doc is None:
        return here[0] if here else None
    held = _named(doc, names)
    first: Optional[Found] = None
    for rests_on in [[w] for w in words] or [[]]:
        joined = chain(doc, [*names, *rests_on])
        speaks = next((c for c in here if joined is None or _hangs_on(doc, c.at, joined, held)), None)
        if speaks is None:
            return None
        first = first or speaks
    return first


__all__: Sequence[str] = ("Found", "against", "chain", "written")
