"""SpanBounds (B3): span birth and completion as one bounded normaliser.

Span edges are SurfaceIndex token edges. :meth:`SpanBounds.birth` snaps a detector span inward to whole tokens.
:meth:`SpanBounds.complete` extends a span to the RIGHT, token by token, and only through DECLARED designators: the
ones the caller passes, i.e. the type's own ``ontology.<T>.span_completion`` designators (F3: core
reads no pack block of its own; a mark such as a brand symbol is never an engine default). A comma is taken only
right before a designator; a connective only inside a declared designator form ("& Co"). A token is never taken
because it is capitalised, and no type is consulted. Extension stops at:

* a hard boundary (``index.HARD_CLASSES``) or a sentence boundary — ``boundary:<class>``;
* a token inside another entity's span — ``sibling_entity``;
* a token that is no designator — ``designator_end``;
* a caller-declared refused suffix — ``refused_suffix``;
* ``max_added_tokens`` tokens ADDED past the born span (the bundle's ``safety.max_extension_tokens``, v1's budget;
  F1) — ``max_tokens``, also a ``record_cap``.

A designator's own period that ends the sentence is not taken (F2): the span ends before it. Every
cut carries one reason; the caller ledgers it. No declared designator means nothing extends: the span is returned
as born (rule off).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable, Mapping, Optional, Sequence, Tuple, Union

from kgspin_core.surface.folds import abbreviations, fold
from kgspin_core.surface.index import HARD_CLASSES, BoundaryClass, SurfaceIndex
from kgspin_core.surface.refusal import record_cap

BOUNDARY = "boundary:"
SIBLING_ENTITY = "sibling_entity"
DESIGNATOR_END = "designator_end"
MAX_TOKENS = "max_tokens"
REFUSED_SUFFIX = "refused_suffix"
EMPTY_AFTER_SNAP = "empty_after_snap"
#: No occurrence to walk from — the v2 spelling of v1's ``_span_completion.STOP_NOT_IN_SOURCE``
#: (the lever seam forbids this package importing it; a test pins the two equal)
NOT_IN_SOURCE = "not_in_source"
#: Occurrences of the surface complete differently — the surface is kept (v1's
#: ``_span_completion.STOP_AMBIGUOUS``; a test pins the two equal)
AMBIGUOUS = "ambiguous"
CUT_REASONS = (SIBLING_ENTITY, DESIGNATOR_END, MAX_TOKENS, REFUSED_SUFFIX)

#: v1's ``_span_completion.DEFAULT_MAX_EXTENSION_TOKENS`` (a test pins the two equal)
DEFAULT_MAX_ADDED_TOKENS = 4
_STOP_CLASSES = HARD_CLASSES | {BoundaryClass.SENTENCE}


@dataclass(frozen=True)
class Span:
    """Tokens ``first..last`` (inclusive) of the index, and their document offsets."""

    first: int
    last: int
    start: int
    end: int


@dataclass(frozen=True)
class Cut:
    reason: str
    at: Optional[int] = None


@dataclass(frozen=True)
class Refusal:
    reason: str
    start: int
    end: int


@dataclass(frozen=True)
class BoundsPolicy:
    #: tokens the walk may ADD past the born span (``safety.max_extension_tokens``)
    max_added_tokens: int = DEFAULT_MAX_ADDED_TOKENS
    #: the designators from the bundle (``ontology.<T>.span_completion``), as written
    designators: Tuple[str, ...] = ()
    #: suffixes the caller refuses to extend over (empty default)
    refused_suffixes: Tuple[str, ...] = ()
    #: ``span_completion.stop_before_types``: a sibling claim of one of these types stops the walk wherever it starts
    #: (the v1 walk's typed arm, ``_span_completion._claiming``); empty default = the type-free arm only
    stop_before_types: Tuple[str, ...] = field(default_factory=tuple)


def _key(text: str, abbrev: frozenset) -> str:
    return fold("norm", text, abbrev=abbrev).rstrip(".")


@lru_cache(maxsize=64)
def _forms(values: Tuple[Any, ...], abbrev: frozenset) -> frozenset:
    """Declared forms as token-key tuples (a multi-word designator matches as a run). Read once per declaration: a
    pack declares thousands of legal forms, and every surface of every pair a sentence forms is completed."""
    out = set()
    for v in values:
        if isinstance(v, str) and v.strip():
            toks = tuple(_key(t, abbrev) for t in v.split() if _key(t, abbrev))
            if toks:
                out.add(toks)
    return frozenset(out)


class SpanBounds:
    def __init__(self, index: SurfaceIndex, pack: Optional[Mapping[str, Any]],
                 policy: Optional[BoundsPolicy] = None):
        self.index = index
        self.policy = policy or BoundsPolicy()
        self._abbrev = abbreviations(pack)
        self._designators = _forms(tuple(self.policy.designators), self._abbrev)
        self._refused = _forms(tuple(self.policy.refused_suffixes), self._abbrev)
        self._keys = [_key(t.text, self._abbrev) for t in index.tokens]

    # -- birth -------------------------------------------------------------------------------------------

    def birth(self, start: int, end: int) -> Union[Span, Refusal]:
        """Snap ``[start, end)`` inward to whole SurfaceIndex tokens."""
        toks = self.index.tokens_in(start, end)
        if not toks:
            return Refusal(EMPTY_AFTER_SNAP, start, end)
        return Span(toks[0].i, toks[-1].i, toks[0].start, toks[-1].end)

    # -- completion ----------------------------------------------------------------------------------------

    def _run_at(self, i: int, forms: frozenset) -> int:
        """Length of the longest declared form starting at token ``i`` (0 if none)."""
        best = 0
        for f in forms:
            n = len(f)
            if n > best and tuple(self._keys[i:i + n]) == f:
                best = n
        return best

    def _stop_between(self, i: int, j: int) -> Optional[str]:
        for b in self.index.boundary_between(i, j):
            if b.cls in _STOP_CLASSES:
                return BOUNDARY + b.cls.value
        return None

    def complete(self, span: Span, siblings: Sequence[Sequence[Any]] = (),
                 designators: Optional[Iterable[str]] = None) -> Tuple[Span, Cut]:
        """Extend ``span`` right through declared designators. ``siblings``: other entities' ``(start, end[, type])``
        claims; ``designators``: extra declared forms for this call (e.g. the type's ``span_completion``).

        A sibling claim stops the walk as the v1 walk's does (``_span_completion._claiming``): when it OPENS
        at the next token, after the span's own start, or, for a ``stop_before_types`` type, wherever it covers the
        token. A claim that starts at or before the span (the span's own containing name) is not a sibling.
        A comma is crossed only right before a designator, as in v1 ("Company X, Inc."). A piece of a
        hyphen-joined word is never a designator: the walk stops before it, but only when the piece after
        the hyphen starts with a lowercase letter (``_hyphen_piece``). A connective is taken only
        inside a declared form, and a designator's sentence-final period never (F2)."""
        forms = self._designators | (_forms(tuple(designators), self._abbrev) if designators else frozenset())
        sib = [(int(s[0]), int(s[1]), s[2] if len(s) > 2 else None) for s in siblings]
        typed = frozenset(self.policy.stop_before_types)
        toks = self.index.tokens
        last = span.last
        while True:
            nxt = last + 1
            if nxt >= len(toks):
                return self._done(span, last), Cut(DESIGNATOR_END, None)
            stop = self._stop_between(last, nxt)
            if stop:
                return self._done(span, last), Cut(stop, toks[nxt].start)
            tok = toks[nxt]
            if any((span.start < a and tok.start <= a < tok.end) or (t in typed and a < tok.end and tok.start < b)
                   for a, b, t in sib):
                return self._done(span, last), Cut(SIBLING_ENTITY, tok.start)
            if self._run_at(nxt, self._refused):
                return self._done(span, last), Cut(REFUSED_SUFFIX, toks[nxt].start)
            if self._hyphen_piece(nxt):
                return self._done(span, last), Cut(DESIGNATOR_END, toks[nxt].start)
            take = self._run_at(nxt, forms)
            if not take and tok.text == "," and nxt + 1 < len(toks) \
                    and not self._stop_between(nxt, nxt + 1) and self._run_at(nxt + 1, forms):
                # the one comma the v1 walk crosses: a comma right before a designator ("Kestrow Industries, Inc.")
                take = 1 + self._run_at(nxt + 1, forms)
            if not take:
                return self._done(span, last), Cut(DESIGNATOR_END, toks[nxt].start)
            inner = next((k for k in range(nxt, nxt + take - 1) if self._stop_between(k, k + 1)), None)
            if inner is not None:              # a declared run never crosses a boundary either
                return self._done(span, last), Cut(self._stop_between(inner, inner + 1),
                                                         toks[inner + 1].start)
            new_last = nxt + take - 1
            if new_last - span.last > self.policy.max_added_tokens:
                record_cap("surface.bounds.complete", limit=self.policy.max_added_tokens,
                           observed=new_last - span.last, unit="tokens")
                return self._done(span, last), Cut(MAX_TOKENS, toks[nxt].start)
            last = new_last

    def _hyphen_piece(self, i: int) -> bool:
        """A piece of a hyphen-joined WORD: token ``i`` touches a ``-`` token with no space between (split by the
        index, ``split == "hyphen"``, or already by the parser: "co-founded" is ``co`` ``-`` ``founded``) AND the
        piece after that hyphen starts with a lowercase letter ("co-founded", "co-led"). A piece after the hyphen
        that is or starts with a digit or a capital is part of a name and never cuts the walk ("GPT-4", "LLaMA-2",
        "Brand™-7", "NSF-DOE")."""
        toks = self.index.tokens
        n = len(toks)

        def joined(a: int, b: int) -> bool:
            return 0 <= a and b < n and toks[a].end == toks[b].start

        if toks[i].text == "-":
            after = i + 1 if joined(i, i + 1) else None
        elif joined(i, i + 1) and toks[i + 1].text == "-":
            after = i + 2 if joined(i + 1, i + 2) else None
        elif joined(i - 1, i) and toks[i - 1].text == "-":
            after = i
        else:
            return False
        return after is not None and toks[after].text[:1].islower()

    def _done(self, born: Span, last: int) -> Span:
        """The completed span ``born.first..last``. When the walk added the last token and that token is a designator
        whose own period also ends the sentence (no token after it, or a sentence or hard boundary before the next),
        the span ends before the period: the period is the sentence's, not the name's (F2)."""
        span = self._span(born.first, last)
        tok = self.index.tokens[last]
        if last > born.last and len(tok.text) > 1 and tok.text.endswith(".") and \
                (last + 1 >= len(self.index.tokens) or self._stop_between(last, last + 1)):
            return Span(span.first, span.last, span.start, span.end - 1)
        return span

    def _span(self, first: int, last: int) -> Span:
        t = self.index.tokens
        return Span(first, last, t[first].start, t[last].end)

    def surface(self, span: Span) -> str:
        """The written form of ``span`` (raw layout text)."""
        return self.index.text[span.start:span.end]
