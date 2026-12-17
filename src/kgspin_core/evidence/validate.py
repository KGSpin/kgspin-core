"""The deterministic post-extract evidence validator.

A model-backed extraction
asserts WHERE its relation is stated — a verbatim quote, character positions
into the text it was given, or both. This module checks that assertion against
the prepared text with pure string work and returns a verdict:

* ``verified`` / ``located`` — the asserted evidence was found in the prepared
  text, and BOTH endpoint surfaces occur inside the sentence that holds it;
* ``unverified`` with a reason otherwise — the edge is KEPT by the caller; the
  verdict is what makes it honest.

``verified`` means text containment, never truth: it says nothing about whether
the sentence supports the predicate.

Mechanics:

* both sides are NFC-normalised and whitespace-collapsed (every run of Unicode
  whitespace becomes one ASCII space); case is preserved;
* a quote is matched with plain ``str.find``; an endpoint surface or a cue is
  matched as a whole word by the shared rule, ``_word_edges.search_whole``
  ("Intel" does not stand in "Intelligent"), the same rule the evidence
  surface offsets use. A cue the bundle declares with ``stem`` is found by the
  engine's own stem rule (``_word_edges.search_stem``): where it begins a word,
  as written ("product" in "products") or, ending in a vowel, without it
  ("include" in "including"); its span is the whole word it begins, the span
  the deterministic provenance reports too. The only pattern
  built from model output is that rule's: the escaped text between its own
  word-edge assertions;
* normalisation builds a piecewise-linear offset projection, so a normalised
  offset maps back to the RAW prepared text in ``O(log pieces)`` and the whole
  projection is built in one linear pass;
* positions are integers checked against the prepared window's length; a
  digest the caller expected is checked against the text's own digest;
* nothing is truncated or repaired: a quote that does not occur verbatim after
  normalisation is ``quote_not_found``.

The engine ships NO cue vocabulary. ``cues`` arrive from the caller's bundle and
default to empty; with none, ``cue_span`` is always ``None``. A cue is a
spelling or a ``(spelling, stem)`` pair; a plain spelling is not stemmed.
"""

from __future__ import annotations

import bisect
import hashlib
import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.execution._word_edges import search_stem, search_whole
from kgspin_core.nlp.segmentation import segment_sentences

#: Bumped when the mechanics change in a way that can move a verdict. "2": endpoint surfaces and cues are matched
#: as whole words (a cue declared with ``stem`` at its left word edge only). "3": a cue declared with ``stem`` is
#: found by the engine's cue matcher's stem rule (its final vowel may drop: "include" in "including") and its span
#: is the whole word it begins.
VALIDATOR_VERSION = "3"

VERIFIED = "verified"
UNVERIFIED = "unverified"
EVIDENCE_STATUSES = (VERIFIED, UNVERIFIED)

LOCATED = "located"
QUOTE_NOT_FOUND = "quote_not_found"
SURFACE_MISSING = "surface_missing"
POSITION_OUT_OF_BOUNDS = "position_out_of_bounds"
NO_EVIDENCE_RETURNED = "no_evidence_returned"
AMBIGUOUS = "ambiguous"
DIGEST_MISMATCH = "digest_mismatch"
#: Every reason a verdict can carry. ``located`` is the only ``verified`` one.
REASONS = (LOCATED, QUOTE_NOT_FOUND, SURFACE_MISSING, POSITION_OUT_OF_BOUNDS,
           NO_EVIDENCE_RETURNED, AMBIGUOUS, DIGEST_MISMATCH)

#: How the evidence was placed.
METHOD_QUOTE = "quote"
METHOD_POSITIONS = "positions"
METHOD_BOTH = "positions+quote"
METHOD_NONE = "none"

_DIGEST_PREFIX = "sha256:"
#: The module's own whitespace pattern (``\s`` is Unicode-aware on ``str``:
#: U+00A0, U+3000 and the other separators collapse with ASCII space).
_WS_RUN = re.compile(r"\s+")

Span = Tuple[int, int]


def text_digest(text: str) -> str:
    """``sha256:<hex>`` of the text's UTF-8 bytes."""
    return _DIGEST_PREFIX + hashlib.sha256((text or "").encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Normalisation with an offset projection
# ---------------------------------------------------------------------------


class _Projection:
    """Normalised offsets -> raw offsets, as a sorted list of pieces.

    A piece is ``(norm_start, norm_end, raw_start, raw_end, affine)``. An affine
    piece maps character for character (``raw = raw_start + (k - norm_start)``);
    a non-affine piece (a collapsed whitespace run, a recomposed cluster) maps
    every offset inside it to its whole raw extent. Built in one pass; a lookup
    is one bisect.
    """

    __slots__ = ("_starts", "_pieces")

    def __init__(self, pieces: List[Tuple[int, int, int, int, bool]]) -> None:
        self._pieces = pieces
        self._starts = [p[0] for p in pieces]

    def _piece(self, k: int) -> Tuple[int, int, int, int, bool]:
        i = bisect.bisect_right(self._starts, k) - 1
        return self._pieces[max(i, 0)]

    def start(self, k: int) -> int:
        """Raw offset of normalised start offset ``k``."""
        if not self._pieces:
            return 0
        ns, ne, rs, re_, affine = self._piece(k)
        if k >= ne:  # the end of the text
            return re_
        return rs + (k - ns) if affine else rs

    def end(self, k: int) -> int:
        """Raw offset of normalised EXCLUSIVE end offset ``k``."""
        if not self._pieces or k <= 0:
            return self.start(0) if self._pieces else 0
        ns, ne, rs, re_, affine = self._piece(k - 1)
        return rs + (k - ns) if affine else re_


def _append(pieces: List[Tuple[int, int, int, int, bool]], ns: int, ne: int, rs: int, re_: int,
            affine: bool) -> None:
    """Append a piece, coalescing contiguous affine runs."""
    if ne <= ns:
        return
    if affine and pieces:
        pns, pne, prs, pre, paffine = pieces[-1]
        if paffine and pne == ns and pre == rs:
            pieces[-1] = (pns, ne, prs, re_, True)
            return
    pieces.append((ns, ne, rs, re_, affine))


def _collapse_whitespace(raw: str) -> Tuple[str, _Projection]:
    """Every whitespace run -> one ASCII space; the projection back to ``raw``."""
    out: List[str] = []
    pieces: List[Tuple[int, int, int, int, bool]] = []
    norm = 0
    cursor = 0
    for m in _WS_RUN.finditer(raw):
        a, b = m.span()
        if a > cursor:
            out.append(raw[cursor:a])
            _append(pieces, norm, norm + (a - cursor), cursor, a, True)
            norm += a - cursor
        out.append(" ")
        _append(pieces, norm, norm + 1, a, b, b - a == 1)
        norm += 1
        cursor = b
    if cursor < len(raw):
        out.append(raw[cursor:])
        _append(pieces, norm, norm + (len(raw) - cursor), cursor, len(raw), True)
    return "".join(out), _Projection(pieces)


def _boundary_before(raw: str, i: int, j: int) -> bool:
    """May NFC treat ``raw[i:j]`` and ``raw[j]`` independently?

    True for an ASCII character (no canonical composition has an ASCII second
    member) and for a starter that does not compose with what precedes it
    (Hangul conjoining jamo and a few vowel signs are starters that do).
    """
    c = raw[j]
    if c < "\x80":
        return True
    if unicodedata.combining(c):
        return False
    head = raw[i:j]
    return unicodedata.normalize("NFC", head + c) == (
        unicodedata.normalize("NFC", head) + unicodedata.normalize("NFC", c))


def _nfc(raw: str) -> Tuple[str, Optional[_Projection]]:
    """NFC of ``raw`` and its projection, or ``(raw, None)`` when already NFC."""
    if raw.isascii() or unicodedata.is_normalized("NFC", raw):
        return raw, None
    out: List[str] = []
    pieces: List[Tuple[int, int, int, int, bool]] = []
    norm = 0
    i, n = 0, len(raw)
    while i < n:
        j = i + 1
        while j < n and not _boundary_before(raw, i, j):
            j += 1
        seg = raw[i:j]
        composed = unicodedata.normalize("NFC", seg)
        out.append(composed)
        _append(pieces, norm, norm + len(composed), i, j, composed == seg)
        norm += len(composed)
        i = j
    return "".join(out), _Projection(pieces)


class _Composed:
    """``outer`` (norm -> mid) then ``inner`` (mid -> raw)."""

    __slots__ = ("_outer", "_inner")

    def __init__(self, outer: _Projection, inner: Optional[_Projection]) -> None:
        self._outer, self._inner = outer, inner

    def start(self, k: int) -> int:
        m = self._outer.start(k)
        return self._inner.start(m) if self._inner is not None else m

    def end(self, k: int) -> int:
        m = self._outer.end(k)
        return self._inner.end(m) if self._inner is not None else m


def normalise_with_projection(raw: str) -> Tuple[str, _Composed]:
    """NFC + whitespace-collapse ``raw`` (case preserved, NOT stripped).

    Returns the normalised text and a projection with ``start(k)`` / ``end(k)``
    mapping normalised offsets back to ``raw``. Linear in ``len(raw)``.
    """
    mid, inner = _nfc(raw)
    norm, outer = _collapse_whitespace(mid)
    return norm, _Composed(outer, inner)


def normalise(value: Any) -> str:
    """The normal form a quote, surface or cue is compared in (stripped)."""
    text = unicodedata.normalize("NFC", str(value or ""))
    return _WS_RUN.sub(" ", text).strip()


# ---------------------------------------------------------------------------
# The prepared text (built once per document, windows cached)
# ---------------------------------------------------------------------------


@dataclass
class _Window:
    start: int
    raw: str
    norm: str
    proj: _Composed
    sentence_starts: List[int]
    sentences: List[Span]
    _normed_sentences: Dict[Span, Tuple[str, _Composed]] = field(default_factory=dict)
    #: (sentence span, subject, object, cues) -> the located surfaces. A quote that
    #: occurs many times inside one long sentence searches that sentence ONCE.
    _located: Dict[Tuple[Span, str, str, Tuple[Tuple[str, bool], ...]], "_Located"] = field(default_factory=dict)

    def sentence_cover(self, a: int, b: int) -> Span:
        """The window-relative span of the sentence(s) overlapping ``[a, b)``,
        or ``[a, b)`` itself when it lies between sentences."""
        k = bisect.bisect_right(self.sentence_starts, a) - 1
        lo: Optional[int] = None
        hi: Optional[int] = None
        for i in range(max(k, 0), len(self.sentences)):
            s, e = self.sentences[i]
            if s >= b:
                break
            if e > a:
                lo = s if lo is None else lo
                hi = e
        if lo is None or hi is None:
            return (a, b)
        return (min(lo, a), max(hi, b))

    def normed(self, span: Span) -> Tuple[str, _Composed]:
        got = self._normed_sentences.get(span)
        if got is None:
            got = normalise_with_projection(self.raw[span[0]:span[1]])
            self._normed_sentences[span] = got
        return got


class PreparedText:
    """The text a model was given, prepared for repeated validation.

    Build ONE per document: the digest is computed once and each window's
    normalisation and sentence split are cached, so validating every edge of a
    document is linear in the text, not in edges x text.

    ``dotless_abbreviations`` / ``dotted_abbreviations`` are the caller's
    bundle-sourced abbreviation sets for the engine's sentence splitter
    (empty = no masking); the engine supplies none.
    """

    def __init__(self, text: str, *, dotless_abbreviations: frozenset = frozenset(),
                 dotted_abbreviations: frozenset = frozenset()) -> None:
        self.text = str(text or "")
        self._digest: Optional[str] = None
        self._abbrev = (frozenset(dotless_abbreviations), frozenset(dotted_abbreviations))
        self._windows: Dict[Span, _Window] = {}

    @property
    def digest(self) -> str:
        if self._digest is None:
            self._digest = text_digest(self.text)
        return self._digest

    def window(self, span: Optional[Span] = None) -> _Window:
        start, end = (0, len(self.text)) if span is None else (int(span[0]), int(span[1]))
        start, end = max(0, start), min(len(self.text), max(start, end))
        got = self._windows.get((start, end))
        if got is None:
            raw = self.text[start:end]
            norm, proj = normalise_with_projection(raw)
            sents = [(s.start, s.end) for s in segment_sentences(
                raw, dotless_abbreviations=self._abbrev[0], dotted_abbreviations=self._abbrev[1])]
            got = _Window(start=start, raw=raw, norm=norm, proj=proj,
                          sentence_starts=[s for s, _ in sents], sentences=sents)
            self._windows[(start, end)] = got
        return got


# ---------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------


def _span_record(span: Optional[Span]) -> Optional[Dict[str, int]]:
    return None if span is None else {"char_start": int(span[0]), "char_end": int(span[1])}


@dataclass(frozen=True)
class EvidenceVerdict:
    """One edge's evidence verdict. Spans are offsets into the PREPARED TEXT
    (the whole document the window was cut from), ``None`` when unknown."""

    evidence_status: str
    reason: str
    doc_text_digest: str
    source_span: Optional[Span] = None
    quote_span: Optional[Span] = None
    subject_span: Optional[Span] = None
    object_span: Optional[Span] = None
    cue_span: Optional[Span] = None
    method: str = METHOD_NONE
    occurrences: int = 0
    positions_agree: Optional[bool] = None
    detail: str = ""

    @property
    def verified(self) -> bool:
        return self.evidence_status == VERIFIED

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evidence_status": self.evidence_status,
            "reason": self.reason,
            "doc_text_digest": self.doc_text_digest,
            "source_span": _span_record(self.source_span),
            "quote_span": _span_record(self.quote_span),
            "subject_span": _span_record(self.subject_span),
            "object_span": _span_record(self.object_span),
            "cue_span": _span_record(self.cue_span),
            "method": self.method,
            "occurrences": self.occurrences,
            "positions_agree": self.positions_agree,
            "detail": self.detail,
            "validator_version": VALIDATOR_VERSION,
        }


# ---------------------------------------------------------------------------
# The validator
# ---------------------------------------------------------------------------


def _position(value: Any) -> Optional[int]:
    """An integer offset, or None. Booleans and numeric strings are not offsets
    (nothing is repaired)."""
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _find_in(norm: str, proj: _Composed, needle: str, *, stem: bool = False) -> Optional[Span]:
    """First whole-word occurrence of a normalised ``needle`` in ``norm``
    (``search_whole``; with ``stem``, the whole word the cue begins by the engine's one stem rule,
    ``search_stem``), as RAW offsets of the text ``proj`` projects to. An empty needle occurs nowhere."""
    m = search_stem(norm, needle) if stem else search_whole(norm, needle)
    if m is None:
        return None
    return proj.start(m.start()), proj.end(m.end())


def _find_surface(norm: str, proj: _Composed, surface: str) -> Optional[Span]:
    """An endpoint surface in a normalised sentence: case-preserved, except that
    the FIRST character also matches in its other case (e.g.
    "The company" opening a sentence is the surface "the company"). The rest of
    the surface stays case-exact; a first character whose case change alters
    its length is matched as written only. A surface is found only as a whole
    word (``search_whole``): "Intel" is not in "Intelligent". The earliest
    occurrence wins."""
    if not surface:
        return None
    head, rest = surface[0], surface[1:]
    best: Optional[Tuple[int, int]] = None
    for needle in dict.fromkeys((surface, head.upper() + rest, head.lower() + rest)):
        if len(needle) != len(surface):
            continue
        m = search_whole(norm, needle)
        if m is not None and (best is None or m.start() < best[0]):
            best = (m.start(), m.end())
    return None if best is None else (proj.start(best[0]), proj.end(best[1]))


def _find_cue(norm: str, proj: _Composed, cues: Sequence[Tuple[str, bool]]) -> Optional[Span]:
    """The first declared cue (in the caller's order) the sentence carries; a
    cue is ``(spelling, stem)``. Case-preserved first; a lower-cased retry only
    where lower-casing keeps every offset (same length)."""
    lowered = norm.lower()
    same_len = len(lowered) == len(norm)
    for cue, stem in cues:
        needle = normalise(cue)
        hit = _find_in(norm, proj, needle, stem=stem)
        if hit is None and same_len and needle:
            lowered_needle = needle.lower()
            if len(lowered_needle) == len(needle):
                hit = _find_in(lowered, proj, lowered_needle, stem=stem)
        if hit is not None:
            return hit
    return None


@dataclass
class _Located:
    sentence: Span
    subject: Optional[Span]
    object: Optional[Span]
    cue: Optional[Span]

    @property
    def both(self) -> bool:
        return self.subject is not None and self.object is not None


def _locate(win: _Window, a: int, b: int, subject: str, object_: str,
            cues: Sequence[Tuple[str, bool]]) -> _Located:
    """The sentence holding window span ``[a, b)`` and the surfaces inside it
    (all window-relative)."""
    sent = win.sentence_cover(a, b)
    key = (sent, subject, object_, tuple(cues))
    got = win._located.get(key)
    if got is not None:
        return got
    norm, proj = win.normed(sent)

    def shift(span: Optional[Span]) -> Optional[Span]:
        return None if span is None else (sent[0] + span[0], sent[0] + span[1])

    got = _Located(sentence=sent, subject=shift(_find_surface(norm, proj, subject)),
                   object=shift(_find_surface(norm, proj, object_)),
                   cue=shift(_find_cue(norm, proj, cues)) if cues else None)
    win._located[key] = got
    return got


def _is_pair(value: Any) -> bool:
    """A ``(spelling, stem)`` pair: a tuple or list of a ``str`` and a ``bool``."""
    return (isinstance(value, (tuple, list)) and len(value) == 2
            and isinstance(value[0], str) and isinstance(value[1], bool))


def _cue_pairs(cues: Any) -> Tuple[Tuple[str, bool], ...]:
    """``cues`` as ``(spelling, stem)`` pairs, in order.

    ``cues`` is a sequence of cues; each entry is a spelling (a ``str``, not
    stemmed) or a pair of a ``str`` spelling and a ``bool`` stem flag. Any other
    entry is skipped: a pair whose flag is not a ``bool`` (``("a", 1)``), a list
    of two spellings given as one entry (``["a", "b"]``), a number. A blank
    spelling is skipped. Two whole-value shapes are read as one cue rather than
    as a sequence: a bare ``str`` (``"acquired"`` is that one spelling, not its
    letters) and a bare pair (``("product", True)``, a spelling and a ``bool``,
    which cannot be two cues since a ``bool`` is not a spelling). A sequence of
    two spellings (``("acquired", "bought")``) is two cues."""
    if not cues:
        return ()
    if isinstance(cues, str) or _is_pair(cues):
        cues = (cues,)
    out: List[Tuple[str, bool]] = []
    for c in cues:
        spelling, stem = (c, False) if isinstance(c, str) else (c if _is_pair(c) else (None, False))
        if spelling is not None and normalise(spelling):
            out.append((spelling, stem))
    return tuple(out)


def validate_evidence(
    assertion: Any,
    prepared_text: Any,
    *,
    subject_surface: Any,
    object_surface: Any,
    cues: Iterable[Any] = (),
    expected_digest: Optional[str] = None,
    window: Optional[Span] = None,
) -> EvidenceVerdict:
    """Validate one edge's asserted evidence against the prepared text.

    ``assertion`` is a mapping with ``quote`` and/or ``char_start`` +
    ``char_end`` (a bare string is read as a quote). ``prepared_text`` is a
    ``str`` or a :class:`PreparedText` (pass one per document when validating
    many edges). ``window`` is the ``[start, end)`` of the prepared text the
    model was actually shown: positions are relative to its start and a quote
    is searched only inside it (``None`` = the whole text). ``expected_digest``
    (``sha256:<hex>`` or bare hex), when given, must equal the prepared text's
    digest. ``cues`` are the caller's bundle-declared relation cues, each a
    spelling or a ``(spelling, stem)`` pair (``_cue_pairs`` says which entries
    are read and which are skipped): a stemmed cue is found where it
    begins a longer word, any other cue only as a whole word.

    Rules, in order (the contract doc states them for consumers):

    1. ``expected_digest`` given and different -> ``digest_mismatch``.
    2. No quote with text after normalisation and no positions ->
       ``no_evidence_returned``.
    3. Positions (both integers, ``0 <= start < end <= len(window)``) are used
       when there is no quote, or when the quote equals the positioned text
       after normalisation. Out-of-bounds or malformed positions with no quote
       -> ``position_out_of_bounds``; with a quote, the quote governs and
       ``positions_agree`` is False.
    4. A quote absent from the window after normalisation -> ``quote_not_found``.
       Found more than once: the first occurrence whose sentence holds both
       surfaces wins; none does -> ``ambiguous``.
    5. The located sentence must contain both endpoint surfaces (normalised,
       non-blank; case-exact except the first character; as whole words) ->
       else ``surface_missing``.

    Empty inputs: every evidence field omitted or ``None`` ->
    ``no_evidence_returned``; an empty or whitespace-only window ->
    ``quote_not_found`` when a quote was asserted, else
    ``position_out_of_bounds``.
    """
    prepared = prepared_text if isinstance(prepared_text, PreparedText) else PreparedText(prepared_text)
    digest = prepared.digest
    cue_list = _cue_pairs(cues)

    if expected_digest is not None:
        want = str(expected_digest).strip()
        if not want.startswith(_DIGEST_PREFIX):
            want = _DIGEST_PREFIX + want
        if want != digest:
            return EvidenceVerdict(UNVERIFIED, DIGEST_MISMATCH, digest,
                                   detail="the caller's expected digest differs from the prepared text's")

    if isinstance(assertion, str):
        assertion = {"quote": assertion}
    if not isinstance(assertion, Mapping):
        assertion = {}
    raw_quote = assertion.get("quote")
    quote = normalise(raw_quote) if isinstance(raw_quote, str) else ""
    # a field present but None is a field omitted
    has_positions = assertion.get("char_start") is not None or assertion.get("char_end") is not None
    if not quote and not has_positions:
        return EvidenceVerdict(UNVERIFIED, NO_EVIDENCE_RETURNED, digest,
                               detail="the edge carries no quote and no positions")

    win = prepared.window(window)
    if not win.raw.strip():
        # Empty or whitespace-only prepared text: nothing can be
        # located, so the verdict names what the model asserted. A quote governs
        # (as everywhere); positions alone index nothing.
        if quote:
            return EvidenceVerdict(UNVERIFIED, QUOTE_NOT_FOUND, digest, method=METHOD_QUOTE,
                                   positions_agree=False if has_positions else None,
                                   detail="the prepared window is empty or whitespace only")
        return EvidenceVerdict(UNVERIFIED, POSITION_OUT_OF_BOUNDS, digest, method=METHOD_POSITIONS,
                               detail="the prepared window is empty or whitespace only")
    base = win.start
    subject = normalise(subject_surface)
    object_ = normalise(object_surface)

    def doc(span: Optional[Span]) -> Optional[Span]:
        return None if span is None else (base + span[0], base + span[1])

    def verdict(loc: _Located, quote_span: Span, method: str, occurrences: int,
                agree: Optional[bool], reason_if_bad: str = SURFACE_MISSING) -> EvidenceVerdict:
        ok = loc.both
        missing = [name for name, span in (("subject", loc.subject), ("object", loc.object)) if span is None]
        return EvidenceVerdict(
            VERIFIED if ok else UNVERIFIED, LOCATED if ok else reason_if_bad, digest,
            source_span=doc(loc.sentence), quote_span=doc(quote_span), subject_span=doc(loc.subject),
            object_span=doc(loc.object), cue_span=doc(loc.cue), method=method,
            occurrences=occurrences, positions_agree=agree,
            detail="" if ok else f"{' and '.join(missing)} surface not in the located sentence")

    agree: Optional[bool] = None
    if has_positions:
        start, end = _position(assertion.get("char_start")), _position(assertion.get("char_end"))
        in_bounds = start is not None and end is not None and 0 <= start < end <= len(win.raw)
        if in_bounds:
            assert start is not None and end is not None
            if not quote or normalise(win.raw[start:end]) == quote:
                loc = _locate(win, start, end, subject, object_, cue_list)
                return verdict(loc, (start, end), METHOD_BOTH if quote else METHOD_POSITIONS, 1 if quote else 0,
                               True if quote else None)
            agree = False
        elif not quote:
            return EvidenceVerdict(
                UNVERIFIED, POSITION_OUT_OF_BOUNDS, digest, method=METHOD_POSITIONS,
                detail=f"positions {assertion.get('char_start')!r}..{assertion.get('char_end')!r} are not "
                       f"integers with 0 <= start < end <= {len(win.raw)}")
        else:
            agree = False

    # The quote governs.
    first = win.norm.find(quote)
    if first < 0:
        return EvidenceVerdict(UNVERIFIED, QUOTE_NOT_FOUND, digest, method=METHOD_QUOTE,
                               positions_agree=agree,
                               detail="the quote does not occur in the prepared window after normalisation")
    occurrences = 0
    at = first
    found: Optional[Tuple[_Located, Span]] = None
    single: Optional[Tuple[_Located, Span]] = None
    while at >= 0:
        occurrences += 1
        if found is None:
            a, b = win.proj.start(at), win.proj.end(at + len(quote))
            loc = _locate(win, a, b, subject, object_, cue_list)
            if single is None:
                single = (loc, (a, b))
            if loc.both:
                found = (loc, (a, b))
        at = win.norm.find(quote, at + 1)
    if found is not None:
        return verdict(found[0], found[1], METHOD_QUOTE, occurrences, agree)
    if occurrences == 1 and single is not None:
        return verdict(single[0], single[1], METHOD_QUOTE, 1, agree)
    return EvidenceVerdict(UNVERIFIED, AMBIGUOUS, digest, method=METHOD_QUOTE, occurrences=occurrences,
                           positions_agree=agree,
                           detail=f"the quote occurs {occurrences} times and no occurrence's sentence "
                                  f"holds both surfaces")


__all__ = [
    "VALIDATOR_VERSION", "VERIFIED", "UNVERIFIED", "EVIDENCE_STATUSES",
    "LOCATED", "QUOTE_NOT_FOUND", "SURFACE_MISSING", "POSITION_OUT_OF_BOUNDS",
    "NO_EVIDENCE_RETURNED", "AMBIGUOUS", "DIGEST_MISMATCH", "REASONS",
    "METHOD_QUOTE", "METHOD_POSITIONS", "METHOD_BOTH", "METHOD_NONE",
    "EvidenceVerdict", "PreparedText", "normalise", "normalise_with_projection",
    "text_digest", "validate_evidence",
]
