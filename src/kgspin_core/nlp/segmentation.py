"""Unified sentence segmentation — single source of truth for chunker + anchor scanner.

The pre-sprint state had two independent splitters disagree on sentence
count, sentence ordering, and per-sentence text, which surfaced as
100% ``index_drift_detected`` in the ``fan_out_deep`` anchor-aware
GLiREL pass: the anchor scanner numbered sentences with one segmenter,
the chunker numbered them with another, and ``sentence_index`` lookups
landed on the wrong sentence (or none).

This module is the single segmenter both call sites import. Combined
with :func:`canonicalize_text` applied upstream of either, it
guarantees both views see identical sentence boundaries.

Two public primitives:

* :func:`canonicalize_text` — the Canonical Document State (CDS).
  Unicode NFC + line-ending unification + horizontal-whitespace
  collapse. Newlines are preserved so paragraph structure survives
  for downstream chunking.

* :func:`segment_sentences` — boundary detection. Returns
  :class:`Sentence` triples ``(text, start, end)`` such that
  ``sentence.text == source[sentence.start:sentence.end]`` (byte-equal,
  not stripped). The segmenter is regex-based with optional
  bundle-sourced abbreviation masking; the implementation deliberately
  mirrors :func:`kgspin_core.utils.text.split_sentences` so the
  semantic split points remain consistent with the pre-sprint chunker.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, List, Tuple

# ---------------------------------------------------------------------------
# Canonical Document State
# ---------------------------------------------------------------------------

# Horizontal-whitespace characters that collapse to a single space.
# Vertical whitespace (\n) is preserved — paragraph structure is the
# chunker's job, and the anchor scanner relies on the same boundaries.
# Covered code points: U+0020 SPACE, U+0009 TAB, U+00A0 NBSP,
# U+2007 FIGURE SPACE, U+202F NARROW NBSP, U+2060 WORD JOINER,
# U+FEFF ZERO WIDTH NO-BREAK SPACE / BOM.
_HORIZONTAL_WS_RE = re.compile("[ 	   ⁠﻿]+")


# ASCII multi-char trademark/service-mark equivalents
# ``(R)`` / ``(TM)`` / ``(SM)`` break entity boundaries in NER/anchor
# scanning. The Unicode forms (``®`` U+00AE, ``™`` U+2122, ``℠`` U+2120)
# are preserved because bundle-driven deterministic anchor rules match
# on them. Stripping the ASCII forms is part of the canonical state so
# the chunker and the anchor scanner see identical input.
_ASCII_SYMBOL_RE = re.compile(r"\s*\((?:R|TM|SM)\)", re.IGNORECASE)


def canonicalize_text(text: str) -> str:
    """Apply the Canonical Document State transformation.

    Four stages, in order:

    1. Unicode NFC normalization — collapses combining-character forms
       (e.g. ``é`` U+0065 U+0301 → ``é`` U+00E9) so two byte-different
       but visually identical inputs hash to the same canonical form.
    2. Line-ending unification — ``\\r\\n`` and bare ``\\r`` are
       rewritten to ``\\n`` so Windows-origin and Mac-classic inputs
       cannot produce different sentence streams downstream.
    3. Horizontal whitespace collapse — runs of spaces, tabs,
       non-breaking spaces, narrow no-break spaces, word joiners, and
       BOM are folded to a single space. Newlines pass through.
    4. ASCII symbol-equivalent stripping — ``(R)`` / ``(TM)`` / ``(SM)``
       multi-character markers are removed. Unicode forms (®, ™, ℠) are
       preserved for bundle-driven anchor detection.

    Apply this ONCE upstream of both the chunker and the anchor scanner.
    Calling it on already-canonical text is idempotent.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HORIZONTAL_WS_RE.sub(" ", text)
    text = _ASCII_SYMBOL_RE.sub("", text)
    return text


def canonicalize_with_offset_map(text: str) -> Tuple[str, List[int]]:
    """Like :func:`canonicalize_text`, but ALSO return a canonical→original offset map.

    The fan-out spine composes entity/slug ``char_offset`` in CANONICAL
    coordinates (offsets into ``canonicalize_text(text)``), which are NOT the caller's document
    coordinates — canonicalization shrinks the text (line-ending unification, horizontal-whitespace
    collapse, ASCII-symbol stripping), so a canonical offset lands earlier than the true one.
    Emitted mention spans must resolve against the CALLER's document (loom span joins, the demo's
    highlight story, evidence re-checks), so the emission path maps them back through THIS.

    Returns ``(canonical, omap)`` where ``canonical == canonicalize_text(text)`` (verified in the
    unit test) and ``omap[i]`` is the index into the ORIGINAL ``text`` of ``canonical[i]``, with a
    sentinel ``omap[len(canonical)] == len(text)`` so an exclusive end offset maps cleanly.

    This is DELIBERATELY separate from :func:`canonicalize_text`: the shipped path is unchanged, so
    nothing that consumes canonical offsets today moves a byte. The shared-offset boundary fix (make
    ``char_offset`` document-absolute for ALL consumers) is a declared behaviour change scoped as a
    follow-on (option "boundary"): it feeds slug-overlap coalescing and is not
    byte-safe without its own census.
    """
    if not text:
        return "", [0]

    # Stage 1 — NFC. On typical filing text NFC is identity (no combining marks), so the map is
    # identity. The rare non-identity case (combining sequences) is aligned char-first: each NFC
    # output char maps to the next unconsumed input char. This keeps the map exact on clean text
    # and best-effort otherwise; the returned canonical string is ALWAYS exact (asserted in test).
    nfc = unicodedata.normalize("NFC", text)
    if nfc == text:
        cur, cmap = text, list(range(len(text)))
    else:
        cur, cmap = nfc, _align_shrink_map(text, nfc)
    cmap.append(len(text) if nfc == text else (cmap[-1] + 1 if cmap else 0))

    # Stages 2–4 are regex/replace shrinks — replayed with the running map so every surviving char
    # keeps its ORIGINAL index and every inserted replacement char inherits the match-start index.
    cur, cmap = _replace_map(cur, cmap, "\r\n", "\n")
    cur, cmap = _replace_map(cur, cmap, "\r", "\n")
    cur, cmap = _regex_sub_map(cur, cmap, _HORIZONTAL_WS_RE, " ")
    cur, cmap = _regex_sub_map(cur, cmap, _ASCII_SYMBOL_RE, "")
    return cur, cmap


def _align_shrink_map(src: str, out: str) -> List[int]:
    """Best-effort map: out[i] -> index in src, for out a length-≤ transform of src. Two-pointer;
    each out char consumes one src char. Only reached for non-identity NFC (rare on filings)."""
    m: List[int] = []
    j = 0
    for ch in out:
        if j < len(src):
            m.append(j)
            j += 1
        else:
            m.append(len(src) - 1)
    return m


def _replace_map(cur: str, cmap: List[int], needle: str, repl: str) -> Tuple[str, List[int]]:
    """Literal replace with offset tracking. ``cmap`` has len(cur)+1 entries (sentinel last)."""
    out_chars: List[str] = []
    out_map: List[int] = []
    i = 0
    n = len(needle)
    while i < len(cur):
        if cur[i:i + n] == needle:
            for k in range(len(repl)):
                out_chars.append(repl[k])
                out_map.append(cmap[i])
            i += n
        else:
            out_chars.append(cur[i])
            out_map.append(cmap[i])
            i += 1
    out_map.append(cmap[len(cur)])  # sentinel
    return "".join(out_chars), out_map


def _regex_sub_map(cur: str, cmap: List[int], pattern, repl: str) -> Tuple[str, List[int]]:
    """Regex sub with offset tracking. Each match becomes ``repl`` chars mapped to the match's
    start original index; kept chars retain their original index. ``cmap`` sentinel preserved."""
    out_chars: List[str] = []
    out_map: List[int] = []
    last = 0
    for m in pattern.finditer(cur):
        for i in range(last, m.start()):
            out_chars.append(cur[i])
            out_map.append(cmap[i])
        for k in range(len(repl)):
            out_chars.append(repl[k])
            out_map.append(cmap[m.start()])
        last = m.end()
    for i in range(last, len(cur)):
        out_chars.append(cur[i])
        out_map.append(cmap[i])
    out_map.append(cmap[len(cur)])
    return "".join(out_chars), out_map


# ---------------------------------------------------------------------------
# Sentence segmentation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Sentence:
    """A segmented sentence with exact byte offsets into the source text.

    Invariant: ``source[start:end] == text`` for the ``source`` passed
    to :func:`segment_sentences`. No leading/trailing whitespace trim —
    if callers want stripped text they call ``.strip()`` themselves.
    """

    text: str
    start: int
    end: int

    @property
    def offsets(self) -> Tuple[int, int]:
        return (self.start, self.end)


# Sentinel for abbreviation period masking (utils/text.py):
# must not appear in source text. We strip null bytes from input as a guard.
_SENTINEL = "\x00"


def _mask_abbreviation_periods(
    text: str,
    dotless_abbreviations: frozenset,
    dotted_abbreviations: frozenset,
) -> Tuple[str, bool]:
    """Mask trailing/internal periods in known abbreviations.

    Mirrors :func:`kgspin_core.utils.text._mask_abbreviation_periods`
    but operates on a list (mutable indices) so the LENGTH of the text
    is preserved — offsets into the masked string are also offsets
    into the original. Length-preservation is what makes byte-exact
    offset recovery possible after segmentation.
    """
    # === THE GUARD IS LENGTH-PRESERVING, OR IT IS THE DEFECT ====
    #
    # This STRIPPED the sentinel, and stripping changes the length. The caller
    # in `preprocess_layout` asserts `len(split_text) == len(text)` — rightly,
    # because a sentence's TEXT is cut from the ORIGINAL string by offsets
    # found in the MASKED one, so a one-character drift silently misquotes
    # every sentence after it. The assertion caught it, which is the assertion
    # working; what it caught was this function.
    #
    # Measured by the tuning instrument: a NUL byte anywhere in a source
    # aborted the whole document, and 7 of 106 tech documents (6.6%) carried
    # one. A guard that turns a stray control byte into a dead document is a
    # worse failure than the collision it guards against.
    #
    # ONE CHARACTER FOR ONE CHARACTER. A NUL carries no content — it is not a
    # letter, a mark or a separator any writer chose — so a space is the honest
    # substitution: the offsets stay exact and the splitter reads it as the
    # nothing it is. The sentinel collision the original guard existed to
    # prevent is still prevented, because after this no NUL remains to collide.
    text = text.replace(_SENTINEL, " ")
    result = list(text)
    changed = False
    n = len(result)

    # Pass 1: multi-dot abbreviations
    for abbr in dotted_abbreviations:
        for variant in (abbr + ".", abbr):
            start = 0
            while True:
                idx = text.find(variant, start)
                if idx == -1:
                    break
                end_idx = idx + len(variant)
                for i in range(idx, end_idx):
                    if result[i] == ".":
                        if variant == abbr and i == end_idx - 1:
                            continue
                        result[i] = _SENTINEL
                        changed = True
                start = idx + 1

    # Pass 2: single uppercase initial + period
    for i in range(n - 1):
        if result[i] == _SENTINEL:
            continue
        if result[i].isupper() and result[i + 1] == ".":
            is_single_char = (i == 0 or not result[i - 1].isalpha())
            if is_single_char:
                result[i + 1] = _SENTINEL
                changed = True

    # Pass 3: known multi-character abbreviations
    for abbr in dotless_abbreviations:
        for variant in (abbr + ".", abbr.lower() + "."):
            start = 0
            while True:
                idx = text.find(variant, start)
                if idx == -1:
                    break
                if idx > 0 and text[idx - 1].isalpha():
                    start = idx + 1
                    continue
                period_idx = idx + len(variant) - 1
                if period_idx < n and result[period_idx] == ".":
                    result[period_idx] = _SENTINEL
                    changed = True
                start = idx + 1

    return "".join(result), changed


# A candidate break: whitespace after a sentence-final mark. Held row C12
# decides it from the language pack, through the run's binding (``surface/patterns``): the break stands when the next
# token is written as a name (``proper_noun_patterns``, whole), and is held when a period closes a token that
# ``non_terminal_period_patterns`` matches (an initial) or that the ``abbreviations`` block lists. The former
# ``(?=[A-Z])`` is that first test written in ASCII.
_BREAK_CANDIDATE_RE = re.compile(r"(?<=[.!?])\s+(?=\S)")
_PREV_TOKEN_RE = re.compile(r"\S+$")
_NEXT_TOKEN_RE = re.compile(r"\S+")
#: how far back the previous token is looked for (a bound, so a long line is not searched from its start per break)
_PREV_TOKEN_REACH = 64


def _pack_tests() -> Any:
    from kgspin_core.surface import patterns as P
    proper = P.active_block("proper_noun_patterns", reader="segment_sentences")
    held = P.active_block("non_terminal_period_patterns", reader="segment_sentences")
    pack = P._BOUND.get()
    abbrev = frozenset(str(a).strip().lower() for a in (pack.require("abbreviations", reader="segment_sentences")
                                                         or ()))
    return proper, held, abbrev, P.matches


def _is_break(line: str, m: "re.Match[str]", tests: Any) -> bool:
    proper, held, abbrev, matches = tests
    nxt = _NEXT_TOKEN_RE.match(line, m.end())
    if nxt is None or not matches(proper, nxt.group(0)):
        return False
    prev = _PREV_TOKEN_RE.search(line, max(0, m.start() - _PREV_TOKEN_REACH), m.start())
    if prev is not None and prev.group(0).endswith("."):
        tok = prev.group(0)
        if matches(held, tok) or tok.lower() in abbrev:
            return False
    return True


def _segment_line(line: str, line_start: int, tests: Any = None) -> List[Sentence]:
    """Segment a single logical line. Offsets are relative to the full
    source (``line_start`` is the line's char offset in source)."""
    sentences: List[Sentence] = []
    cursor = 0
    tests = tests if tests is not None else _pack_tests()
    for m in _BREAK_CANDIDATE_RE.finditer(line):
        if not _is_break(line, m, tests):
            continue
        seg = line[cursor:m.start()]
        if seg.strip():
            sentences.append(Sentence(
                text=seg,
                start=line_start + cursor,
                end=line_start + cursor + len(seg),
            ))
        cursor = m.end()
    tail = line[cursor:]
    if tail.strip():
        sentences.append(Sentence(
            text=tail,
            start=line_start + cursor,
            end=line_start + cursor + len(tail),
        ))
    return sentences


def segment_sentences(
    text: str,
    *,
    dotless_abbreviations: frozenset = frozenset(),
    dotted_abbreviations: frozenset = frozenset(),
) -> List[Sentence]:
    """Segment ``text`` into Sentence triples with exact source offsets.

    Two-stage pipeline:

    1. Pre-split on newlines (structural boundaries — HTML→text
       paragraphs, list items, headings).
    2. Within each line, apply the sentence-boundary regex
       (``(?<=[.!?])\\s+(?=[A-Z])``) with optional bundle-sourced
       abbreviation masking applied to a length-preserving overlay so
       offset arithmetic remains correct.

    Sentences with no non-whitespace content are dropped (matches
    legacy splitter behavior). Otherwise the sentence text is the
    EXACT source substring — no ``.strip()``, no normalization. The
    invariant ``source[s.start:s.end] == s.text`` holds for every
    Sentence in the returned list.

    Apply :func:`canonicalize_text` to ``text`` upstream if you want
    chunker and anchor scanner to agree on indices. (This function
    does NOT canonicalize implicitly — that's a caller policy choice
    documented in the segmentation design.)
    """
    if not text:
        return []

    if dotless_abbreviations or dotted_abbreviations:
        masked, _ = _mask_abbreviation_periods(
            text, dotless_abbreviations, dotted_abbreviations,
        )
    else:
        masked = text

    out: List[Sentence] = []
    line_start = 0
    tests = _pack_tests()               # held row C12: read once per call, from the run's binding
    for line in masked.split("\n"):
        for sent in _segment_line(line, line_start, tests):
            # Recover the ORIGINAL (un-masked) substring via offset slicing —
            # _mask_abbreviation_periods is length-preserving so the
            # offsets are valid in both strings.
            original = text[sent.start:sent.end]
            out.append(Sentence(text=original, start=sent.start, end=sent.end))
        line_start += len(line) + 1  # +1 for the '\n' delimiter

    return out


__all__ = [
    "Sentence",
    "canonicalize_text",
    "segment_sentences",
]
