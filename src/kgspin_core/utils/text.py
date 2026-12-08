"""
Text splitting utilities for the kgspin-core extraction pipeline.

Extracted from DocumentChunker._split_sentences to provide
a standalone sentence splitter. Used by GLiNERBackend for token window
alignment and by DocumentChunker for chunk subdivision.

VP Anti-Pattern Guard (Circular Import): This module lives in utils/
to break the extractor.py <-> backends.py import cycle.

Abbreviation masking strategy replaces naive regex to prevent
false sentence splits on middle initials (D.), honorifics (Dr.), corporate
suffixes (Inc.), and geographic abbreviations (U.S.).
"""

import logging
import re
from typing import List, Tuple

logger = logging.getLogger(__name__)

_SENTENCE_PATTERN = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
DEFAULT_MAX_SENTENCE_TOKENS = 150
SLIDING_WINDOW_OVERLAP = 30

# Lexical-primitive migration:
# the protected-abbreviation and multi-dot-abbreviation frozensets held
# language-universal lexical primitives. They are relocated to
# references/common/en-linguistic-v1.yaml and reach split_sentences() /
# _mask_abbreviation_periods() as the `dotless_abbreviations` /
# `dotted_abbreviations` arguments, resolved by the caller from
# `bundle.identity.linguistic_pack.vocabulary.dotless_abbreviations` / `bundle.identity.linguistic_pack.vocabulary.dotted_abbreviations`.
# An empty set ⇒ no masking for that abbreviation class.

# Sentinel character for masking periods. Must not appear
# in source text. We strip null bytes from input as a guard.
_SENTINEL = "\x00"


def _mask_abbreviation_periods(
    text: str,
    dotless_abbreviations: frozenset[str],
    dotted_abbreviations: frozenset[str],
) -> Tuple[str, bool]:
    """Mask periods in known abbreviation contexts to prevent false sentence splits.

    Two-pass masking strategy:
    1. Single-character initials: Any uppercase letter followed by a period (A.-Z.)
    2. Known multi-character abbreviations from ``dotless_abbreviations``
    3. Multi-dot abbreviations from ``dotted_abbreviations``

    ``dotless_abbreviations`` / ``dotted_abbreviations`` are the
    bundle-sourced lexical primitives (resolved from
    ``bundle.identity.linguistic_pack.vocabulary.dotless_abbreviations`` / ``bundle.identity.linguistic_pack.vocabulary.dotted_abbreviations``);
    an empty set skips that masking class.

    Returns:
        Tuple of (masked_text, had_changes) where had_changes indicates if any
        masking was performed (optimization: skip unmask if no changes).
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

    # Pass 1: Multi-dot abbreviations (must come first — they contain periods)
    for abbr in dotted_abbreviations:
        # Find all occurrences of the abbreviation followed by a period
        search_with_period = abbr + "."
        start = 0
        while True:
            idx = text.find(search_with_period, start)
            if idx == -1:
                break
            # Mask all periods within this abbreviation span (including trailing)
            for i in range(idx, idx + len(search_with_period)):
                if result[i] == ".":
                    result[i] = _SENTINEL
                    changed = True
            start = idx + 1

        # Also handle the abbreviation without trailing period (e.g., "U.S" at end)
        start = 0
        while True:
            idx = text.find(abbr, start)
            if idx == -1:
                break
            # Mask internal periods only (not trailing)
            for i in range(idx, idx + len(abbr)):
                if result[i] == ".":
                    result[i] = _SENTINEL
                    changed = True
            start = idx + 1

    # Pass 2: Single uppercase letter followed by period (middle initials: A.-Z.)
    # Pattern: word boundary or space, then single uppercase, then period
    for i in range(n - 1):
        if result[i] == _SENTINEL:
            continue
        if result[i].isupper() and result[i + 1] == ".":
            # Check it's a single letter (preceded by space/start, followed by period)
            is_single_char = (i == 0 or not result[i - 1].isalpha())
            if is_single_char:
                # Don't mask if the letter is followed by period + non-space (e.g., "A.J.")
                # In that case, the multi-dot pass or next iteration will handle it
                result[i + 1] = _SENTINEL
                changed = True

    # Pass 3: Known multi-character abbreviations
    for abbr in dotless_abbreviations:
        # Find "Abbr." pattern — the abbreviation followed by a period
        target = abbr + "."
        start = 0
        while True:
            idx = text.find(target, start)
            if idx == -1:
                # Try lowercase match too
                idx = text.find(abbr.lower() + ".", start)
                if idx == -1:
                    break
                target_len = len(abbr) + 1
            else:
                target_len = len(target)
            # Verify it's a word boundary (not middle of a larger word)
            if idx > 0 and text[idx - 1].isalpha():
                start = idx + 1
                continue
            # Mask the period
            period_idx = idx + target_len - 1
            if period_idx < n and result[period_idx] == ".":
                result[period_idx] = _SENTINEL
                changed = True
            start = idx + 1

    return "".join(result), changed


def _unmask_periods(text: str) -> str:
    """Restore masked periods after sentence splitting."""
    return text.replace(_SENTINEL, ".")


def _estimate_token_count(text: str) -> int:
    """Estimate token count via whitespace split (conservative)."""
    return len(text.split())


def _forced_split(text: str, max_tokens: int) -> List[str]:
    """Split oversized text at whitespace boundaries with overlap.

    30-token overlap whenever a split occurs to prevent
    entity loss at split boundaries.
    """
    words = text.split()
    if len(words) <= max_tokens:
        return [text]

    overlap = SLIDING_WINDOW_OVERLAP if len(words) > max_tokens else 0
    stride = max(1, max_tokens - overlap)

    parts = []
    i = 0
    while i < len(words):
        part = " ".join(words[i:i + max_tokens])
        if part.strip():
            parts.append(part.strip())
        i += stride
    return parts if parts else [text]


def split_sentences(
    text: str,
    max_tokens: int = DEFAULT_MAX_SENTENCE_TOKENS,
    chunk_id: str = "",
    *,
    dotless_abbreviations: frozenset[str] = frozenset(),
    dotted_abbreviations: frozenset[str] = frozenset(),
) -> List[str]:
    """Split text into sentences with abbreviation masking and forced-split safety valve.

    Four-stage pipeline:
    0. Mask abbreviation periods to prevent false splits
    1. Pre-split on newlines (structural boundaries from HTML conversion)
    2. Apply sentence regex within each line
    3. Force-split any sentence exceeding max_tokens
    4. Unmask abbreviation periods in results

    Args:
        text: Input text to split.
        max_tokens: Maximum whitespace tokens per sentence before forced split.
        chunk_id: Identifier for logging forced-split warnings.
        dotless_abbreviations: Bundle-sourced single-token abbreviations
            (``bundle.identity.linguistic_pack.vocabulary.dotless_abbreviations``) whose
            trailing period is masked; empty ⇒ no masking.
        dotted_abbreviations: Bundle-sourced multi-dot abbreviations
            (``bundle.identity.linguistic_pack.vocabulary.dotted_abbreviations``); empty ⇒ no masking.

    Returns:
        List of sentence strings, each within max_tokens limit.
    """
    # Stage 0: Mask abbreviation periods to prevent false splits
    masked_text, had_changes = _mask_abbreviation_periods(
        text, dotless_abbreviations, dotted_abbreviations
    )

    # Stage 1: Pre-split on newlines (structural boundaries from BeautifulSoup)
    lines = masked_text.split("\n")
    raw_sentences: List[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Stage 2: Apply sentence regex within each line
        line_sents = _SENTENCE_PATTERN.split(line)
        line_sents = [s.strip() for s in line_sents if s.strip()]
        raw_sentences.extend(line_sents)

    # Stage 3: Force-split any sentence exceeding max_tokens
    safe_sentences: List[str] = []
    for sent in raw_sentences:
        if _estimate_token_count(sent) > max_tokens:
            logger.warning(
                "[FORCED_SPLIT] Sentence in %s has %d tokens "
                "(max=%d), splitting at whitespace",
                chunk_id,
                _estimate_token_count(sent),
                max_tokens,
            )
            safe_sentences.extend(_forced_split(sent, max_tokens))
        else:
            safe_sentences.append(sent)

    # Stage 4: Unmask abbreviation periods in results
    if had_changes:
        safe_sentences = [_unmask_periods(s) for s in safe_sentences]

    return safe_sentences
