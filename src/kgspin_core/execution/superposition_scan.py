"""Backward scan horizon for coreference Superposition.

When the L-Module encounters an ambiguous pronoun anchor (``he``, ``she``,
``they``...) it needs a pool of candidate proper nouns that the
SuperpositionCollapser can then resolve against. This module implements
the backward scan that builds that pool — a pure helper with no
dependency on the full extraction pipeline so it is cheap to unit test.

Design constraints:

* **500-token hard cap** on the lookback scan. Anything further away is
  out of scope; this is the latency guard for 10-K-scale documents.
* **Distance-weighted confidence** — linear decay to zero at the cap.
* **Seed anchors out-rank dynamic proper nouns** at comparable distances
  via a multiplicative boost.
* **Top-K cap** on the returned pool (default 10) to prevent geometric
  explosion on documents with many proper nouns.
* **spaCy optional** — if ``get_nlp_full`` raises ``ImportError`` or
  ``OSError`` the scan degrades to a pure capitalization heuristic, matching
  the graceful-degradation pattern.
"""

from __future__ import annotations

import logging
import re
from typing import Iterable, List, Set

from ..models.lineage import AmbiguousActorCandidate

logger = logging.getLogger(__name__)


SCAN_HORIZON_TOKENS = 500
DEFAULT_POOL_CAP = 10
SEED_BOOST = 1.5

# A token is anything between whitespace; we do not need linguistic
# tokenization to enforce the hard cap or compute distance priors.
_TOKEN_RE = re.compile(r"\S+")

# Mid-sentence capitalization heuristic: a token starting with an
# uppercase letter that is not sentence-initial is a proper-noun candidate.
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?]\s+")


def _tokenize_with_offsets(text: str) -> List[tuple[str, int]]:
    """Tokenize text into (token, char_offset) pairs."""
    return [(m.group(0), m.start()) for m in _TOKEN_RE.finditer(text)]


def _is_sentence_initial(text: str, char_offset: int) -> bool:
    """Return True if the token at char_offset is the first token of a sentence."""
    if char_offset == 0:
        return True
    preceding = text[:char_offset]
    # Trailing whitespace stripped, does the last non-whitespace character
    # look like a sentence terminator?
    stripped = preceding.rstrip()
    if not stripped:
        return True
    return stripped[-1] in ".!?"


def _is_proper_noun_candidate(token: str) -> bool:
    """Capitalization heuristic for proper-noun detection."""
    if not token:
        return False
    # Strip common trailing punctuation for the check
    cleaned = token.rstrip(",.;:!?")
    if not cleaned:
        return False
    return cleaned[0].isupper() and cleaned[0].isalpha()


def _clean_surface(token: str) -> str:
    """Strip common trailing punctuation for comparison + display."""
    return token.rstrip(",.;:!?\"')")


def scan_preceding_proper_nouns(
    text: str,
    anchor_char_offset: int,
    max_tokens: int = SCAN_HORIZON_TOKENS,
) -> List[tuple[str, int]]:
    """Walk backward from ``anchor_char_offset`` and yield proper-noun candidates.

    Returns a list of ``(surface_text, distance_tokens)`` tuples, nearest
    first. Stops at exactly ``max_tokens`` preceding tokens — the
    hard cap. Uses a mid-sentence capitalization heuristic; no spaCy
    dependency on this path.
    """
    if anchor_char_offset <= 0 or max_tokens <= 0:
        return []
    window = text[:anchor_char_offset]
    tokens = _tokenize_with_offsets(window)
    # Distance is measured in tokens: the nearest preceding token is at
    # distance 1, which matches "how far is this candidate from the anchor".
    tail = tokens[-max_tokens:]
    anchor_position = len(tokens)
    candidates: List[tuple[str, int]] = []
    for idx, (tok, offset) in enumerate(tail):
        if _is_sentence_initial(text, offset):
            continue
        if not _is_proper_noun_candidate(tok):
            continue
        distance = anchor_position - (idx + (len(tokens) - len(tail)))
        candidates.append((_clean_surface(tok), distance))
    # Return nearest-first for convenient downstream use.
    candidates.reverse()
    return candidates


def _distance_confidence(
    distance_tokens: int,
    max_tokens: int = SCAN_HORIZON_TOKENS,
) -> float:
    """Linear-decay distance prior: 1.0 at distance 0, 0.0 at the hard cap."""
    if distance_tokens <= 0:
        return 1.0
    if distance_tokens >= max_tokens:
        return 0.0
    return max(0.0, 1.0 - (distance_tokens / float(max_tokens)))


def build_ambiguous_actor_pool(
    text: str,
    anchor_char_offset: int,
    seed_surface_texts: Iterable[str] = (),
    max_tokens: int = SCAN_HORIZON_TOKENS,
    pool_cap: int = DEFAULT_POOL_CAP,
    seed_boost: float = SEED_BOOST,
) -> List[AmbiguousActorCandidate]:
    """Build an ambiguous actor pool by scanning backwards from an anchor.

    Args:
        text: The full document (or chunk) text.
        anchor_char_offset: Character offset where the pronoun anchor sits.
        seed_surface_texts: Optional iterable of bundle-provided seed anchors
            (e.g., document-context proper nouns) that earn a confidence
            boost when matched in the scan window.
        max_tokens: Hard cap on the backward scan (500 tokens).
        pool_cap: Max candidates in the returned pool (default 10).
        seed_boost: Multiplicative boost applied to seed-matched candidates.
            Capped at 1.0 so the boost can't push confidences out of range.

    Returns:
        A list of ``AmbiguousActorCandidate`` entries sorted by confidence
        descending. Empty if no proper nouns were found in the window.
    """
    seed_norm: Set[str] = {s.lower().strip() for s in seed_surface_texts if s}
    raw = scan_preceding_proper_nouns(text, anchor_char_offset, max_tokens=max_tokens)
    # De-duplicate on surface text, keeping the nearest occurrence.
    seen_nearest: dict[str, int] = {}
    for surface, distance in raw:
        key = surface.lower().strip()
        if key not in seen_nearest or distance < seen_nearest[key]:
            seen_nearest[key] = distance

    pool: List[AmbiguousActorCandidate] = []
    for surface, distance in raw:
        key = surface.lower().strip()
        if seen_nearest.get(key) != distance:
            continue  # drop non-nearest occurrences of duplicates
        base_conf = _distance_confidence(distance, max_tokens=max_tokens)
        is_seed = key in seed_norm
        if is_seed:
            confidence = min(1.0, base_conf * seed_boost)
            origin = "seed_anchor"
            rationale = f"Distance={distance}, seed match"
        else:
            confidence = base_conf
            origin = "local_proper_noun"
            rationale = f"Distance={distance}, mid-sentence capitalization"
        pool.append(
            AmbiguousActorCandidate(
                surface_text=surface,
                confidence=confidence,
                origin=origin,
                distance_tokens=distance,
                rationale=rationale,
            )
        )
    pool.sort(key=lambda c: (-c.confidence, c.distance_tokens))
    from kgspin_core.surface.refusal import record_cap
    record_cap('execution.superposition_scan.build_ambiguous_actor_pool', limit=pool_cap,
               observed=len(pool), unit='candidates')
    return pool[:pool_cap]


def spacy_proper_nouns_available() -> bool:
    """Check whether spaCy NER can be loaded without crashing.

    Defensive probe per the graceful-degradation pattern: wraps ``get_nlp_full()`` in a
    try/except for ``ImportError`` and ``OSError`` so callers can decide
    whether to use spaCy-backed proper-noun detection or fall back to the
    capitalization heuristic alone.
    """
    try:
        from ..utils.nlp import get_nlp_full
        get_nlp_full()
        return True
    except (ImportError, OSError):
        return False
