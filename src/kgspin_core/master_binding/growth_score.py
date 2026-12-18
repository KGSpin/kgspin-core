"""The name score of the growth step: how close an entity's name is to a candidate master's.

Integer arithmetic only, in parts per million (``0..1_000_000``), so the same names give the
same score on every machine. Both names are first put in the engine's comparison form,
:func:`kgspin_interface.master_binding.raw_name_of` (NFC, whitespace collapsed, casefolded).

- ``token_overlap_ppm`` = 10^6 x |A and B| // |A or B|, over the ``\\w+`` tokens of each name;
- ``edit_similarity_ppm`` = 10^6 x (m - d) // m, where d is the edit distance between the two
  names and m the longer name's length;
- ``score_ppm`` = (token overlap + edit similarity) // 2.

A candidate is scored against each of its names (canonical name, aliases, grown aliases); its
score is the best of them, and ``matched_name`` is the first name, in sorted order, that reaches
it. A name of at most :data:`~kgspin_interface.master_growth.SHORT_NAME_MAX_TOKENS` tokens is
*short*: the growth step binds it only by an equal name, never by score.
"""

from __future__ import annotations

import re
from typing import Iterable, NamedTuple, Tuple

from kgspin_interface.master_binding import raw_name_of
from kgspin_interface.master_growth import PPM, SHORT_NAME_MAX_TOKENS

__all__ = ["NameScore", "best_name_score", "edit_distance", "edit_similarity_ppm", "is_short",
           "name_score", "name_tokens", "token_overlap_ppm"]

_TOKEN = re.compile(r"\w+")


class NameScore(NamedTuple):
    """One name scored against one candidate name."""

    matched_name: str
    token_overlap_ppm: int
    edit_similarity_ppm: int
    score_ppm: int


def name_tokens(name: str) -> Tuple[str, ...]:
    """The ``\\w+`` tokens of the name's comparison form, in order (repeats kept)."""
    return tuple(_TOKEN.findall(raw_name_of(name)))


def is_short(name: str) -> bool:
    """A name of at most the fixed number of tokens: it binds only by an equal name."""
    return len(name_tokens(name)) <= SHORT_NAME_MAX_TOKENS


def token_overlap_ppm(a: str, b: str) -> int:
    """10^6 x |A and B| // |A or B| over the two names' token sets; 0 when both have none."""
    left, right = set(name_tokens(a)), set(name_tokens(b))
    union = left | right
    if not union:
        return 0
    return PPM * len(left & right) // len(union)


def edit_distance(a: str, b: str) -> int:
    """The Levenshtein distance between two strings (insert, delete, substitute; cost 1)."""
    if len(a) < len(b):
        a, b = b, a
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            current.append(min(previous[j] + 1, current[j - 1] + 1,
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def edit_similarity_ppm(a: str, b: str) -> int:
    """10^6 x (m - d) // m over the two names' comparison forms (m the longer length)."""
    left, right = raw_name_of(a), raw_name_of(b)
    longer = max(len(left), len(right))
    if longer == 0:
        return PPM
    return PPM * (longer - edit_distance(left, right)) // longer


def name_score(name: str, other: str) -> NameScore:
    """``name`` scored against one candidate name ``other``."""
    t = token_overlap_ppm(name, other)
    e = edit_similarity_ppm(name, other)
    return NameScore(matched_name=other, token_overlap_ppm=t, edit_similarity_ppm=e,
                     score_ppm=(t + e) // 2)


def best_name_score(name: str, candidate_names: Iterable[str]) -> NameScore:
    """The best score of ``name`` over a candidate's names; the first best in sorted order."""
    best = None
    for other in sorted(set(candidate_names)):
        scored = name_score(name, other)
        if best is None or scored.score_ppm > best.score_ppm:
            best = scored
    if best is None:
        raise ValueError("a candidate has at least one name")
    return best
