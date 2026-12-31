"""The third-party possessive / attributive relationship FIXED POINT.

WHAT WAS MISSING
-----------------
``formation.possessive_is_rel_marker`` fired only on a RESOLVED SELF-REFERENCE
("The Company's …"), so a document with no protagonist (every arXiv paper) or a
third-party possessor ("Google's Cirq", "Google TPU") had no relationship fixed
point at all: fan-out never claimed the span, so it never birthed the possessed
member; discovery binds only SETTLED objects, so an undetected product was
dropped before ``re_observe`` could type it.

THE CONSTRUCTION, AS SHAPE
---------------------------
Two constructions, both read from the document's ORTHOGRAPHY and the candidates
already on the wire — no word list, no type name, no predicate name:

* **possessive** — a possessor span, a possessive clitic, one space, and a
  name-shaped span (``X's Y``);
* **attributive** — a possessor span, one space, and a name-shaped span with
  nothing between (``X Y``). No verb can stand in a single space, which is the
  whole of "no verb" here.

The POSSESSED span is either a candidate that already starts at that offset (the
longest one) or the proper-noun run covering that offset, cut to start there —
``proper_noun_runs`` fuses "Google's Cirq" and "Google TPU" into one run, and the
cut is what separates the member from its possessor.

WHAT THIS MODULE DOES NOT DO
-----------------------------
It decides nothing about types. Which spans are possessors (typeable in the
predicate's subject types) is the caller's question, asked of candidates; the
possessed span's type is decided by the observation, with the seat prior as ONE
more family under the agreeing-mass rule and never alone.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from kgspin_core.execution._cue_claim import (
    is_proper_noun_shaped, possessive_after, proper_noun_runs,
)

__all__ = [
    "CONSTRUCTION_ATTRIBUTIVE",
    "CONSTRUCTION_POSSESSIVE",
    "POSSESSED_MEMBER_BIRTH",
    "POSSESSOR_MEMBER_BIRTH",
    "OPENED_FROM_POSSESSED",
    "OPENED_FROM_POSSESSOR",
    "POSSESSIVE_FIXED_POINT_FORMATION",
    "POSSESSIVE_FIXED_POINT_MECHANISM",
    "Construction",
    "find_constructions",
    "find_left_constructions",
]

#: The R10 mechanism every decision of this fixed point is ledgered under.
POSSESSIVE_FIXED_POINT_MECHANISM = "possessive_fixed_point"

#: The ``formation`` an edge formed here carries, and the key admission's
#: seat-type gate recognises it by.
POSSESSIVE_FIXED_POINT_FORMATION = "possessive_fixed_point"

#: The ``birth`` attribute of a possessed span no detector born.
POSSESSED_MEMBER_BIRTH = "possessed_member"

#: The ``birth`` attribute of a possessor span no detector born, found by a look from the possessed
#: side
POSSESSOR_MEMBER_BIRTH = "possessor_member"

CONSTRUCTION_POSSESSIVE = "possessive"
CONSTRUCTION_ATTRIBUTIVE = "attributive"


@dataclass(frozen=True)
class Construction:
    """One possessor/possessed pair, in SENTENCE coordinates."""

    construction: str
    possessor_index: int
    possessor_start: int
    possessor_end: int
    possessed_start: int
    possessed_end: int
    possessed_surface: str
    #: The candidate span the possessed coincides with, or ``None`` when the
    #: span is a proper-noun run no candidate covers (a birth).
    possessed_occupied: Optional[Tuple[int, int]]
    clitic: Optional[str] = None
    #: Which side OPENED the look - ``possessor`` (the name looks right, the found span
    #: is the possessed) or ``possessed`` (the name looks left, the found span is the possessor; ``possessor_index``
    #: then indexes the caller's possessed openers). The construction's votes never depend on it
    opened_from: str = "possessor"
    #: the candidate span the possessor coincides with when the look opened from the possessed side, or ``None`` when
    #: it is a proper-noun run no candidate covers (a birth)
    possessor_occupied: Optional[Tuple[int, int]] = None


def _possessed_at(text: str, at: int,
                  occupied: Sequence[Tuple[int, int]],
                  runs: Sequence[Tuple[int, int, str]],
                  behind_title: Optional[Callable[[str], int]] = None,
                  ) -> Optional[Tuple[int, int, str, Optional[Tuple[int, int]]]]:
    """The name-shaped span starting at ``at``, or ``None``.

    A candidate starting exactly there wins (the longest), because birth is the
    FLOOR under detection and never a second opinion about it. Otherwise the
    proper-noun run covering ``at``, cut to start there. Where that run opens on a person's title and a candidate is
    the rest of it ("X's Chairman <Name>"), the candidate is the possessed: the run is that name again, not a second
    person. ``behind_title`` says how far into a run its name starts (0: no title is read off).
    """
    starting = [span for span in occupied if span[0] == at and span[1] > at]
    if starting:
        span = max(starting, key=lambda s: s[1])
        surface = text[span[0]:span[1]].strip()
        # THE SAME SHAPE TEST A BORN RUN MEETS. A detected common noun
        # ("coding agents", "assistance") after a possessor is a phrase, not a
        # member — measured on arxiv 2607.01418 before this line — and the
        # claimed-span seat refuses it for the same reason
        # (`no_proper_noun_content`).
        if surface and is_proper_noun_shaped(surface.split()[0]):
            return span[0], span[1], surface, span
        return None
    for start, end, _surface in runs:
        if start <= at < end:
            surface = text[at:end].strip()
            named = (at + behind_title(surface), at + len(text[at:end].rstrip())) if behind_title else (at, at)
            if named[0] > at and named in occupied:
                return *named, text[slice(*named)], named
            if surface and is_proper_noun_shaped(surface.split()[0]):
                return at, at + len(text[at:end].rstrip()), surface, None
    return None


def find_constructions(text: str,
                       possessors: Sequence[Tuple[int, int]],
                       occupied: Sequence[Tuple[int, int]] = (),
                       behind_title: Optional[Callable[[str], int]] = None,
                       ) -> List[Construction]:
    """Every possessive / attributive construction a possessor span opens.

    ``possessors`` are candidate spans (sentence coordinates) the caller has
    already judged typeable in the predicate's subject types; ``occupied`` is
    every candidate span in the sentence. A possessor inside a LONGER candidate
    ("Google Cloud" detected whole) opens no attributive construction: the
    detectors read the adjacency as one name, and splitting it would be a
    second opinion about detection. ``behind_title`` is :func:`_possessed_at`'s.
    """
    runs = proper_noun_runs(text)
    out: List[Construction] = []
    seen: set = set()
    for index, (a, b) in enumerate(possessors):
        if a < 0 or b <= a or b > len(text):
            continue
        clitic = possessive_after(text, b)
        after = b
        if not clitic and text[b:b + 1] == ".":
            # A DOTTED ABBREVIATION ENDING THE NAME ("… Inc.'s"): a candidate's
            # surface drops the trailing period its suffix carries, so the
            # clitic stands one character past the span. Punctuation, not
            # vocabulary — any name ending in a period.
            clitic = possessive_after(text, b + 1)
            after = b + 1 if clitic else b
        construction = CONSTRUCTION_POSSESSIVE if clitic else CONSTRUCTION_ATTRIBUTIVE
        gap = after + (len(clitic) if clitic else 0)
        # EXACTLY ONE SPACE. A wider gap, a line break or punctuation is a
        # boundary the writer or the layout put there (the proper-noun run
        # rule, for the same reason).
        if text[gap:gap + 1] != " " or text[gap + 1:gap + 2].isspace():
            continue
        if construction == CONSTRUCTION_ATTRIBUTIVE and any(
                s <= a and e > b for s, e in occupied if (s, e) != (a, b)):
            continue
        found = _possessed_at(text, gap + 1, occupied, runs, behind_title)
        if found is None:
            continue
        start, end, surface, span = found
        key = (a, b, start, end)
        if key in seen:
            continue
        seen.add(key)
        out.append(Construction(
            construction=construction, possessor_index=index,
            possessor_start=a, possessor_end=b,
            possessed_start=start, possessed_end=end,
            possessed_surface=surface, possessed_occupied=span,
            clitic=clitic))
    return out


OPENED_FROM_POSSESSOR = "possessor"
OPENED_FROM_POSSESSED = "possessed"


def _possessor_ending_at(text: str, end: int,
                         occupied: Sequence[Tuple[int, int]],
                         runs: Sequence[Tuple[int, int, str]],
                         ) -> Optional[Tuple[int, int, str, Optional[Tuple[int, int]]]]:
    """The name-shaped span ENDING at ``end`` - the mirror of :func:`_possessed_at`. A candidate ending exactly there
    wins (the longest); otherwise the proper-noun run covering ``end - 1``, cut to end there. Its LAST token must be
    name-shaped (the same shape test, read from the pack)."""
    ending = [span for span in occupied if span[1] == end and span[0] < end]
    if ending:
        span = min(ending, key=lambda s: s[0])
        surface = text[span[0]:span[1]].strip()
        if surface and is_proper_noun_shaped(surface.split()[-1]):
            return span[0], span[1], surface, span
        return None
    for start, run_end, _surface in runs:
        if start < end <= run_end:
            surface = text[start:end].strip()
            if surface and is_proper_noun_shaped(surface.split()[-1]):
                lead = len(text[start:end]) - len(text[start:end].lstrip())
                return start + lead, start + lead + len(surface), surface, None
    return None


def find_left_constructions(text: str,
                            openers: Sequence[Tuple[int, int]],
                            occupied: Sequence[Tuple[int, int]] = (),
                            ) -> List[Construction]:
    """Every possessive / attributive construction a POSSESSED-side name opens by looking LEFT.

    ``openers`` are candidate spans (sentence coordinates) the caller judged to carry an independent label of the
    predicate's possessed-seat types. The same two constructions, read backwards and with the same shape rules:
    exactly one space before the opener; before it either a possessive clitic closing a name-shaped span ("X's Y")
    or a name-shaped span ending right there ("X Y"). An opener inside a LONGER candidate that starts before it
    opens nothing (the detectors read the adjacency as one name), nor does an opener whose first word is not name-shaped
    (the test the look from the possessor side makes of the same span). No word list, no type name, no predicate name."""
    runs = proper_noun_runs(text)
    out: List[Construction] = []
    seen: set = set()
    for index, (a, b) in enumerate(openers):
        if a < 2 or b <= a or b > len(text):
            continue
        if text[a - 1:a] != " " or text[a - 2:a - 1].isspace():
            continue
        # the possessed side's shape test, as in :func:`_possessed_at`: a common noun a detector typed ("X's revenue")
        # is a phrase, not a member
        head = text[a:b].split()
        if not head or not is_proper_noun_shaped(head[0]):
            continue
        if any(s < a and e >= b for s, e in occupied if (s, e) != (a, b)):
            continue
        gap = a - 1
        clitic, found, clitic_seen = None, None, False
        # a clitic closing the possessor: try each end position a clitic of up to three characters can start at
        for k in (1, 2, 3):
            end = gap - k
            if end <= 0:
                break
            c = possessive_after(text, end)
            if c and end + len(c) == gap:
                clitic_seen = True
                found = _possessor_ending_at(text, end, occupied, runs)
                if found is None and text[end - 1:end] == ".":
                    found = _possessor_ending_at(text, end - 1, occupied, runs)   # "… Inc.'s"
                clitic = c if found is not None else None
                break
        if found is None and not clitic_seen:
            found = _possessor_ending_at(text, gap, occupied, runs)
        if found is None:
            continue                        # a clitic with no name-shaped possessor before it opens nothing
        start, end, surface, span = found
        key = (start, end, a, b)
        if key in seen:
            continue
        seen.add(key)
        out.append(Construction(
            construction=CONSTRUCTION_POSSESSIVE if clitic else CONSTRUCTION_ATTRIBUTIVE,
            possessor_index=index, possessor_start=start, possessor_end=end,
            possessed_start=a, possessed_end=b, possessed_surface=text[a:b].strip(),
            possessed_occupied=(a, b), clitic=clitic,
            opened_from=OPENED_FROM_POSSESSED, possessor_occupied=span))
    return out
