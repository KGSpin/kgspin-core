"""Candidate BIRTH on a bound list block.

THE MEASUREMENT THIS EXISTS FOR
---------------------------------
On a held-out filing the legacy v0.2.5 engine emitted 47 ``offers`` edges off one
colon-headed block; v6.3 with the block BOUND emits roughly half, and the
missing half are not refused anywhere — the detectors simply never born them.
``_object_enumeration`` states the pre-existing position plainly and it is the
right default: *"a constituent that was never born as a candidate is not
seated … not something this producer should paper over by inventing a node."*

THIS MODULE IS THE DECLARED EXCEPTION TO THAT, AND THE EXCEPTION IS NARROW
----------------------------------------------------------------------------
Every objection ``_object_enumeration`` raises against synthesis is about what
a synthesised node LACKS: "no identity, no verdict, no type distribution and no
provenance". A member born here has all four. It is registered under the same
``<section>:<normalized surface>`` identity every other candidate gets; it
carries ``birth: list_member`` and the row span it was cut from; it enters
``re_observe`` and ``admit`` like any candidate, and the bound seat's ``role``
vote is the evidence that types it. What it does NOT get is entityhood on its
own account: a list member is admitted only where it is seated in an admitted
relationship, because the only thing the document said about it is that it is
a member of this list.

So the reversal is not "synthesis is fine after all". It is: a BOUND list block
is a place where the domain has declared that each row states a claim, and a
member of a claim the domain declared is a different object from a comma-split
fragment of arbitrary prose.

THE FOUR REFUSALS, AND WHY EACH IS A SHAPE AND NOT A WORD LIST
----------------------------------------------------------------
1. **No name token.** A segment with no capitalised, all-caps, digit-bearing or
   mark-bearing token is a DESCRIPTION, not a name — "a game subscription
   service" beside "Aperture Cloud®" in the same enumeration. This is the same
   claim :mod:`kgspin_core.execution._seat_surface` makes on the other side
   (there: a surface that is only the artifact's cue is not an instance; here:
   a segment with nothing name-shaped in it is not one either), and on the
   observed beds it is what keeps the appositive glosses out.
2. **A token budget.** :data:`MAX_MEMBER_TOKENS`. A list member is a NAME; a
   clause that runs on past the budget is the row's prose tail, and the
   observed rows carry exactly that ("… as well as other brands that have
   experienced patent-based expirations").
3. **Bracketed spans are removed before splitting.** A parenthetical inside a
   row is a gloss on the member before it, and splitting through it manufactures
   two junk members out of one real one. This LOSES the gloss where the gloss is
   itself a name, which is a real and declared cost.
4. **A segment that overlaps a candidate some detector already born is not
   born again.** Birth here is the FLOOR under detection, never a second
   opinion about it.

NO DOMAIN CONTENT. The separators are the predicate's own
``formation.enumeration`` policy; the row geometry is
:func:`_anchor_bind.colon_list_rows`; the brackets and the name-shape test are
Unicode character classes. Not one token of any filing is spelled here.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, List, Sequence, Tuple

from kgspin_core.execution._word_edges import lower_in_place

__all__ = [
    "LIST_MEMBER_BIRTH",
    "MAX_MEMBER_TOKENS",
    "Member",
    "synthesise_members",
]

#: The ``birth`` provenance value a synthesised candidate carries, and the
#: ledger's reason code.
LIST_MEMBER_BIRTH = "list_member"

#: How many whitespace tokens a synthesised member may carry. Six: the longest
#: real member on the observed beds is four (a brand, a sub-brand, a mark and a
#: category noun), and the shortest prose tail that must be refused is eleven.
MAX_MEMBER_TOKENS = 6

#: Bracket pairs whose content is removed before a row is split. Typographic,
#: not lexical — see refusal 3 in the module docstring.
_BRACKETS = (("(", ")"), ("[", "]"), ("{", "}"))

#: Trimmed from a segment's edges. Everything that is not alphanumeric and not
#: a mark a NAME may legitimately open or close with.
_KEEP_EDGE = "™®℠©+"


@dataclass(frozen=True)
class Member:
    """One synthesised list member: its surface and its row-relative span."""

    surface: str
    span: Tuple[int, int]
    #: The separator text that preceded it in the row, "" for the first.
    separator: str = ""


def _blank_brackets(text: str) -> str:
    """``text`` with bracketed content replaced by spaces — offsets preserved.

    Unbalanced opens run to the end of the row, which is the conservative
    reading: a row that opens a bracket and never closes it has lost its
    closing cell to the render, and everything after the open is gloss.
    """
    out = list(text)
    for open_ch, close_ch in _BRACKETS:
        depth = 0
        for index, ch in enumerate(out):
            if ch == open_ch:
                depth += 1
                out[index] = " "
            elif ch == close_ch and depth:
                depth -= 1
                out[index] = " "
            elif depth:
                out[index] = " "
    return "".join(out)


def _has_name_token(segment: str) -> bool:
    """Does any token of ``segment`` look like a NAME rather than a common noun?

    Capitalised, all-caps, digit-bearing or mark-bearing. The test is on the
    text as the FILING wrote it, which is the only evidence a list row offers
    about which of its segments name something.
    """
    for raw in segment.split():
        token = raw.strip(".,;:'\"()[]{}")
        if not token:
            continue
        if any(ch.isdigit() for ch in token):
            return True
        if any(ch in _KEEP_EDGE for ch in token):
            return True
        letters = [ch for ch in token if ch.isalpha()]
        if not letters:
            continue
        if letters[0].isupper():
            return True
    return False


def _split_points(text: str, policy: Any) -> List[Tuple[int, int, str]]:
    """``(start, end, separator text)`` of every separator occurrence.

    Punctuation separators match as characters; word separators match whole,
    case-folded — the same split :func:`_object_enumeration._gap_is_a_link`
    applies when it judges a gap, read forwards instead of backwards.
    """
    out: List[Tuple[int, int, str]] = []
    marks = set(policy.marks)
    for index, ch in enumerate(text):
        if ch in marks:
            out.append((index, index + 1, ch))
    lowered = lower_in_place(text)
    for word in policy.words:
        start = 0
        while True:
            at = lowered.find(word, start)
            if at < 0:
                break
            before = text[at - 1] if at else " "
            after = text[at + len(word)] if at + len(word) < len(text) else " "
            if not (before.isalnum() or after.isalnum()):
                out.append((at, at + len(word), word))
            start = at + len(word)
    out.sort()
    return out


def _trim(text: str, start: int, end: int) -> Tuple[str, int, int]:
    """Trim a segment's edges to its name core, carrying the offsets along."""
    while start < end and not (text[start].isalnum() or text[start] in _KEEP_EDGE):
        start += 1
    while end > start and not (text[end - 1].isalnum() or text[end - 1] in _KEEP_EDGE):
        end -= 1
    return text[start:end], start, end


#: At most this many lower-case modifier words follow a leading determiner ("the modular X"), as the
#: enumeration walk's own item lead (``_object_enumeration.MAX_ITEM_MODIFIERS``)
MAX_LEAD_MODIFIERS = 2


def _name_phrase(text: str, lo: int, hi: int, policy: Any) -> Tuple[str, int, int]:
    """A trimmed segment cut to the name it carries, offsets kept.

    A leading declared determiner (``policy.lead_words``; with up to :data:`MAX_LEAD_MODIFIERS` lower-case
    modifiers after it) or declared title (``policy.lead_titles``) is the item's lead, not its name, and is
    dropped ("the Kestine Solution" -> "Kestine Solution"). The member ends at the first declared function word
    (``policy.stop_words``) after a name token ("the Vessal Solution to clients" -> "Vessal Solution"): the row
    ran on past the noun phrase. With none declared the segment is returned as it was."""
    words = getattr(policy, "lead_words", frozenset()) or frozenset()
    titles = getattr(policy, "lead_titles", frozenset()) or frozenset()
    stops = getattr(policy, "stop_words", frozenset()) or frozenset()
    if not (words or titles or stops):
        return text[lo:hi], lo, hi
    toks = [(m.start() + lo, m.end() + lo) for m in re.finditer(r"\S+", text[lo:hi])]
    i, seen_det, mods = 0, False, 0
    while i < len(toks) - 1:
        w = text[toks[i][0]:toks[i][1]]
        low = w.casefold()
        if mods == 0 and (low in titles or low.rstrip(".") in titles):
            i += 1
            continue
        if mods == 0 and low in words:
            seen_det = True
            i += 1
            continue
        if seen_det and w.isalpha() and w.islower() and mods < MAX_LEAD_MODIFIERS:
            mods += 1
            i += 1
            continue
        break
    j = i
    named = False
    while j < len(toks):
        w = text[toks[j][0]:toks[j][1]]
        if named and w.casefold() in stops:
            break
        named = named or _has_name_token(w)
        j += 1
    if j <= i:
        return "", lo, lo
    a, b = toks[i][0], toks[j - 1][1]
    return _trim(text, a, b)


def synthesise_members(
    *,
    row_text: str,
    region: int,
    occurrences: Sequence[Tuple[int, int, Any]],
    policy: Any,
    max_tokens: int = MAX_MEMBER_TOKENS,
) -> List[Member]:
    """The members of one bound list row that NO detector born.

    ``occurrences`` is the caller's own ``(start, end, candidate)`` index for
    this row, sentence-relative and sorted — the same structure
    :func:`_object_enumeration.enumerate_constituents` consumes, so the two
    producers agree about what is already on the wire.

    Returns an empty list — the common answer — for a row whose members were
    all born, for a row with no separator and nothing name-shaped in it, and
    always when the predicate's enumeration policy is unarmed.
    """
    if not policy.enabled or not row_text:
        return []
    region = max(0, int(region))
    scan = _blank_brackets(row_text)
    bounds: List[Tuple[int, int, str]] = []
    cursor = region
    separator = ""
    for start, end, text in _split_points(scan[region:], policy):
        bounds.append((cursor, region + start, separator))
        cursor, separator = region + end, text
    bounds.append((cursor, len(scan), separator))

    # A candidate spanning TWO OR MORE of the row's segments — across the list's own separator ("<A> and <B>"
    # coalesced into one slug on fan-out) — is a span over several members, not a member: it never
    # counts as having born a segment, so the members it hides are born.
    def _segments_covered(a: int, b: int) -> int:
        return sum(1 for s0, s1, _sep in bounds if a < s1 and s0 < b and s1 > s0)

    occurrences = [(a, b, o) for a, b, o in occurrences if _segments_covered(a, b) < 2]

    out: List[Member] = []
    for start, end, sep in bounds:
        surface, lo, hi = _trim(scan, start, end)
        if surface:
            surface, lo, hi = _name_phrase(scan, lo, hi, policy)
        if not surface:
            continue
        if len(surface.split()) > int(max_tokens):
            continue
        if not _has_name_token(surface):
            continue
        if any(a < hi and lo < b for a, b, _obj in occurrences):
            continue
        # The surface the caller carries is the ROW's own text, never the
        # bracket-blanked scan: blanking is how the row is SPLIT, not what the
        # document says. The two agree on every character outside a bracket,
        # and a member whose span reached into one was refused above.
        out.append(Member(surface=row_text[lo:hi], span=(lo, hi), separator=sep))
    return out
