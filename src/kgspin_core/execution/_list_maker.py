"""A LIST MEMBER'S MAKER — the co-member invariant extended to maker/product.

The co-member invariant (``_coordinated_pair``) says two members of one coordination are
never each other's subject and object. Its maker/product form, measured on the five
tuning filings (six NOISE edges on one sentence; names invented here):

    "NMS semi-custom SoC products power the Zentra PlayBox® 5, the Orvo ®
     Arcline S™ and X™ game consoles, as well as the Kestrel Trek Deck PC."

formed ``kestrel corporation offers playbox 5``, ``zentra offers arcline s``,
``northwind micro systems inc offers the kestrel trek deck`` … — every maker the
sentence names paired with every product it names. THE RULE: in a list, a member's
maker is the name written INSIDE its own member span (``Zentra PlayBox 5``,
``the Kestrel Trek Deck``) — or, when the member names none, whatever seats it
otherwise (the registrant of a claiming cue, the clause subject) — and NEVER the
name written inside ANOTHER member's span.

STRUCTURE ONLY. "Inside the member span" is orthography: a subject-seat name whose
mention lies inside the member's mention, or immediately before it with nothing
but whitespace or a mark between (no letter, digit or list separator). No word of
any filing, no gazetteer; the list separators are the pack's (``_pieces``).
"""

from __future__ import annotations

from typing import AbstractSet, Any, Iterable, List, Optional, Pattern, Sequence, Set, Tuple

from kgspin_core.execution._list_unit import _pieces

__all__ = [
    "LIST_MAKER",
    "MAKER_OUTSIDE_MEMBER",
    "ANOTHER_MEMBERS_MAKER",
    "Mention",
    "makers_in_span",
    "maker_refusal",
    "same_maker",
]

#: The R10 mechanism (admit) and its two reason codes.
LIST_MAKER = "list_maker"
#: the member names its own maker, and the edge's subject is someone else
MAKER_OUTSIDE_MEMBER = "maker_outside_member"
#: the member names no maker, and the edge's subject is the maker another member names
ANOTHER_MEMBERS_MAKER = "another_members_maker"

#: characters that may stand between a maker's name and the member it makes:
#: anything that is not a letter, a digit or a list separator
_SEPARATORS = ",;:()"

#: (start, end, identity) — a mention, sentence-relative
Mention = Tuple[int, int, str]


def _adjacent(text: str, end: int, start: int, clitic: Optional[Pattern[str]] = None) -> bool:
    """A maker ending at ``end`` is written right before a member starting at ``start``: the gap holds no letter,
    digit or list separator - or the gap is EXACTLY a possessive clitic and
    whitespace, ``clitic`` being the pattern the language pack's ``possessive_clitics`` compile to
    (``ParserFacts.clitic_space``; core writes no apostrophe and no letter). The caller passes only makers the entity
    layer already holds as subject-eligible candidates, so the apostrophe alone triggers nothing."""
    if end > start:
        return False
    gap = text[end:start]
    if clitic is not None and clitic.fullmatch(gap):
        return True
    return all(not c.isalnum() and c not in _SEPARATORS for c in gap)


def makers_in_span(text: str, member: Tuple[int, int], makers: Iterable[Mention],
                   member_identity: str, clitic: Optional[Pattern[str]] = None) -> Set[str]:
    """The maker identities written INSIDE ``member``'s span: a maker mention lying
    within it, or ending right before it with only whitespace / marks between."""
    a, b = member
    out: Set[str] = set()
    for s, e, ident in makers:
        if ident == member_identity:
            continue
        if (a <= s and e <= b and (s, e) != (a, b)) or _adjacent(text, e, a, clitic):
            out.add(ident)
    return out


def same_maker(maker: str, subject: str, drop: Iterable[str] = (),
               trailing_drop: Iterable[str] = ()) -> bool:
    """Is the in-span maker the edge's SUBJECT written another way? Orthography only:
    the same identity; the maker's tokens a subset of the subject's name tokens
    (`jpmorgan` of `jpmorgan chase co`); or the maker is the INITIALISM of the
    subject's name tokens, less the pack's function words ``drop`` (anywhere) and its
    legal forms ``trailing_drop`` (only as the name's trailing
    designation) (`nms` of `northwind micro systems inc`)."""
    if maker == subject:
        return True
    m = [t for t in maker.split(":", 1)[-1].split() if t]
    s = [t for t in subject.split(":", 1)[-1].split() if t]
    if not m or not s:
        return False
    if set(m) <= set(s):
        return True
    dropped = set(drop)
    trail = set(trailing_drop)
    end = len(s)
    while end > 1 and s[end - 1] in trail:
        end -= 1
    core = [t for t in s[:end] if t not in dropped]
    return len(m) == 1 and len(core) >= 2 and m[0] == "".join(t[0] for t in core)


def maker_refusal(text: str, *, subject: str, obj: str,
                  object_mentions: Sequence[Mention],
                  maker_mentions: Sequence[Mention],
                  connectors: Sequence[str],
                  drop: Iterable[str] = (),
                  trailing_drop: Iterable[str] = (),
                  registrant: Optional[str] = None,
                  clitic: Optional[Pattern[str]] = None,
                  own_possessor: AbstractSet[str] = frozenset(),
                  maker_before: bool = True) -> Optional[Tuple[str, List[str]]]:
    """``(reason_code, makers)`` when the edge ``subject -> obj`` breaks the rule in
    this sentence, else None.

    A member that names no maker takes the maker
    of the NEAREST member written before it that names one ("Maker1 X1 and X2" - X2 is
    Maker1's), and is judged as if it named that maker (``maker_outside_member`` with
    the inherited maker). ``maker_before`` is the reading order, from the language
    pack's word order (the subject's side of its verb); False looks after the member.
    Inheritance stops at a member that carries its own possessor (``own_possessor``:
    the identities whose member span has a possessive dependent or a possessive clitic
    before it; the caller reads both from the pack) - the object itself, or one met on
    the way. Only a member with no maker-naming member before it keeps the earlier
    rule (the registrant, ``another_members_maker``). ``clitic``: part 1B, see
    :func:`_adjacent`.

    ``object_mentions`` are the mentions of every candidate eligible for the
    predicate's OBJECT seat, ``maker_mentions`` of every candidate eligible for its
    SUBJECT seat. The rule applies only inside a LIST: the object seat's mentions
    stand in at least two separator-delimited pieces of the sentence. ``registrant``
    (the protagonist's identity) is the maker of every member that names none — the
    plan's "the registrant of a claiming cue" — so it is never "another member's
    maker"; a member that names ANOTHER maker is still not the registrant's.
    """
    pieces = _pieces(text, 0, len(text), connectors)

    def piece_of(pos: int) -> int:
        for i, (pa, pb) in enumerate(pieces):
            if pa <= pos < pb:
                return i
        return -1

    member_pieces = {piece_of(s) for s, _e, _i in object_mentions}
    member_pieces.discard(-1)
    if len(member_pieces) < 2:
        return None
    own = [(s, e) for s, e, i in object_mentions if i == obj]
    if not own:
        return None
    mine: Set[str] = set()
    for span in own:
        mine |= makers_in_span(text, span, maker_mentions, obj, clitic)
    drop = tuple(drop)
    if mine:
        if any(same_maker(m, subject, drop, trailing_drop) for m in mine):
            return None
        return MAKER_OUTSIDE_MEMBER, sorted(mine)
    inherited = _inherited_maker(text, own, obj, object_mentions, maker_mentions, member_pieces, piece_of,
                                 clitic, own_possessor, maker_before)
    if inherited:
        if any(same_maker(m, subject, drop, trailing_drop) for m in inherited):
            return None
        return MAKER_OUTSIDE_MEMBER, sorted(inherited)
    others: Set[str] = set()
    for s, e, ident in object_mentions:
        if ident == obj:
            continue
        others |= makers_in_span(text, (s, e), maker_mentions, ident, clitic)
    if subject == registrant:
        return None
    if any(same_maker(m, subject, drop, trailing_drop) for m in others):
        return ANOTHER_MEMBERS_MAKER, sorted(others)
    return None


def _inherited_maker(text: str, own: Sequence[Tuple[int, int]], obj: str, object_mentions: Sequence[Mention],
                     maker_mentions: Sequence[Mention], member_pieces: AbstractSet[int], piece_of: Any,
                     clitic: Optional[Pattern[str]], own_possessor: AbstractSet[str],
                     maker_before: bool) -> Set[str]:
    """The makers named by the nearest list member before ``obj`` (in reading order) that
    names one; empty when ``obj`` carries its own possessor, when a member carrying its own possessor stands between,
    or when no member before it names a maker. Mentions overlapping ``obj``'s own span (a name inside it) are not
    members of their own."""
    if obj in own_possessor:
        return set()
    a0 = min(s for s, _e in own)
    b0 = max(e for _s, e in own)
    cands = []
    for s, e, ident in object_mentions:
        if ident == obj or (s < b0 and a0 < e) or piece_of(s) not in member_pieces:
            continue
        if (maker_before and e <= a0) or (not maker_before and s >= b0):
            cands.append((a0 - e if maker_before else s - b0, s, e, ident))
    for _dist, s, e, ident in sorted(cands):
        named = makers_in_span(text, (s, e), maker_mentions, ident, clitic)
        if named:
            return named
        if ident in own_possessor:
            return set()
    return set()

