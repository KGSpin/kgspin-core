"""LIST CO-TYPING — a cue-headed list is ONE structural unit, and its members vote on each other.

Design: typing stays a distribution; the seat is the prior.

WHAT WAS WRONG
--------------
JNJ's "Key products in the Innovative Medicine segment include: REMICADE
(infliximab), …; SPRAVATO (Esketamine), …" names twenty-odd products. The
ent-first type signature asks each member, alone, whether it is ALREADY settled
as the object type; a zero-shot model reads a capitalised drug brand as a
company, so REMICADE settled COMPANY, SPRAVATO stayed UNKNOWN, and nothing
formed. The relationship's declared object-seat prior was cast only where a
seat was filled — never on a list's members — and nothing let the members of
one list say what the list is.

THE MECHANISM, IN TWO VOTES
---------------------------
1. **The seat prior on every member.** When a declared cue heads a list and the
   subject seat is the registrant's (the predicate's declared
   ``formation.subject_coreference``), the object seat's declared types are cast
   on EVERY member (family ``seat_prior``, basis ``cue_claim``) — not on the
   member beside the cue.
2. **The ``sibling`` family — the list's EXPECTED TYPE** (it replaces the 2026-09-17
   "share of siblings without contrary evidence" rule and the 2026-09-22
   settled-majority source). Each member's OWN evidence (its live typing markers
   minus ``seat_prior`` and ``sibling``, pooled as ``observe()`` pools) becomes a
   per-type share; the shares are averaged over the members that carry own
   evidence; the argmax is the list's type when it passes ``minimum_members`` and
   ``min_margin``; and every member — none withheld — receives one ``sibling``
   vote for that type, raw score = its leave-one-out expected share. Quorum
   counts families, so the list is one independent observer beside the models;
   a member whose own evidence outweighs the list keeps its type — the
   observation, not this module, decides — and the per-member finding
   ``list_member_typed_against_list`` records it.

The weight is the artifact's: ``evidence_weights.<T>.sibling``. Core branches on no type.

WHAT A LIST IS (orthography only)
---------------------------------
* a COLON list: a declared cue, then ``:`` in the same clause; each ``;``-segment
  after it opens on a member;
* a COMMA list: a declared cue followed directly by a member;
and inside either, a chain of members joined by ``,`` or the pack's
``list_delimiters`` words, each member optionally followed by one parenthetical.
A piece that does not open on a recorded span is stepped over while it is short
(at most :data:`MAX_REFUSED_PIECE_TOKENS` tokens) and stands between two
separators; a longer piece, or the last one, ends the chain (on
both paths). Tables are out of this module (a column is the same unit; it lands
after prose lists measure).

COMPLEXITY: one pass over the sentence to cut pieces, one dictionary of spans by
start offset, one running sum of the dominant type's share —
O(characters + members × types) per list, no per-member rescans.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import (Any, Callable, Collection, Dict, Iterable, List, Mapping, NamedTuple, Optional,
                    Sequence, Tuple)

from kgspin_core.execution._anchor_bind import UNIT_MASKED
from kgspin_core.execution._word_edges import lower_in_place

__all__ = [
    "LIST_UNIT_COLON",
    "LIST_UNIT_COMMA",
    "LIST_UNIT_COLON_ROWS",
    "LIST_UNIT_MEMBER",
    "LIST_MEMBER_SETTLED_OUTSIDE_SEAT",
    "SIBLING_FAMILY",
    "SIBLING_VOTE",
    "ListUnit",
    "LIST_OWNER",
    "LIST_OWNER_CATEGORY_HEAD",
    "find_list_unit",
    "members_in_region",
    "row_category_labels",
    "ListVote",
    "LIST_MEMBER_TYPED_AGAINST_LIST",
    "LIST_TYPE_DISAGREES_WITH_SEAT",
    "TYPE_SOURCE_EXPECTED_VALUE",
    "leave_one_out_share",
    "leave_one_out_shares",
    "list_expected_type",
    "member_type_shares",
    "sibling_markers",
]

#: The R4 evidence family, declared in ``capabilities/evidence_families.py``.
SIBLING_FAMILY = "sibling"
#: Reason code of the per-member vote event.
SIBLING_VOTE = "sibling_vote"
#: Reason code of a list-unit member seated in the object seat.
LIST_UNIT_MEMBER = "list_unit_member"
#: Reason code of the admission refusal when a member's final verdict did not
#: settle in the seat's types (its own evidence outweighed the list's).
LIST_MEMBER_SETTLED_OUTSIDE_SEAT = "list_member_settled_outside_seat"
LIST_UNIT_COLON = "colon_list"
LIST_UNIT_COMMA = "comma_list"
#: A colon list whose members stand on the layout ROWS a colon-ended cue header
#: opens (item 2); the header itself holds none.
LIST_UNIT_COLON_ROWS = "colon_list_rows"
#: The mechanism that
#: records a refused list OWNER, and its reason code when the refused candidate
#: is the label of one of the list's own rows (a category of the list).
LIST_OWNER = "list_owner"
LIST_OWNER_CATEGORY_HEAD = "category_head"

_PAREN = re.compile(r"\s*\([^()]{0,160}\)")


@dataclass(frozen=True)
class ListUnit:
    kind: str
    #: sentence-relative offset where the members region starts
    region_start: int
    #: ``(start, end, obj)`` per member, sentence-relative, in document order
    members: Tuple[Tuple[int, int, Any], ...]
    #: ``(start, end, tokens)`` per short piece the no-birth chain stepped over
    #: (empty on the birth path). The caller ledgers them.
    skipped: Tuple[Tuple[int, int, int], ...] = ()


def _pieces(text: str, start: int, stop: int, connectors: Sequence[str]) -> List[Tuple[int, int]]:
    """Cut ``text[start:stop]`` at ``,`` and at the connector words, keeping offsets."""
    words = sorted({c.strip().lower() for c in connectors if c and c.strip()},
                   key=len, reverse=True)
    pattern = r"," + "".join(rf"|\b{re.escape(w)}\b" for w in words)
    cuts = [(m.start(), m.end()) for m in re.finditer(pattern, text[start:stop], re.IGNORECASE)]
    out, at = [], start
    for a, b in cuts:
        # a delimiter inside a parenthetical does not separate members
        seg = text[at:start + a]
        if seg.count("(") > seg.count(")"):
            continue
        out.append((at, start + a))
        at = start + b
    out.append((at, stop))
    return out


#: ``several(start, end, obj)``: is this recorded span one stretch over several names ("<A> and <B>" read as one),
#: not one name? The caller's own rule; without it every recorded span is one name.
Several = Callable[[int, int, Any], bool]


class _Items(NamedTuple):
    """One list's pieces: ``pieces[:stop]`` are its items; what stands behind ``stop`` is read only for a member that
    re-enters on the list's own signature (:func:`_resume_after_gloss`). ``last``: the list ends with this segment."""
    pieces: List[Tuple[int, int]]
    stop: int
    last: bool = False


def _items(text: str, start: int, stop: int, connectors: Sequence[str], spans: Sequence[Tuple[int, int, Any]],
           several: Optional[Several] = None) -> _Items:
    """A LIST ENDS WITH THE ITEM ITS FIRST JOINING WORD BRINGS IN: in "<A>, <B> and <C>, and <D> attended" the first
    "and" brings in <C>, so <D> belongs to the next statement. A joining word is a delimiter written with letters; a
    mark (the comma) joins nothing. One inside a recorded name ("<Marrow and Velt Corporation>") is part of the name."""
    pieces = _pieces(text, start, stop, connectors)
    joined, seen = False, 0
    for i, (a, b) in enumerate(pieces):
        if i and not joined:
            x = pieces[i - 1][1]                       # the delimiter that opens this piece is text[x:a]
            joined = text[x].isalpha() and not any(
                s <= x and a <= e and not (several is not None and several(s, e, o)) for s, e, o in spans)
        if text[a:b].strip():
            seen += 1
            if joined:
                # a segment the joining word opens ("<A>; <B>; and <C>") is the list's last
                return _Items(pieces, i + 1, seen == 1)
    return _Items(pieces, len(pieces))


def _segments(text: str, start: int, connectors: Sequence[str], spans: Sequence[Tuple[int, int, Any]],
              several: Optional[Several] = None) -> Iterable[Tuple[int, _Items]]:
    """The ``;`` segments of a list from ``start``, up to its last: ``(segment start, its items)``."""
    for seg in re.finditer(r"[^;]+", text[start:]):
        items = _items(text, start + seg.start(), start + seg.end(), connectors, spans, several)
        yield start + seg.start(), items
        if items.last:
            return


#: A list piece a BIRTH refused (not instance-shaped) still stands between two
#: separators; the chain walks past it only while it is this short — a longer
#: piece is prose, and prose closes a list (item 1).
MAX_REFUSED_PIECE_TOKENS = 6

def _short_inner_piece(text: str, piece: Tuple[int, int], lead: int,
                       live: Sequence[Tuple[int, int]]) -> bool:
    """THE ONE SKIP RULE, both paths: a piece that yields
    no member is stepped over — not a member, nothing born, the chain goes on —
    only while it stands BETWEEN two separators (it is not the last live piece)
    and holds at most :data:`MAX_REFUSED_PIECE_TOKENS` tokens. A longer piece is
    prose, and prose closes a list; the last piece ends the chain either way."""
    return piece != live[-1] and len(text[lead:piece[1]].split()) <= MAX_REFUSED_PIECE_TOKENS


#: A piece the chain stepped over: ``(start, end, tokens)``, sentence-relative.
Skipped = Tuple[int, int, int]


#: ``birth(lead, end, last) -> (start, end, obj) | None`` — the caller's
#: list-member birth (schema v6.3.15 ``formation.list_member_birth``): given a
#: piece that opens on NO recorded span, return the member it births (or an
#: already-born identity it names), or None when the piece is not
#: instance-shaped. Sentence-relative offsets.
Birth = Callable[[int, int, bool], Optional[Tuple[int, int, Any]]]


_WORD = re.compile(r"[0-9A-Za-z]+")


def _abbreviation_period(text: str, start: int, end: int, rest: str,
                         abbreviations: Collection[str]) -> str:
    """``rest`` with the member's own ABBREVIATION PERIOD taken off.

    A member born as ``Vantor Systems Inc`` (the slug birth drops the period)
    leaves ``.`` before the separator; that period completes the member's last
    word, a declared abbreviation, and is not prose. Only a period touching the
    member, only when its last word is in ``abbreviations`` (the pack's dotless
    ``abbreviations`` and the abbreviated ``corporate_legal_forms``, supplied by the caller).
    """
    if not abbreviations or rest[:1] != ".":
        return rest
    words = _WORD.findall(text[start:end])
    if words and words[-1].lower() in abbreviations:
        return rest[1:]
    return rest


#: At most this many declared titles may stand before one list member ("Chairman Dr. <Name>").
MAX_LEAD_TITLES = 3


def _past_titles(text: str, at: int, stop: int, titles: Collection[str]) -> int:
    """The offset after the declared titles written at ``at`` (each a whole phrase followed by
    whitespace), or ``at`` itself when none is. ``titles`` are lower-cased phrases from the bundle: the pack's
    honorifics and the types' own anchor / keyword tokens (the caller supplies them; empty reads as before)."""
    phrases = sorted(titles, key=len, reverse=True)
    pos = at
    for _ in range(MAX_LEAD_TITLES):
        low = lower_in_place(text[pos:stop])
        step = next((len(t) for t in phrases if t and low.startswith(t)
                     and len(low) > len(t) and low[len(t)].isspace()), 0)
        if not step:
            break
        pos += step
        while pos < stop and text[pos].isspace():
            pos += 1
    return pos


def _chain(text: str, pieces: Sequence[Tuple[int, int]],
           spans_at: Mapping[int, Tuple[int, int, Any]],
           birth: Optional[Birth] = None,
           signature: bool = True,
           abbreviations: Collection[str] = (),
           lead_titles: Collection[str] = (),
           skipped: Optional[List[Skipped]] = None,
           ends: Optional[int] = None) -> List[Tuple[int, int, Any]]:
    """Members from consecutive pieces: each must OPEN on a recorded span; the chain
    continues only while a piece holds nothing but its member (and one
    parenthetical).

    With ``birth`` (a cue-CLAIMED unit, schema v6.3.15 ``list_member_birth``) a
    piece that opens on no recorded span is offered to the birth first — its lead
    read past a layout marker. A piece that yields no member (the birth refused
    it, or there is no birth) ends the chain only when it is the last piece or
    longer than :data:`MAX_REFUSED_PIECE_TOKENS` (:func:`_short_inner_piece`): a
    short piece between two separators is still one item of the list ("the <Brand>
    family" between two products; "Sentrycs" no detector recorded, between two
    recorded competitors). Without ``birth`` only a piece holding NO recorded span
    is stepped over (one with a name behind an undeclared word still ends the
    chain), and the skipped piece is never a member
    and births nothing (no birth on comma lists); each one is
    appended to ``skipped`` as ``(start, end, tokens)`` for the caller to ledger —
    this module writes no ledger. ``ends``: how many pieces the list has (:func:`_items`); None = all."""
    members: List[Tuple[int, int, Any]] = []
    covered = -1
    live = [(a, b) for a, b in pieces if text[a:b].strip()]
    for i, (a, b) in enumerate(pieces):
        if not text[a:b].strip():
            continue                 # "; and X": the connector opened the segment
        lead = a + (len(text[a:b]) - len(text[a:b].lstrip()))
        if lead < covered:
            continue                 # inside the previous member's own span (a nested span is not a second member)
        if ends is not None and i >= ends:
            # the list has had its last item; only a member behind a gloss re-enters, on the list's own signature
            if birth is not None and signature and lead not in spans_at and \
                    not _short_inner_piece(text, (a, b), lead, live):
                _resume_after_gloss(text, pieces, (a, b), members, spans_at, birth, live)
            break
        hit = spans_at.get(lead)
        if hit is None and lead_titles:
            # A declared title before the member ("Chairman <Name>", "Dr. <Name>") is not prose;
            # the member is still the recorded span after it.
            past = _past_titles(text, lead, b, lead_titles)
            if past != lead:
                hit = spans_at.get(past)
        if hit is None and birth is not None:
            core = lead
            while core < b and not (text[core].isalnum()):
                core += 1            # a layout marker before the member
            hit = spans_at.get(core) if core < b else None
            if hit is None and core < b:
                hit = birth(core, b, (a, b) == live[-1])
            if hit is None:
                if _short_inner_piece(text, (a, b), lead, live):
                    continue
                if signature and _resume_after_gloss(text, pieces, (a, b), members,
                                                     spans_at, birth, live):
                    return members
                break
        if hit is None:
            # Only an UNRECORDED piece is stepped over: a piece that
            # holds a recorded span behind an undeclared word ("formerly <Name>") is prose
            # around a name, and it still closes the list (the title guard).
            if _short_inner_piece(text, (a, b), lead, live) and \
                    not any(k in spans_at for k in range(lead, b)):
                if skipped is not None:
                    skipped.append((lead, b, len(text[lead:b].split())))
                continue
            break
        members.append(hit)
        covered = hit[1]
        # L3: "<A>/<B>" — a regional or
        # brand-pair alias is a SECOND member, in a claimed unit. Not when the
        # slash token continues with a hyphen ("<X>/<Y>-<Z>": one compound name).
        while birth is not None and text[covered:covered + 1] == "/":
            tok_end = covered
            while tok_end < b and not text[tok_end].isspace():
                tok_end += 1
            if "-" in text[covered:tok_end]:
                break
            nxt = spans_at.get(covered + 1) or birth(covered + 1, b, (a, b) == live[-1])
            if nxt is None or nxt[0] != covered + 1:
                break
            members.append(nxt)
            covered = nxt[1]
        rest = _abbreviation_period(text, hit[0], covered, text[covered:b], abbreviations)
        paren = _PAREN.match(rest)
        if paren:
            rest = rest[paren.end():]
        if birth is not None and _HEAD_NOUN_TAIL.fullmatch(rest):
            # L1: "the <Brand> family" — the born member's own lower-case head noun
            # (at most three words, no punctuation) is not prose; the list goes on.
            continue
        if rest.strip():
            if birth is not None and signature and _resume_after_gloss(
                    text, pieces, (a, b), members, spans_at, birth, live):
                return members
            break
    return members


#: L5: how far after the last cue a declared copula may stand (words).
_COPULA_WINDOW_TOKENS = 4


def _clause_breaks(text: str, abbreviations: Collection[str]) -> bool:
    """Does a clause end inside ``text``: a ``;`` before a space, or a period before one whose word is no declared
    abbreviation ("Orvane Corp. are: ...")?"""
    for m in re.finditer(r"[;.](?=\s)", text):
        words = _WORD.findall(text[:m.start()]) if m.group(0) == "." else ()
        if not words or words[-1].lower() not in abbreviations:
            return True
    return False


def _copula_after(text: str, at: int, copulas: Sequence[str],
                  abbreviations: Collection[str] = ()) -> Optional[int]:
    """L5 — the offset just after a declared copula standing within
    :data:`_COPULA_WINDOW_TOKENS` words of ``at`` with no clause break (``; . :``)
    before it, or None."""
    words = {c.strip().lower() for c in copulas if c and c.strip()}
    for n, m in enumerate(re.finditer(r"\S+", text[at:])):
        if n > _COPULA_WINDOW_TOKENS:
            return None
        tok = m.group(0)
        if tok.lower() in words:
            nxt = at + m.end()
            while nxt < len(text) and text[nxt].isspace():
                nxt += 1
            return nxt
        if re.search(r"[;:]", tok) or _clause_breaks(tok + " ", abbreviations):
            return None
    return None


#: L1: a lower-case head-noun tail after a born member ("<Brand> family").
_HEAD_NOUN_TAIL = re.compile(r"\s+[a-z]+(?:\s+[a-z]+){0,2}\s*")

#: L4: the orthographic signature a member
#: must share to re-enter a chain after a gloss: an ALL-CAPS run of >= 3 letters
#: directly followed by one parenthetical ("SYMTUZA (…)").
_CAPS_PAREN = re.compile(r"\s*([A-Z][A-Z0-9\-/]{2,}(?:\s[A-Z][A-Z0-9\-/]{2,})*)\s*\(")


def _resume_after_gloss(text: str, pieces: Sequence[Tuple[int, int]], current: Tuple[int, int],
                        members: List[Tuple[int, int, Any]],
                        spans_at: Mapping[int, Tuple[int, int, Any]],
                        birth: Birth, live: Sequence[Tuple[int, int]]) -> bool:
    """L4 — inside ONE ``;`` segment of a claimed list, after the chain broke on a
    gloss, a later piece re-enters it only when it opens on the SAME signature every
    member so far is written with (ALL-CAPS run + parenthetical). Appends to
    ``members``; True when one re-entered. Orthography only."""
    if not members or not all(_CAPS_PAREN.match(text[s:]) for s, _e, _o in members):
        return False
    start = [i for i, p in enumerate(pieces) if p == current]
    added = False
    for a, b in pieces[(start[0] + 1 if start else len(pieces)):]:
        m = _CAPS_PAREN.match(text[a:b])
        if not m:
            continue
        lead = a + m.start(1)
        hit = spans_at.get(lead) or birth(lead, b, (a, b) == live[-1])
        if hit is not None and hit[0] == lead:
            members.append(hit)
            added = True
    return added


def members_in_region(text: str, region: int, spans: Iterable[Tuple[int, int, Any]],
                      connectors: Sequence[str],
                      birth: Optional[Birth] = None,
                      abbreviations: Collection[str] = (),
                      several: Optional[Several] = None) -> List[Tuple[int, int, Any]]:
    """The members of ONE list row: from ``region`` (after the row's own label
    colon, if any), each ``;``-segment chained exactly as a colon list's
    segments are in :func:`find_list_unit`. Sentence-relative."""
    spans = list(spans)
    spans_at: Dict[int, Tuple[int, int, Any]] = {}
    for s, e, o in spans:
        if s not in spans_at or e > spans_at[s][1]:
            spans_at[s] = (s, e, o)
    members: List[Tuple[int, int, Any]] = []
    for _at, items in _segments(text, region, connectors, spans, several):
        members.extend(_chain(text, items.pieces, spans_at, birth, abbreviations=abbreviations,
                              ends=items.stop))
    return members


def find_list_unit(text: str, cue_hits: Iterable[Tuple[int, int]],
                   spans: Iterable[Tuple[int, int, Any]],
                   connectors: Sequence[str],
                   birth: Optional[Birth] = None,
                   copulas: Sequence[str] = (),
                   abbreviations: Collection[str] = (),
                   several: Optional[Several] = None) -> Optional[ListUnit]:
    """The cue-headed list in one sentence, or ``None``.

    ``cue_hits`` are ``(start, end)`` of the declared cues present;
    ``spans`` are every recorded occurrence ``(start, end, obj)``, sentence-relative.
    A list needs two members, and ends with the item its first joining word brings in (:func:`_items`).
    """
    hits = sorted(cue_hits)
    if not hits:
        return None
    spans = list(spans)
    spans_at: Dict[int, Tuple[int, int, Any]] = {}
    for s, e, o in spans:
        if s not in spans_at or e > spans_at[s][1]:
            spans_at[s] = (s, e, o)
    first = hits[0][0]
    colon = text.find(":", first)
    if colon >= 0 and not _clause_breaks(text[first:colon], abbreviations):
        members: List[Tuple[int, int, Any]] = []
        seg_start = colon + 1
        for _at, items in _segments(text, seg_start, connectors, spans, several):
            members.extend(_chain(text, items.pieces, spans_at, birth, abbreviations=abbreviations,
                                  ends=items.stop))
        if len(members) >= 2:
            return ListUnit(LIST_UNIT_COLON, seg_start, tuple(members))
        # a colon that heads no list (fewer than two members after it) is not the list's header: the cue's own
        # comma list is still read below
    for _s, end in reversed(hits):
        lead = end + (len(text[end:]) - len(text[end:].lstrip()))
        if lead not in spans_at and birth is not None and copulas:
            # L5: "<cued subject> are A, B, C" —
            # a DECLARED copula (the pack's `copulas` block) within
            # _COPULA_WINDOW_TOKENS words of the last cue, in the same clause, opens
            # the list after it; the copula is the claim, so the list may open on a
            # BORN member (the first brand is not swallowed by the header).
            cop = _copula_after(text, end, copulas, abbreviations)
            if cop is not None:
                stop = text.find(";", cop)
                stop = len(text) if stop < 0 else stop
                items = _items(text, cop, stop, connectors, spans, several)
                members = _chain(text, items.pieces, spans_at, birth, abbreviations=abbreviations, ends=items.stop)
                if len(members) >= 2:
                    return ListUnit(LIST_UNIT_COMMA, cop, tuple(members))
        if lead not in spans_at:
            # A COMMA list opens on a recorded span directly after the cue
            # — in birth mode too: a born piece may CONTINUE a list,
            # never open one — measured 2026-09-22, opening on a birth turned
            # every claimed sentence with capitalised prose into a "list"
            # ("… including under the <Act>, the <Program>, …").
            continue
        stop = text.find(";", lead)
        stop = len(text) if stop < 0 else stop
        items = _items(text, lead, stop, connectors, spans, several)
        members = _chain(text, items.pieces, spans_at, birth, abbreviations=abbreviations, ends=items.stop)
        if len(members) >= 2:
            return ListUnit(LIST_UNIT_COMMA, lead, tuple(members))
        if birth is None:
            return None
        # birth mode: a later cue ("... to its clients") heads no list; the
        # earlier one may — the same walk the recorded-span rule makes by
        # skipping a cue no span follows.
    return None


# ── THE LIST EXPECTED-TYPE VOTE ──────────────────────
#
# On EVERY recognised unit, bound and unbound:
#   1. each member's OWN evidence — every live typing marker except the families
#      `seat_prior` and `sibling`, calibrated and pooled exactly as `observe()`
#      pools — normalised to a per-type share (:func:`member_type_shares`);
#   2. the shares averaged over the members that CARRY own evidence; dominant =
#      argmax; guards `minimum_members` (STRUCTURAL schema default, counted over
#      evidence-carrying members only, Q6) and `min_margin` (TUNABLE bundle slot
#      `list_vote.min_margin`; dominant minus runner-up) (:func:`list_expected_type`);
#   3. a `sibling` marker of the dominant type on EVERY member — no-evidence
#      members included, none withheld — raw score = the member's leave-one-out
#      expected share (:func:`leave_one_out_shares`, :func:`sibling_markers`).
# Core holds no number: both guards are the caller's parameters.

#: The schema's `sibling.applies_when.type_source` (6.3.42, STRUCTURAL).
TYPE_SOURCE_EXPECTED_VALUE = "list_expected_value"
#: Families that never enter a member's OWN evidence (the list's own vote and the
#: relationship's expectation are not observations of the member).
#: The relationship's own votes (`role`, `seat_prior`) and the list vote
#: (`sibling`) are never a member's own evidence — `role` was missing until the role vote moved before the collapse.
NOT_OWN_EVIDENCE = frozenset({"seat_prior", "role", SIBLING_FAMILY})
#: Refusal reasons of :func:`list_expected_type` (``why``); the first two are also
#: the guard events' reason codes (`sibling_vote/below_minimum_members`,
#: `sibling_vote/below_min_margin`). ``no_member_evidence`` is ledgered under
#: ``below_minimum_members`` (zero evidence-carrying members is below any minimum).
SIBLING_BELOW_MINIMUM_MEMBERS = "below_minimum_members"
SIBLING_BELOW_MIN_MARGIN = "below_min_margin"
SIBLING_NO_MEMBER_EVIDENCE = "no_member_evidence"
#: The two FINDING events (names fixed): per unit, the list's dominant
#: type falls outside the object seat's types; per member, the member's final
#: type differs from its unit's dominant type.
LIST_TYPE_DISAGREES_WITH_SEAT = "list_type_disagrees_with_seat"
LIST_MEMBER_TYPED_AGAINST_LIST = "list_member_typed_against_list"
#: Reason code of a short piece the no-birth chain stepped over.
LIST_PIECE_SKIPPED = "piece_skipped"


class ListVote(NamedTuple):
    """The unit's expected type. ``ev`` is the mean share per type over the
    evidence-carrying members; ``why`` is :data:`TYPE_SOURCE_EXPECTED_VALUE` when
    the unit casts, else the refusal reason (nothing is cast)."""
    dominant: Optional[str]
    ev: Dict[str, float]
    margin: float
    why: str
    evidence_members: int
    #: The dominant's family siblings left out of the runner-up (the collapse's
    #: within-family rule), and whether no type outside that family stands in the pool at all
    siblings_excluded: Tuple[str, ...] = ()
    uncontested: bool = False

    @property
    def casts(self) -> bool:
        return self.why == TYPE_SOURCE_EXPECTED_VALUE

    @property
    def share(self) -> float:
        return float(self.ev.get(self.dominant, 0.0)) if self.dominant else 0.0


def member_type_shares(distribution: Mapping[str, float]) -> Dict[str, float]:
    """One member's own pooled per-type mass normalised to sum 1; empty when the
    member carries no own evidence (no positive mass)."""
    masses = {str(t): float(m) for t, m in distribution.items() if float(m) > 0.0}
    total = sum(masses.values())
    if total <= 0.0:
        return {}
    return {t: m / total for t, m in masses.items()}


def list_expected_type(shares_per_member: Sequence[Mapping[str, float]], *,
                       minimum_members: int, min_margin: float,
                       parent_of: Optional[Mapping[str, str]] = None,
                       families_contested: Collection[str] = ()) -> ListVote:
    """Mean share per type over the members that carry own evidence (Q6: only
    those count toward ``minimum_members`` and enter the denominator); argmax with
    a deterministic tie-break (sorted type name — a tie is margin 0, so it casts
    nothing whenever ``min_margin > 0``). A margin strictly below ``min_margin``
    casts nothing; at the value it casts. O(members × types).

    THE COLLAPSE'S WITHIN-FAMILY RULE
    (`algebra.observation.observe`, `within_family_siblings_excluded`): with
    ``parent_of`` (the ontology's ``children_by_parent`` map, the one the collapse
    reads), the runner-up is the best type OUTSIDE the dominant's family; siblings
    do not contest. A dominant with no type outside its family is uncontested and
    casts whatever its margin. A family in ``families_contested`` (a member carries
    a master-data identity vote in it — the collapse's own exception) is read
    exactly as before: its siblings contest."""
    carrying = [s for s in shares_per_member if s]
    n = len(carrying)
    if n == 0:
        return ListVote(None, {}, 0.0, SIBLING_NO_MEMBER_EVIDENCE, 0)
    sums: Dict[str, float] = {}
    for s in carrying:
        for t, v in s.items():
            sums[t] = sums.get(t, 0.0) + float(v)
    ev = {t: v / n for t, v in sums.items()}
    ranked = sorted(ev.items(), key=lambda kv: (-kv[1], kv[0]))
    dominant, top = ranked[0]
    rivals = ranked[1:]
    excluded: Tuple[str, ...] = ()
    uncontested = False
    family = (parent_of or {}).get(dominant)
    if family is not None and family not in set(families_contested):
        excluded = tuple(t for t, _v in rivals if parent_of.get(t) == family)
        if excluded:
            rivals = [(t, v) for t, v in rivals if parent_of.get(t) != family]
            uncontested = not rivals
    margin = top - (rivals[0][1] if rivals else 0.0)
    if n < int(minimum_members):
        return ListVote(dominant, ev, margin, SIBLING_BELOW_MINIMUM_MEMBERS, n, excluded, uncontested)
    if margin < float(min_margin) and not uncontested:
        return ListVote(dominant, ev, margin, SIBLING_BELOW_MIN_MARGIN, n, excluded, uncontested)
    return ListVote(dominant, ev, margin, TYPE_SOURCE_EXPECTED_VALUE, n, excluded, uncontested)


def leave_one_out_shares(shares_per_member: Sequence[Mapping[str, float]],
                         dominant: str) -> List[float]:
    """Per member, the mean of ``dominant``'s share over the OTHER
    evidence-carrying members; a member with no own evidence reads the full mean
    (it fed nothing). One running sum, then O(1) per member — the
    O(members) bound."""
    total, n = 0.0, 0
    for s in shares_per_member:
        if s:
            total += float(s.get(dominant, 0.0))
            n += 1
    out: List[float] = []
    for s in shares_per_member:
        if not s:
            out.append(total / n if n else 0.0)
        elif n > 1:
            out.append((total - float(s.get(dominant, 0.0))) / (n - 1))
        else:
            out.append(0.0)
    return out


def leave_one_out_share(shares_per_member: Sequence[Mapping[str, float]], index: int,
                        dominant: str) -> float:
    """:func:`leave_one_out_shares` for one member (O(members); a caller voting a
    whole unit uses the list form)."""
    return leave_one_out_shares(shares_per_member, dominant)[index]


def sibling_markers(members: Sequence[Any], vote: ListVote, loo: Sequence[float], *,
                    unit_key: str, predicate: Optional[str] = None) -> List[Any]:
    """Cast ONE ``sibling`` marker of the unit's dominant type on each member —
    no-evidence members included (Q6), none withheld — raw score = its
    leave-one-out expected share. Idempotent per (member, type): one list type,
    one vote, however many cues or recognisers read the unit. Returns the markers
    cast (a member whose leave-one-out share is 0 carries no mass and gets none)."""
    from kgspin_core.algebra.markers import Derivation, EvidenceMarker

    if not vote.casts or vote.dominant is None:
        return []
    type_name = vote.dominant
    source_id = f"{SIBLING_FAMILY}:{TYPE_SOURCE_EXPECTED_VALUE}:{type_name}"
    out: List[Any] = []
    for i, obj in enumerate(members):
        share = float(loo[i]) if i < len(loo) else 0.0
        if obj is None or share <= 0.0:
            continue
        if any(m.family == SIBLING_FAMILY and m.type_name == type_name
               and str(m.source_id) == source_id for m in obj.markers.live()):
            continue
        detail = {"type_source": TYPE_SOURCE_EXPECTED_VALUE, "list_unit": unit_key,
                  "members": len(members), "ev": round(vote.share, 6),
                  "margin": round(float(vote.margin), 6), "loo_share": round(share, 6)}
        if predicate:
            detail["predicate"] = predicate
        marker = obj.markers.append(EvidenceMarker(
            source_id=source_id, family=SIBLING_FAMILY, type_name=type_name,
            raw_score=round(share, 6),
            derivation=Derivation(SIBLING_VOTE, detail=detail)))
        if marker is not None:
            out.append(marker)
    return out


# ── Schema v6.3.15 `sibling.applies_when` — ANY enumerated list ────
#
# Design: a recognised list is an indexed OBJECT
# in the run — its members, its header and the claim on it, and the evidence
# that accumulates on it. The keyed design points, as amended by schema 6.3.42:
#   type_source  list_expected_value on EVERY unit, bound and unbound (above);
#                the 6.3.15 settled-majority source and its "contrary
#                evidence" refusal are retired, and so is
#                the 6.3.17 settled-member floor (-> minimum_members).
#   self_vote    leave_one_out: a member's own evidence never feeds the vote that
#                types it, so every vote counts toward the quorum.
#   recognisers  find_list_unit WITHOUT its cue requirement (below), the
#                signature-block regions and the officer-table rows core already
#                marks — no new recogniser. A member of a unit a predicate binds
#                takes its vote from that unit only.

#: Kinds of an indexed unit (the schema's `shapes`).
LIST_UNIT_SIGNATURE_BLOCK = "signature_block"
LIST_UNIT_TABLE_ROWS = "layout_table_rows"
#: Reason codes of the indexing and the collapse events.
LIST_UNIT_INDEXED = "list_unit_indexed"
SIBLING_COLLAPSED = "sibling_collapsed"


def find_list_units_without_cue(text: str, spans: Iterable[Tuple[int, int, Any]],
                                connectors: Sequence[str],
                                abbreviations: Collection[str] = (),
                                lead_titles: Collection[str] = (),
                                several: Optional[Several] = None) -> List[ListUnit]:
    """Every enumerated list in one sentence — :func:`find_list_unit`'s colon and
    comma shapes with the cue requirement removed (schema recogniser
    ``find_list_unit_without_cue``). A colon list reads the members after the
    sentence's first colon (no clause break before it); otherwise each chain of
    two or more recorded spans joined by ``,`` or a connector word is a unit; each ends as a cue-headed one does.
    ``lead_titles``: declared titles a member may be written behind ("Chairman <Name>"); the member
    is the recorded span after them. Empty: byte-identical to before.
    Sentence-relative offsets; O(characters + spans)."""
    spans = list(spans)
    spans_at: Dict[int, Tuple[int, int, Any]] = {}
    for s, e, o in spans:
        if s not in spans_at or e > spans_at[s][1]:
            spans_at[s] = (s, e, o)
    colon = text.find(":")
    if colon >= 0 and not _clause_breaks(text[:colon], abbreviations):
        members: List[Tuple[int, int, Any]] = []
        skipped: List[Skipped] = []
        segments: List[Tuple[int, List[Tuple[int, int, Any]], List[Skipped]]] = []
        for a, items in _segments(text, colon + 1, connectors, spans, several):
            seg_skipped: List[Skipped] = []
            got = _chain(text, items.pieces, spans_at, abbreviations=abbreviations, lead_titles=lead_titles,
                         skipped=seg_skipped, ends=items.stop)
            members.extend(got)
            skipped.extend(seg_skipped)
            segments.append((a, got, seg_skipped))
        runs = [(a, got, sk) for a, got, sk in segments if len(got) >= 2]
        if len(runs) >= 2:
            # "include: A, B and C for X; D, E and F for Y" is TWO lists — a ";" between two
            # runs starts a new list with its own id, as on the separator path. (A colon list of single items
            # separated by ";" stays one list.)
            return [ListUnit(LIST_UNIT_COLON, a, tuple(got), _inside(sk, got)) for a, got, sk in runs]
        if len(members) >= 2:
            return [ListUnit(LIST_UNIT_COLON, colon + 1, tuple(members),
                             _inside(skipped, members))]
    out: List[ListUnit] = []
    consumed = -1
    for start in sorted(spans_at):
        if start < consumed:
            continue
        stop = text.find(";", start)
        stop = len(text) if stop < 0 else stop
        skipped = []
        items = _items(text, start, stop, connectors, spans, several)
        members = _chain(text, items.pieces, spans_at, abbreviations=abbreviations, lead_titles=lead_titles,
                         skipped=skipped, ends=items.stop)
        if len(members) >= 2:
            out.append(ListUnit(LIST_UNIT_COMMA, start, tuple(members), _inside(skipped, members)))
            consumed = members[-1][1]
    return out


def _inside(skipped: Sequence[Skipped], members: Sequence[Tuple[int, int, Any]]
            ) -> Tuple[Skipped, ...]:
    """The skipped pieces that stand INSIDE the unit (after its first member and
    before its last) — a piece skipped before a chain's first member, or after
    its last, joined nothing and is not the unit's."""
    if not members:
        return ()
    lo, hi = members[0][0], members[-1][0]
    return tuple(p for p in skipped if lo < p[0] < hi)


#: Schema v6.3.16 keys it:
#: recogniser `colon_header_table_rows`.
LIST_UNIT_TABLE_UNDER_HEADER = "colon_header_table_rows"
_CELL_BREAK = re.compile(r"\t| {2,}")


def colon_header_table_rows(sentences: Sequence[Mapping[str, Any]], header_index: int,
                            anchor_end: int, max_rows: int
                            ) -> List[Tuple[Mapping[str, Any], int]]:
    """The TABLE a claimed colon header opens: the run of rows directly under it
    that are tab- or multi-space-delimited (two cells or more). Returns
    ``(row, first_cell_end)`` per body row; the FIRST row of the run is the
    column header and is not returned (it births nothing). The member of a row
    is its FIRST cell. Orthography only; the birth filter's instance-shape test
    still applies to every cell (a numeric table births nothing)."""
    header = sentences[header_index]
    if not str(header.get("text", ""))[int(anchor_end):].rstrip().endswith(":"):
        return []
    run: List[Tuple[Mapping[str, Any], int]] = []
    for idx in range(header_index + 1, min(header_index + 2 + int(max_rows), len(sentences))):
        row = sentences[idx]
        if row.get(UNIT_MASKED):
            continue  # a masked (out-of-unit) sentence is stepped over
        text = str(row.get("text", ""))
        cut = _CELL_BREAK.search(text.strip())
        if cut is None:
            break
        lead = len(text) - len(text.lstrip())
        run.append((row, lead + cut.start()))
    return run[1:] if len(run) >= 2 else []


def row_category_labels(rows: Iterable[Tuple[Mapping[str, Any], int]]
                        ) -> List[Tuple[str, Mapping[str, Any]]]:
    """The CATEGORY LABEL each labelled row of a colon-row list carries.

    ``rows`` is what ``colon_list_rows`` returns: ``(row, region)``, where
    ``region`` is the offset just past the row's label colon (0 for a row that
    carries no label). The label is the row's text before that colon with the
    row's own leading list marker set aside — the marker test is the SAME one
    ``_is_list_row`` applies (a non-alphanumeric opening character), so no
    bullet character is spelled here. ``"◦Category: Item one, Item two"`` gives
    ``"Category"``; ``"◦Item one"`` gives nothing.

    Reads only the rows the unit was built from: no vocabulary, no bundle key.
    Returns ``(label, row)`` in row order; the caller folds the label with the
    engine's own normaliser before comparing.
    """
    out: List[Tuple[str, Mapping[str, Any]]] = []
    for row, region in rows:
        if int(region) <= 0:
            continue
        text = str(row.get("text", ""))[:int(region) - 1]
        at = 0
        while at < len(text) and not text[at].isalnum():
            at += 1
        label = text[at:].strip()
        if label:
            out.append((label, row))
    return out
