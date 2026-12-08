"""List and co-member grammar.

One recogniser over the SurfaceIndex for every list shape: separator lists (punctuation and the pack's
``list_delimiters``), colon-introduced lists, row lists (consecutive layout rows each opening with a member),
and introducer lists — the last only when the pack declares the optional ``list_introducers`` block (empty
default: the rule is off and the result says so). Members are the candidate spans detection found; the
recogniser decides which of them stand in one list. Abbreviation periods inside a member need no rule here: the
SurfaceIndex keeps a pack-declared abbreviation whole.

A list never crosses a paragraph or a heading boundary. There is no member cap below 200; a list longer than
``max_members`` is cut to that many members AND the cut is recorded (:func:`surface.refusal.record_cap`).

Every unit carries ``list_id`` in the one spelling the engine already uses
(:func:`kgspin_core.execution._co_member.list_id_key`: ``s<sentence>:<start>-<end>:<kind>``), and every member
its mention key ``<sentence>:<doc start>`` — the key ``FlowState.mention_lists`` indexes. No connective, cue or
member word is a literal here: connectives and introducers come from the pack, punctuation is read
as "a token with no letter or digit".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.execution._co_member import list_id_key
from kgspin_core.surface.index import BoundaryClass, SurfaceIndex
from kgspin_core.surface.refusal import record_cap

#: Boundaries a list never crosses.
_LIST_STOPS = frozenset({BoundaryClass.PARAGRAPH, BoundaryClass.HEADING})
#: Boundaries a row list may cross between members (one member per layout row).
_ROW_CROSSINGS = frozenset({BoundaryClass.LINE, BoundaryClass.SENTENCE, BoundaryClass.SECTION_SHAPE,
                            BoundaryClass.LIST_ROW, BoundaryClass.TABLE_ROW, BoundaryClass.LIST_SEPARATOR,
                            BoundaryClass.BRACKET})
#: Separator classes (the list's ``kind``).
SEPARATOR = "separator"
ROW = "row"
#: Cue kinds.
CUE_COLON = "colon"
CUE_INTRODUCER = "introducer"
CUE_DECLARED = "declared_cue"

_COLON = ":"


@dataclass(frozen=True)
class ListMember:
    start: int
    end: int
    sentence: int
    mention_key: str
    payload: Any = None


@dataclass(frozen=True)
class ListUnit:
    list_id: str
    head_span: Tuple[int, int]
    members: Tuple[ListMember, ...]
    separator_class: str
    cue: Optional[str]
    truncated_from: Optional[int] = None


@dataclass
class ListResult:
    units: List[ListUnit] = field(default_factory=list)
    #: ``list_introducers`` is undeclared in the pack: introducer lists are off.
    introducers_declared: bool = False


def _phrases(values: Iterable[Any]) -> Tuple[Tuple[str, ...], ...]:
    out = set()
    for v in values or ():
        if isinstance(v, str) and v.split():
            out.add(tuple(w.casefold() for w in v.split()))
    return tuple(sorted(out, key=lambda p: (-len(p), p)))


def _pack_phrases(pack: Optional[Mapping[str, Any]], block: str) -> Tuple[Tuple[str, ...], ...]:
    return _phrases((pack or {}).get(block))


def _is_punct(text: str) -> bool:
    return bool(text) and not any(ch.isalnum() for ch in text)


def _member_tokens(index: SurfaceIndex, start: int, end: int) -> Optional[Tuple[int, int]]:
    """The member's token range, or ``None`` when the span does not sit on token edges. One allowance: a span that
    stops just before the period of its last token ("Deodar LLC" in "…, and Deodar LLC.") — at a sentence end the
    index keeps a pack abbreviation's period on the token, and that period is also the full stop."""
    toks = index.tokens_in(start, end)
    last = index.token_at(end)
    if last is not None and last.end == end + 1 and last.text.endswith(".") and last.start >= start:
        toks = index.tokens_in(start, end + 1)
    if not toks or toks[0].start != start:
        return None
    return toks[0].i, toks[-1].i


def _inside(spans: Sequence[Tuple[int, int]], start: int, end: int) -> bool:
    return any(a <= start and end <= b for a, b in spans)


def _gap_kind(index: SurfaceIndex, i_end: int, j_start: int, delimiters: Sequence[Tuple[str, ...]],
              excluded: Sequence[Tuple[int, int]] = ()) -> Optional[str]:
    """How the tokens strictly between two members separate them: ``SEPARATOR`` (punctuation and/or one pack
    delimiter phrase, within the flow of text), ``ROW`` (punctuation only, across a row/line boundary), or
    ``None`` (anything else, or a paragraph/heading boundary). Tokens inside an ``excluded`` span (a clause the
    caller's parse set apart) are not part of the gap."""
    between = index.boundary_between(i_end, j_start)
    classes = {b.cls for b in between}
    if classes & _LIST_STOPS:
        return None
    gap = [index.tokens[k] for k in range(i_end + 1, j_start)
           if not _inside(excluded, index.tokens[k].start, index.tokens[k].end)]
    words = [t for t in gap if not _is_punct(t.text)]
    if not gap:
        return None
    crosses_row = bool(classes & {BoundaryClass.LINE, BoundaryClass.SECTION_SHAPE, BoundaryClass.LIST_ROW,
                                  BoundaryClass.TABLE_ROW})
    if not words:
        if crosses_row:
            return ROW if classes <= _ROW_CROSSINGS else None
        return SEPARATOR
    if crosses_row:
        return None
    seq = tuple(t.form("lower") if "lower" in t.folds else t.text.casefold() for t in words)
    return SEPARATOR if seq in set(delimiters) else None


def _cue_before(index: SurfaceIndex, first_tok: int, introducers: Sequence[Tuple[str, ...]],
                cue_spans: Sequence[Tuple[int, int]]) -> Optional[str]:
    if first_tok > 0 and index.tokens[first_tok - 1].text == _COLON:
        return CUE_COLON
    start = index.tokens[first_tok].start
    for a, b in cue_spans:
        if b <= start and not any(bd.cls in _LIST_STOPS for bd in index.boundaries
                                  if b <= bd.offset <= start):
            return CUE_DECLARED
    for phrase in introducers:
        n = len(phrase)
        if first_tok - n < 0:
            continue
        words = tuple(t.text.casefold() for t in index.tokens[first_tok - n:first_tok])
        if words == phrase:
            return CUE_INTRODUCER
    return None


def recognise_lists(index: SurfaceIndex, pack: Optional[Mapping[str, Any]],
                    members_spans: Iterable[Any], max_members: int = 200,
                    cue_spans: Sequence[Tuple[int, int]] = (),
                    excluded_spans: Sequence[Tuple[int, int]] = (),
                    delimiters: Sequence[str] = ()) -> ListResult:
    """Every list the candidate spans form. ``members_spans``: ``(start, end)`` or ``(start, end, payload)`` in
    document offsets; a span that does not align with SurfaceIndex tokens is not a member.

    ``excluded_spans`` (document offsets) are clauses the caller's parse sets apart — a relative clause inside
    the list ("…, Cedar Corporation, which acquired Quintar Corporation in 2020, Dogwood Inc., …"): a span inside
    one is never a member, and its tokens do not break the run around it. Nothing lexical decides them here.

    ``delimiters``: further word delimiters the caller's bundle declares for this list (a predicate's
    ``formation.enumeration.separators``), joined to the pack's ``list_delimiters``; empty default."""
    delimiters = _phrases(list((pack or {}).get("list_delimiters") or ()) + list(delimiters))
    introducers = _pack_phrases(pack, "list_introducers")
    result = ListResult(introducers_declared=bool(introducers))
    cands = []
    for sp in members_spans:
        a, b = int(sp[0]), int(sp[1])
        rng = _member_tokens(index, a, b)
        if rng is None or _inside(excluded_spans, a, b):
            continue
        cands.append((a, b, rng, sp[2] if len(sp) > 2 else None))
    cands.sort(key=lambda c: (c[0], -c[1]))
    dedup = []
    for c in cands:
        if dedup and c[0] < dedup[-1][1]:
            continue                       # nested or overlapping: the longer, earlier span stands
        dedup.append(c)
    groups: List[Tuple[List[Any], str]] = []
    run: List[Any] = []
    kind: Optional[str] = None
    for c in dedup:
        if run:
            g = _gap_kind(index, run[-1][2][1], c[2][0], delimiters, excluded_spans)
            if g is not None and (kind is None or g == kind):
                run.append(c)
                kind = g
                continue
            if len(run) > 1:
                groups.append((run, kind or SEPARATOR))
        run, kind = [c], None
    if len(run) > 1:
        groups.append((run, kind or SEPARATOR))
    for members, kind in groups:
        total = len(members)
        truncated = None
        if total > max_members:
            record_cap("surface.lists.recognise_lists", limit=max_members, observed=total, unit="members")
            members = members[:max_members]
            truncated = total
        first_tok = members[0][2][0]
        sentence = index.sentence_of(first_tok)
        lo, hi = members[0][0], members[-1][1]
        out = tuple(ListMember(a, b, index.sentence_of(rng[0]), f"{index.sentence_of(rng[0])}:{a}", p)
                    for a, b, rng, p in members)
        result.units.append(ListUnit(list_id_key(sentence, lo, hi, kind), (lo, hi), out, kind,
                                     _cue_before(index, first_tok, introducers, cue_spans), truncated))
    return result
