"""Anchor token matching that HONOURS the contract the marker records.

## The defect this closes

A bundle declares a COMPANY anchor as
``{"tokens": ["Co", ...], "position": "trailing"}``, the adornment table
defaults it ``match: word_boundary``, and the emitted marker's derivation
records exactly that::

    detail: {token: "Co", match: "word_boundary", case: "insensitive",
             position: "trailing"}

The behaviour was neither. The assert site tested ``token.lower() in lowered``
— a plain Python substring test — so ``Co`` fired on *consolidated financial
statements*, *commission*, *oncology*, *congress*. Measured on JNJ/N5a at
``91631cd``: ``anchor:COMPANY:co`` fired on **140** candidates, of which **138**
contain ``co`` only as a substring and **2** at a word boundary.

Two things were wrong and only one of them is the matcher:

1. the match did not implement ``word_boundary`` or ``position`` at all;
2. the marker copied ``match`` / ``position`` from the STATIC adornment table
   rather than from what the match actually did, so the ledger asserted a
   contract the mechanism was not keeping. Every card built on that ledger
   inherited the claim.

(2) is the more serious half. A wrong answer is a bug; an instrument that
reports the *declared* mode regardless of the observed one cannot be used to
find bugs at all — and this one was found in spite of the ledger, not with it.

So this module returns **what happened**, and the caller records THAT. The
declared mode is the REQUEST; the returned :class:`AnchorMatch` is the outcome.

## Complexity (VP-Eng MAJOR-1, binding)

Single pass, pre-tokenised, **no regular expressions** — nothing here can
backtrack on filing text. A surface is tokenised once (``str.split`` plus a
terminal-character strip); matching is then a linear scan over that token list
with O(1) comparisons. Cost is O(len(surface)) per (surface, token) pair, with
the tokenisation shared across every token of every anchor entry when the
caller reuses :func:`tokenise` — which the assert site does, once per candidate.

## Domain-agnostic

No token, vocabulary, suffix or language is named here. Tokens arrive from the
bundle; delimiters are structural punctuation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence, Tuple

from ._word_edges import lower_in_place, search_whole

__all__ = [
    "TOKEN_STRIP_CHARS",
    "WORD_BOUNDARY",
    "EXACT",
    "COMPOSITIONAL",
    "DELIMITER",
    "LEADING",
    "TRAILING",
    "INTERIOR",
    "ADJACENT",
    "ROW",
    "DELIMITER_ROLE",
    "AnchorMatch",
    "APPOSITIVE_SEPARATORS",
    "LAYOUT_MAX_BLANK_LINES",
    "LAYOUT_MARKER_MAX_CHARS",
    "LAYOUT_MARKER_MAX_RUN",
    "match_adjacent",
    "match_adjacent_layout",
    "match_adjacent_row",
    "tokenise",
    "match_anchor",
]


#: Terminal punctuation stripped from a token before comparison. The same set
#: ``anchor_scanner`` already uses, so the two sites agree on what a token is.
#:
#: The HYPHEN is deliberately absent, and this is a decision, not an oversight
#: (the sprint plan left "Co-op per the delimiter rule" to be decided here):
#: a hyphen does NOT open a token boundary. Corporate suffixes attach as
#: separate whitespace-delimited words — "Acme Co.", "Acme Co Ltd" — whereas a
#: hyphenated compound is one lexical unit. Treating "-" as a boundary would
#: re-admit exactly the false-positive class this module exists to close
#: ("co-development", "co-founder", "co-op" all matching a COMPANY anchor),
#: and would do it under the name of a fix.
TOKEN_STRIP_CHARS = ".,;:!?\"'()[]"

#: ``match`` modes — EXACTLY ``adornments._ANCHOR_MATCH``, the vocabulary the
#: assert use declares. Not invented here: a matcher that accepts a mode the
#: adornment table cannot express would be a second contract.
#:
#: ``compositional`` is the OLD behaviour — a bare substring test — and it stays
#: reachable because an entry may legitimately declare it. What changed is that
#: it must now be ASKED for; it is no longer what ``word_boundary`` silently did.
WORD_BOUNDARY = "word_boundary"
EXACT = "exact"
COMPOSITIONAL = "compositional"

#: An OBSERVED-only match mode, on the ``interior`` precedent below: no entry
#: may REQUEST it (``adornments._ANCHOR_MATCH`` does not offer it), but a match
#: made under ``role: delimiter`` is neither a token-boundary match nor a
#: substring one, and calling it either would put a mode in the marker that the
#: mechanism did not use — the defect this module closes, in the mode field this time.
#:
#: A delimiter is a MARK ADJOINING the name, not a word in it.
#: ``"Ryzen™"`` tokenises to the single token ``ryzen™``, so ``™`` matches at no
#: token boundary and occurs "only inside a word" — which is how every
#: ``role: delimiter`` anchor declared since v6.3.1 recorded neither an
#: ``applied`` nor a ``refused`` event.
DELIMITER = "delimiter"

#: ``position`` values. ``leading`` / ``trailing`` come from
#: ``adornments.ASSERT_POSITIONS`` and are decidable from the surface alone.
#:
#: ``interior`` is OBSERVED-only: no entry may request it, but a match that
#: lands mid-surface must be able to say so, or the marker is back to describing
#: a position it did not occupy.
#:
#: ``adjacent`` is the third declared request and is NOT decidable here — see
#: :class:`AnchorMatch.position_enforced`.
LEADING = "leading"
TRAILING = "trailing"
INTERIOR = "interior"
ADJACENT = "adjacent"
#: The TABLE-ROW reading of ``adjacent``: the adorning token stands in
#: the same layout ROW as the name, with any number of other cells between them.
#: A distinct observed position rather than a wider window on ``adjacent``,
#: because the two answer different questions — ``adjacent`` measures DISTANCE
#: in lines, and a row measures MEMBERSHIP of a cell group. Widening the
#: distance window to reach across an age cell would also let the next
#: officer's title adorn this officer's name, which is a wrong answer rather
#: than a missing one.
ROW = "row"

#: The one member of ``adornments.ROLES``. An entry carrying it declares that
#: its tokens TERMINATE a capture rather than participate in it — the
#: anchor-object SPEC s3, verbatim: *"COMMERCIAL_OFFERING
#: {ref: brand_symbols, position: trailing, role: delimiter, surface: strip} —
#: 'Ryzen™ processors' emits 'Ryzen', capture ends at the mark."*
DELIMITER_ROLE = "delimiter"


@dataclass(frozen=True)
class AnchorMatch:
    """What the matcher actually did. NOT what the bundle asked for.

    ``matched`` False means the caller must emit no marker; ``reason`` then
    says why in one line, so a refusal is as findable as a hit.

    ``match`` and ``position`` are the OBSERVED values and are what belongs in
    the marker's derivation detail. ``requested_match`` / ``requested_position``
    carry the declared mode alongside, so a reader can see the contract and the
    behaviour in the same record and never again have to trust that they agree.
    """

    matched: bool
    requested_match: str
    requested_position: Optional[str]
    match: Optional[str] = None
    position: Optional[str] = None
    token_index: Optional[int] = None
    token_count: Optional[int] = None
    reason: str = ""
    #: Was the REQUESTED position actually checked?
    #:
    #: False for ``adjacent``, which asks where the token sits relative to the
    #: thing it adorns — a relation in the surrounding TEXT, not inside the
    #: candidate surface this matcher is given. The engine has never
    #: implemented it (every anchor was a substring test), and inventing a
    #: semantics for it here would be worse than the defect: a made-up rule
    #: recorded as if it were the declared one.
    #:
    #: So the boundary contract is still enforced, the position is reported as
    #: OBSERVED, and this flag plus ``position_note`` say the request was not
    #: adjudicated — findable, rather than quietly treated as satisfied.
    position_enforced: bool = True
    position_note: str = ""
    #: Which side of the candidate the token adjoined, for an ADJACENT match:
    #: ``leading`` (before the name) or ``trailing`` (after it). ``None`` for
    #: every other contract, where the question does not arise.
    side: Optional[str] = None
    #: How many LINES separated the name line from the adorning line, for an
    #: adjacency decided by :func:`match_adjacent_layout`. ``1`` is the next
    #: line, ``2`` is one blank line between, and so on. ``None`` for every
    #: adjacency decided inside a running-text separator run, where lines are
    #: not what was measured — so a reader can tell the two adjudications apart
    #: without parsing the reason.
    line_distance: Optional[int] = None
    #: The adorning token WAS found on a line near the name and the
    #: window refused it. Not a plain miss and not a hit: the one outcome the
    #: engine used to have no way of reporting, which is why a filing whose
    #: titles sit three lines below its names looked identical to a filing that
    #: carries no titles at all.
    near_miss: bool = False


def tokenise(surface: str, *, keep_case: bool = False) -> List[str]:
    """The token list a surface presents to anchor matching.

    Lower-cased (unless ``keep_case``: the ``case: sensitive`` contract),
    whitespace-split, terminal punctuation stripped, empties dropped. Computed
    ONCE per candidate by the caller and reused across every token of every
    anchor entry — which is what keeps the assert loop linear.
    """
    out: List[str] = []
    for raw in (surface if keep_case else surface.lower()).split():
        tok = raw.strip(TOKEN_STRIP_CHARS)
        if tok:
            out.append(tok)
    return out


def _observed_position(index: int, count: int) -> str:
    if index == 0 and count == 1:
        # A single-token surface is BOTH first and last. Reported as trailing
        # because ``position: trailing`` is the mode corporate suffixes declare
        # and a one-token surface genuinely satisfies it; ``leading`` requests
        # are satisfied by the same index and checked against it below.
        return TRAILING
    if index == 0:
        return LEADING
    if index == count - 1:
        return TRAILING
    return INTERIOR


def _match_delimiter(
    surface: str, token: str, want_match: str, want_position: Optional[str],
) -> AnchorMatch:
    """``role: delimiter`` — the mark ADJOINS the name; it is not a word in it.

    Every other mode in this module asks where a token stands among
    the surface's WORDS. A delimiter stands at the surface's EDGE, against the
    last character of the name and with no separator between: "Ryzen™" is one
    whitespace token, so the token-boundary scan finds ``™`` "only inside a
    word" and refuses, and the substring mode would accept it anywhere in the
    string — including "Ryzen™ Pro", where the mark is not a delimiter of THIS
    capture at all.

    So the contract is character adjacency at the declared edge, and nothing
    else:

    * ``position: trailing`` — the surface ENDS with the mark;
    * ``position: leading``  — the surface BEGINS with it;
    * no declared position   — either edge, and the observed one is reported.

    A surface that IS the mark and nothing else is REFUSED: a delimiter
    terminates a capture, and there is no capture to terminate. Without that
    rule a document's bare "™" would assert the type the mark delimits.

    The needle is NOT stripped of :data:`TOKEN_STRIP_CHARS` here. Delimiters are
    punctuation by nature, and a "©" or a "." stripped to the empty string would
    make every surface match every delimiter.
    """
    needle = token.lower().strip()
    lowered = surface.lower().strip()
    if not needle:
        return AnchorMatch(False, want_match, want_position,
                           reason="the delimiter token is empty")
    if lowered == needle:
        return AnchorMatch(
            False, want_match, want_position,
            reason=(f"{token!r} IS the whole surface {surface!r}: a delimiter "
                    f"terminates a capture, and there is no capture here to "
                    f"terminate"),
        )

    ends = lowered.endswith(needle)
    begins = lowered.startswith(needle)
    # === A MARK INSIDE THE RUN MARKS THE RUN ======================
    #
    # WHAT STOOD HERE refused "Ryzen™ Pro": the mark is INTERIOR, "it delimits
    # an earlier capture, not this surface". That reading is RETRACTED by the
    # standing rule: a mark is a TOKEN inside a proper-noun
    # run and never a span terminator. "Apple Watch® Series 10" is one name,
    # and the ® on it is evidence about that name. Measured on the AAPL 10-K at
    # 27be2d2: `'®' does not close 'Apple Watch Ultra® 2'` — a marked product
    # refused its own mark.
    #
    # The declared position still binds, read against the name's TOKENS: a
    # trailing mark closes a token of the surface (with more of the run after
    # it), a leading mark opens one. The OBSERVED position is reported as
    # `interior`, so a reader can tell this from a mark at the edge. A mark
    # glued inside a word ("Wid®get") is neither and stays refused.
    if not ends and want_position != LEADING:
        words = lowered.split()
        if any(w.endswith(needle) and len(w) > len(needle) for w in words[:-1]):
            return AnchorMatch(True, want_match, want_position, match=DELIMITER,
                               position=INTERIOR, token_index=None,
                               token_count=None)
    if not begins and want_position == LEADING:
        words = lowered.split()
        if any(w.startswith(needle) and len(w) > len(needle) for w in words[1:]):
            return AnchorMatch(True, want_match, want_position, match=DELIMITER,
                               position=INTERIOR, token_index=None,
                               token_count=None)
    if want_position == TRAILING and not ends:
        return AnchorMatch(
            False, want_match, want_position,
            reason=(f"{token!r} does not close {surface!r}, and the entry "
                    f"declares position: trailing"),
        )
    if want_position == LEADING and not begins:
        return AnchorMatch(
            False, want_match, want_position,
            reason=(f"{token!r} does not open {surface!r}, and the entry "
                    f"declares position: leading"),
        )
    if not (ends or begins):
        return AnchorMatch(
            False, want_match, want_position,
            reason=f"{token!r} adjoins neither edge of {surface!r}",
        )
    observed = TRAILING if (ends and want_position != LEADING) else LEADING
    return AnchorMatch(True, want_match, want_position, match=DELIMITER,
                       position=observed, token_index=None, token_count=None)


def match_anchor(
    surface: str,
    token: str,
    *,
    requested_match: Optional[str] = None,
    requested_position: Optional[str] = None,
    requested_role: Optional[str] = None,
    surface_tokens: Optional[Sequence[str]] = None,
    requested_case: Optional[str] = None,
) -> AnchorMatch:
    """Match ``token`` against ``surface`` under the requested contract.

    ``requested_match`` defaults to ``word_boundary`` — the adornment table's
    declared default for ``anchors``, and the mode the ledger has been claiming
    all along while the code ran a substring test.

    ``requested_position`` of ``None`` means the entry declares none: the token
    need only stand as its own word, wherever it stands. ``adjacent`` is
    accepted but not adjudicated (see :class:`AnchorMatch.position_enforced`).

    ``requested_role`` of ``delimiter`` (the only member of
    ``adornments.ROLES``) switches to the character-adjacency contract in
    :func:`_match_delimiter` — see there.

    ``surface_tokens`` lets a caller hand in the result of :func:`tokenise` so
    one candidate is tokenised once rather than once per anchor token.

    Case is folded on both sides, unless ``requested_case`` is ``sensitive``
    (a ``corporate_legal_forms`` entry with ``case: exact``
    maps to it): then the token is compared as WRITTEN on both sides, and
    ``surface_tokens`` (lowercased) is ignored. The all-caps rule of an
    ``exact`` legal form is the caller's (it knows the entry); this module
    only compares.
    """
    sensitive = requested_case == "sensitive"
    want_match = requested_match or WORD_BOUNDARY
    want_position = requested_position
    # ``role`` is checked FIRST, and deliberately: it changes what "a match"
    # means, not merely which matches are admitted. An entry declaring
    # ``role: delimiter`` inherits ``match: word_boundary`` from the anchors
    # sugar and would otherwise be adjudicated by a rule that cannot describe
    # what its tokens do.
    if requested_role == DELIMITER_ROLE:
        return _match_delimiter(surface, token, want_match, want_position)

    needle = (token if sensitive else token.lower()).strip(TOKEN_STRIP_CHARS)
    lowered = (surface if sensitive else surface.lower()).strip()

    if not needle:
        return AnchorMatch(False, want_match, want_position,
                           reason="the anchor token is empty after stripping "
                                  "terminal punctuation")

    if want_match == EXACT:
        if lowered.strip(TOKEN_STRIP_CHARS) == needle:
            return AnchorMatch(True, want_match, want_position, match=EXACT,
                               position=TRAILING, token_index=0, token_count=1)
        return AnchorMatch(False, want_match, want_position,
                           reason=f"{token!r} is not the exact surface {surface!r}")

    if want_match == COMPOSITIONAL:
        # The old substring behaviour, now reachable only when ASKED for. The
        # position of a substring hit is not a token position, so none is
        # claimed — the marker says compositional and nothing more.
        if needle in lowered:
            return AnchorMatch(True, want_match, want_position,
                               match=COMPOSITIONAL, position=None,
                               position_enforced=False,
                               position_note="a compositional match has no token "
                                             "position to report")
        return AnchorMatch(False, want_match, want_position,
                           reason=f"{token!r} does not occur in {surface!r}")

    tokens = (tokenise(surface, keep_case=True) if sensitive
              else list(surface_tokens) if surface_tokens is not None else tokenise(surface))
    count = len(tokens)
    if not count:
        return AnchorMatch(False, want_match, want_position,
                           reason="the surface holds no tokens")

    # Single linear scan. A multi-word anchor token ("chief executive officer")
    # is matched as a contiguous token RUN, so a phrase anchor is held to the
    # same boundary rule as a single-word one rather than falling back to
    # substring — which is how "chief executive officer" used to match inside
    # any longer phrase containing it.
    needle_tokens = [t for t in (p.strip(TOKEN_STRIP_CHARS) for p in needle.split()) if t]
    span = len(needle_tokens)
    hits: List[Tuple[int, str]] = []
    for i in range(count - span + 1):
        if tokens[i:i + span] != needle_tokens:
            continue
        hits.append((i, _observed_position(i, count) if span == 1
                     else _observed_position(i + span - 1, count)))

    if not hits:
        contained = needle in lowered
        return AnchorMatch(
            False, want_match, want_position,
            reason=(f"{token!r} occurs in {surface!r} only INSIDE a word, not at a "
                    f"token boundary" if contained
                    else f"{token!r} does not occur in {surface!r}"),
        )

    if want_position == ADJACENT:
        index, observed = hits[0]
        return AnchorMatch(
            True, want_match, want_position, match=WORD_BOUNDARY,
            position=observed, token_index=index, token_count=count,
            position_enforced=False,
            position_note=("'adjacent' asks where the token sits relative to the "
                           "entity it adorns — a relation in the surrounding text, "
                           "not inside this candidate surface. The boundary "
                           "contract IS enforced; the position request is not "
                           "adjudicated, and the position reported here is the "
                           "OBSERVED one"),
        )

    if want_position is None:
        index, observed = hits[0]
        return AnchorMatch(True, want_match, want_position, match=WORD_BOUNDARY,
                           position=observed, token_index=index, token_count=count)

    for index, observed in hits:
        if observed == want_position:
            return AnchorMatch(True, want_match, want_position, match=WORD_BOUNDARY,
                               position=observed, token_index=index, token_count=count)
        # A one-token surface satisfies a `leading` request too: it is the first
        # token as much as the last. _observed_position labels it TRAILING, so
        # `leading` is checked against the INDEX, not the label.
        if want_position == LEADING and index == 0:
            return AnchorMatch(True, want_match, want_position, match=WORD_BOUNDARY,
                               position=observed, token_index=index, token_count=count)

    found = ", ".join(sorted({o for _, o in hits}))
    return AnchorMatch(
        False, want_match, want_position,
        reason=(f"{token!r} matches at a token boundary in {surface!r} but in the "
                f"{found} position, and the entry declares {want_position!r}"),
    )


# ---------------------------------------------------------------------------
# F17 · ``position: adjacent``, ADJUDICATED
# ---------------------------------------------------------------------------
#
# ``adjacent`` is the third declared position and the engine has never
# implemented it. :class:`AnchorMatch.position_enforced` says so honestly and
# ``evidence_anchors`` counts the affected markers in every run — which is what
# made the gap findable, and is why closing it is honouring a declaration
# rather than adding a behaviour nobody asked for.
#
# THE MEASURED COST. The compiled ``financial-v6.3.3`` artifact declares
# ``ontology.PERSON.CORPORATE_LEADER.anchors`` as ``{position: adjacent,
# source: linguistic/vocabulary/office_titles}`` — twenty-one office titles.
# An office title is not a substring of a person's name, so on real filings the
# entry matched NOTHING: not applied, not refused, one aggregate line saying the
# position was not adjudicated. Downstream, 226 ``holds_position_at`` triggers
# on a held-out filing were refused "no typed subject before it (subject wants
# CORPORATE_LEADER)", because nothing had ever typed one.
#
# WHAT CORE KNOWS, AND WHAT IT DOES NOT. Core knows the SHAPE — a name, an
# optional appositive separator, and the adorning token — and structural
# punctuation. It knows NO titles, no officer taxonomy and no company names:
# every token arrives from the artifact's own declared vocabulary, and an
# artifact declaring no ``adjacent`` entry reaches none of this code.

#: The punctuation that may stand between a name and an adjacent adornment.
#: STRUCTURAL PUNCTUATION ONLY — never a word. "Corveau, Chairman" and
#: "Chairman Corveau" are both adjacency; which languages write which is not
#: core's to encode, so the separator is optional on both sides and no token
#: sequence is required.
APPOSITIVE_SEPARATORS: str = ",;:\u2014\u2013-"

#: How far past the separator the adornment may begin: whitespace and at most
#: ONE separator character. A wider budget would let "Lina Ro. The Chief
#: Executive Officer of a competitor said" read as an appositive, which is a
#: different sentence about a different person.
_MAX_SEPARATOR_RUN = 3


def _separator_len(text: str, start: int, forward: bool) -> Optional[int]:
    """Length of the appositive separator run at ``start``, or ``None``.

    ``forward`` walks right (the token follows the name); otherwise left.
    Returns 0 for direct adjacency across a single space, which is the
    no-comma form ("Chairman Lina Ro").
    """
    seen_separator = False
    used = 0
    i = start
    while used <= _MAX_SEPARATOR_RUN:
        ch = text[i] if 0 <= i < len(text) else ""
        if ch in (" ", "\t", "\n", "\r"):
            pass
        elif ch in APPOSITIVE_SEPARATORS and not seen_separator:
            seen_separator = True
        else:
            return used
        used += 1
        i = i + 1 if forward else i - 1
    return None


def _case_of(requested_case: Optional[str]) -> Callable[[str], str]:
    """How a text and a token are read before they are compared: as written for ``sensitive``, else lower-cased."""
    return str if requested_case == "sensitive" else lower_in_place


def match_adjacent(text: str, spans: Sequence[Sequence[int]], token: str, *,
                   surface: str = "", requested_case: Optional[str] = None) -> AnchorMatch:
    """Does ``token`` ADJOIN one of ``spans`` in ``text``? F17.

    The contract ``position: adjacent`` actually asks for, adjudicated against
    the document rather than against the candidate's own surface — which is the
    only place the answer lives.

    Every mention is considered and the first adjacency wins, the same rule
    :func:`kgspin_core.flow.spine_bindings._pre_strip_surface` applies to
    declared decoration: a name written bare in one sentence and adorned in
    another is ONE candidate, and the adornment is evidence about it wherever
    it was written.

    The boundary contract is enforced on BOTH ends of the token, so a title
    cannot match the first word of a longer word. No regular expression is
    used and nothing here can backtrack (VP-Eng MAJOR-1): the cost is
    O(len(token)) per (span, side, token).
    """
    read = _case_of(requested_case)
    needle = read(token.strip())
    if not text or not needle or not spans:
        return AnchorMatch(False, WORD_BOUNDARY, ADJACENT,
                           reason=f"{token!r} has no adjacency to test")
    lowered = read(text)
    for span in spans:
        try:
            start, end = int(span[0]), int(span[1])
        except (TypeError, ValueError, IndexError):
            continue
        if surface and text[start:end] != surface:
            # A span that does not point at the surface it belongs to cannot be
            # adjudicated honestly. Skipped rather than guessed at — the same
            # refusal `_pre_strip_surface` makes for the same reason.
            continue
        # A SEPARATOR RUN THAT CROSSES A LINE BREAK IS A LAYOUT CLAIM.
        #
        # `_separator_len` treats a newline as whitespace, which is what lets a
        # signature page's "/s/Jane Okonkwo" reach the title on the next line
        # (F17). It also let the NVDA 10-K's "Director\nFebruary 26, 2025" read
        # as "Director February": `February` took CORPORATE_LEADER at 0.85
        # from the title of the signatory ABOVE it, graduated on nine
        # `holds_position_at` bindings and was admitted on fan_out_balanced.
        #
        # Across a line break the claim is no longer "an appositive in a
        # sentence" but "a name line adjoining a title line", and the engine
        # already states what that claim needs (`match_adjacent_layout`): the
        # name STANDS ALONE on its line, bar a bounded marker prefix. The same
        # test is applied here, and nothing else changes — a same-line run is
        # byte-identical, and no token is added.
        alone = _mention_stands_alone(text, start, end)
        # TRAILING: "<name>, <token>"
        gap = _separator_len(text, end, forward=True)
        if gap is not None and not alone and "\n" in text[end:end + gap]:
            gap = None
        if gap is not None:
            at = end + gap
            if lowered[at:at + len(needle)] == needle and \
                    not _is_word_char(lowered[at + len(needle):at + len(needle) + 1]):
                return AnchorMatch(
                    True, WORD_BOUNDARY, ADJACENT, match=WORD_BOUNDARY,
                    position=ADJACENT, side=TRAILING, position_enforced=True,
                    reason=f"{token!r} adjoins the candidate on the right, "
                           f"across {gap} separator character(s)",
                )
        # LEADING: "<token> <name>"
        gap = _separator_len(text, start - 1, forward=False)
        if gap is not None and not alone and "\n" in text[start - gap:start]:
            gap = None
        if gap is not None:
            at = start - gap - len(needle)
            if at >= 0 and lowered[at:at + len(needle)] == needle and \
                    not _is_word_char(lowered[at - 1:at] if at else ""):
                return AnchorMatch(
                    True, WORD_BOUNDARY, ADJACENT, match=WORD_BOUNDARY,
                    position=ADJACENT, side=LEADING, position_enforced=True,
                    reason=f"{token!r} adjoins the candidate on the left, "
                           f"across {gap} separator character(s)",
                )
    return AnchorMatch(
        False, WORD_BOUNDARY, ADJACENT, position_enforced=True,
        reason=f"{token!r} does not adjoin any mention of this candidate",
    )


def _is_word_char(ch: str) -> bool:
    return bool(ch) and (ch.isalnum() or ch == "_")


def _contains_word(hay: str, needle: str) -> bool:
    """Does ``needle`` stand in ``hay`` as a whole word (word edges as ``_word_edges`` states)?"""
    return search_whole(hay, needle) is not None


def _mention_stands_alone(text: str, start: int, end: int) -> bool:
    """Is the mention at ``[start, end)`` the whole of its LINE, bar a marker?

    The layout arm's own name-line test (:func:`_is_name_line`),
    asked of one recorded mention rather than of every line in a region: the
    line must END with the mention, and what precedes it must fit the marker
    budget. A mention followed on its line by anything — "February 26, 2025" —
    is prose or a date, not a name standing alone.
    """
    line_start = text.rfind("\n", 0, start) + 1
    line_end = text.find("\n", end)
    line = text[line_start:len(text) if line_end < 0 else line_end]
    return _is_name_line(line, text[start:end].strip())


# ---------------------------------------------------------------------------
# ``position: adjacent`` ON A FILING'S LAYOUT
# ---------------------------------------------------------------------------
#
# :func:`match_adjacent` adjudicates adjacency across a SEPARATOR RUN — a comma,
# a dash, a space. That is what running prose writes ("Marco Velatti, Senior Vice
# President, and Officer B…"), and on a three-sentence probe it works:
# both officers acquire an anchor-family CORPORATE_LEADER marker and both
# resolve.
#
# A FILING DOES NOT WRITE THE TITLE IN THE NAME'S SENTENCE. It writes a
# signature page::
#
#     /s/ Marco Velatti
#
#     Marco Velatti
#
#     Senior Vice President,Chief Financial Officer
#
# and an officer table with the same geometry. Measured on the AAPL 10-K at
# ``81b4231``: ``Marco Velatti`` occurs four times, and the two occurrences that
# a title DOES adjoin are the second and fourth. The span inventory records the
# FIRST occurrence per chunk (``span_inventory: first_per_chunk``), so the only
# span :func:`match_adjacent` was ever given is the one on the ``/s/`` line,
# whose right-hand neighbour is the name again and not a title. The candidate
# therefore kept its eight PERSON markers, never reached CORPORATE_LEADER, and
# the ``holds_position_at`` seat refused it — 39 of the 55 dev6 officer facts
# have exactly this shape.
#
# So the geometry the filing actually uses is a LINE relation, and it is the one
# thing neither the separator-run scan nor the span inventory can express: a
# NAME LINE, then up to :data:`LAYOUT_MAX_BLANK_LINES` blank lines, then a line
# the adorning token opens. This function adjudicates that, and it reports the
# LINE DISTANCE it measured so a reader can tell the two adjudications apart.
#
# AND IT REPORTS THE NEAR MISS. A title found on a line just outside the window
# used to be indistinguishable from a document with no titles in it: no applied
# event, no refused event, nothing. That silence is what the RCA had to work
# around, so it is closed here — :attr:`AnchorMatch.near_miss` with the distance
# that lost.
#
# CORE SUPPLIES THE SHAPE, NEVER THE WORDS. Not one title, not one officer noun,
# not one section name is written here: the token is the artifact's, and the
# regions are the GENRE's (the caller hands in the character ranges its
# ``signature_block``-shaped sections occupy). An artifact declaring no
# ``adjacent`` entry, or a run with no such region, reaches none of this.

# --- LAYOUT SHAPE CONSTANTS -------------------------------------------------
#
# The three below are SHAPE, not vocabulary: they say how far apart two lines
# may stand and how much may precede a name on its own line, and neither answer
# is different in finance than in medicine. Same standing as
# ``_candidate_sieves._SPAN_MIN_CHARS`` / ``_SPAN_MAX_CHARS``, and named and
# exported for the same reason those are documented — a bare integer inside a
# line scan is a number nobody can argue with (kimi vp-eng MINOR-5).

#: How many BLANK lines may stand between the name line and the adorning line.
#: Two, which is the sprint's declared N and is what the observed renders need:
#: a plain-text extraction of an HTML signature table puts one blank line
#: between cells, and a two-column row puts two. A wider budget starts reading
#: the NEXT signatory's title onto this signatory's name, which is a wrong
#: answer rather than a missing one.
LAYOUT_MAX_BLANK_LINES = 2

#: How much may stand BEFORE the name on its own line and still leave the line
#: a name line. A signature page writes a conformed-signature marker in the same
#: cell as the name ("/s/ Thomas D. Avelin"), and a name-line test that admits
#: only the bare name reads that whole family as prose — 12 of the AAPL 10-K's
#: 13 signatories.
#:
#: The budget is GEOMETRIC and carries no token, which is what lets it live in
#: an engine that may not know a genre: at most this many characters, and no
#: alphanumeric run inside them longer than :data:`LAYOUT_MARKER_MAX_RUN`. A
#: marker glyph passes ("/s/ " is four characters whose longest run is one) and
#: a clause does not — "…jointly and severally, his or her attorneys-in-fact"
#: ends with no name at all, and a sentence that DOES end with one carries far
#: more than eight characters before it.
LAYOUT_MARKER_MAX_CHARS = 8
LAYOUT_MARKER_MAX_RUN = 2


def _line_bounds(text: str) -> List[Tuple[int, int]]:
    """(start, end) of every line in ``text``, end EXCLUSIVE of the newline.

    One linear pass with ``str.find``; no regular expression, nothing that can
    backtrack (VP-Eng MAJOR-1). Computed once per document by the caller and
    reused across every candidate and every token.
    """
    out: List[Tuple[int, int]] = []
    start = 0
    n = len(text)
    while start <= n:
        nl = text.find("\n", start)
        if nl < 0:
            out.append((start, n))
            break
        out.append((start, nl))
        start = nl + 1
    return out


def _in_regions(pos: int, regions: Sequence[Sequence[int]]) -> bool:
    """Is ``pos`` inside any of ``regions``? Empty regions means NOWHERE.

    Deliberately not "everywhere": a run whose genre declares no
    signature-block-shaped section has no layout for this rule to read, and
    scanning the whole document for a name on its own line would hand a
    CORPORATE_LEADER marker to every name in a table of contents. Absent
    regions is unarmed, which is the byte-identical case.
    """
    for region in regions:
        try:
            start, end = int(region[0]), int(region[1])
        except (TypeError, ValueError, IndexError):
            continue
        if start <= pos < end:
            return True
    return False


def _opens_with(lowered: str, needle: str) -> bool:
    """Does the line OPEN with ``needle`` at a token boundary (both read by :func:`_case_of`)?

    Opening rather than containing, and that is the decision: a title line
    states the office ("Senior Vice President,Chief Financial Officer"), while a
    line that merely mentions one somewhere inside it is prose about somebody
    ("…appoints Thomas D. Avelin and Marco Velatti, jointly…"). Requiring the open
    is what keeps the Power-of-Attorney paragraph out of the officer table.
    """
    lowered = lowered.strip()
    if not lowered.startswith(needle):
        return False
    return not _is_word_char(lowered[len(needle):len(needle) + 1])


def _is_name_line(line: str, want: str) -> bool:
    """Is ``line`` a line that IS ``want`` — bar a bounded marker prefix?

    The layout claim is that the name STANDS ALONE, so the line must end with
    it and whatever precedes it must be short enough and blank enough to be a
    marker rather than a clause. See :data:`LAYOUT_MARKER_MAX_CHARS`.
    """
    stripped = line.strip()
    if stripped == want:
        return True
    if not stripped.endswith(want):
        return False
    prefix = stripped[: len(stripped) - len(want)]
    if len(prefix) > LAYOUT_MARKER_MAX_CHARS:
        return False
    run = 0
    for ch in prefix:
        run = run + 1 if (ch.isalnum() or ch == "_") else 0
        if run > LAYOUT_MARKER_MAX_RUN:
            return False
    return True


def match_adjacent_layout(text: str, surface: str, token: str, *,
                          regions: Sequence[Sequence[int]] = (),
                          lines: Optional[Sequence[Tuple[int, int]]] = None,
                          transparent: Sequence[Sequence[int]] = (),
                          max_blank_lines: int = LAYOUT_MAX_BLANK_LINES,
                          requested_case: Optional[str] = None,
                          ) -> AnchorMatch:
    """Does ``token`` open a line ADJOINING a line that IS ``surface``?

    The name must stand ALONE on its line — that is the layout claim, and a
    name embedded in a sentence is :func:`match_adjacent`'s question, not this
    one. The adorning line is looked for on both sides, TRAILING first, because
    every render observed puts the title under the name.

    ``regions`` bounds the search to the character ranges the caller says are
    signature-block-shaped. ``lines`` lets a caller hand in :func:`_line_bounds`
    once per document rather than once per candidate.

    ``transparent`` names character ranges that are NOT part of the document's
    layout — the engine's own synthetic sentences, inserted into the text by
    layout normalization. They are neither content nor separation: a line
    inside one is stepped over without being counted, because the distance this
    function reports is a claim about what the FILING wrote. Measured on the
    AAPL 10-K: normalization inserts "<name> holds a position at the Company."
    between the ``/s/`` line and the title line for all thirteen signatories,
    so without this every officer but one is refused by a line the filing does
    not contain — the engine hiding a fact from itself.

    Returns the first adjacency found. With none, returns the nearest NEAR MISS
    when the token opened a line just outside the window, and a plain refusal
    otherwise.
    """
    read = _case_of(requested_case)
    needle = read(token.strip())
    want = surface.strip()
    if not text or not needle or not want or not regions:
        return AnchorMatch(False, WORD_BOUNDARY, ADJACENT,
                           reason=f"{token!r} has no layout adjacency to test")
    bounds = list(lines) if lines is not None else _line_bounds(text)
    # The window: 1 = the very next line, 1 + max_blank_lines = the furthest a
    # hit may stand. Anything past that and up to the NEAR band is reported as
    # a near miss rather than as nothing at all.
    window = 1 + max_blank_lines
    near_band = window + 1 + max_blank_lines
    near: Optional[AnchorMatch] = None
    for index, (start, end) in enumerate(bounds):
        if not _is_name_line(text[start:end], want):
            continue
        if not _in_regions(start, regions):
            continue
        for side, step in ((TRAILING, 1), (LEADING, -1)):
            probe = index
            distance = 0
            absorbing = False
            while distance <= near_band:
                probe += step
                if not (0 <= probe < len(bounds)):
                    break
                lo, hi = bounds[probe]
                line = text[lo:hi]
                if transparent and _in_regions(lo, transparent):
                    # Not the filing's own text: stepped over, and it ABSORBS
                    # the blank lines it brought with it. An inserted sentence
                    # arrives with its own separators, so counting them would
                    # measure core's insertion instead of the document's
                    # geometry. Measured on the AAPL 10-K: the filing writes
                    # "/s/ Thomas D. Avelin", one blank line, the title —
                    # distance 2, inside the window. After normalization the
                    # same pair stands 5 lines apart, and EVERY officer but one
                    # was refused by padding the engine had added itself. The
                    # near-miss records are what made that visible; before them
                    # it was 12 documents' worth of nothing.
                    absorbing = True
                    continue
                if not line.strip():
                    if absorbing:
                        continue      # separation the insertion brought
                    distance += 1
                    continue          # a blank line is separation, not content
                absorbing = False
                distance += 1
                if not _opens_with(read(line), needle):
                    # The FIRST non-blank line on this side is the adorning
                    # line or there is none: walking past it would let a title
                    # two signatories away adorn this name.
                    break
                if distance <= window:
                    return AnchorMatch(
                        True, WORD_BOUNDARY, ADJACENT, match=WORD_BOUNDARY,
                        position=ADJACENT, side=side, position_enforced=True,
                        line_distance=distance,
                        reason=(f"{token!r} opens the line {distance} line(s) "
                                f"{'below' if side == TRAILING else 'above'} the "
                                f"line that IS {surface!r}, inside the "
                                f"{max_blank_lines}-blank-line window"),
                    )
                if near is None:
                    near = AnchorMatch(
                        False, WORD_BOUNDARY, ADJACENT, position_enforced=True,
                        side=side, line_distance=distance, near_miss=True,
                        reason=(f"{token!r} opens a line {distance} line(s) "
                                f"{'below' if side == TRAILING else 'above'} the "
                                f"line that IS {surface!r} — OUTSIDE the window, "
                                f"which admits at most {max_blank_lines} blank "
                                f"line(s) between them"),
                    )
                break
    if near is not None:
        return near
    return AnchorMatch(
        False, WORD_BOUNDARY, ADJACENT, position_enforced=True,
        reason=(f"{token!r} opens no line adjoining a line that IS {surface!r} "
                f"inside the declared layout region(s)"),
    )


def match_adjacent_row(text: str, surface: str, token: str, *,
                       rows: Sequence[Sequence[int]] = (),
                       lines: Optional[Sequence[Tuple[int, int]]] = None,  # noqa: ARG001 — sibling-arm signature, see docstring
                       requested_case: Optional[str] = None,
                       ) -> AnchorMatch:
    """Does ``token`` stand in the same table ROW as a line that IS ``surface``?

    The third geometry this module adjudicates ``position:
    adjacent`` against. The first reads a separator run around a recorded
    mention; the second reads a line and its neighbours inside a
    signature-block region; this one reads a CELL GROUP, which is what an
    officer biography table is.

    ``rows`` are the character ranges of the table's rows — one per row, from
    :func:`kgspin_core.execution.officer_tables.officer_table_regions`. A row
    boundary is the whole safety argument: the age cell between a name and its
    title is stepped over, and the NEXT officer's title is not, because it is
    in the next row.

    IT WALKS THE ROWS, NOT THE DOCUMENT, and that is a cost decision with a
    measured reason. This function is asked once per (candidate, declared
    token), which on a real filing is thousands of times; a version that
    scanned the document's whole line table each time cost ~3x the run on the
    observed bed. A biography table is a few hundred characters per row and
    there are tens of rows, so walking the rows is bounded by the TABLE's size
    rather than by the filing's.

    ``lines`` is accepted and unused: the two sibling adjudications take a
    document line table and the call sites hand one to all three, and a
    signature that refused it would make the seam's three arms look different
    for a reason that is purely internal.

    Returns a plain refusal when nothing matches; there is no near-miss band,
    because "in the row or not" has no distance to report.
    """
    read = _case_of(requested_case)
    needle = read(token.strip())
    want = surface.strip()
    if not text or not needle or not want or not rows:
        return AnchorMatch(False, WORD_BOUNDARY, ADJACENT,
                           reason=f"{token!r} has no table row to test")
    for row in rows:
        try:
            lo, hi = int(row[0]), int(row[1])
        except (TypeError, ValueError, IndexError):
            continue
        block = text[lo:hi]
        if want not in block or needle not in read(block):
            # One containment test per row rejects almost every (row, token)
            # pair before a single line is split.
            continue
        name_at = -1
        cells: List[Tuple[int, str]] = []
        pos = 0
        for cell in block.split("\n"):
            cells.append((pos, cell))
            if name_at < 0 and _is_name_line(cell, want):
                name_at = pos
            pos += len(cell) + 1
        if name_at < 0:
            continue
        for at, cell in cells:
            if at == name_at:
                continue
            if _contains_word(read(cell.strip()), needle):
                return AnchorMatch(
                    True, WORD_BOUNDARY, ADJACENT, match=WORD_BOUNDARY,
                    position=ROW, side=TRAILING if at > name_at else LEADING,
                    position_enforced=True,
                    reason=(f"{token!r} stands in the same biography table ROW "
                            f"as the cell that IS {surface!r}"),
                )
    return AnchorMatch(
        False, WORD_BOUNDARY, ADJACENT, position_enforced=True,
        reason=(f"{token!r} stands in no biography table row containing a cell "
                f"that IS {surface!r}"),
    )


def ends_with(surface: str, entry: str, *, keep_case: bool = False) -> bool:
    """Is ``entry`` the last whole word, or words, of ``surface``? A brand mark or punctuation after it is no word."""
    end = len(surface)
    while end and not surface[end - 1].isalnum():
        end -= 1
    words = tokenise(surface[:end], keep_case=keep_case)
    last = tokenise(entry, keep_case=keep_case)
    return bool(last) and words[-len(last):] == last
