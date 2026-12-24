"""TYPE-LEVEL NEGATION — ``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.negation``.

WHAT WAS WRONG
--------------
The schema declares a type's ``negation`` list TUNABLE. The compiled artifact
carries it, ``NativeBundle`` serves it and ``_type_vocabulary`` copied it into a
dict — and nothing read the dict's key. "The defunct Orlith Corporation" kept
its COMPANY anchor vote with ``defunct`` declared as a COMPANY negation cue, at
every arm of the lever.

WHAT THE SCHEMA DECLARES (and therefore what this implements)
-------------------------------------------------------------
``negation (use=negate): position: preceding|following (binds to the anchor
match it modifies); window: <tokens>`` (schema v6.3.14, spaCy-tier reference),
and the anchor-object registry's ``negate`` use: "A negation cue BOUND to the
anchor match it modifies … emits: negation of the marker its anchor emitted"
(``capabilities/adornments.USES``). So the mode is EVIDENCE, not refusal: a cue
negates the type's ANCHOR MARKER — the vote the anchor match cast — and the
observation decides the type from whatever evidence remains (the schema's
declared semantics decide).

THE BINDING
-----------
A cue binds an anchor occurrence when it stands within ``window`` tokens on the
declared ``position`` side of the anchor match, inside the same sentence, and is
SPAN-DISJOINT from it (the relationship-level rule). The anchor may sit inside
the candidate's surface ("the defunct Orlith *Corporation*") or beside it (an
adjacent title, "the honorary *chairman* Orrin Velt"); either way the cue is
measured from the ANCHOR, never from the name.

ONE CUE MODIFIES ONE MATCH — the nearest it can. When a relationship's declared
trigger (an ``anchors`` or ``cues`` token of a predicate whose OWN ``negation``
list carries the same cue) stands between the cue and the anchor, the cue
modifies that relation: "Brassvane Corporation has not acquired Orvik
Corporation" negates the ``acquired`` edge (relationship-level negation) and
leaves Orvik's anchor vote standing.

The marker is negated only when EVERY located occurrence of its anchor is.
Pure functions over the document text; the caller supplies the entries (the
artifact's) and retracts the marker. Core carries no cue.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.capabilities.adornments import NEGATION_POSITIONS
from kgspin_core.execution.anchor_match import TOKEN_STRIP_CHARS, tokenise

#: A sentence ends at a terminal mark followed by whitespace. The window never
#: crosses one: a cue in the previous sentence modifies nothing in this one.
_SENTENCE_END = re.compile(r"[.!?;]\s")

#: How far beside a mention an ADJACENT anchor occurrence is looked for, in
#: characters. The adjacency arms decided the anchor adjoins; this only finds
#: where, so the cue can be measured from it.
_ADJACENT_REACH = 64

Cue = Tuple[Tuple[str, ...], str, int, str]
#: ``[(trigger token tuple, frozenset of the cue token tuples that predicate negates with)]``
Blockers = Sequence[Tuple[Tuple[str, ...], frozenset]]


def cue_tokens(entries: Iterable[Mapping[str, Any]]) -> List[Cue]:
    """``[(cue token tuple, position, window, cue text)]`` from EFFECTIVE entries.

    An entry whose ``position`` or ``window`` cannot be read, or a cue that is no text, holds no word or is longer than
    its window, is refused (``ValueError``), never skipped: a negation that is dropped asserts what the text denies.
    The bundle loader reads every entry through here."""
    out: List[Cue] = []
    for eff in entries:
        tokens = eff.get("tokens")
        tokens = [tokens] if isinstance(tokens, str) else list(tokens or ())
        position, window = eff.get("position"), eff.get("window")
        if position not in NEGATION_POSITIONS:
            raise ValueError(f"negation position {position!r}: one of {', '.join(NEGATION_POSITIONS)}")
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise ValueError(f"negation window {window!r}: a whole number of tokens, 1 or more")
        if not tokens:
            raise ValueError("a negation entry with no cue")
        for tok in tokens:
            seq = tuple(tokenise(tok)) if isinstance(tok, str) else ()
            if not seq:
                raise ValueError(f"negation cue {tok!r}: a word or a phrase")
            if window < len(seq):
                raise ValueError(f"negation cue {tok!r}: {len(seq)} tokens, longer than its window of {window}")
            out.append((seq, position, window, tok))
    return out


def _contains(hay: Sequence[str], needle: Tuple[str, ...]) -> bool:
    n = len(needle)
    return any(tuple(hay[i:i + n]) == needle for i in range(len(hay) - n + 1))


def relation_blockers(relationships: Iterable[Tuple[Iterable[str], Iterable[str]]]) -> List[Tuple[Tuple[str, ...], frozenset]]:
    """From ``[(trigger tokens, negation tokens)]`` per predicate, the blockers
    :func:`anchor_negation` consults. Pure: the caller reads the artifact."""
    out = []
    for triggers, negation in relationships:
        neg = frozenset(t for t in (tuple(tokenise(x)) for x in negation or ()
                                    if isinstance(x, str)) if t)
        if not neg:
            continue
        for trig in triggers or ():
            if isinstance(trig, str):
                seq = tuple(tokenise(trig))
                if seq:
                    out.append((seq, neg))
    return out


def _claimed_by_relation(gap: Sequence[str], cue: Tuple[str, ...], blockers: Blockers) -> bool:
    return any(cue in neg and _contains(gap, trig) for trig, neg in blockers)


def _token_pattern(token: str) -> "re.Pattern[str]":
    """The anchor token located as the matcher matched it: ``match_anchor`` strips terminal punctuation
    (``TOKEN_STRIP_CHARS``) from the token before it compares, so "Corp." matches a name written "Orlith Corp".
    The stripped part is optional here, and kept in the occurrence when it is written."""
    core = token.strip(TOKEN_STRIP_CHARS) or token
    i = token.find(core)
    head, after = token[:i], token[i + len(core):]
    lead = r"(?<!\w)" if core[:1].isalnum() else ""
    edge = r"(?!\w)" if core[-1:].isalnum() else ""
    body = (f"(?:{re.escape(head)})?" if head else "") + re.escape(core) + edge \
        + (f"(?:{re.escape(after)})?" if after else "")
    return re.compile(lead + body, re.IGNORECASE)


def anchor_occurrences(text: str, spans: Sequence[Any], token: str) -> List[Tuple[int, int]]:
    """Where the anchor ``token`` stands for each mention: inside the mention's
    span when it occurs there, else the nearest occurrence beside it (an
    adjacent anchor). A mention with neither contributes nothing."""
    if not text or not token:
        return []
    pat = _token_pattern(token)
    out: List[Tuple[int, int]] = []
    for span in spans or ():
        try:
            start, end = int(span[0]), int(span[1])
        except (TypeError, ValueError, IndexError):
            continue
        if not (0 <= start < end <= len(text)):
            continue
        lo = max(0, start - _ADJACENT_REACH - len(token))
        hi = min(len(text), end + _ADJACENT_REACH + len(token))
        best = None
        for m in pat.finditer(text, lo, hi):
            inside = m.start() >= start and m.end() <= end
            dist = 0 if inside else min(abs(m.end() - start), abs(m.start() - end))
            key = (not inside, dist)
            if best is None or key < best[0]:
                best = (key, (m.start(), m.end()))
        if best is not None:
            out.append(best[1])
    return out


def anchor_negation(text: str, start: int, end: int, cues: Sequence[Cue],
                    blockers: Blockers = ()) -> Optional[Dict[str, Any]]:
    """The first cue negating the anchor match ``text[start:end]``, or ``None``."""
    before = text[:start]
    cut = None
    for m in _SENTENCE_END.finditer(before):
        cut = m.end()
    before = before[cut:] if cut is not None else before
    after = text[end:]
    m = _SENTENCE_END.search(after)
    after = after[:m.start() + 1] if m else after
    left, right = tokenise(before), tokenise(after)
    for seq, position, window, tok in cues:
        ctx = left[-window:] if position == "preceding" else right[:window]
        n = len(seq)
        for i in range(len(ctx) - n + 1):
            if tuple(ctx[i:i + n]) != seq:
                continue
            gap = ctx[i + n:] if position == "preceding" else ctx[:i]
            if _claimed_by_relation(gap, seq, blockers):
                continue
            return {"token": tok, "position": position, "window": window}
    return None


def marker_negation(text: str, spans: Sequence[Any], anchor_token: str,
                    cues: Sequence[Cue], blockers: Blockers = ()) -> Optional[Dict[str, Any]]:
    """Negation of ONE anchor marker: every located occurrence of its anchor
    negated, else ``None``. Returns the first occurrence's cue and the count."""
    if not cues:
        return None
    occ = anchor_occurrences(text, spans, anchor_token)
    hits: List[Dict[str, Any]] = []
    for a, b in occ:
        hit = anchor_negation(text, a, b, cues, blockers)
        if hit is None:
            return None
        hits.append(hit)
    if not hits:
        return None
    return {**hits[0], "occurrences": len(hits)}
