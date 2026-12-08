"""Item 4 — WHO takes the subject seat of a same-type predicate,
and which reading of one clause is formed.

AUTHORITY: schema v6.3.16
``relationships.<REL>.formation.clause_subject_precedence`` (schema default
``explicit_subject_first``) and ``relationships.<REL>.formation.claim_precedence``
(schema default ``per_clause``), both STRUCTURAL with no per-bundle switch.

1. **clause_subject_precedence.** An EXPLICIT CLAUSE SUBJECT — a candidate whose
   token is the nominal subject of the trigger verb in ACTIVE voice — keeps the
   subject seat; ``protagonist_role`` seats the registrant only in an EMPTY seat
   (a nominal trigger, an agentless passive). A trigger carrying a passive
   auxiliary or an agent is never read as having an explicit subject; it falls
   through to the passive-voice behaviour (the agent marker itself is deferred).
2. **claim_precedence.** Inside ONE clause (coordinating-conjunction boundaries
   between verbs), when the anchor of another same-type predicate P matches and
   P's reading seats the registrant in P's protagonist seat, the reading of Q
   that seats the registrant OPPOSITE Q's protagonist seat is not formed.

WHAT THIS READS. A dependency parse, through a duck-typed token interface
(``i``, ``idx``, ``text``, ``dep_``, ``pos_``, ``head``, ``children``) so the
rules are testable with hand-built token graphs and no model. The labels are
grammatical (Universal-Dependencies-style), never words: core names no
auxiliary, no agent marker, no predicate.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Tuple

__all__ = [
    "CLAUSE_SUBJECT",
    "CLAIM_PRECEDENCE",
    "clause_bounds",
    "explicit_active_subject",
    "token_at",
]

#: Reason code: the explicit clause subject kept the seat (no re-orientation).
CLAUSE_SUBJECT = "clause_subject"
#: Reason code: a reading suppressed by another predicate's claim on the clause.
CLAIM_PRECEDENCE = "claim_precedence"

_VERBAL = frozenset({"VERB", "AUX"})
#: Dependents that mark a PASSIVE construction (the passive auxiliary, the
#: agent phrase, a passive subject).
_PASSIVE = frozenset({"auxpass", "agent", "nsubjpass"})
_ACTIVE_SUBJECT = frozenset({"nsubj"})


def token_at(doc: Sequence[Any], offset: int) -> Optional[Any]:
    """The token covering character ``offset`` (sentence-relative), or None."""
    for tok in doc:
        if tok.idx <= offset < tok.idx + len(tok.text):
            return tok
    return None


def _is_passive(verb: Any) -> bool:
    return any(c.dep_ in _PASSIVE for c in verb.children)


def explicit_active_subject(doc: Optional[Sequence[Any]], trigger_at: int,
                            subject_span: Tuple[int, int]) -> bool:
    """Is the candidate at ``subject_span`` the nominal subject of the trigger verb
    at ``trigger_at``, in ACTIVE voice? False — today's behaviour — for no parse,
    a nominal trigger, a passive trigger, or any other relation. A verb
    coordinated with the subject's verb ("<X> purchased and licensed") shares its
    subject. Offsets are sentence-relative."""
    if doc is None:
        return False
    verb = token_at(doc, trigger_at)
    if verb is None or verb.pos_ not in _VERBAL or _is_passive(verb):
        return False
    governors = {verb.i}
    if verb.dep_ == "conj" and verb.head.pos_ in _VERBAL and not _is_passive(verb.head):
        governors.add(verb.head.i)
    lo, hi = subject_span
    for tok in doc:
        if lo <= tok.idx < hi and tok.dep_ in _ACTIVE_SUBJECT and tok.head.i in governors:
            return True
    return False


def clause_bounds(doc: Optional[Sequence[Any]], text_len: int, at: int) -> Tuple[int, int]:
    """The clause holding offset ``at``: the sentence cut at every coordinating
    conjunction that joins two VERBS (a ``cc`` whose head is verbal and has a
    verbal ``conj``). Without a parse, the whole sentence."""
    if doc is None:
        return 0, text_len
    cuts: List[int] = []
    for tok in doc:
        if tok.dep_ == "cc" and tok.head.pos_ in _VERBAL and any(
                c.dep_ == "conj" and c.pos_ in _VERBAL for c in tok.head.children):
            cuts.append(tok.idx)
    lo, hi = 0, text_len
    for c in sorted(cuts):
        if c <= at:
            lo = c
        elif c < hi:
            hi = c
            break
    return lo, hi
