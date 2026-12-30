"""Item 4 — WHO takes the subject seat of a same-type predicate,
and which reading of one clause is formed.

AUTHORITY: schema v6.3.16
``relationships.<REL>.formation.clause_subject_precedence`` (schema default
``explicit_subject_first``) and ``relationships.<REL>.formation.claim_precedence``
(schema default ``per_clause``), both STRUCTURAL with no per-bundle switch.

1. **clause_subject_precedence.** An EXPLICIT CLAUSE SUBJECT — a candidate whose
   token is the nominal subject of the trigger verb in ACTIVE voice — keeps the
   subject seat; ``protagonist_role`` seats the registrant only in an EMPTY seat
   (a nominal trigger, an agentless passive) and never turns a pair whose two
   ends are written. A trigger carrying a passive auxiliary or an agent is never
   read as having an explicit subject.
2. **claim_precedence.** Inside ONE clause (coordinating-conjunction boundaries
   between verbs), when the anchor of another same-type predicate P matches and
   P's reading seats the registrant in P's protagonist seat, the reading of Q
   that seats the registrant OPPOSITE Q's protagonist seat is not formed.

WHAT THIS READS. A dependency parse, through a duck-typed token interface
(``i``, ``idx``, ``text``, ``dep_``, ``pos_``, ``head``, ``children``) so the
rules are testable with hand-built token graphs and no model. The labels are
the language pack's ``dependency_roles``; core names no auxiliary, no agent
marker, no predicate.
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


def _facts() -> Any:
    from kgspin_core.surface.parser_facts import active
    return active(reader="execution._clause_seating")


def _verbal(tok: Any) -> bool:
    dep = _facts().dep
    return tok.pos_ in dep["verb_tags"] or tok.pos_ in dep["auxiliary_tags"]


def token_at(doc: Sequence[Any], offset: int) -> Optional[Any]:
    """The token covering character ``offset`` (sentence-relative), or None."""
    for tok in doc:
        if tok.idx <= offset < tok.idx + len(tok.text):
            return tok
    return None


def _is_passive(verb: Any) -> bool:
    """Does a dependent mark the construction passive: the passive auxiliary, the agent phrase, a passive subject?"""
    dep = _facts().dep
    return any(c.dep_ in dep["auxiliary_passive"] | dep["passive_agent"] | dep["passive_subject"]
               for c in verb.children)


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
    if verb is None or not _verbal(verb) or _is_passive(verb):
        return False
    governors = {verb.i}
    if verb.dep_ in _facts().dep["conjunct"] and _verbal(verb.head) and not _is_passive(verb.head):
        governors.add(verb.head.i)
    lo, hi = subject_span
    for tok in doc:
        if lo <= tok.idx < hi and tok.dep_ in _facts().active_subject and tok.head.i in governors:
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
        if tok.dep_ in _facts().dep["coordinator"] and _verbal(tok.head) and any(
                c.dep_ in _facts().dep["conjunct"] and _verbal(c) for c in tok.head.children):
            cuts.append(tok.idx)
    lo, hi = 0, text_len
    for c in sorted(cuts):
        if c <= at:
            lo = c
        elif c < hi:
            hi = c
            break
    return lo, hi
