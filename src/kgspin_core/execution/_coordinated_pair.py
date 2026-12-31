"""Co-members of one coordination are never each other's subject and object.

THE FAILURE, ON REAL FILINGS
-----------------------------
The relation model scores a PAIR, and a list is full of pairs. "The fiscal year
acquisitions primarily included; <A>, <B>, and <C>" became `C acquired B`; a
goodwill note listing a filer's own acquisitions became three edges between the
acquired companies; "competes with <W>, <X>, and <Y>" became `W competes_with Y`.
Nine of the seventeen NOISE edges on the five-filing set are this shape, all
model proposals, all on predicates whose two seats want the SAME type — the only
predicates where two list members are both seat-eligible, because nothing about
their types says which seat either one takes.

THE RULE
--------
The subject of an enumeration is the clause subject, never a sibling member.
Two mentions are CO-MEMBERS when the text between them
carries a list separator and NOTHING RELATIONAL: no verb or auxiliary, and no
declared anchor of the predicate. "<A>, <B>, and <C>", "<A> in <segment>, <B>"
and "<A> and <B>" are co-member gaps; "<A> acquired <B>", "<A>'s acquisition of
<B>" (a declared anchor) and "<A> completed its purchase of <B>" are not.

STRUCTURAL (the standing classification rule): whether two mentions stand in one
coordination is a fact about the sentence, and no confidence value can see it — the
proposal floor and the seat prior move true and co-member proposals together (both
clear the floor at the same scores, 0.55–0.67 on the set). ONE bundle value does
enter the rule: the predicate's declared anchors (``relationships.<REL>.anchors``),
because a declared anchor in the gap makes it relational. A relational noun the
bundle does not declare ("<A> (parent, <B>)" without "parent") reads as a list
separator.

Separators are the predicate's ``formation.enumeration`` separators (the same
policy the list walk uses) and fall back to its defaults; the verb test reads
the pack's ``dependency_roles.verb_tags`` / ``auxiliary_tags``.

A RELATIVE CLAUSE IS NOT A
LIST. ``<A>, of which <B> is a subsidiary, …`` and ``<A>, which <B> acquired,
…`` put a comma and no verb between the two mentions, so the gap test above read
them as co-members and refused the relation the clause states. The parse already
says what the comma opens: a token with a ``relative_clause`` label whose HEAD is
inside the first mention (the antecedent) and whose subtree holds the second
mention. Then the gap is relational. Read from the parse, never from a word list
(no relative pronoun is named here); a list nested INSIDE a relative clause is
still a list, because that clause's antecedent is not its first member.

NOR IS AN APPOSITION THAT NAMES THE OTHER. ``<A>, the <B> subsidiary, …`` and ``<A>, a supplier of <B>, …`` say what
``<A>`` is, in a noun that ``<B>`` belongs to. The parse says so: a token with an ``apposition`` label whose head is
inside the first mention, written as a common noun, and the second mention among the words that depend on it. Then the
gap is relational. A name in apposition is still read as a list member (``<A>, <B>``: a parser gives a short list that
label too), and so is a name reached through a conjunct or a further apposition (``<A>, a maker of tools, <B> and <C>``).
"""

from __future__ import annotations

import re
from typing import FrozenSet, Iterable, Optional, Sequence, Tuple

__all__ = ["COORDINATED_MEMBERS", "NESTED_MENTION", "co_member_gap",
           "closest_pair", "only_nested"]

#: The reason code a refused co-member proposal carries.
COORDINATED_MEMBERS = "coordinated_members"

#: The reason code of a proposal whose two endpoints are ONE mention: every
#: occurrence of one lies inside an occurrence of the other in the sentence
#: ("<First Republic Bank> acquisition" proposed as `first republic bank
#: acquired republic bank`). A relationship needs two mentions.
NESTED_MENTION = "nested_mention"


def _relational_tags() -> FrozenSet[str]:
    """The pack's verb and auxiliary tags: a verb in the gap says something happens between the two mentions."""
    from kgspin_core.surface.parser_facts import active
    dep = active(reader="execution._coordinated_pair").dep
    return dep["verb_tags"] | dep["auxiliary_tags"]


def closest_pair(a_spans: Iterable[Tuple[int, int]], b_spans: Iterable[Tuple[int, int]]
                 ) -> Optional[Tuple[Tuple[int, int], Tuple[int, int]]]:
    """The non-overlapping (a, b) occurrence pair with the smallest gap, in text order.

    Returns ``(first, second)`` ordered by position, or ``None`` when every pair
    overlaps (one surface inside the other is not two mentions).
    """
    best = None
    for a in a_spans:
        for b in b_spans:
            first, second = (a, b) if a[0] <= b[0] else (b, a)
            if first[1] > second[0]:
                continue
            gap = second[0] - first[1]
            if best is None or gap < best[0]:
                best = (gap, first, second)
    return None if best is None else (best[1], best[2])


def only_nested(a_spans: Iterable[Tuple[int, int]], b_spans: Iterable[Tuple[int, int]]) -> bool:
    """True when both have occurrences here and EVERY pair of them overlaps.

    Then the sentence holds one mention, not two, and no relationship between
    "them" is stated by it.
    """
    a_spans, b_spans = list(a_spans), list(b_spans)
    return bool(a_spans) and bool(b_spans) and closest_pair(a_spans, b_spans) is None


def _has_phrase(text: str, phrase: str) -> bool:
    words = phrase.lower().split()
    if not words:
        return False
    return re.search(r"(?<!\w)" + r"\s+".join(map(re.escape, words)) + r"(?!\w)",
                     text.lower()) is not None


def co_member_gap(sentence: str, first: Tuple[int, int], second: Tuple[int, int], *,
                  separators: Sequence[str], anchors: Sequence[str],
                  token_pos: Sequence[Tuple[int, int, str]],
                  relative_clauses: Sequence[Tuple[int, int, int, int]] = (),
                  appositions: Sequence[Tuple[int, int, int, int, int, int]] = ()
                  ) -> Optional[str]:
    """The gap text when the two mentions are co-members, else ``None``.

    ``first``/``second`` are sentence-relative spans in text order; ``token_pos``
    is ``(start, end, coarse_pos)`` for the sentence's tokens. The gap must hold a
    separator (a punctuation mark as a character, a word as a whole word) and no
    relational token (a verb or auxiliary token lying inside it, or a declared
    anchor phrase of the predicate), and it must not open a relative clause on
    the first mention. ``relative_clauses`` is ``(antecedent_start,
    antecedent_end, clause_start, clause_end)`` per relative-clause token of the parse;
    empty — no parse of dependencies — is the pre-fix reading. ``appositions`` is ``(antecedent_start, antecedent_end,
    noun_start, noun_end, word_start, word_end)`` per word that belongs to a common noun in apposition.
    """
    lo, hi = int(first[1]), int(second[0])
    if hi <= lo:
        return None
    gap = sentence[lo:hi]
    marks = [s for s in separators if s and not s[0].isalpha()]
    words = [s for s in separators if s and s[0].isalpha()]
    lowered = gap.lower()
    if not (any(m in gap for m in marks)
            or any(re.search(rf"(?<!\w){re.escape(w)}(?!\w)", lowered) for w in words)):
        return None
    relational = _relational_tags()
    if any(pos in relational and start >= lo and end <= hi
           for start, end, pos in token_pos):
        return None
    if any(_has_phrase(gap, a) for a in anchors if a):
        return None
    if any(first[0] <= a0 and a1 <= first[1] and c0 <= second[0] and second[1] <= c1
           for a0, a1, c0, c1 in relative_clauses):
        return None
    if any(first[0] <= a0 and a1 <= first[1] and second[0] <= w0 and w1 <= second[1]
           and not (second[0] <= n0 and n1 <= second[1])
           for a0, a1, n0, n1, w0, w1 in appositions):
        return None
    return " ".join(gap.split())
