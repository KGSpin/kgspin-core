"""F4 — the CANDIDATE-CLEANING SIEVE ROSTER. One authority, two consumers.

row **F4**. The legacy ``SieveRegistry`` was
LIVE in the v1.3 rubric and has no v6.3 capability at all, so every one of its
surface rules — a candidate that is only a determiner, an all-lowercase phrase,
a function word capitalised because it opened a sentence — simply did not run on
the engine we ship. This module is the closed roster the new
``clean_candidates`` capability declares and the handler dispatches, in the same
shape and for the same reason as :mod:`kgspin_core.capabilities.evidence_families`:
one list, so a flow's ``policy.sieves`` and the code that runs them cannot name
different things.

WHY A CLOSED ROSTER (the R2 argument, restated for policy)
-----------------------------------------------------------
A flow declares ``policy: {sieves: [...]}``. A typo'd name in that list must
FAIL COMPILE, because an unrecognised sieve simply does not cut and a step that
cut nothing is indistinguishable from a step whose sieves all passed. That is
the "declared but never acts" family this whole sprint exists to close, so it
must not be reintroduced by the mechanism that closes it.

WHY A SIEVE MAY REQUIRE PACK VOCABULARY, AND WHAT HAPPENS WHEN IT IS MISSING
-----------------------------------------------------------------------------
Two of the five rules need to know which words are DETERMINERS and which are
FUNCTION WORDS. Those are facts about a language, not about a customer's domain,
and SPEC §D judgement 2 routes exactly that class to **pack governance** — a
request to the template team — rather than letting core carry the list. The v6
pack carries ``abbreviations`` and ``honorifics`` and neither of the two blocks
these sieves need.

So ``requires_pack_block`` is declared here, and a sieve whose block the
artifact does not carry reports ``no_op`` NAMING THE MISSING BLOCK. It never
silently passes every candidate: "the rule could not run" and "the rule ran and
found nothing" are different runs, and only one of them is a measurement.

THE ENGINE CARRIES NO VOCABULARY. Every token these sieves compare against comes
from the artifact's inlined pack. The two shape-only rules (``span_shape``,
``lowercase_multiword``) compare a surface against ITSELF — casing and token
count — and need no list at all, which is why they ship acting on day one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

__all__ = ["SIEVES", "SIEVE_NAMES", "SieveSpec", "is_sieve", "assert_sieve"]


@dataclass(frozen=True)
class SieveSpec:
    """One surface rule ``clean_candidates`` can be asked to run."""

    name: str
    #: The ``reason_code`` its refusals carry into the ledger. Equal to the
    #: name: a second string would be a second thing to keep in step, and the
    #: spec asks for "the sieve's reason code", not for a translation of it.
    summary: str
    #: The legacy site this rule is re-homed FROM, so a reader can check the
    #: behaviour against what it replaces rather than against this docstring.
    legacy: str
    #: The linguistic-pack vocabulary block this rule needs, or ``None`` for a
    #: rule that is pure surface shape. A declared block the artifact does not
    #: carry makes the sieve report ``no_op`` with the block named.
    requires_pack_block: Optional[str] = None


def _s(name: str, summary: str, legacy: str, block: Optional[str] = None) -> SieveSpec:
    return SieveSpec(name=name, summary=summary, legacy=legacy,
                     requires_pack_block=block)


SIEVES: Mapping[str, SieveSpec] = {
    s.name: s
    for s in (
        _s("zero_determiner",
           "Refuse a candidate whose surface OPENS with a determiner or a "
           "possessive ('the Company', 'our products'): the determiner belongs "
           "to the sentence, not to the name, and a candidate that carries one "
           "is a noun phrase the document used rather than an entity it named.",
           "execution/entity_filters.looks_like_proper_noun rule 1; "
           "execution/slug_fan_out zero_determiner_sieve.",
           "determiners"),
        _s("lowercase_multiword",
           "Refuse a multi-token surface that is entirely lower case. Real "
           "named entities are consistently capitalised; an all-lowercase "
           "phrase is a common noun the extractor happened to span. Single "
           "tokens are exempt: a lowercase single token may be a ticker, a "
           "product code or a stylised brand, and refusing those would be a "
           "recall cost paid for no precision.",
           "execution/entity_filters.looks_like_proper_noun rule 2. The SPEC "
           "names this row 'lowercase_filter_e'; the roster keeps the "
           "descriptive name because the rule is what a flow author has to "
           "reason about, and the lettered legacy id names nothing.")
        ,
        _s("span_shape",
           "Refuse a surface outside the declared length band — shorter than "
           "two characters or longer than eighty. Both ends are shape, not "
           "vocabulary: a one-character span is a tokenizer artifact and an "
           "eighty-character one is a clause.",
           "execution/entity_filters.looks_like_proper_noun rule 3; "
           "compile span_shape_filter (min_tokens / boundary_trim)."),
        _s("sentence_initial_function_word",
           "Refuse a single-token candidate that IS a function word and sits "
           "at a sentence start — capitalised by position rather than by "
           "naming. Needs the layout to know where sentences begin, which is "
           "why `clean_candidates` takes an optional layout_document: without "
           "it this rule cannot run, and says so.",
           "execution/slug_fan_out _pos_reject_phrase_starts; "
           "execution/entity_filters "
           "sentence-initial discipline.",
           "function_words"),
        _s("ixbrl_camelcase_residue",
           "Refuse an XBRL element name that reached the candidate pool as a "
           "surface ('AccruedLiabilitiesCurrent'). A 10-K opens with thousands "
           "of them and they are document PLUMBING, not entities. The CamelCase "
           "shape alone is not the evidence (a brand name has it too): the rule "
           "refuses only a surface the document itself writes as an XBRL concept, "
           "with a taxonomy prefix ('xyz:AccruedLiabilitiesCurrent') or as a taxonomy URI's fragment ('…/2024#AccruedLiabilitiesCurrent').",
           "execution/_candidate_sieves._ixbrl_camelcase_residue and "
           "xbrl_concepts_in (the legacy recogniser, "
           "entity_filters.is_ixbrl_camelcase_residue, is deleted)."),
    )
}

#: The enum the capability's ``sieves`` policy entry declares. Sorted, so the
#: compile error listing legal values reads the same every time.
SIEVE_NAMES: Tuple[str, ...] = tuple(sorted(SIEVES))


def is_sieve(name: str) -> bool:
    return name in SIEVES


def assert_sieve(name: str) -> str:
    if name not in SIEVES:
        raise ValueError(
            f"unknown sieve {name!r}; the roster declares {sorted(SIEVES)}. "
            f"It is CLOSED for the same reason the mechanism roster is: an "
            f"unrecognised sieve does not cut, and a step that cut nothing "
            f"reads exactly like a step whose sieves all passed."
        )
    return name
