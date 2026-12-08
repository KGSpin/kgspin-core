"""D7 — WHAT THE ENGINE EMITS MUST BE IN THE DOCUMENT IT READ.

Three invariants, three measured
defects, one module — because all three are the same claim from three
directions: *a fact the engine reports is a fact the text of record states.*

(a) SUBSTRING OF THE RECORD.  Every emitted ``evidence`` string and every
    emitted entity or relationship surface must occur in the ingested text.
    Two shipped violations:

      (i)      evidence "<officer> holds a position at Company." — a
               SENTENCE THE ENGINE WROTE.  ``preprocess_layout`` splices
               synthetic clauses into the text so a signature-block executive
               can be seated (a good mechanism), and the edges then carried the
               synthetic clause as their evidence.  An operator checking that
               quote against the filing finds nothing, and the natural reading
               of "nothing" is that the engine invented the fact, not the
               sentence.
      (ii)     surface "Product X Product Y" — a run that swallowed a
               comma and fused two product names into one that no filing
               contains.  See (b).

    A synthetic sentence is not a defect and this invariant is not a request to
    stop writing them: it is a request that the EVIDENCE be the source lines the
    clause was derived from, which is what a reader needs and what the record
    contains.

(b) A MEMBER NEVER SPANS A LIST DELIMITER.  "Surface Pro, Surface Laptop and
    Surface Studio" is three names; a run that crosses the comma is one name
    that does not exist.  The delimiters are the artifact's — a pack that
    declares none enforces nothing — because punctuation conventions are a
    property of a writing system and the list of them is content.

(c) NO EDGE CARRIES THE REGISTRANT ON BOTH ENDPOINTS.  After
    self-reference resolution "The Company" and "Apple Inc." are one identity,
    so a sentence naming both produces ``apple --offers--> apple``.  The seat's
    own ``subject_id == object_id`` test does not catch it, and this is the
    subtle part: the two mentions are DIFFERENT candidates at the moment the
    seat compares, and only resolution — which runs later — makes them one.

WHY IT IS ENFORCED AT EMISSION, not at each producer.  There are nine sites
that write an ``evidence`` string and more that write a surface; a check at each
is a check that one new producer silently escapes.  Emission is where the engine
makes its claim, it is where the operator's question ("is this in the filing?")
is asked, and it is the one place that cannot be bypassed by adding a producer.

WHY IT REFUSES rather than repairs.  A repaired string is a claim about what the
engine MEANT, and the whole point of the invariant is that the engine does not
get to say.  The refusal names the offending string so the producer can be found.
"""

from __future__ import annotations

import re
from typing import Optional, Sequence

#: The linguistic pack block D7(b) reads.  A pack that declares it enforces the
#: WORD half of the enumeration boundary ("and", "or"); one that does not
#: enforces only the PUNCTUATION half, which lives at the run producer
#: (``_cue_claim._RUN_SEPARATORS``) as orthography and needs no declaration.
#: An undeclared block is a `no_op` naming the block, never a silent pass —
#: the posture every other `identity.linguistic_pack.vocabulary` reader takes.
LIST_DELIMITERS_BLOCK = "list_delimiters"

__all__ = [
    "LIST_DELIMITERS_BLOCK",
    "PROVENANCE_INVARIANT_MECHANISM",
    "REASON_NOT_IN_RECORD",
    "REASON_SELF_LOOP_AFTER_RESOLUTION",
    "SELF_LOOP_AFTER_RESOLUTION",
    "REASON_SPANS_A_DELIMITER",
    "in_record",
    "normalise_for_record",
    "record_index",
    "spans_a_delimiter",
]

#: The R10 mechanism all three invariants ledger under.
PROVENANCE_INVARIANT_MECHANISM = "provenance_invariant"

REASON_NOT_IN_RECORD = "not_in_text_of_record"
REASON_SPANS_A_DELIMITER = "member_spans_a_delimiter"
REASON_SELF_LOOP_AFTER_RESOLUTION = "registrant_on_both_endpoints"
#: A post-resolution self-loop whose identity is NOT the registrant.
SELF_LOOP_AFTER_RESOLUTION = "self_loop_after_resolution"

#: Whitespace is the ONE difference the comparison forgives, and it forgives it
#: in both directions.  A sentence splitter joins a line-wrapped sentence with a
#: single space and a table renderer emits runs of them; neither changes what
#: the document says, and refusing an edge because the filing wrapped its line
#: would make the invariant a formatting check.  Nothing else is forgiven: a
#: changed word is a changed claim.
_WS = re.compile(r"\s+")


def normalise_for_record(value: str) -> str:
    return _WS.sub(" ", str(value or "")).strip()


def record_index(record: str) -> str:
    """The record, prepared once per document for many membership tests.

    Callers check hundreds of strings against one document; normalising the
    document per check turns an O(n) pass into an O(n·m) one on the largest
    string in the run.
    """
    return normalise_for_record(record)


def in_record(value: str, index: str) -> bool:
    """Is ``value`` — whitespace-normalised — present in the record?

    An EMPTY value is vacuously present: an edge that carries no evidence is a
    different defect (and a different event), and reporting it here would put
    two findings under one reason code.
    """
    needle = normalise_for_record(value)
    return not needle or needle in index


def spans_a_delimiter(surface: str, delimiters: Sequence[str]) -> Optional[str]:
    """The declared list delimiter this surface crosses, or ``None``.

    ``delimiters`` is the artifact's — ``identity.linguistic_pack.vocabulary.get(LIST_DELIMITERS_BLOCK, [])``.
    This module holds none: a comma is a list separator in English and a
    decimal point in half of Europe, and "and" is an English word.  A literal
    here would be an English rule wearing a structural costume.

    A delimiter that is a WORD is matched on token boundaries and a delimiter
    that is PUNCTUATION as a character; otherwise "Standard Chartered" would
    span "and".  Which of the two an entry is, is read off the entry — a
    declaration of alphabetic characters is a word — rather than declared
    twice.
    """
    text = str(surface or "").strip()
    if not text:
        return None
    for entry in delimiters:
        token = str(entry or "").strip()
        if not token:
            continue
        if any(ch.isalpha() for ch in token):
            # A WORD. Never the first or last token — a run that BEGINS "and"
            # is a shape defect and not an enumeration boundary, and one that
            # ends with it has already been trimmed by the producer.
            words = [t.strip(".,;:!?()[]\"'").lower() for t in text.split()]
            if token.lower() in words[1:-1]:
                return token
        else:
            # PUNCTUATION. Stripped at the edges first: a TRAILING delimiter is
            # punctuation the run ended AT, which is correct; one INSIDE the
            # run is two names fused.
            if token in text.strip(token).strip():
                return token
    return None
