"""F7 ``enumeration`` — the coordinated-object-list PRODUCER.

row **F7**, sub-feature ``enumeration``; the
one of C7's four with no cover anywhere, carried as follow-on
``F7-ENUMERATION``.

THE CLAIM THE ENGINE WAS LOSING
---------------------------------
"Halcyon Dynamics offers Aperture Cloud, Vantor Mesh and Corvid Analytics" is
THREE facts. The binder seats ONE object — the first typed candidate after the
anchor — so the second and third constituents of a coordinated list were never
edges. Not refused, not ledgered: never proposed. That is the shape of absence
this spec's ACTS discipline exists to end, and it cannot be fixed by a value:
one seat cannot become three by changing a threshold. It needs a producer.

WHY THIS SEATS EXISTING CANDIDATES RATHER THAN SYNTHESISING NOUN PHRASES
--------------------------------------------------------------------------
The obvious implementation splits the text after the anchor on commas and calls
each fragment an object. It is also the implementation that puts un-adjudicated
strings into the graph: a synthesised surface has no identity, no verdict, no
type distribution and no provenance, so every downstream consumer — dedupe,
alias registration, the type ledger — receives a node the engine never decided
anything about.

So enumeration is a SEATING rule over candidates that already exist, exactly as
the E3b decision made ``object_typing_by_role`` a seating rule ("legacy
synthesised the NP from a dependency parse; v6.3 seats an existing candidate
and lets the observation settle the type"). A constituent that was never born
as a candidate is not seated, and that is a birth-coverage question with its own
instrument — not something this producer should paper over by inventing a node.

THE RULE, IN ONE SENTENCE
--------------------------
Starting at the END of the seated object, walk the candidate occurrences that
follow it in the same sentence; each one whose gap from the previous item
consists of NOTHING BUT list punctuation is another constituent, and the walk
stops at the first gap that carries anything else.

The stop condition is the whole safety argument. "offers Aperture Cloud, which
competes with Vantor Mesh" has ``, which competes with`` in the gap, so the walk
ends at the comma and Vantor Mesh is not made into an offering. A rule that
merely looked for "candidates later in the sentence" would bind it.

TRADEMARK MARKS
---------------
``Aperture Cloud™, Vantor Mesh™ and Corvid Analytics™`` puts a ™ in every gap.
The marks are stripped from the gap before it is judged, because a trademark
symbol is a property of the ITEM and its presence in the gap is an artefact of
where the candidate's recorded span ends. They are not themselves separators
and a mark alone does not join two items.

CONNECTIVES ARE PACK CONTENT
---------------------------
The list WORDS are the language pack's ``list_delimiters`` block, read whole (vocabulary review R7,
rule 3); this module keeps only the list punctuation. ``separators`` is still a per-predicate policy a
domain can declare; without it the flow reads the block (``with_list_words``).

ABSENT ⇒ UNARMED ⇒ BYTE-IDENTICAL. ``enumeration`` disarmed makes this module
uncalled and the binder seats exactly one object, as it did before.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "LIST_PUNCTUATION",
    "SEPARATOR_BLOCK",
    "ENUMERATION_REASON",
    "EnumerationPolicy",
    "Constituent",
    "enumerate_constituents",
    "policy_from_block",
    "TRADEMARK_MARKS",
]

#: The ledger / candidate-trace reason code an enumerated edge carries.
ENUMERATION_REASON = "enumeration"

#: The list PUNCTUATION a gap may consist of (``,`` and ``;``): punctuation, not vocabulary (G5). The list
#: WORDS are the pack's ``list_delimiters`` block, read whole by the flow when a predicate declares no ``separators``
#: (vocabulary review R7, rule 3). The block holds ``or``, so "X, Y or Z" now reads as a list: the
#: v2 sheet's first named cost, measured by the pass.
LIST_PUNCTUATION: tuple = (",", ";")
#: The pack block the default separators read.
SEPARATOR_BLOCK = "list_delimiters"

#: Marks that belong to the ITEM and are stripped from a gap before it is
#: judged. Not separators: a mark alone never joins two items.
TRADEMARK_MARKS: tuple = ("™", "®", "℠", "©")


@dataclass(frozen=True)
class EnumerationPolicy:
    """The compiled, immutable form of one predicate's ``enumeration`` block."""

    enabled: bool = False
    separators: tuple = LIST_PUNCTUATION
    #: True when the predicate's ``enumeration`` block declares its own ``separators``; otherwise the flow adds the
    #: pack's ``list_delimiters`` to :data:`LIST_PUNCTUATION` (``with_list_words``).
    separators_declared: bool = False
    #: The pack's determiners ("the", "a"), which may open a list item ("..., the Hexa Solution and the
    #: Vessal Solution"); after one, up to MAX_ITEM_MODIFIERS lower-case modifier words may follow ("the modular
    #: Corvo 9000"). Empty: the walk reads exactly as before.
    lead_words: frozenset = frozenset()
    #: Declared titles an item may be written behind ("Dr. Orsa Brackwell") — the pack's honorifics and the
    #: types' own keyword / anchor tokens, as the list recogniser reads them. Empty: as before.
    lead_titles: frozenset = frozenset()
    #: The pack's function words; a synthesised list member ends at the first one after its name
    #: ("the Vessal Solution to clients" -> "Vessal Solution"). Empty: as before.
    stop_words: frozenset = frozenset()

    @property
    def words(self) -> tuple:
        """Separator entries that are WORDS (matched whole, case-folded)."""
        return tuple(s for s in self.separators if s and s[0].isalpha())

    @property
    def marks(self) -> tuple:
        """Separator entries that are PUNCTUATION (matched as characters)."""
        return tuple(s for s in self.separators if s and not s[0].isalpha())


@dataclass(frozen=True)
class Constituent:
    """One further member of the coordinated list, with its own evidence span.

    ``span`` is SENTENCE-RELATIVE ``(start, end)`` — the constituent's own
    offsets, not the head's. Each enumerated edge is a separate claim made at a
    separate place in the text, and giving them all the head's span would make
    the evidence for three facts point at one of them.
    """

    obj: Any
    span: Tuple[int, int]
    #: The gap text that joined this constituent to the previous item, with
    #: trademark marks stripped — the ledger's ``value_used`` for this edge, so
    #: a run says WHICH separator formed the binding rather than only that one
    #: did.
    separator: str


def policy_from_block(block: Any) -> EnumerationPolicy:
    """Build the policy from ``relationships.<REL>.formation.enumeration``.

    Accepts both authored spellings — the bare enum (``enumeration: enabled``)
    and the block (``{enabled: enabled, separators: [...]}``) — because the
    schema declares both and a mechanism must never learn that a field has two
    shapes. An unrecognised value reads UNARMED here; the REFUSAL for it lives
    at load in ``NativeBundle.relationship_formation``, where the artifact is
    seen whole.
    """
    if isinstance(block, Mapping):
        raw_enabled = block.get("enabled")
        raw_separators = block.get("separators")
    else:
        raw_enabled = block
        raw_separators = None
    enabled = str(raw_enabled).strip().lower() in ("enabled", "true", "on")
    separators, is_declared = LIST_PUNCTUATION, False
    if raw_separators and not isinstance(raw_separators, (str, bytes)):
        declared = tuple(
            str(s).strip().lower() for s in raw_separators if str(s).strip()
        )
        if declared:
            separators, is_declared = declared, True
    return EnumerationPolicy(enabled=enabled, separators=separators, separators_declared=is_declared)


def with_list_words(policy: EnumerationPolicy, list_delimiters: Any) -> EnumerationPolicy:
    """A policy without declared ``separators``: :data:`LIST_PUNCTUATION` plus the pack's list words (the
    ``list_delimiters`` block, whole, lower-cased). A declared ``separators`` list is returned unchanged. The
    separators apply whether or not the fan-out is armed: the C6 coordinated-subject walk reads them from a
    disarmed policy too."""
    import dataclasses
    if policy.separators_declared:
        return policy
    words = tuple(str(w).strip().lower() for w in list_delimiters if str(w).strip())
    return dataclasses.replace(policy, separators=LIST_PUNCTUATION + words)


#: After a declared determiner, at most this many lower-case modifier words may stand before an item
MAX_ITEM_MODIFIERS = 2


def _is_item_lead(tokens: List[str], policy: EnumerationPolicy) -> bool:
    """Do ``tokens`` (the gap's words left after the separators) only OPEN the next item?

    Declared titles and determiners, in any order; after a determiner, up to :data:`MAX_ITEM_MODIFIERS`
    lower-case alphabetic modifier words, last. Anything else is prose, and prose closes the list."""
    modifiers, seen_det = 0, False
    for tok in tokens:
        low = tok.casefold()
        if modifiers == 0 and (low in policy.lead_titles or low.rstrip(".") in policy.lead_titles):
            continue
        if modifiers == 0 and low in policy.lead_words:
            seen_det = True
            continue
        if seen_det and tok.isalpha() and tok.islower() and modifiers < MAX_ITEM_MODIFIERS:
            modifiers += 1
            continue
        return False
    return True


def _gap_is_a_link(gap: str, policy: EnumerationPolicy) -> Optional[str]:
    """The gap text if it is NOTHING BUT list punctuation, else ``None``.

    Returns the gap (trademark-stripped, whitespace-collapsed) so the caller can
    put the actual separator in the ledger. An EMPTY gap is not a link: two
    candidates abutting with nothing between them are one surface the birth pass
    split, not a list.
    """
    text = gap
    for mark in TRADEMARK_MARKS:
        text = text.replace(mark, " ")
    text = " ".join(text.split())
    if not text:
        return None
    remainder = text
    for mark in policy.marks:
        remainder = remainder.replace(mark, " ")
    for word in policy.words:
        # whole words only: "andover" must not read as "and"
        remainder = " ".join(
            "" if token == word else token for token in remainder.lower().split()
        )
    if remainder.strip():
        # The separators' leftovers may be the next item's own lead ("the", "the modular", "Dr."),
        # when the bundle declares determiners / titles; only when a separator was actually present
        if not (policy.lead_words or policy.lead_titles) or remainder.split() == text.lower().split() \
                or not _is_item_lead(_original_tokens(text, remainder), policy):
            return None
    return text


def _original_tokens(text: str, remainder: str) -> List[str]:
    """The remainder's tokens with their written case (the separators removed), for the lower-case modifier
    test: ``remainder`` was case-folded by the separator pass, ``text`` was not."""
    left = remainder.split()
    out, i = [], 0
    for tok in text.split():
        stripped = tok
        if i < len(left) and stripped.lower() == left[i]:
            out.append(stripped)
            i += 1
    return out


def enumerate_constituents(
    *,
    sentence: str,
    head_span: Tuple[int, int],
    occurrences: Sequence[Tuple[int, int, Any]],
    policy: EnumerationPolicy,
    exclude: Iterable[Any] = (),
) -> List[Constituent]:
    """The further members of the list the seated object opened.

    ``occurrences`` is ``(start, end, obj)`` SENTENCE-RELATIVE and sorted by
    start — the caller's own candidate index, not a re-scan. ``head_span`` is
    the seated object's span. ``exclude`` names objects that must not be seated
    again (the subject, above all: "Halcyon offers Aperture and Halcyon Mesh"
    must not bind Halcyon to itself).

    The walk stops at the first gap that is not pure list punctuation. It also
    stops at the end of the sentence, because a list that continues across a
    sentence boundary is a different claim about a different piece of text.
    """
    if not policy.enabled or not sentence:
        return []
    excluded = {id(o) for o in exclude}
    cursor = int(head_span[1])
    out: List[Constituent] = []
    for start, end, obj in occurrences:
        if start < cursor:
            continue
        link = _gap_is_a_link(sentence[cursor:start], policy)
        if link is None:
            break
        cursor = int(end)
        if id(obj) in excluded:
            # A barred candidate still CONSUMES its position in the list: the
            # walk must continue past it, or "Aperture, Halcyon and Vantor"
            # would stop at the subject and lose Vantor.
            continue
        out.append(Constituent(obj=obj, span=(int(start), int(end)),
                               separator=link))
    return out
