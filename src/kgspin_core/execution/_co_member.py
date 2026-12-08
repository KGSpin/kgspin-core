"""Co-member pairs decided at the COLLAPSE, per (relationship, settled type), by a
mention-level ``list_id``.

This supersedes the earlier universal invariant RR-4
(``formation.co_member_invariant``: "two
members of one enumerated list are never each other's subject and object").
The edge stays on the wire, tagged, and the collapse only removes.

WHY THE INVARIANT WAS NOT ENOUGH
--------------------------------
RR-4 was right for some lists and wrong as a universal. An ``acquired`` list
(a company's acquisitions) does not cross-reference; a
competitor list of COMPANIES does (rulebook G-41: every pair of its members
competes). Co-listed PRODUCTS are usually one maker's portfolio (siblinghood, not
rivalry). So the behaviour lives at (relationship, entity type), and the type is
only known once typing settles — which is the collapse, not the bind.

THE MECHANISM, IN FOUR PARTS
----------------------------------------------------------------------------------
1. **``list_id`` on the MENTION.** When a list recogniser claims a list in a
   sentence (``find_list_unit`` and its colon-rows / table-under-header forms on
   the cue path; ``find_list_units_without_cue`` on the index path and at the
   proposal site), every member MENTION is keyed ``(sentence index, document
   offset)`` to the list's id ``(sentence index, list span start–end, kind)``. On
   the mention, never on the entity: one entity is a list member in one sentence
   and singular in another. The span disambiguates two lists in one sentence.
2. **Resolution path:** relationship instance → its evidence sentence →
   (sentence, endpoint entity) → the endpoint MENTION (the closest
   non-overlapping occurrence pair the co-member test already reads) → its
   ``list_id``. Two endpoint mentions sharing one ``list_id`` are a co-member pair.
3. **The edge stays ON THE WIRE (Amendment 1, replacing Decision 3).** Where the
   bind-time co-member refusal fires (``rel_endpoint_binding`` /
   ``coordinated_members``) AND the two mentions share a ``list_id``, the
   proposer puts the instance on the wire as an ordinary
   ``relationship_candidate`` TAGGED ``co_member: {list_id, decided: false}``
   (event ``co_member_pairs`` / ``co_member_provisional``). It casts no seat
   prior. Every step after the proposer judges it as an edge — the sieve
   (``sieve_relationships``) included.
   Per evidence instance (Decision 5), no OTHER instance of the same triple is
   ever merged into an undecided co-member edge: the dedupe maps a producer seeds
   from the wire (:func:`dedupe_view`) leave it out, so the collapse can remove it
   without taking another instance's evidence with it.
4. **The collapse decides and only REMOVES** (at ``re_observe``, once types have
   settled; Amendment 1 replacing Decision 4), by the bundle's
   ``relationships.<REL>.formation.co_member_pairs`` cell: a map keyed by entity
   type, values ``cross | refuse``. Unlisted type → ``refuse`` (today's
   behaviour, the default everywhere); an endpoint whose type never settled →
   retract; a mixed-type pair → retract. A retraction removes the edge from the
   wire, event ``co_member_retracted`` naming the ``list_id`` and the cell read;
   a kept edge stays where it is with ``decided: true``, event ``co_member_kept``.
   ``re_observe`` emits no ``relationship_candidate``.

END OF FLOW. An edge still tagged undecided at ``admit`` (a flow with no
``re_observe`` after its proposer) is refused there: ``co_member_retracted``,
``why = undecided_at_end_of_flow``, ``closed_at = admit`` (Amendment 1 §4,
replacing the executor end-of-flow closer of ``446d43026``).

UNCHANGED AT THE DEFAULT. With no bundle declaring the key, every tagged edge
still on the wire at the collapse is removed there (or earlier, by the sieve),
and the bind-time refusal event it sits beside is still emitted exactly as
before — so the admitted graph is byte-identical and the ledger differs only
by events about the tagged edges.

COMPLEXITY: a sentence is indexed at most once, and only when the co-member test
fired in it (O(characters + spans)); the collapse is O(edges on the wire).
"""

from __future__ import annotations

from typing import Any, Collection, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "CO_MEMBER_MECHANISM",
    "CO_MEMBER_PAIRS_KEY",
    "CO_MEMBER_PAIRS_VALUES",
    "CO_MEMBER_PROVISIONAL",
    "CO_MEMBER_RETRACTED",
    "CO_MEMBER_KEPT",
    "CROSS",
    "REFUSE",
    "LIST_ID_RECORDED",
    "LIST_ID_ABSENT_IN_EXPORT",
    "WHY_UNDECIDED",
    "CLOSED_AT_ADMIT",
    "TAG_KEY",
    "new_index",
    "list_id_key",
    "record_unit",
    "index_sentence",
    "lookup",
    "cell_of",
    "decide",
    "tag",
    "tag_of",
    "is_undecided",
    "mark_decided",
    "dedupe_view",
    "candidate_from_held",
]

#: The mechanism every event of this module is emitted under.
CO_MEMBER_MECHANISM = "co_member_pairs"
#: The formation sub-key (``relationships.<REL>.formation.co_member_pairs``).
CO_MEMBER_PAIRS_KEY = "co_member_pairs"
CROSS = "cross"
REFUSE = "refuse"
#: The CLOSED value vocabulary of one cell; anything else refuses at load.
CO_MEMBER_PAIRS_VALUES = (CROSS, REFUSE)

#: Reason codes.
CO_MEMBER_PROVISIONAL = "co_member_provisional"
CO_MEMBER_RETRACTED = "co_member_retracted"
CO_MEMBER_KEPT = "co_member_kept"

#: ``mention_lists["status"]``: the run recorded list ids itself.
LIST_ID_RECORDED = "recorded"
#: ``mention_lists["status"]`` of a state rehydrated from a state export older
#: than 1.3.0, which carried no ``list_id``: every provisional pair collapses as
#: ``refuse`` (today's behaviour), and the retraction says why.
LIST_ID_ABSENT_IN_EXPORT = "absent_in_export"

#: Why a provisional instance was retracted (the event's ``why``).
WHY_UNSETTLED = "unsettled_type"
WHY_MIXED = "mixed_type"
WHY_UNLISTED = "unlisted_type"
WHY_CELL_REFUSE = "cell_refuse"
WHY_OUTSIDE_SEAT = "outside_seat_types"
WHY_EXPORT = "list_id_absent_in_export"
WHY_INVERSE = "inverse_direction"
WHY_KEPT = "cell_cross"
#: An edge still tagged undecided when it reaches ``admit`` — the flow had no
#: ``re_observe`` after the proposer that tagged it. Refused at ``admit``, never
#: admitted.
WHY_UNDECIDED = "undecided_at_end_of_flow"
#: ``closed_at`` of that refusal: the step that closed it.
CLOSED_AT_ADMIT = "admit"

#: The key the tag rides under on a ``relationship_candidate``:
#: ``co_member: {"list_id": <id>, "decided": <bool>}`` (Amendment 1 §1).
TAG_KEY = "co_member"


def new_index(status: str = LIST_ID_RECORDED) -> Dict[str, Any]:
    """An empty mention-level list index (plain JSON: it is exported as is).

    ``mentions``: ``"<sentence index>:<doc start>"`` -> list id key;
    ``lists``: list id key -> the list id (with its member mention keys).
    """
    return {"status": status, "mentions": {}, "lists": {}}


def list_id_key(sentence_index: int, start: int, end: int, kind: str) -> str:
    """The list id, spelled once: ``s<sentence>:<start>-<end>:<kind>`` (document
    offsets). Two lists in one sentence differ by their span."""
    return f"s{int(sentence_index)}:{int(start)}-{int(end)}:{kind}"


def _mention_key(sentence_index: int, start: int) -> str:
    return f"{int(sentence_index)}:{int(start)}"


def record_unit(index: Dict[str, Any], sentence_index: int, kind: str,
                members: Sequence[Tuple[int, int, int]]) -> Optional[str]:
    """Record one claimed list. ``members`` are ``(mention sentence index, doc
    start, doc end)`` in document order; the list's ``sentence_index`` is the
    sentence that holds (or heads) it. FIRST WRITER WINS per mention, so a mention
    two recognisers claim keeps one id and the record is order-deterministic.
    Returns the list id key (``None`` for fewer than two members)."""
    if len(members) < 2:
        return None
    lo = min(int(m[1]) for m in members)
    hi = max(int(m[2]) for m in members)
    key = list_id_key(sentence_index, lo, hi, kind)
    lists = index.setdefault("lists", {})
    mentions = index.setdefault("mentions", {})
    if key not in lists:
        lists[key] = {"sentence_index": int(sentence_index), "start": lo, "end": hi,
                      "kind": str(kind),
                      "members": [_mention_key(s, a) for s, a, _b in members]}
    for s, a, _b in members:
        mentions.setdefault(_mention_key(s, a), key)
    return key


def index_sentence(index: Dict[str, Any], sentence_index: int, sentence_start: int,
                   text: str, spans: Iterable[Tuple[int, int, Any]],
                   connectors: Sequence[str],
                   abbreviations: Collection[str] = (),
                   lead_titles: Collection[str] = ()) -> int:
    """Index every list the cue-less recogniser claims in one sentence
    (``spans`` sentence-relative; ``lead_titles`` as in the recogniser).
    Idempotent per sentence; returns units found."""
    from kgspin_core.execution._list_unit import find_list_units_without_cue

    done = index.setdefault("indexed_sentences", [])
    if int(sentence_index) in done:
        return 0
    done.append(int(sentence_index))
    units = find_list_units_without_cue(text, spans, connectors, abbreviations, lead_titles)
    for unit in units:
        record_unit(index, sentence_index, unit.kind,
                    [(sentence_index, sentence_start + a, sentence_start + b)
                     for a, b, _o in unit.members])
    return len(units)


def lookup(index: Mapping[str, Any], sentence_index: int, doc_start: int) -> Optional[str]:
    """The list id of the mention written at ``doc_start`` in this sentence."""
    return (index.get("mentions") or {}).get(_mention_key(sentence_index, doc_start))


def cell_of(block: Any, type_name: str) -> Tuple[str, bool]:
    """``(value, declared)`` of one ``co_member_pairs`` cell. An absent block or
    an unlisted type reads ``refuse`` (today's behaviour), ``declared=False``."""
    if isinstance(block, Mapping) and type_name in block:
        return str(block[type_name]).strip().lower(), True
    return REFUSE, False


def decide(subject_type: Optional[str], object_type: Optional[str], block: Any, *,
           seat_types: Sequence[str] = (), list_ids_absent: bool = False
           ) -> Tuple[bool, str, Optional[str], Optional[str]]:
    """The collapse decision for one provisional instance.

    Returns ``(keep, why, type the cell was read for, cell value read)``. The
    order is the design's: an unsettled endpoint retracts, a mixed-type pair
    retracts, then the cell for the settled type decides (unlisted = refuse).
    A ``cross`` cell for a type the predicate's seats do not hold still retracts
    (``outside_seat_types``): the cell scopes co-members, it never widens a seat.
    """
    if list_ids_absent:
        return False, WHY_EXPORT, None, REFUSE
    if not subject_type or not object_type:
        return False, WHY_UNSETTLED, subject_type or object_type, None
    if subject_type != object_type:
        return False, WHY_MIXED, None, None
    value, declared = cell_of(block, subject_type)
    if not declared:
        return False, WHY_UNLISTED, subject_type, REFUSE
    if value != CROSS:
        return False, WHY_CELL_REFUSE, subject_type, value
    if seat_types and subject_type not in set(seat_types):
        return False, WHY_OUTSIDE_SEAT, subject_type, value
    return True, WHY_KEPT, subject_type, value


def tag(list_id: str, sentence_index: Optional[int] = None) -> Dict[str, Any]:
    """The tag a proposer puts on a co-member edge: undecided until the collapse.
    ``sentence_index`` is the instance's evidence sentence (the list's), carried
    so every later event about the edge can name the instance."""
    out: Dict[str, Any] = {"list_id": str(list_id), "decided": False}
    if sentence_index is not None:
        out["sentence_index"] = int(sentence_index)
    return out


def tag_of(rel: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """The co-member tag of an edge, or ``None`` for an ordinary edge."""
    value = rel.get(TAG_KEY) if isinstance(rel, Mapping) else None
    return value if isinstance(value, Mapping) else None


def is_undecided(rel: Mapping[str, Any]) -> bool:
    """A co-member edge no collapse has decided yet."""
    t = tag_of(rel)
    return t is not None and not t.get("decided")


def mark_decided(rel: Dict[str, Any]) -> None:
    """The collapse KEPT the edge: it stays on the wire, ``decided: true``."""
    rel[TAG_KEY] = dict(tag_of(rel) or {}, decided=True)


def dedupe_view(rels: Iterable[Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """The edges a producer may seed its dedupe map from (Decision 5).

    An UNDECIDED co-member edge is left out. Seen by a dedupe map, a later
    instance of the same triple from another sentence (an anchor bind, a span
    claim, a type signature, a list-unit row) would be counted as support ON the
    co-member edge, and the collapse — which may remove that edge — would then
    remove the other instance's evidence with it. Leaving it out keeps the two
    instances separate, which is what "per evidence instance" means. Every other
    judgement (the sieve, the admission arms) sees the edge as it sees any edge.
    """
    return [r for r in rels if not is_undecided(r)]


def candidate_from_held(rec: Mapping[str, Any]) -> Dict[str, Any]:
    """A 1.3.0 state export's HELD record (``co_member_provisional``) as the edge
    it is now: on the wire, tagged undecided (Amendment 1 §5)."""
    from kgspin_core.capabilities.relationship_sources import SOURCE_MODEL_PROPOSAL

    return {"subject": rec["subject"], "predicate": rec["predicate"],
            "object": rec["object"], "confidence": rec.get("confidence"),
            "evidence": rec.get("evidence", ""), "support": 1,
            "source": rec.get("source"), "evidence_source": SOURCE_MODEL_PROPOSAL,
            TAG_KEY: tag(str(rec.get("list_id")), rec.get("sentence_index"))}
