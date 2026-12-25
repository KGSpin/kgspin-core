"""What formed a relationship: one evidence record per formation.

A FORMATION is one producer's one reading of one place in the text that put an edge on the wire, or met an edge that was
already there. Each formation writes what it read, and nothing it did not read, and the edge carries them all under
``formations``, in the order they were made. Admission judges each one on its own evidence (:mod:`._reading_worth`), and
the edge carries one of them as its headline (:func:`._rel_producers.headline`).

One record holds:

* ``producer``: who formed it, in the vocabulary the evidence collapse weighs (:mod:`._rel_producers`).
* ``formation_reason``: ``{"element": <kind>, "reason": <the producer's own reason>}``. The kind says what sort of thing
  in the text linked the two endpoints (:data:`ELEMENT_KINDS`); ``none`` where the producer read no such thing (a
  relation model, an LLM's assertion, two types in one sentence).
* ``element``: ``{"spans": [[start, end], ...], "tokens": [...]}``, or None where the kind is ``none``.
* ``endpoint_spans``: ``{"subject": [start, end] | None, "object": ...}``; None for an endpoint nothing wrote there
  (a document's own subject put into an empty seat).
* ``support_span``: the text that supports the edge. It may cross sentences. For a table row or a signature block it is
  the row or the block. None where the reading named no text.
* ``sentence_index``: the sentence of the support span, or ``[first, last]`` where it crosses sentences.
* ``confidence`` and ``confidence_basis``: ``measured`` (a probability or a seat-choice mass), ``declared_strength``
  (a number the bundle declares) or ``undeclared``, and then the confidence is None.
* ``list_cue_at``: only on a list member's reading, where the trigger word that opens the list stands. The member is
  read there: in that word's clause, and in its sentence.
* ``worth``, ``against`` and ``stands`` (added at admission): the confidence less what speaks against the reading, what
  was taken off by name, and whether the reading holds the edge up.
* ``votes`` and ``births``: the typing votes this reading cast on its endpoints, and the endpoints it gave birth to
  (added at admission, :func:`stamp_votes`).

Every span is in document offsets, end exclusive. The layout step writes sentences of its own that say what a table row
or a signature block says. What was read in one is placed in that row or block: the support is the block, and a name or
a word stands where the block writes it. A name or a word the block does not write, or writes more than once, has no
place: the endpoint is None, and the element keeps its word with no span.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Tuple, Union

#: The edge key the records ride on, written to the output with the admitted edge.
FORMATIONS_KEY = "formations"

ANCHOR_TOKEN = "anchor_token"
CUE_TOKENS = "cue_tokens"
CLITIC = "clitic"
ATTRIBUTIVE = "attributive"
COMPOUND = "compound"
LIST_HEADER = "list_header"
TABLE_CELL = "table_cell"
MASTER_CLAIM = "master_claim"
NO_ELEMENT = "none"
ELEMENT_KINDS = frozenset({ANCHOR_TOKEN, CUE_TOKENS, CLITIC, ATTRIBUTIVE, COMPOUND, LIST_HEADER, TABLE_CELL,
                           MASTER_CLAIM, NO_ELEMENT})

MEASURED = "measured"
DECLARED_STRENGTH = "declared_strength"
UNDECLARED = "undeclared"
BASES = frozenset({MEASURED, DECLARED_STRENGTH, UNDECLARED})

#: The edge key naming what the parent of a hierarchy edge rests on, and its two values.
HIERARCHY_EVIDENCE_KEY = "hierarchy_evidence"
SELF_REFERENCE = "self_reference"
STRUCTURED_FIELD = "structured_field"

#: The record key of the offset where a list's trigger word stands.
LIST_CUE_AT = "list_cue_at"

Span = Tuple[int, int]
_OTHER = {"subject": "object", "object": "subject"}


def _span(value: Any) -> Optional[List[int]]:
    return None if not value else [int(value[0]), int(value[1])]


def hull(spans: Iterable[Optional[Sequence[int]]]) -> Optional[List[int]]:
    """The shortest span that covers every span given (the None ones left out); None where there is none."""
    have = [s for s in spans if s]
    return [min(int(s[0]) for s in have), max(int(s[1]) for s in have)] if have else None


def sentence_range(support: Optional[Sequence[int]], sentences: Iterable[Mapping[str, Any]]
                   ) -> Union[int, List[int], None]:
    """The index of the sentence ``support`` stands in, or ``[first, last]`` where it crosses sentences."""
    if not support:
        return None
    a, b = int(support[0]), int(support[1])
    held = [int(s["index"]) for s in sentences if int(s["start"]) < b and a < int(s["end"])]
    if not held:
        return None
    return held[0] if len(held) == 1 else [min(held), max(held)]


def record(*, producer: str, element: str, reason: str, confidence: Any, basis: str,
           support_span: Optional[Sequence[int]], sentence_index: Union[int, List[int], None],
           subject: Optional[Sequence[int]] = None, object: Optional[Sequence[int]] = None,  # noqa: A002 - a seat name
           spans: Iterable[Sequence[int]] = (), tokens: Iterable[str] = (),
           list_cue_at: Optional[int] = None) -> Dict[str, Any]:
    """One formation's record (the fields are the module's)."""
    if element not in ELEMENT_KINDS or basis not in BASES:
        raise ValueError(f"not a formation record: element {element!r}, confidence basis {basis!r}")
    return {
        "producer": producer,
        "formation_reason": {"element": element, "reason": reason},
        "element": (None if element == NO_ELEMENT
                    else {"spans": [_span(s) for s in spans if s], "tokens": [str(t) for t in tokens if t]}),
        "endpoint_spans": {"subject": _span(subject), "object": _span(object)},
        "support_span": _span(support_span),
        "sentence_index": sentence_index,
        "confidence": None if basis == UNDECLARED or confidence is None else float(confidence),
        "confidence_basis": basis,
        **({} if list_cue_at is None else {LIST_CUE_AT: int(list_cue_at)}),
    }


def add(rel: MutableMapping[str, Any], formation: Mapping[str, Any]) -> None:
    """``formation`` joins the edge it formed or met."""
    rel.setdefault(FORMATIONS_KEY, []).append(dict(formation))


def join(kept: MutableMapping[str, Any], other: Mapping[str, Any]) -> None:
    """Two edges became one: every formation of ``other`` stands on ``kept``."""
    if other.get(FORMATIONS_KEY):
        kept[FORMATIONS_KEY] = list(kept.get(FORMATIONS_KEY) or ()) + list(other[FORMATIONS_KEY])


def flipped(formations: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """The records of an edge written in the other order: what each says of a seat goes with the endpoint."""
    return [{**f, "endpoint_spans": {_OTHER[s]: v for s, v in f["endpoint_spans"].items()},
             **{k: [{**x, "seat": _OTHER[x["seat"]]} for x in f[k]] for k in ("votes", "births") if k in f}}
            for f in formations]


def hierarchy_evidence(formations: Iterable[Mapping[str, Any]], parent_seat: str,
                       self_reference: Callable[[Sequence[int]], bool]) -> List[str]:
    """The kinds of evidence the parent of a hierarchy edge rests on, over all its formations: ``self_reference`` where
    the parent is written as the document's own reference to itself ("we", "the Company"), ``structured_field`` where a
    table's cell states the edge. A parent named in prose is neither."""
    formations = list(formations)
    ends = [f["endpoint_spans"][parent_seat] for f in formations]
    return ([SELF_REFERENCE] if any(end and self_reference(end) for end in ends) else []) + (
        [STRUCTURED_FIELD] if any(f["formation_reason"]["element"] == TABLE_CELL for f in formations) else [])


def moved(formations: Iterable[Mapping[str, Any]], to: Callable[[Sequence[int]], Optional[Sequence[int]]],
          support: Callable[[Sequence[int]], Optional[Sequence[int]]]) -> List[Dict[str, Any]]:
    """The records with every span given in other offsets (``to``, and ``support`` for the supporting text; None for a
    span that has no place there)."""
    def at(span: Optional[Sequence[int]], to: Callable[[Sequence[int]], Optional[Sequence[int]]] = to
           ) -> Optional[List[int]]:
        return _span(to(span)) if span else None
    def head(f: Mapping[str, Any]) -> Dict[str, Any]:
        if LIST_CUE_AT not in f:
            return {}
        there = at((f[LIST_CUE_AT], f[LIST_CUE_AT] + 1))
        return {LIST_CUE_AT: there and there[0]}
    return [{**f, **head(f), "support_span": at(f["support_span"], support),
             "endpoint_spans": {s: at(v) for s, v in f["endpoint_spans"].items()},
             "element": f["element"] and {**f["element"], "spans": [s for s in map(at, f["element"]["spans"]) if s]}}
            for f in formations]


#: The seat-prior basis each producer's votes are cast under (``execution/_seat_prior.py``); an anchor's vote may be
#: cast on the reading order or on the parse. An LLM's assertion and a master's name cast none.
_VOTE_BASES = {
    "agentic_proposal": frozenset(),
    "anchor": frozenset({"declared_anchor", "dependency"}),
    "bind": frozenset({"declared_anchor", "dependency"}),
    "construction": frozenset({"possessive"}),
    "embedded_master": frozenset(),
    "cue_claim": frozenset({"cue_claim"}),
    "model_proposal": frozenset({"model_proposal"}),
}


def sentences_apart(formation: Mapping[str, Any]) -> int:
    """How many sentences lie between the first and the last sentence of the formation's support; 0 for a list member,
    which is read where its list opens."""
    return 0 if formation.get(LIST_CUE_AT) is not None else max(0, len(sentences(formation["sentence_index"])) - 1)


def sentences(value: Any) -> range:
    if isinstance(value, (list, tuple)):
        return range(int(value[0]), int(value[1]) + 1)
    return range(0) if value is None else range(int(value), int(value) + 1)


def _cast_by(formation: Mapping[str, Any], predicate: str, seat: str, detail: Mapping[str, Any]) -> bool:
    """Is this vote's own record (its marker's derivation) the one this formation's reading casts: the same
    relationship, seat, sentence and basis? A list's vote names its list unit, whose key opens with the header's
    sentence; a vote whose record names no sentence (the role vote) is the relationship's own, wherever it is read."""
    if detail.get("predicate") != predicate or detail.get("seat", seat) != seat:
        return False
    if not detail.keys() & {"basis", "bind_kind", "list_unit"}:
        return False        # a type vote asked for the seat ahead of any reading (a recogniser's), cast by none
    if "basis" in detail and detail["basis"] not in _VOTE_BASES.get(str(formation["producer"]), ()):
        return False
    at = detail.get("sentence_index")
    if at is None:
        head = str(detail.get("list_unit") or "").partition(":")[0]
        at = int(head) if head.isdigit() else None
    return at is None or int(at) in sentences(formation["sentence_index"])


def stamp_votes(rel: MutableMapping[str, Any], endpoints: Mapping[str, Sequence[Any]], families: Iterable[str]) -> None:
    """Each formation of ``rel`` names the votes it cast and the endpoints it gave birth to.

    ``endpoints``: the objects of each seat's identity. A vote is a live marker of one of ``families`` (the families a
    relationship casts) whose own record names this formation's relationship, seat, sentence and basis. One relationship
    casts one vote per type however many of its readings call for it, so two readings in one sentence may name the same
    vote. A birth is an endpoint object that a relationship's reading put on the wire, at the span this reading read."""
    families = frozenset(families)
    out = []
    for f in rel.get(FORMATIONS_KEY) or ():
        votes, births = [], []
        for seat in ("subject", "object"):
            for obj in endpoints.get(seat) or ():
                for m in obj.markers.live():
                    detail = getattr(m.derivation, "detail", None) or {}
                    if m.family in families and _cast_by(f, str(rel.get("predicate")), seat, detail):
                        votes.append({"seat": seat, "family": m.family, "type": m.type_name, "source": m.source_id})
                born, at = obj.attributes.get("birth"), f["endpoint_spans"].get(seat)
                if born and at and _span(obj.attributes.get("span")) == at:
                    births.append({"seat": seat, "birth": str(born)})
        out.append({**f, "votes": votes, "births": births})
    if out:
        rel[FORMATIONS_KEY] = out
