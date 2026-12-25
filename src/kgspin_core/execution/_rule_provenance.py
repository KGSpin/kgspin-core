"""RULE PROVENANCE AND SPANS ON EVERY ADMITTED EDGE AND ENTITY.

The ledger (contract 1.4) already knows which bundle fields every decision read
(``inputs.bundle_key`` and ``inputs.reads``). The admitted edge did not: a store
holding only the edge cannot answer "which edges depend on field X", which is the
selection half of applying a bundle change by replay. So at ``admit``, after every
gate has ruled and offsets are placed, each admitted relationship and each admitted
entity carries its own ``rule_provenance``::

    {"event_id": <the admitting event's content identity (event_id())>,
     "mechanism": <the admitting event's mechanism>,
     "step": <the admitting event's step>,
     "formation_step": <the producing capability, edges only>,
     "reads": [<bundle field paths>]}

THE ADMITTING EVENT. An edge had none of its own at the default log level — the
producers' formation events are aggregates and the per-edge records at ``admit``
(seat verdicts, the relation-kind stamp, floors) depend on what the artifact
declares. So ``admit`` emits one ``edge_admission`` event per admitted edge, and that
event is the edge's anchor. An entity's anchor is its own ``graduation_gate`` event
with outcome ``applied`` (one per graduated candidate, already in every ledger).

``event_id`` is the admitting event's CONTENT identity (:func:`event_id`: a digest
of its step, mechanism, outcome, object id and inputs), recomputed from the ``-ledger.jsonl``
record to join it. Neither the ledger's ``seq`` (process-global: two runs of one
document in one process would ship different graphs) nor the event's position
(every event added upstream would move every edge's provenance) is carried.

``reads`` — the union of the bundle field paths cited by every event naming the
edge (its subject, predicate and object) or the entity (its object id, or the id of
a mention resolving to it). An edge's reads do not repeat its endpoints' typing
reads: those are on the endpoint entities, joinable by id. Paths as the ledger
writes them (instance names included: they are the customer's field paths, never
vocabulary this engine holds).

SPANS, all in the run's INPUT text — the basis of ``evidence_offsets``:
``source_span`` (the quote), ``subject_span`` / ``object_span`` (a mention of each
endpoint inside the quote: the endpoint's own layout mention mapped to the input
when one lies in the quote, else its written form found in it) and ``cue_span``
(a declared cue or anchor surface of the predicate inside the quote, the one
nearest the endpoints; ``None`` for a model proposal, which names no cue).
``span_basis`` says how each was placed. Absent placement is ``None``, never 0.

DIRECTION. Every admitted
edge's record also carries ``direction``: how its two seats were ORIENTED, so a reader
holding only the edge (a grader, a downstream store) can tell a direction the evidence fixed
from one the binder fell back to, without joining ledger events::

    {"basis": "bind" | "protagonist" | "parse" | "reading_order" | "model" | "none",
     "determined": <bool: the orientation is fixed by evidence, not a fallback>,
     "first_seat": "subject" | "object"}   # only where reading_order_first_seat was read

``none`` = no direction rule ran: the seats want different types (the types orient the
pair, ``determined: true``) or the predicate is symmetric/undirected (direction carries no
meaning, ``determined: false``). A producer records its stamp on the formed relationship
under :data:`DIRECTION_STAMP_KEY`; ``admit`` moves it here. An edge a producer did not
stamp gets :func:`default_direction`. Additive: a record without the block (an edge
admitted by an engine before this field) is still a valid record.

DECISION RECORD (source-link design decisions 2, 6 and 8).
Beside ``rule_provenance`` (unchanged), every anchored edge and entity carries two more blocks:

* ``decision`` — the small inline summary, validated against kgspin-interface's
  ``LinkDecision`` at stamp time (core defines no summary type of its own)::

      {"ledger_event_id": <rule_provenance.event_id>, "mechanism", "step",
       "score", "score_kind", "declared_weight", "status", "verification_status"}

  A field the admitting mechanism does not emit is ABSENT (omitted), never 0. Which ledger
  or record field supplies each one is the item 1 field census:
  ``score`` is one of five different quantities and always travels with its
  ``score_kind`` (:func:`edge_score`, :func:`entity_score`); ``rule_id`` has no carrier.
* ``decision_payload`` — the sidecar candidate, OUT of the inline summary: the admitting
  event in full (so ``ledger_event_id`` recomputes from the payload alone), ``reads``, the
  ``chain_digest`` of the other events the decision depended on (count, content address,
  first :data:`CHAIN_HEAD` ids; the full list is the ledger's ``decision_chain`` record
  under that address, :func:`resolve_chain` — bounded for output size), the
  full direction block and span exhaust (edges) or the mention ``occurrences`` in INPUT
  offsets with their ``token_kind`` (entities). Canonical JSON (:func:`canonical_payload_bytes`);
  the store content-addresses it (:func:`payload_key`). Serialization failures raise.

Domain-agnostic: no vocabulary. The cue surfaces are the artifact's own.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.capabilities.relationship_sources import (
    SOURCE_ANCHOR, SOURCE_CUE_CLAIM, SOURCE_MODEL_PROPOSAL, kind_of,
)
from kgspin_core.execution._cue_claim import OBJECT_SEAT_TYPED_OFFERINGS, TYPE_SIGNATURE_MECHANISM
from kgspin_core.execution._word_edges import stem_pattern

#: The key an admitted relationship (and an admitted entity's attributes) carries.
RULE_PROVENANCE_KEY = "rule_provenance"
#: The per-edge admission event (one per admitted edge, at ``admit``).
EDGE_ADMISSION_MECHANISM = "edge_admission"
#: The entity's admitting event.
ENTITY_ADMISSION_MECHANISM = "graduation_gate"

SPAN_KEYS = ("source_span", "subject_span", "object_span", "cue_span")

#: The direction block's key inside ``rule_provenance`` (item 3).
DIRECTION_KEY = "direction"
#: Where a producer leaves its stamp on a formed relationship until ``admit``.
DIRECTION_STAMP_KEY = "_direction_stamp"
DIRECTION_BIND = "bind"
DIRECTION_PROTAGONIST = "protagonist"
DIRECTION_PARSE = "parse"
DIRECTION_READING_ORDER = "reading_order"
DIRECTION_MODEL = "model"
DIRECTION_NONE = "none"
DIRECTION_BASES = (DIRECTION_BIND, DIRECTION_PROTAGONIST, DIRECTION_PARSE,
                   DIRECTION_READING_ORDER, DIRECTION_MODEL, DIRECTION_NONE)
#: Producers whose pair is a MODEL's proposal (its orientation is the model's).
MODEL_SOURCES = frozenset({"hmodule", "relation_model", "agentic"})
SPAN_BASIS_KEY = "span_basis"

#: How a span was placed.
BASIS_EVIDENCE_OFFSETS = "evidence_offsets"
BASIS_MENTION = "mention"
BASIS_WRITTEN_FORM = "written_form"
BASIS_DECLARED_SURFACE = "declared_surface"
BASIS_MODEL_PROPOSAL = "model_proposal"
BASIS_UNPLACED = "unplaced"

#: The producer step behind an edge's ``source`` stamp. Engine vocabulary (the
#: producers' own names), not domain content. An unknown source is reported as such.
FORMATION_STEP_BY_SOURCE: Mapping[str, str] = {
    "trigger": "extract_relationships_trigger",
    "hmodule": "extract_relationships_hmodule",
    "relation_model": "enrich_relation_model",
    "anchor_binder": "bind_relationships",
    "agentic": "agentic_extract",
}
#: An edge with no ``source`` stamp is the anchor binder's (it stamps only
#: ``evidence_source``).
_UNSTAMPED_SOURCE_STEP = "bind_relationships"


def event_reads(inputs: Mapping[str, Any]) -> List[str]:
    """The bundle field paths one event's inputs cite (contract 1.3 home + 1.4 reads)."""
    out: List[str] = []
    key = inputs.get("bundle_key") if isinstance(inputs, Mapping) else None
    if key:
        out.append(str(key))
    for read in (inputs.get("reads") or ()) if isinstance(inputs, Mapping) else ():
        if isinstance(read, Mapping) and read.get("bundle_key"):
            out.append(str(read["bundle_key"]))
    return out


class EventIndex:
    """The document's events, indexed once for the two lookups admission needs."""

    def __init__(self, events: Sequence[Any]) -> None:
        self.events = events
        self.by_object: Dict[str, List[int]] = {}
        #: events naming one edge: (subject, predicate, object)
        self.by_triple: Dict[Tuple[str, str, str], List[int]] = {}
        #: events about a predicate in one sentence (formation at default level)
        self.by_sentence: Dict[Tuple[str, int], List[int]] = {}
        #: events about a predicate as a whole (a floor read per predicate/source)
        self.by_predicate: Dict[str, List[int]] = {}
        #: run-level calibration events about one (type, family) cell (typing's
        #: `evidence_weight_applied`, `family_normalization`): every entity whose
        #: markers that cell calibrated depends on it
        self.by_cell: Dict[Tuple[str, str], List[int]] = {}
        for i, e in enumerate(events):
            oid = getattr(e, "object_id", None)
            if oid:
                self.by_object.setdefault(str(oid), []).append(i)
            inputs = getattr(e, "inputs", None) or {}
            if not isinstance(inputs, Mapping):
                continue
            t, fam = inputs.get("type_name"), inputs.get("family")
            if not oid and isinstance(t, str) and isinstance(fam, str) and "predicate" not in inputs:
                self.by_cell.setdefault((t, fam), []).append(i)
            s, o, p = inputs.get("subject"), inputs.get("object"), inputs.get("predicate")
            if not isinstance(p, str):
                continue
            if isinstance(s, str) and isinstance(o, str):
                self.by_triple.setdefault((s, p, o), []).append(i)
                continue
            if s is not None or o is not None or oid:
                continue
            at = inputs.get("sentence_index")
            if isinstance(at, int) and not isinstance(at, bool):
                self.by_sentence.setdefault((p, at), []).append(i)
            elif at is None:
                self.by_predicate.setdefault(p, []).append(i)

    def edge_events(self, subject: str, predicate: str, obj: str,
                    sentences: Iterable[int], source: Optional[str]) -> List[int]:
        """The events an edge's admission depended on: those naming it, those
        about its predicate in the sentence(s) it was read from, and the
        predicate-wide decisions (a floor per source: only this edge's source)."""
        out = list(self.by_triple.get((subject, predicate, obj), ()))
        for at in sentences:
            out.extend(self.by_sentence.get((predicate, at), ()))
        for i in self.by_predicate.get(predicate, ()):
            src = (getattr(self.events[i], "inputs", None) or {}).get("evidence_source")
            if src is None or source is None or src == source:
                out.append(i)
        return sorted(set(out))

    def reads_of(self, indices: Iterable[int]) -> List[str]:
        out: set = set()
        for i in indices:
            out.update(event_reads(getattr(self.events[i], "inputs", None) or {}))
        return sorted(out)


def direction_record(basis: str, determined: bool,
                     first_seat: Optional[str] = None) -> Dict[str, Any]:
    """One edge's direction block (see the module docstring)."""
    if basis not in DIRECTION_BASES:
        raise ValueError(f"unknown direction basis {basis!r}")
    rec: Dict[str, Any] = {"basis": basis, "determined": bool(determined)}
    if first_seat is not None:
        rec["first_seat"] = str(first_seat)
    return rec


def default_direction(rel: Mapping[str, Any], seats: Mapping[str, Any],
                      model_proposal: Optional[str] = None) -> Dict[str, Any]:
    """The block for an edge its producer did not stamp: a model's proposal is the
    model's orientation; otherwise no direction rule is on record — the seat types
    fix it when they differ, and nothing fixes it when they are the same."""
    if _source_family(rel) in MODEL_SOURCES or (
            model_proposal is not None and kind_of(rel) == model_proposal):
        return direction_record(DIRECTION_MODEL, True)
    undirected = bool(seats.get("symmetric")) or seats.get("direction") == "undirected"
    differ = set(seats.get("subject_types") or ()) != set(seats.get("object_types") or ())
    return direction_record(DIRECTION_NONE, differ and not undirected)


def formation_step(rel: Mapping[str, Any]) -> str:
    src = rel.get("source")
    if not src:
        return _UNSTAMPED_SOURCE_STEP
    # Keyed on the producer family: agentic stamps ``agentic:<template>``.
    return FORMATION_STEP_BY_SOURCE.get(_source_family(rel), f"unknown:{src}")


def event_id(step: str, mechanism: str, outcome: str, inputs: Mapping[str, Any],
             object_id: Optional[str] = None) -> str:
    """A ledger event's CONTENT identity: sha256 over ``[step, mechanism, outcome,
    object_id, inputs]`` (canonical JSON), 16 hex. Recomputable from any
    ``-ledger.jsonl`` event record, equal for the same decision in any process, and
    unmoved by events elsewhere in the run."""
    blob = json.dumps([str(step), str(mechanism), str(outcome), object_id, dict(inputs or {})],
                      sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=repr)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def provenance_record(event: Any, index: int, reads: Sequence[str],
                      formation: Optional[str] = None,
                      direction: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    # NOT the ledger's `seq` (a process-global counter: two runs of one document
    # in one process would ship different graphs) and NOT the event's position
    # (every event added anywhere upstream would move every edge's provenance):
    # the event's CONTENT identity, which joins the ledger line by recomputation.
    del index
    rec: Dict[str, Any] = {
        "event_id": event_id(getattr(event, "step", ""), getattr(event, "mechanism", ""),
                             getattr(event, "outcome", ""), getattr(event, "inputs", None) or {},
                             getattr(event, "object_id", None)),
        "mechanism": str(getattr(event, "mechanism", "")),
        "step": str(getattr(event, "step", "")),
    }
    if formation is not None:
        rec["formation_step"] = formation
    rec["reads"] = list(reads)
    if direction is not None:
        rec[DIRECTION_KEY] = dict(direction)
    return rec


# ------------------------------------------------------------------ decision record

#: The inline summary's key (validated against kgspin-interface ``LinkDecision``).
DECISION_KEY = "decision"
#: The sidecar candidate's key (content-addressed by the store; never inline in a row).
DECISION_PAYLOAD_KEY = "decision_payload"
DECISION_PAYLOAD_FORMAT = 1

#: ``score_kind`` values (kgspin-interface ``ScoreKind``). What ``score`` measures; two
#: scores of different kinds are never compared, ranked or pooled.
SCORE_DECLARED_WEIGHT = "declared_weight"
SCORE_CUE_SUM = "cue_sum"
SCORE_CUE_RATIO = "cue_ratio"
SCORE_MODEL_PROPOSAL = "model_proposal"
SCORE_EVIDENCE_MASS = "evidence_mass"

#: The list-unit producer's formation stamp (``_form_list_units``).
LIST_UNIT_FORMATION = "list_unit"
#: Producers whose ``model_proposal`` edges carry the relation model's own score.
RELATION_MODEL_SOURCES = frozenset({"hmodule", "relation_model"})
#: The agentic producer stamps ``source`` as ``agentic:<template>``.
AGENTIC_SOURCE = "agentic"
#: An entity's score comes from its own ``admit`` floor gate (its pooled calibrated mass).
ENTITY_SCORE_MECHANISM = "confidence_floor_gate"
#: The agentic validator's verdict on an edge — ONE home, ``_agentic_helpers``.
from kgspin_core.execution._agentic_helpers import EVIDENCE_VALIDATION_KEY  # noqa: E402

#: ``token_kind`` of one entity occurrence.
TOKEN_SURFACE = "surface"
TOKEN_ALIAS = "alias"
TOKEN_SELF_REF = "self_ref"
TOKEN_RESOLVING = "resolving"
TOKEN_KINDS = (TOKEN_SURFACE, TOKEN_ALIAS, TOKEN_SELF_REF, TOKEN_RESOLVING)
#: How an occurrence's input text matched a recorded form of its mention.
MATCH_EXACT = "exact"
MATCH_LEADING = "leading"
#: Why a recorded span is not exported as an occurrence.
UNMAPPABLE_NO_INPUT_OFFSET = "no_input_offset"
UNMAPPABLE_NOT_A_RECORDED_FORM = "slice_not_a_recorded_form"
#: ``resolved_by`` values that name the occurrence's kind.
_SELF_REFERENCE = "self_reference"
_DOC_ALIAS_PREFIX = "doc_alias:"

#: The ``LinkDecision`` fields counted present/absent on the ``admit`` summary event.
DECISION_FIELDS = ("ledger_event_id", "mechanism", "step", "rule_id", "declared_weight",
                   "score", "score_kind", "status", "verification_status")


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) if math.isfinite(value) else None


def _source_family(rel: Mapping[str, Any]) -> str:
    return str(rel.get("source") or "").split(":", 1)[0]


def edge_score(rel: Mapping[str, Any]) -> Tuple[Optional[float], Optional[str], Optional[float]]:
    """``(score, score_kind, declared_weight)`` of an admitted edge, per its producer path.

    The carrier is the record's ``confidence``; what it MEANS depends on the path (field
    census §3):

    * ``anchor`` — the bundle's ``relationships.<p>.signal_strength``, an author-set dial:
      ``declared_weight`` (as score kind and as the declared weight);
    * ``cue_claim`` · ``type_signature`` / ``list_unit`` — declared weight + cue sum, capped:
      ``cue_sum``;
    * ``cue_claim`` · ``typed_offerings_in_span`` — cue sum / threshold, capped: ``cue_ratio``;
    * ``model_proposal`` from the relation model: ``model_proposal``;
    * agentic — the producer writes a constant 1.0, not a score: none.

    Any other path is UNMAPPED and has no score: a new producer is mapped explicitly, never
    guessed into a kind.
    """
    value = _finite(rel.get("confidence"))
    evidence = kind_of(rel)
    # an edge that carries a headline record is scored on that record's own reading
    formation = (rel.get("formation_reason") or {}).get("reason") or rel.get("formation")
    family = _source_family(rel)
    if value is None or family == AGENTIC_SOURCE:
        return None, None, None
    if evidence == SOURCE_ANCHOR:
        return value, SCORE_DECLARED_WEIGHT, value
    if evidence == SOURCE_CUE_CLAIM and formation in (TYPE_SIGNATURE_MECHANISM, LIST_UNIT_FORMATION):
        return value, SCORE_CUE_SUM, None
    if evidence == SOURCE_CUE_CLAIM and formation == OBJECT_SEAT_TYPED_OFFERINGS:
        return value, SCORE_CUE_RATIO, None
    if evidence == SOURCE_MODEL_PROPOSAL and (family in RELATION_MODEL_SOURCES or rel.get("formation_reason")):
        return value, SCORE_MODEL_PROPOSAL, None
    return None, None, None


def edge_score_is_unmapped(rel: Mapping[str, Any]) -> bool:
    """A non-agentic edge with a numeric ``confidence`` on no mapped path (counted, not guessed)."""
    return (_finite(rel.get("confidence")) is not None
            and _source_family(rel) != AGENTIC_SOURCE and edge_score(rel)[1] is None)


def edge_verification_status(rel: Mapping[str, Any]) -> Optional[str]:
    meta = rel.get("metadata")
    verdict = meta.get(EVIDENCE_VALIDATION_KEY) if isinstance(meta, Mapping) else None
    status = verdict.get("evidence_status") if isinstance(verdict, Mapping) else None
    return str(status) if status is not None else None


def entity_score(floor_event: Any) -> Tuple[Optional[float], Optional[str]]:
    """``(score, score_kind)`` of an admitted entity: its ``admit`` floor gate's ``score``
    input, the winning type's pooled calibrated mass (unbounded; ``evidence_mass``). None
    when no floor gate ran (an ambiguous verdict admitted at floor 0)."""
    inputs = getattr(floor_event, "inputs", None)
    value = _finite(inputs.get("score")) if isinstance(inputs, Mapping) else None
    return (value, SCORE_EVIDENCE_MASS) if value is not None else (None, None)


def decision_record(provenance: Mapping[str, Any], *, score: Optional[float] = None,
                    score_kind: Optional[str] = None, declared_weight: Optional[float] = None,
                    status: Optional[str] = None,
                    verification_status: Optional[str] = None) -> Dict[str, Any]:
    """The inline ``decision`` summary, validated against kgspin-interface ``LinkDecision``
    (absent fields omitted). A record that does not validate raises: core never ships a
    summary the adapter would refuse."""
    from kgspin_interface.source_links import LinkDecision

    model = LinkDecision(
        ledger_event_id=str(provenance["event_id"]), mechanism=str(provenance["mechanism"]),
        step=str(provenance["step"]), score=score, score_kind=score_kind,
        declared_weight=declared_weight, status=status, verification_status=verification_status)
    return model.model_dump(mode="json")


def canonical_payload_bytes(payload: Any) -> bytes:
    """The payload's canonical bytes: sorted keys, fixed separators, UTF-8, no NaN. Raises on
    anything JSON cannot carry — a payload is never written lossy."""
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def payload_key(payload: Any) -> str:
    """The content address a store files the payload under (``PayloadRef.key``)."""
    return "sha256:" + hashlib.sha256(canonical_payload_bytes(payload)).hexdigest()


def event_content(event: Any) -> Dict[str, Any]:
    """An event as :func:`event_id` digests it: ``event_id(**event_content(e))`` is its id."""
    return {"step": str(getattr(event, "step", "")), "mechanism": str(getattr(event, "mechanism", "")),
            "outcome": str(getattr(event, "outcome", "")),
            "inputs": dict(getattr(event, "inputs", None) or {}),
            "object_id": getattr(event, "object_id", None)}


#: How many dependent-event ids the in-output digest lists.
CHAIN_HEAD = 8


def chain_key(chain: Sequence[Sequence[str]]) -> str:
    """The content address of a dependent-events list (canonical bytes, sha256)."""
    return payload_key([list(c) for c in chain])


def chain_digest(chain: Sequence[Sequence[str]]) -> Dict[str, Any]:
    """What the payload carries in place of the full dependent-events list (output
    size): its length, its content address and the first
    :data:`CHAIN_HEAD` event ids. The full list is the ledger's ``decision_chain`` record
    under that address (:func:`resolve_chain`)."""
    return {"count": len(chain), "sha256": chain_key(chain),
            "head": [str(c[0]) for c in list(chain)[:CHAIN_HEAD]]}


def resolve_chain(payload: Mapping[str, Any],
                  chains: Mapping[str, Sequence[Sequence[str]]]) -> List[List[str]]:
    """The full dependent-events list a payload's digest names, VERIFIED against the digest
    (address, count and head). ``chains`` is the run's ``decision_chains`` (the ledger's
    ``decision_chain`` records). Raises ``KeyError`` when the record is missing and
    ``ValueError`` when it does not match: a chain is never trusted unverified."""
    digest = payload["chain_digest"]
    chain = [list(c) for c in chains[digest["sha256"]]]
    if chain_digest(chain) != dict(digest):
        raise ValueError(f"decision chain {digest['sha256']} does not match its digest")
    return chain


def decision_payload(event: Any, *, target: str, reads: Sequence[str],
                     chain: Sequence[Sequence[str]],
                     direction: Optional[Mapping[str, Any]] = None,
                     spans: Optional[Mapping[str, Any]] = None,
                     occurrences: Optional[Sequence[Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """The sidecar candidate (see the module docstring), returned as its canonical JSON
    round-trip so the in-memory record is exactly what a store writes. The dependent
    events travel as :func:`chain_digest`; the caller keeps the full list for the ledger."""
    payload: Dict[str, Any] = {
        "format": DECISION_PAYLOAD_FORMAT, "target": target, "event": event_content(event),
        "reads": list(reads), "chain_digest": chain_digest(chain),
    }
    if direction is not None:
        payload[DIRECTION_KEY] = dict(direction)
    if spans is not None:
        payload["spans"] = dict(spans)
    if occurrences is not None:
        payload["occurrences"] = [dict(o) for o in occurrences]
    return json.loads(canonical_payload_bytes(payload))


def _norm_form(text: str) -> str:
    return " ".join(str(text or "").split()).casefold()


def entity_occurrences(entity: Any, members: Sequence[Any], *,
                       to_input: Callable[[int, int], Optional[Tuple[int, int]]],
                       text: str) -> Tuple[List[Dict[str, Any]], Dict[str, int]]:
    """Every RECORDED mention occurrence of an admitted entity, in INPUT offsets, with its
    ``token_kind``; and the recorded occurrences that could not be exported, by reason.

    ``members`` is the entity's identity group (its own object and every candidate that
    resolves to it). Only spans the engine recorded (``all_spans``, else ``span``) count;
    nothing is searched for or imputed. ``token_kind``:

    * a mention resolved by self-reference: ``self_ref``;
    * a mention resolved as an in-document alias (``doc_alias:*``): ``alias``;
    * any other resolving mention: ``resolving``;
    * the entity's own spans: ``alias`` when the text there is one of its aliases and not
      one of its written forms, else ``surface``.

    A recorded span LOCATES the mention only if the input text there is one of the forms
    the recording object holds (its surface, written forms or aliases): ``match`` is
    ``exact``, or ``leading`` when the text is the leading part of such a form (a span
    recorded at detection, before span completion extended the surface). Any other
    mapped span does not locate the mention (a span recorded in another coordinate
    space) and is not exported. Unmappable occurrences are counted by reason:
    ``no_input_offset`` and ``slice_not_a_recorded_form``.

    Two members can record the same text: an exact duplicate keeps one occurrence (own
    spans first), and an occurrence lying strictly inside another occurrence of the same
    entity is the same mention read twice and is dropped.
    """
    own_forms = {_norm_form(entity.attributes.get("surface") or "")}
    own_forms.update(_norm_form(w) for w in entity.attributes.get("written_forms") or ())
    aliases = {_norm_form(a) for a in entity.attributes.get("aliases") or ()} - own_forms

    def forms_of(member: Any) -> List[str]:
        a = member.attributes
        out = [a.get("surface"), *(a.get("written_forms") or ()), *(a.get("aliases") or ())]
        return [f for f in (_norm_form(x) for x in out if x) if f]

    def match_of(member: Any, start: int, end: int) -> Optional[str]:
        written = _norm_form(text[start:end])
        if not written:
            return None
        forms = forms_of(member)
        if written in forms:
            return MATCH_EXACT
        if any(f.startswith(written) for f in forms):
            return MATCH_LEADING
        return None

    def kind_of(member: Any, start: int, end: int) -> str:
        resolved_by = str(member.attributes.get("resolved_by") or "")
        if resolved_by == _SELF_REFERENCE:
            return TOKEN_SELF_REF
        if resolved_by.startswith(_DOC_ALIAS_PREFIX):
            return TOKEN_ALIAS
        if member.attributes.get("resolves_to"):
            return TOKEN_RESOLVING
        return TOKEN_ALIAS if _norm_form(text[start:end]) in aliases else TOKEN_SURFACE

    ordered = sorted(members, key=lambda m: (m is not entity, str(m.object_id)))
    found: Dict[Tuple[int, int], Tuple[str, str]] = {}
    unmappable = {UNMAPPABLE_NO_INPUT_OFFSET: 0, UNMAPPABLE_NOT_A_RECORDED_FORM: 0}
    for member in ordered:
        spans = member.attributes.get("all_spans") or (
            [member.attributes["span"]] if member.attributes.get("span") else [])
        for sp in spans:
            try:
                mapped = to_input(int(sp[0]), int(sp[1]))
            except (TypeError, ValueError, IndexError):
                mapped = None
            if mapped is None or not (0 <= mapped[0] < mapped[1] <= len(text)):
                unmappable[UNMAPPABLE_NO_INPUT_OFFSET] += 1
                continue
            start, end = int(mapped[0]), int(mapped[1])
            match = match_of(member, start, end)
            if match is None:
                unmappable[UNMAPPABLE_NOT_A_RECORDED_FORM] += 1
                continue
            found.setdefault((start, end), (kind_of(member, start, end), match))
    keys = sorted(found)
    kept = [k for k in keys
            if not any(o != k and o[0] <= k[0] and k[1] <= o[1] for o in keys)]
    return ([{"start": s, "end": e, "token_kind": found[(s, e)][0], "match": found[(s, e)][1]}
             for s, e in kept], unmappable)


# ------------------------------------------------------------------ spans

def _surface_pattern(spelling: str, *, stem: bool) -> Optional["re.Pattern[str]"]:
    """A spelling as a whole-token pattern, case-insensitive, any run of spaces between its words. A stemmed spelling
    reads the engine's one stem rule (``_word_edges.stem_pattern``): the whole word it begins, also without a final
    vowel ("include" in "including")."""
    s = str(spelling or "").strip()
    if not s:
        return None
    gap = r"[\s ]+"
    if stem:
        return re.compile(stem_pattern(" ".join(s.split()), gap=gap), re.IGNORECASE)
    body = gap.join(re.escape(p) for p in s.split())
    return re.compile(r"(?<!\w)" + body + r"(?!\w)", re.IGNORECASE)


def find_surfaces(text: str, surfaces: Iterable[Tuple[str, bool]]) -> List[Tuple[int, int]]:
    """Every whole-token occurrence of each ``(spelling, stem)`` in ``text``."""
    found: set = set()
    for spelling, stem in surfaces:
        pat = _surface_pattern(spelling, stem=stem)
        if pat is None:
            continue
        for m in pat.finditer(text):
            found.add((m.start(), m.end()))
    return sorted(found)


def _first_written(quote: str, forms: Sequence[str]) -> Optional[Tuple[int, int]]:
    best: Optional[Tuple[int, int]] = None
    for form in forms:
        for span in find_surfaces(quote, [(form, False)])[:1]:
            if best is None or span < best:
                best = span
    return best


def _nearest(spans: Sequence[Tuple[int, int]], anchors: Sequence[Tuple[int, int]]) -> Tuple[int, int]:
    """The span nearest the endpoints: between them first, then by distance, then first."""
    if not anchors:
        return spans[0]
    lo = min(a[0] for a in anchors)
    hi = max(a[1] for a in anchors)

    def dist(sp: Tuple[int, int]) -> Tuple[int, int, int]:
        if sp[0] >= lo and sp[1] <= hi:
            return (0, 0, sp[0])
        d = lo - sp[1] if sp[1] <= lo else sp[0] - hi
        return (1, max(d, 0), sp[0])

    return min(spans, key=dist)


def edge_spans(rel: Mapping[str, Any], *, record: str,
               mention_spans: Callable[[Any], List[Tuple[int, int]]],
               written_forms: Callable[[Any], List[str]],
               cue_surfaces: Callable[[str], List[Tuple[str, bool]]],
               model_proposal: str) -> Dict[str, Any]:
    """``source_span``, ``subject_span``, ``object_span``, ``cue_span`` and their basis.

    ``mention_spans(endpoint_id)`` returns the endpoint's mention spans in INPUT
    offsets; ``written_forms(endpoint_id)`` its written forms; ``cue_surfaces(p)``
    the predicate's declared cue/anchor ``(spelling, stem)`` pairs.
    """
    out: Dict[str, Any] = {k: None for k in SPAN_KEYS}
    basis: Dict[str, str] = {}
    off = rel.get("evidence_offsets") or {}
    try:
        start, end = int(off["char_start"]), int(off["char_end"])
    except (KeyError, TypeError, ValueError):
        out[SPAN_BASIS_KEY] = {"source": BASIS_UNPLACED}
        return out
    out["source_span"] = [start, end]
    basis["source"] = BASIS_EVIDENCE_OFFSETS
    quote = record[start:end]
    placed: List[Tuple[int, int]] = []
    for seat in ("subject", "object"):
        endpoint = rel.get(seat)
        inside = [sp for sp in mention_spans(endpoint) if start <= sp[0] and sp[1] <= end]
        if inside:
            sp = min(inside)
            out[f"{seat}_span"] = [sp[0], sp[1]]
            basis[seat] = BASIS_MENTION
            placed.append(sp)
            continue
        rel_sp = _first_written(quote, written_forms(endpoint))
        if rel_sp is not None:
            sp = (start + rel_sp[0], start + rel_sp[1])
            out[f"{seat}_span"] = [sp[0], sp[1]]
            basis[seat] = BASIS_WRITTEN_FORM
            placed.append(sp)
        else:
            basis[seat] = BASIS_UNPLACED
    if kind_of(rel) == model_proposal:
        basis["cue"] = BASIS_MODEL_PROPOSAL
    else:
        hits = [(start + a, start + b) for a, b in
                find_surfaces(quote, cue_surfaces(str(rel.get("predicate") or "")))]
        # a cue inside an endpoint's own mention is part of a name, not the cue
        hits = [h for h in hits if not any(p[0] <= h[0] and h[1] <= p[1] for p in placed)]
        if hits:
            sp = _nearest(hits, placed)
            out["cue_span"] = [sp[0], sp[1]]
            basis["cue"] = BASIS_DECLARED_SURFACE
        else:
            basis["cue"] = BASIS_UNPLACED
    out[SPAN_BASIS_KEY] = basis
    return out
