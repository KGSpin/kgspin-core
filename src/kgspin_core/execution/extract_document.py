"""One run's extract as the ingest contract's ``ExtractDocument``.

The world store is a replay of the extracts ("world always equals the extracts"), so this writer emits the
typed graph exactly as core admitted it, read off the finished run's ``FlowState``, and shapes nothing. The
rules it implements:

* **Entity id = core's identity key** (D1): ``<top-level type>|<identity fold>|<key>``. The key is the
  run's own identity rule (the spine's ``_normalize``), and the type is the top of the declared two-level hierarchy, so the same name in
  two documents is one node in world. Several admitted objects of one document that share a key are one
  entity. Their per-document object ids stay beside it, as ``metadata["mention_ids"]``.
* **Relationship id = the fact id** (D2): ``sha256_hex([subject key, predicate, object key])``. The
  assertion is ``(fact id, doc_id)``, so one document asserts a fact once. Every admitted edge of the fact
  keeps its decision record, under its ledger event id, and every admitted row is on the wire as one
  assertion with its own evidence sentence and offsets: ``provenance`` is the lead row's (highest
  confidence) and ``assertions`` (interface 0.53.0 ``FactAssertion``) lists all of them, lead first
  (the fact is the identity, each row an assertion; a store links every one).
* **Trust** (D3): core's own evidence verdict (the evidence validator) is carried where core emitted one,
  as the provenance's ``evidence_status`` / ``evidence_reason``. No other trust rule is applied.
* **Evidence** (D4): core's own offsets into the prepared text, when they slice to the quoted sentence
  (whitespace aside); otherwise ``unlocated``. The writer never searches the text.
* **Scope** (D5): everything admitted, as extracted. A display or admit filter is the consumer's or
  ingest's (an admit setting is an ingest filter).
* **Relationship fields** (EXPERIMENTAL, schema 6.3.49): an admitted row's ``fields`` (its stating sentence's
  entries) become its assertion's ``typed_metadata`` (``assertion_fields_container``), and the fact's
  ``typed_metadata`` is the roll-up of its assertions (``build_fact_rollup``), never written on its own. A row
  without fields adds nothing, so a bundle that declares none writes exactly what it wrote before. The document's
  date, when the caller knows it, is each fact's ``document_time``.

The chunk map is :func:`~kgspin_core.execution.store_chunk_map.store_chunk_map` of the same text, when the caller names
a window; without one there is none, and the reader cuts the text by its own rule.
"""

from __future__ import annotations

import hashlib
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_interface.graph_store import (Entity, EvidenceProvenance, FactAssertion, RelationshipDetail,
                                          RuleProvenanceSummary, SourceSpan, SpanStatus)
from kgspin_interface.hashing import sha256_hex
from kgspin_interface.ingest import (INGEST_CONTRACT_VERSION, BindingRecord, DecisionRecord,
                                     ExtractDocument)
from kgspin_interface.provenance import PROVENANCE_DIST_PREFIX, ProvenanceTriple
from kgspin_interface.relationship_fields import (RelationshipFieldEntry, assertion_fields_container,
                                                  build_fact_rollup)
from kgspin_interface.source_links import LinkDecision

from kgspin_core.execution._agentic_helpers import EVIDENCE_VALIDATION_KEY
from kgspin_core.execution.store_chunk_map import store_chunk_map
from kgspin_core.surface import dispatch

__all__ = ["entity_identity", "extract_document", "fact_id", "run_triple"]

_REASONS = frozenset(("located", "quote_not_found", "surface_missing", "position_out_of_bounds",
                      "no_evidence_returned", "ambiguous", "digest_mismatch"))


#: The fold segment of an entity id: names are keyed as written.
IDENTITY_FOLD = "exact"


def entity_identity(top_type: str, fold: str, key: str) -> str:
    """The extract's entity id: ``<top-level type>|<identity fold>|<identity key>``."""
    return f"{top_type}|{fold}|{key}"


def fact_id(subject_id: str, predicate: str, object_id: str) -> str:
    """The relationship id: the fact, hashed from its two identities and its predicate."""
    return sha256_hex([subject_id, predicate, object_id])


def run_triple(header: Mapping[str, Any]) -> ProvenanceTriple:
    """What made the extract, from the run's own ledger header. The engine is its commit; an installed release its
    version; a tree that has neither the digest of its source."""
    engine = str(header["engine_sha"])
    if engine == "unknown":
        engine = f"source:{header['source_digest']}"
    elif engine.startswith("kgspin-core=="):
        engine = PROVENANCE_DIST_PREFIX + engine.removeprefix("kgspin-core==")
    return ProvenanceTriple(code_sha=engine, bundle_version=header["bundle_digest"],
                            pipeline_version=header["flow_id"])


def _type_of(obj: Any) -> str:
    verdict = getattr(obj, "verdict", None)
    if verdict is None:
        return ""
    return verdict.type_name if verdict.typed else verdict.state


def _top_type(type_name: str, eligibility: Any) -> str:
    parent = eligibility.parent(type_name) if eligibility is not None and type_name else ""
    return parent or type_name


def _rule_provenance(record: Any) -> Optional[RuleProvenanceSummary]:
    return RuleProvenanceSummary.from_record(record) if record else None


def _score(obj: Any) -> float:
    score = ((getattr(obj, "attributes", None) or {}).get("decision") or {}).get("score")
    return float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else 0.0


def _int_pair(value: Any) -> Optional[Tuple[int, int]]:
    if isinstance(value, Mapping):
        value = (value.get("char_start"), value.get("char_end"))
    if (isinstance(value, (list, tuple)) and len(value) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) for v in value)):
        return int(value[0]), int(value[1])
    return None


def _span(value: Any, limit: int) -> Optional[SourceSpan]:
    pair = _int_pair(value)
    if pair is None or not 0 <= pair[0] < pair[1] <= limit:
        return None
    return SourceSpan(char_start=pair[0], char_end=pair[1])


def _same_words(a: str, b: str) -> bool:
    return " ".join(a.split()) == " ".join(b.split())


def _evidence(row: Mapping[str, Any], doc_id: str, text: str, digest: str) -> EvidenceProvenance:
    """D3 + D4: core's verdict when it emitted one, else core's offsets, else unlocated."""
    limit = len(text)
    sentence = str(row.get("evidence") or "").strip()
    verdict = (row.get("metadata") or {}).get(EVIDENCE_VALIDATION_KEY)
    if isinstance(verdict, Mapping) and verdict.get("evidence_status"):
        named = str(verdict.get("doc_text_digest") or "").removeprefix("sha256:")
        if named and named != digest:
            raise ValueError(f"{doc_id}: an evidence verdict names text {named[:12]}, not this "
                             f"document's prepared text {digest[:12]}")
        src = _span(verdict.get("source_span"), limit)
        reason = verdict.get("reason")
        return EvidenceProvenance(
            source_span=src or SourceSpan(char_start=0, char_end=0),
            source_sentence=text[src.char_start:src.char_end] if src is not None else sentence,
            source_doc_id=doc_id, doc_text_digest=digest,
            span_status=SpanStatus.LOCATED if src is not None else SpanStatus.UNLOCATED,
            evidence_status=verdict["evidence_status"],
            evidence_reason=reason if reason in _REASONS else None,
            subject_span=_span(verdict.get("subject_span"), limit),
            object_span=_span(verdict.get("object_span"), limit),
            cue_span=_span(verdict.get("cue_span"), limit))
    offsets = row.get("evidence_offsets") or {}
    src = _span(offsets, limit)
    if src is None or not sentence or not _same_words(text[src.char_start:src.char_end], sentence):
        return EvidenceProvenance(source_span=SourceSpan(char_start=0, char_end=0),
                                  source_sentence=sentence, source_doc_id=doc_id,
                                  span_status=SpanStatus.UNLOCATED, doc_text_digest=digest)
    surface = _span((offsets.get("surface_start"), offsets.get("surface_end")), len(sentence))
    return EvidenceProvenance(
        source_span=src, source_sentence=sentence, source_doc_id=doc_id, doc_text_digest=digest,
        span_status=SpanStatus.LOCATED, surface_span=surface,
        subject_span=_span(row.get("subject_span"), limit),
        object_span=_span(row.get("object_span"), limit),
        cue_span=_span(row.get("cue_span"), limit))


def _entities(objects: Sequence[Any], keys: Mapping[str, str],
              aliases: Mapping[str, Sequence[str]]) -> Tuple[Entity, ...]:
    from kgspin_core.flow.document_names import name_of
    by_key: Dict[str, List[Any]] = {}
    for obj in objects:
        by_key.setdefault(keys[obj.object_id], []).append(obj)
    out = []
    for key in sorted(by_key):
        group = sorted(by_key[key], key=lambda o: (-_score(o), o.object_id))
        lead = group[0]
        attrs = lead.attributes
        metadata: Dict[str, object] = {"mention_ids": sorted(o.object_id for o in group)}
        name = name_of(lead) or key
        if name != str(attrs.get("surface") or key):
            metadata["written_surface"] = str(attrs["surface"])     # the name was put together from the slots
        others = sorted({a for o in group for a in aliases.get(o.object_id, ())} - {name})
        if others:
            metadata["aliases"] = others
        types = sorted({_type_of(o) for o in group})
        if len(types) > 1:
            metadata["types"] = types
        out.append(Entity(entity_id=key, entity_type=_type_of(lead),
                          name=name, metadata=metadata,
                          rule_provenance=_rule_provenance(attrs.get("rule_provenance"))))
    return tuple(out)


def _chunk_map(text: str, bundle: Any, max_chars: int) -> Any:
    """The store chunk map, its sentences segmented under the run's language pack (held row C12): the writer runs
    after the executor, so it binds the bundle's pattern blocks itself."""
    from kgspin_core.surface.patterns import bound
    with bound(bundle.lists):
        return store_chunk_map(text, max_chars=max_chars)


def _confidence(row: Mapping[str, Any]) -> Optional[float]:
    value = row.get("confidence")
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _assertions(rows: Sequence[Mapping[str, Any]], doc_id: str, text: str,
                digest: str) -> Tuple[FactAssertion, ...]:
    """Every admitted row of one fact as a :class:`FactAssertion`: its evidence by the same
    D3/D4 rule as ``provenance``, its confidence and its decision event. Lead row first, so ``assertions[0]`` is
    ``provenance``. The fact is the identity; each row is an assertion, and none is dropped."""
    return tuple(FactAssertion(provenance=_evidence(row, doc_id, text, digest), confidence=_confidence(row),
                               ledger_event_id=(row.get("decision") or {}).get("ledger_event_id") or None,
                               **_fields_of(row))
                 for row in rows)


def _fields_of(row: Mapping[str, Any]) -> Dict[str, Any]:
    """``{"typed_metadata": <container>}`` for a row whose stating sentence carries fields, else ``{}``."""
    entries = row.get("fields")
    if not entries:
        return {}
    return {"typed_metadata": assertion_fields_container(
        str(row.get("predicate") or ""), (RelationshipFieldEntry.model_validate(e) for e in entries))}


def extract_document(state: Any, *, doc_id: str, text: str, triple: Optional[ProvenanceTriple],
                     bundle: Any, max_chars: Optional[int] = None,
                     bindings: Optional[Mapping[str, BindingRecord]] = None,
                     master_version: Optional[str] = None,
                     document_time: Optional[str] = None) -> ExtractDocument:
    """The :class:`~kgspin_interface.ingest.ExtractDocument` of one finished run.

    ``state`` is the run's ``FlowState``; ``text`` the prepared input text the run read (every span
    indexes it); ``bundle`` the bundle the run used; ``max_chars`` the store chunker's window (``None`` = no chunk map). ``bindings`` are master-binding records
    keyed by this writer's entity id, passed through. A relationship endpoint that names no admitted
    entity raises: the contract cannot hold such an edge, and dropping it would not be "as extracted".

    ``master_version``: the run's master snapshot id, the SAME service value
    the master-binding service carries onto each ``MasterBinding.master_version`` (interface D2);
    ``None`` = the run read no versioned master, and the field is omitted.

    ``document_time``: the document's own date (ISO 8601) when the caller knows it, written on every fact; ``None``
    leaves the field absent, as before.
    """
    from kgspin_core.flow.document_names import aliases_of, name_of
    from kgspin_core.flow.spine_bindings import _normalize

    eligibility = state.get("children_by_parent")[0] if state.get("children_by_parent") else None
    objects = list(state.get("admitted_entity"))
    with dispatch.bind({"bundle": bundle}):
        keys = {o.object_id: entity_identity(_top_type(_type_of(o), eligibility), IDENTITY_FOLD,
                                             _normalize(name_of(o)))
                for o in objects}
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()

    facts: Dict[str, List[Mapping[str, Any]]] = {}
    ends: Dict[str, Tuple[str, str, str]] = {}
    for row in state.get("admitted_relationship"):
        missing = [end for end in (row.get("subject"), row.get("object")) if end not in keys]
        if missing:
            raise ValueError(f"{doc_id}: relationship {row.get('predicate')!r} names {missing}, "
                             "which is not an admitted entity of this run")
        s, p, o = keys[row["subject"]], str(row.get("predicate") or ""), keys[row["object"]]
        fid = fact_id(s, p, o)
        facts.setdefault(fid, []).append(row)
        ends[fid] = (s, p, o)

    relationships, decisions = [], {}
    for fid in sorted(facts):
        rows = sorted(facts[fid], key=lambda r: (-(_confidence(r) or 0.0), str(
            (r.get("decision") or {}).get("ledger_event_id") or "")))
        lead = rows[0]
        s, p, o = ends[fid]
        assertions = _assertions(rows, doc_id, text, digest)
        rollup = build_fact_rollup(p, assertions)
        relationships.append(RelationshipDetail(
            rel_id=fid, subject_id=s, predicate=p, object_id=o,
            provenance=_evidence(lead, doc_id, text, digest),
            confidence=_confidence(lead),
            rule_provenance=_rule_provenance(lead.get("rule_provenance")),
            assertions=assertions,
            **({"typed_metadata": rollup} if rollup is not None else {}),
            **({"document_time": document_time} if document_time else {})))
        for row in rows:
            decision = row.get("decision")
            if decision:
                record = DecisionRecord(decision=LinkDecision.model_validate(decision),
                                        payload=row.get("decision_payload") or None)
                decisions[record.decision.ledger_event_id] = record

    return ExtractDocument(
        schema_version=INGEST_CONTRACT_VERSION, doc_id=doc_id, provenance_triple=triple,
        text=text, chunk_map=None if max_chars is None else _chunk_map(text, bundle, max_chars),
        entities=_entities(objects, keys, aliases_of(state.get("entity_candidate"))), relationships=tuple(relationships),
        decisions=decisions, bindings=dict(bindings or {}),
        **({"master_version": master_version} if master_version else {}))
