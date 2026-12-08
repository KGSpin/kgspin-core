"""
Lineage-aware data models for kgspin-core.

Every extracted fact carries a "birth certificate" with full provenance:
- Source document and sentence
- Extraction rationale (why this was extracted)
- Version of extraction logic used
- Timestamp and confidence scores

For derived facts (multi-hop reasoning), we also track:
- The inference rule applied
- The premise facts used
- The derivation chain
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from typing import Dict, List, Optional, Any, Tuple, TYPE_CHECKING
from enum import Enum

# ``ExtractionMethod`` and ``Predicate`` are now defined in kgspin-interface
# (the cross-repo contract). We re-export ``ExtractionMethod`` from this
# module so existing imports — ``from kgspin_core.models.lineage import
# ExtractionMethod`` — keep resolving unchanged. The interface version is a
# ``StrEnum``; string-equality semantics (``method == "semantic_fingerprint"``)
# and JSON serialization (``json.dumps`` emits the bare value) are preserved.
#
# ``Predicate`` was REMOVED from kgspin-interface in 0.32.0
# — a predicate is a bundle-declared domain
# VALUE, so the contract layer must not freeze any bundle's vocabulary. Core
# carries it as an open ``str``. The wire format is unchanged (bare string,
# e.g. ``"acquired"``); what changed is that core no longer rejects an
# out-of-vocabulary predicate at the type layer. Validation of a predicate
# against the vocabulary that declares it belongs bundle-side, at compile
# time.
from kgspin_interface import ExtractionMethod

if TYPE_CHECKING:
    # slug_bag forward-ref. The runtime body of
    # `to_dict(verbosity="full")` does a local late-import to read
    # SlugSpan/SlugCandidate fields without creating an import cycle
    # between kgspin_core.models.lineage and kgspin_core.execution.
    from kgspin_core.execution._slug_span import SlugSpan


def _utc_now() -> datetime:
    """Return current UTC time as timezone-aware datetime."""
    return datetime.now(timezone.utc)


def _slug_candidate_to_dict(c: Any) -> Dict[str, Any]:
    """Project a SlugCandidate to a JSON-serialisable dict.

    Emitted only when caller passes
    `verbosity="full"`. Local late-import inside Entity.to_dict avoids
    a `kgspin_core.models.lineage` ↔ `kgspin_core.execution._fan_out_types`
    cycle (the runtime import never resolves until the projection
    actually runs).
    """
    return {
        "raw_text": c.raw_text,
        "char_offset": c.char_offset,
        "sentence_index": c.sentence_index,
        "section_id": c.section_id,
        "type_scores": dict(c.type_scores),
        "relationship_count": c.relationship_count,
        "relationships": list(c.relationships),
        "is_proper_noun": c.is_proper_noun,
        "provenance_type": c.provenance_type,
        "camelcase_proper_noun": c.camelcase_proper_noun,
        "allcaps_proper_noun": c.allcaps_proper_noun,
        "spacy_confirmed": c.spacy_confirmed,
        "spacy_ner_type": c.spacy_ner_type,
        "recall_tier": c.recall_tier,
        "anchor_signal": c.anchor_signal,
    }


def _slug_span_to_dict(s: Any) -> Dict[str, Any]:
    """Project a SlugSpan to a JSON-serialisable dict, recursively
    serialising the nested `candidates` audit trail.

    See `_slug_candidate_to_dict`.
    """
    return {
        "text": s.text,
        "char_offset": s.char_offset,
        "char_len": s.char_len,
        "sentence_index": s.sentence_index,
        "source_phase": s.source_phase,
        "ner_signal": s.ner_signal,
        "type_confidence": s.type_confidence,
        "candidates": [_slug_candidate_to_dict(c) for c in s.candidates],
    }


@dataclass
class ExtractionContext:
    """Token-level extraction provenance metadata.

     Every entity candidate carries a "birth certificate" describing
    what triggered its extraction, where it appeared, and what was adjacent.
    Enables self-healing reassembly, audit trails, and tuning replay.

    Design directives:
    - sentence_hash uses hashlib.sha256 (deterministic, stable across environments)
    - token_before/token_after truncated to 20 chars (prevents bloat/PII leakage)
    """
    # Trigger provenance
    trigger: str = ""                     # "gliner_ner", "keyword_match", "sieve_honorific"
    trigger_label: Optional[str] = None   # NER label or anchor token
    trigger_confidence: float = 0.0       # raw confidence from trigger

    # Position
    char_start: int = 0
    char_end: int = 0
    sentence_hash: str = ""               # SHA-256 hash of source sentence text (stable ID)

    # Boundary context
    at_sentence_start: bool = False
    at_sentence_end: bool = False

    # Adjacent tokens
    token_before: Optional[str] = None    # token before entity (truncated to 20 chars max)
    token_after: Optional[str] = None     # token after entity (truncated to 20 chars max)

    @staticmethod
    def compute_sentence_hash(sentence_text: str) -> str:
        """Compute deterministic SHA-256 hash of sentence text.

        Must use hashlib (not Python's built-in hash() which
        is salted per process). Immutable — survives re-ordering, filtering,
        re-chunking.
        """
        return hashlib.sha256(sentence_text.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def extract_adjacent_token(text: str, char_start: int, char_end: int, direction: str) -> Optional[str]:
        """Extract the token before or after an entity span.

        Args:
            text: Full source text.
            char_start: Entity start offset in text.
            char_end: Entity end offset in text.
            direction: "before" or "after".

        Returns:
            Adjacent token truncated to 20 chars, or None if at boundary.
        """
        if direction == "before":
            prefix = text[:char_start].rstrip()
            if not prefix:
                return None
            token = prefix.split()[-1] if prefix.split() else None
            return token[:20] if token else None
        else:  # "after"
            suffix = text[char_end:].lstrip()
            if not suffix:
                return None
            token = suffix.split()[0] if suffix.split() else None
            return token[:20] if token else None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "trigger": self.trigger,
            "trigger_label": self.trigger_label,
            "trigger_confidence": self.trigger_confidence,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "sentence_hash": self.sentence_hash,
            "at_sentence_start": self.at_sentence_start,
            "at_sentence_end": self.at_sentence_end,
            "token_before": self.token_before,
            "token_after": self.token_after,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExtractionContext":
        """Deserialize from dict (for roundtrip testing and tuning replay)."""
        return cls(
            trigger=data.get("trigger", ""),
            trigger_label=data.get("trigger_label"),
            trigger_confidence=data.get("trigger_confidence", 0.0),
            char_start=data.get("char_start", 0),
            char_end=data.get("char_end", 0),
            sentence_hash=data.get("sentence_hash", ""),
            at_sentence_start=data.get("at_sentence_start", False),
            at_sentence_end=data.get("at_sentence_end", False),
            token_before=data.get("token_before"),
            token_after=data.get("token_after"),
        )


class ConfidenceLevel(Enum):
    """Confidence thresholds for routing."""
    HIGH = "high"  # >= 0.85, direct to storage
    MEDIUM = "medium"  # 0.70 - 0.85, Q-Head validation
    LOW = "low"  # < 0.70, likely rejected


@dataclass
class Evidence:
    """
    Evidence linking an extraction to its source.

    This is the core of the lineage system - every fact must have
    evidence showing where it came from.
    """
    source_document: str  # URI or path to source document
    chunk_id: str  # Which chunk within the document
    sentence_index: int  # Sentence number within chunk
    sentence_text: str  # The actual sentence (for audit)
    character_span: Optional[Tuple[int, int]] = None  # Start/end in chunk

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source_document": self.source_document,
            "chunk_id": self.chunk_id,
            "sentence_index": self.sentence_index,
            "sentence_text": self.sentence_text,
            "character_span": self.character_span,
        }


@dataclass
class Slug:
    """
    A role-based descriptor that may resolve to a canonical proper noun.

    Slugs are triggered when an extraction candidate is a valid non-proper noun
    (e.g., "The CEO", "The Plaintiff", "The Company") that can potentially be
    resolved to a named entity via the Assignment Engine.
    """
    tokens: List[str]  # ["chief", "executive", "officer"]
    raw_text: str  # "The CEO"
    char_offset: int  # Character offset in document
    sentence_index: int  # Sentence index in chunk
    entity_type: str  # "PERSON", "ORGANIZATION"
    subtype: Optional[str] = None  # "EXECUTIVE"
    resolved_to: Optional[str] = None  # Canonical proper noun (None until resolved)
    resolution_pass: Optional[int] = None  # 1 (serendipitous), 2 (propagation), 3 (mop-up)
    definition_moment: Optional[str] = None  # Evidence sentence for resolution
    scope_id: Optional[str] = None  # Section/paragraph where resolved
    confidence: float = 0.0

    def __hash__(self) -> int:
        return hash((self.raw_text, self.char_offset))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Slug):
            return NotImplemented
        return self.raw_text == other.raw_text and self.char_offset == other.char_offset

    @property
    def is_resolved(self) -> bool:
        return self.resolved_to is not None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tokens": self.tokens,
            "raw_text": self.raw_text,
            "char_offset": self.char_offset,
            "sentence_index": self.sentence_index,
            "entity_type": self.entity_type,
            "subtype": self.subtype,
            "resolved_to": self.resolved_to,
            "resolution_pass": self.resolution_pass,
            "definition_moment": self.definition_moment,
            "scope_id": self.scope_id,
            "confidence": self.confidence,
        }


@dataclass
class EntityType:
    """
    A type of entity (PERSON, ORGANIZATION, etc.).

    In kgspin-core, entity types are emergent - discovered by the
    Ontology Discovery Agent from corpus analysis.

    Entity types form a hierarchy where:
    - Base types are NLP-level labels (e.g., PERSON, ORGANIZATION)
    - Domain types inherit from base types (e.g., EXECUTIVE inherits from PERSON)

    Example hierarchy:
        PERSON (base NLP type)
        ├── EXECUTIVE (financial domain)
        ├── RESEARCHER (academic domain)
        └── AUTHOR (academic domain)
    """
    name: str  # e.g., "PERSON", "ORGANIZATION", "EXECUTIVE"
    semantic_definition: str  # Natural language description
    parent_type: Optional[str] = None  # e.g., "PERSON" (None for base types)
    domain: Optional[str] = None  # e.g., "financial", "academic"
    # A ``fingerprint`` field (the learned
    # 384-dim centroid) sat here. Nothing ever wrote it — ``to_dict`` even said
    # so ("fingerprint omitted - too large for JSON") — and the mechanism that
    # would have is gone. Removed rather than left as a permanently-None slot
    # that reads like a feature.
    threshold: float = 0.80  # Similarity threshold for classification
    version: str = "v1.0.0"
    discovered_from: Optional[str] = None  # Which corpus analysis
    examples: List[str] = field(default_factory=list)
    master_only: bool = False  #  If true, entities must match a seed alias or be rejected
    admission_gate: Optional[Dict[str, Any]] = None  #  Birth Certificate Protocol admission gate config
    color: Optional[str] = None  # Hex color for UI rendering (e.g., "#5B9FE6")

    @property
    def is_base_type(self) -> bool:
        """Check if this is a base (root) type with no parent."""
        return self.parent_type is None

    def is_subtype_of(self, type_name: str) -> bool:
        """
        Check if this type inherits from type_name.

        Returns True if:
        - This type's name matches type_name
        - This type's parent_type matches type_name
        """
        return self.name == type_name or self.parent_type == type_name

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "name": self.name,
            "semantic_definition": self.semantic_definition,
            "parent_type": self.parent_type,
            "domain": self.domain,
            "threshold": self.threshold,
            "version": self.version,
            "discovered_from": self.discovered_from,
            "examples": self.examples,
        }
        if self.color is not None:
            d["color"] = self.color
        return d


@dataclass
class RelationshipType:
    """
    A type of relationship (leads, acquired, competes_with, etc.).

    Compiled by the Pattern Compiler Agent into the bundle's relationship
    constraints and anchors.
    """
    name: str  # e.g., "leads", "acquired", "competes_with"
    semantic_definition: str  # What this relationship means
    source_entity_types: List[str]  # Allowed subject types
    target_entity_types: List[str]  # Allowed object types
    # ``fingerprint`` (the learned 384-dim centroid) removed here too — same
    # reason as EntityTypeDef above.
    threshold: float = 0.847  # Similarity threshold
    version: str = "v1.0.0"
    bidirectional: bool = False  # Can relationship go both ways?
    equivalents: List[str] = field(default_factory=list)  # Synonymous phrases

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "semantic_definition": self.semantic_definition,
            "source_entity_types": self.source_entity_types,
            "target_entity_types": self.target_entity_types,
            "threshold": self.threshold,
            "version": self.version,
            "bidirectional": self.bidirectional,
            "equivalents": self.equivalents,
        }


@dataclass
class Entity:
    """
    An extracted entity with full lineage.

    Entities are the nodes in our knowledge graph.
    """
    id: str  # Unique identifier (hash of text + type + source)
    text: str  # The entity mention text
    normalized_text: str  # Cleaned/normalized version
    entity_type: str  # Type name (e.g., "PERSON")
    confidence: float  # Extraction confidence

    # Lineage
    evidence: Evidence  # Where this entity was found
    extraction_method: ExtractionMethod  # Required — provenance must be asserted, not assumed
    extractor_version: str = "v1.0.0"
    fingerprint_similarity: Optional[float] = None  # If semantic extraction
    timestamp: datetime = field(default_factory=_utc_now)

    # Coreference (from H-Module)
    canonical_id: Optional[str] = None  # If resolved to master entity
    coreference_source: Optional[str] = None  # e.g., "we" resolved to "NMS"

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    #  H-Module identifier for alias-aware deduplication
    h_module_identifier: Optional[str] = None

    #  Tiered extraction provenance
    # CORE = standard extraction, EXTENDED = zero-regret mode, RESCUED = DLQ rescue, SEED = domain seed
    recall_tier: str = "CORE"

    # Slug-bag composition: slug_bag carries the
    # spatial primitives + full SlugCandidate audit trail per span.
    # Empty for entities produced by non-fan-out paths (e.g.,
    # gliner-only, manual-extract). Emitted at output projection only
    # when caller passes `verbosity="full"`.
    slug_bag: List["SlugSpan"] = field(default_factory=list)

    # (F4) — TYPE_PROMOTE
    # parent-typed-predecessor cleanup. When a child-typed variant
    # (e.g. CORPORATE_LEADER from a PERSON predecessor, COMPANY from an
    # ORGANIZATION predecessor) is created via the TYPE_PROMOTE split
    # path, the parent-typed predecessor is retained for audit but
    # marked here so the subject/object candidate pool in
    # `resolution_engine.find_subject_entity`/`find_object_entity`
    # skips it. Value is the child entity's id. Preserves the audit
    # trail (downstream consumers can still follow), so we don't
    # hard-delete the parent.
    superseded_by: Optional[str] = None

    # Extraction stamps, targeting the
    # kgspin-interface v0.33.0 @ affa904 DTO surface. Each is written by
    # :mod:`kgspin_core.stamping` only when its own bundle flag is on, and each
    # follows the ABSENT-not-empty contract established by
    # ``unattached_mentions`` below: ``None`` means the stamp did not run and
    # the key is omitted from to_dict(), so the all-flags-off payload is
    # byte-identical. ``{}`` means the stamp ran and found nothing — a
    # different, meaningful state.
    tri_temporal: Optional[Dict[str, Any]] = None
    provenance_stamp: Optional[Dict[str, Any]] = None
    typed_metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if not self.id:
            # Generate deterministic ID from content
            content = f"{self.text}|{self.entity_type}|{self.evidence.source_document}"
            self.id = f"ent-{hashlib.sha256(content.encode()).hexdigest()[:12]}"

    def to_dict(self, verbosity: str = "minimal") -> Dict[str, Any]:
        d = {
            "id": self.id,
            "text": self.text,
            "normalized_text": self.normalized_text,
            "entity_type": self.entity_type,
            "confidence": self.confidence,
            "evidence": self.evidence.to_dict(),
            "extraction_method": self.extraction_method.value,
            "extractor_version": self.extractor_version,
            "fingerprint_similarity": self.fingerprint_similarity,
            "timestamp": self.timestamp.isoformat(),
            "canonical_id": self.canonical_id,
            "coreference_source": self.coreference_source,
            "metadata": self.metadata,
            "h_module_identifier": self.h_module_identifier,
            "recall_tier": self.recall_tier,
        }
        #  Include canonical_type if set by macro consolidation
        canonical = getattr(self, "canonical_type", None)
        if canonical:
            d["canonical_type"] = canonical
        # F4: emit superseded_by when set so downstream consumers can
        # follow the type-promotion shadow chain.
        if self.superseded_by:
            d["superseded_by"] = self.superseded_by
        # Emit slug_bag only when caller opts into
        # full provenance. minimal (default) is byte-identical to
        # pre-sprint output; full adds the spatial primitives + nested
        # SlugCandidate audit trail per the slug-bag composition.
        if verbosity == "full":
            d["slug_bag"] = [_slug_span_to_dict(s) for s in self.slug_bag]
        # Lane-3 stamps: emitted ONLY when the stamp ran (not None), keeping the
        # all-flags-off payload byte-identical. See kgspin_core.stamping.
        for _key, _value in (
            ("tri_temporal", self.tri_temporal),
            ("provenance_stamp", self.provenance_stamp),
            ("typed_metadata", self.typed_metadata),
        ):
            if _value is not None:
                d[_key] = _value
        return d


@dataclass
class AmbiguousActorCandidate:
    """A candidate resolution for an ambiguous coreference anchor.

    When the L-Module emits a pronoun-anchored relationship, the downstream
    SuperpositionCollapser needs a pool of possible resolutions. Each entry
    in the pool is one candidate with its prior weight (distance-based) and
    origin (seed anchor vs. dynamically-detected local proper noun).
    """
    surface_text: str                   # the candidate proper noun or seed tag as seen in text
    confidence: float                   # distance-weighted prior in [0.0, 1.0]
    origin: str                         # "seed_anchor" | "local_proper_noun" | "emergent"
    distance_tokens: int                # token distance from the ambiguous anchor
    entity_id: Optional[str] = None     # seed-anchored candidate → Entity.id; None if emergent
    rationale: str = ""                 # one-line audit note

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "surface_text": self.surface_text,
            "confidence": self.confidence,
            "origin": self.origin,
            "distance_tokens": self.distance_tokens,
        }
        if self.entity_id is not None:
            d["entity_id"] = self.entity_id
        if self.rationale:
            d["rationale"] = self.rationale
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AmbiguousActorCandidate":
        return cls(
            surface_text=data["surface_text"],
            confidence=data["confidence"],
            origin=data["origin"],
            distance_tokens=data["distance_tokens"],
            entity_id=data.get("entity_id"),
            rationale=data.get("rationale", ""),
        )


@dataclass
class Relationship:
    """
    An extracted relationship with full lineage.

    Relationships are the edges in our knowledge graph.
    """
    id: str  # Unique identifier
    subject: Entity  # Source entity
    predicate: str  # Canonical relationship-predicate — open str: a bundle-declared domain VALUE, never an enum (interface 0.32.0)
    object: Entity  # Target entity
    confidence: float  # Extraction confidence

    # Lineage
    evidence: Evidence  # Where this relationship was found
    extraction_method: ExtractionMethod  # Required — provenance must be asserted, not assumed
    extractor_version: str = "v1.0.0"
    extraction_bundle: str = "bundle-v1.0.0"
    fingerprint_similarity: Optional[float] = None
    threshold_used: Optional[float] = None
    rationale_code: str = ""  # e.g., "SEMANTIC_MATCH_0.91"
    timestamp: datetime = field(default_factory=_utc_now)

    # Validation
    validated_by_q_head: bool = False
    q_head_confidence: Optional[float] = None

    # Metadata
    metadata: Dict[str, Any] = field(default_factory=dict)

    # D3: Aggregated evidence from deduplicated identical triples
    additional_evidence: List[Evidence] = field(default_factory=list)

    # Pool of candidate resolutions for an ambiguous coreference anchor.
    # Populated by the L-Module when subject/object is a pronoun; consumed by the
    # SuperpositionCollapser. None by default — most relationships are unambiguous.
    ambiguous_actor_pool: Optional[List[AmbiguousActorCandidate]] = None

    # Extraction stamps — see the identical block
    # on Entity. ABSENT-not-empty: None = stamp did not run, key omitted from
    # to_dict(); {} = stamp ran and found nothing. ``assertion_semantics`` is
    # relationship-only (polarity/quantification/modality describe an assertion,
    # which an entity mention is not).
    tri_temporal: Optional[Dict[str, Any]] = None
    provenance_stamp: Optional[Dict[str, Any]] = None
    assertion_semantics: Optional[Dict[str, Any]] = None
    typed_metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        if not self.id:
            # Generate deterministic ID
            content = f"{self.subject.id}|{self.predicate}|{self.object.id}|{self.evidence.source_document}"
            self.id = f"rel-{hashlib.sha256(content.encode()).hexdigest()[:12]}"

        if not self.rationale_code and self.fingerprint_similarity:
            self.rationale_code = f"SEMANTIC_MATCH_{self.fingerprint_similarity:.2f}"

    def _provenance_block(self) -> Dict[str, Any]:
        """Build the cross-repo provenance block carried by every edge.

        The cross-repo provenance contract is authoritative. Exact field names
        are a cross-repo contract shared with kgspin-loom (serialize) and the
        demo application (render):

            {"source_span": {"char_start": int, "char_end": int} | None,
             "source_sentence": str,
             "source_doc_id": str}

        ``source_sentence`` and ``source_doc_id`` are read from the edge's
        Evidence (``sentence_text`` / ``source_document``); ``source_span``
        carries only the offsets and is ``None`` when no verbatim span was
        located (see :func:`kgspin_core.provenance.source_span.stamp_source_spans`).

        Phase B fields (``confidence`` / ``verification_status``) are reserved
        and intentionally NOT emitted this phase — their semantics await the
        VP-DS gold-set validation protocol.
        """
        ev = self.evidence
        span = ev.character_span if ev is not None else None
        source_span = (
            {"char_start": span[0], "char_end": span[1]}
            if span is not None
            else None
        )
        return {
            "source_span": source_span,
            "source_sentence": ev.sentence_text if ev is not None else "",
            "source_doc_id": ev.source_document if ev is not None else "",
        }

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "id": self.id,
            "subject": self.subject.to_dict(),
            "predicate": self.predicate,
            "object": self.object.to_dict(),
            "confidence": self.confidence,
            "evidence": self.evidence.to_dict(),
            "extraction_method": self.extraction_method.value,
            "extractor_version": self.extractor_version,
            "extraction_bundle": self.extraction_bundle,
            "fingerprint_similarity": self.fingerprint_similarity,
            "threshold_used": self.threshold_used,
            "rationale_code": self.rationale_code,
            "timestamp": self.timestamp.isoformat(),
            "validated_by_q_head": self.validated_by_q_head,
            "q_head_confidence": self.q_head_confidence,
            "metadata": self.metadata,
            # Phase-A cross-repo provenance contract (provenance-contract-20260617):
            # verbatim source sentence + its char offsets + source doc id, on
            # EVERY edge so loom can serialize and the demo can render evidence.
            "provenance": self._provenance_block(),
        }
        if self.additional_evidence:
            result["additional_evidence"] = [e.to_dict() for e in self.additional_evidence]
        # Omit the key entirely when null to prevent payload bloat
        # on the standard extraction path.
        if self.ambiguous_actor_pool is not None:
            result["ambiguous_actor_pool"] = [c.to_dict() for c in self.ambiguous_actor_pool]
        # Lane-3 stamps: emitted ONLY when the stamp ran (not None), keeping the
        # all-flags-off payload byte-identical. See kgspin_core.stamping.
        for _key, _value in (
            ("tri_temporal", self.tri_temporal),
            ("provenance_stamp", self.provenance_stamp),
            ("assertion_semantics", self.assertion_semantics),
            ("typed_metadata", self.typed_metadata),
        ):
            if _value is not None:
                result[_key] = _value
        return result

    def to_triple(self) -> Tuple[str, str, str]:
        """Return as (subject, predicate, object) triple."""
        return (self.subject.text, self.predicate, self.object.text)


@dataclass
class DerivedFact:
    """
    A fact derived through multi-hop reasoning.

    Unlike direct extractions, derived facts have a derivation chain
    showing which premise facts and inference rules were used.
    """
    id: str  # Unique identifier
    relationship: Relationship  # The derived relationship

    # Derivation lineage
    inference_rule: str  # Rule name/version (e.g., "transitive_responsibility_v1.0.0")
    rule_definition: str  # Human-readable rule (e.g., "leads(X,Y) ∧ acquired(Y,Z) ⟹ ...")
    premises: List[str]  # IDs of premise facts used
    derivation_timestamp: datetime = field(default_factory=_utc_now)

    # Chain for deep derivations
    derivation_depth: int = 1  # How many hops
    derivation_chain: List[Dict[str, Any]] = field(default_factory=list)

    def __post_init__(self):
        if not self.id:
            content = f"{self.relationship.id}|{self.inference_rule}|{'|'.join(self.premises)}"
            self.id = f"derived-{hashlib.sha256(content.encode()).hexdigest()[:12]}"

        # Mark the relationship as derived
        self.relationship.extraction_method = ExtractionMethod.INFERENCE_RULE

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "relationship": self.relationship.to_dict(),
            "inference_rule": self.inference_rule,
            "rule_definition": self.rule_definition,
            "premises": self.premises,
            "derivation_timestamp": self.derivation_timestamp.isoformat(),
            "derivation_depth": self.derivation_depth,
            "derivation_chain": self.derivation_chain,
        }


@dataclass
class DocumentContextEntry:
    """A single entry in the structured document context dict.

     Multi-role contextual identity resolution.
    Each entry maps a metadata role (e.g., "sponsor", "nct_id") to a
    known value with self-referential tokens that resolve to it.
    """
    value: str  # The canonical value (e.g., "Sanofi", "NCT00174785")
    entity_type: str = ""  # Optional type hint (e.g., "ORGANIZATION", "CLINICAL_TRIAL")
    self_refs: List[str] = field(default_factory=list)  # Tokens that resolve to this value


@dataclass
class GlobalContext:
    """
    Document-level context from the H-Module.

    The H-Module (System 2) runs once per document to establish:
    - The main entity being discussed
    - Coreference resolution map
    - Document type and domain

     Added document_context for multi-role identity resolution.
    The document_context dict maps metadata roles to known values with
    per-role self-referential tokens. This generalizes the flat
    protagonist.self_reference → main_entity pattern to support multiple
    context anchors (e.g., sponsor, trial_id, filing_date) — carried
    opaquely on ``source_extras`` when source-specific.
    """
    main_entity: str  # Primary entity (e.g., "NMS", "Apple Inc")
    main_entity_type: str  # Type of main entity

    # Coreference map: token -> resolved entity
    # e.g., {"we": "NMS", "our": "NMS", "the Company": "NMS"}
    coreference_map: Dict[str, str] = field(default_factory=dict)

    #  Structured document context — multi-role metadata anchors
    # e.g., {"company_name": DocumentContextEntry(value="Apple Inc.", self_refs=["the company", "we"])}
    document_context: Dict[str, DocumentContextEntry] = field(default_factory=dict)

    # Document metadata
    document_type: Optional[str] = None  # e.g., "10-K", "10-Q", "8-K"
    domain: Optional[str] = None  # e.g., "financial_filings", "news"

    # Wave-A (2026-04-22): SEC-specific fields (filing_date, cik,
    # accession_number) moved into this opaque bag. Set at the fetcher
    # boundary, passed through to downstream consumers that know their
    # source. Core does not inspect it.
    source_extras: Dict[str, Any] = field(default_factory=dict)

    # H-Module metadata
    h_module_version: str = "v1.0.0"
    extraction_timestamp: datetime = field(default_factory=_utc_now)
    confidence: float = 1.0

    def resolve(self, token: str) -> Optional[str]:
        """Resolve a token to its canonical entity."""
        return self.coreference_map.get(token.lower())

    def resolve_context_role(self, token: str) -> Optional[tuple]:
        """Resolve a token to its context role and value.

        Returns (role, value) tuple if found, None otherwise.
        Uses the pre-built coreference_map which includes context entries.
        """
        resolved = self.coreference_map.get(token.lower())
        if resolved is None:
            return None
        # Find which context role this value belongs to
        for role, entry in self.document_context.items():
            if entry.value == resolved:
                return (role, resolved)
        return None

    def get_context_value(self, role: str) -> Optional[str]:
        """Get the value for a specific context role (e.g., 'sponsor', 'nct_id')."""
        entry = self.document_context.get(role)
        return entry.value if entry else None

    def to_dict(self) -> Dict[str, Any]:
        result = {
            "main_entity": self.main_entity,
            "main_entity_type": self.main_entity_type,
            "coreference_map": self.coreference_map,
            "document_context": {
                role: {"value": entry.value, "entity_type": entry.entity_type, "self_refs": entry.self_refs}
                for role, entry in self.document_context.items()
            },
            "document_type": self.document_type,
            "domain": self.domain,
            "source_extras": dict(self.source_extras),
            "h_module_version": self.h_module_version,
            "extraction_timestamp": self.extraction_timestamp.isoformat(),
            "confidence": self.confidence,
        }
        return result

    @staticmethod
    def document_context_from_dict(data: Dict[str, Any]) -> Dict[str, "DocumentContextEntry"]:
        """Deserialize document_context from a plain dict."""
        result = {}
        for role, entry_data in data.items():
            if isinstance(entry_data, dict):
                result[role] = DocumentContextEntry(
                    value=entry_data.get("value", ""),
                    entity_type=entry_data.get("entity_type", ""),
                    self_refs=entry_data.get("self_refs", []),
                )
        return result


@dataclass
class Provenance:
    """
    Complete provenance for an extraction run.

    This is the "birth certificate" for all facts extracted from a document.

    (Phase A1) extends the
    triple-hash surface with three additional fields and a tuple of
    ``ResolvedModelRef`` records, mirroring the rename + additions
    landed in :class:`kgspin_interface.provenance.ExtractionProvenance`.

    | Old name | New canonical name |
    |---|---|
    | ``pipeline_version_hash`` | ``core_code_hash`` |
    | ``bundle_version_hash``   | ``bundle_yaml_hash`` |
    | ``installation_version_hash`` | ``installation_yaml_hash`` |

    Plus three new fields: ``interface_code_hash``,
    ``pipeline_yaml_hash``, and ``resolved_models``.

    For the migration window, the old field names remain on the
    dataclass and are mirrored to the new names by ``__post_init__``
    (set either name on construction; both end up populated with the
    same value). ``to_dict`` emits both names. The next minor release
    drops the old names per kgspin-interface's removal plan.
    """
    extraction_bundle_version: str  # e.g., "bundle-v2.3.1"
    timestamp: datetime
    source_document: str

    # Component versions
    extractor_versions: Dict[str, str] = field(default_factory=dict)
    h_module_version: str = "v1.0.0"
    embedding_model: str = "all-MiniLM-L6-v2-int8"
    embedding_model_hash: str = ""  # SHA256 for reproducibility

    # Global context used
    global_context: Optional[GlobalContext] = None

    # Statistics
    total_entities: int = 0
    total_relationships: int = 0
    total_derived: int = 0
    q_head_validations: int = 0
    # LLM-path metrics (0 for zero-LLM extractors). Populated by
    # AgenticFlashExtractor / AgenticAnalystExtractor from the backend's
    # ``BackendResult.tokens_used`` totals.
    tokens_used: int = 0
    llm_calls: int = 0

    # Phase 2 INSTALLATION — triple-hash provenance.
    # Frozen at extraction start in the parent orchestrator; never
    # mutated. Empty strings are the migration-window default for
    # extractors not yet wired through the orchestrator's triple-hash
    # propagation.
    pipeline_version_hash: str = ""
    bundle_version_hash: str = ""
    installation_version_hash: str = ""

    # The dirty-aware kgspin-core checkout SHA, captured
    # ONCE at extraction start by the orchestrator (run_pipeline) — NOT in
    # serialization. ``ExtractionResult.to_dict()`` reads this stored value
    # and performs zero git/subprocess I/O. Empty string is the migration-
    # window default for Provenance objects not stamped via the orchestrator
    # (direct construction in tests / legacy callers); the envelope renders
    # an empty ``code_sha`` as the honest marker ``"unknown"``. Intentionally
    # NOT emitted by ``to_dict()`` below — it belongs to the gate-axis
    # ``_provenance`` block built by
    # :func:`kgspin_core.provenance.envelope.build_provenance_block`, not the
    # nested informational ``provenance`` block (keeping the latter byte-
    # identical to the pre-sprint golden).
    code_sha: str = ""

    # Phase A1: canonical
    # field names + the three new fields. Migration-shim mirrors the
    # old → new pairs via __post_init__; serializers emit both for the
    # one-release window. ``resolved_models`` carries one
    # ``ResolvedModelRef`` per (domain, task, version) actually invoked
    # during the extraction; empty when the feature flag was off /
    # invoker abstained / not yet wired through. List (not tuple) for
    # dataclass-default ergonomics; coerced to tuple in
    # ExtractionProvenance round-trip.
    core_code_hash: str = ""
    bundle_yaml_hash: str = ""
    installation_yaml_hash: str = ""
    interface_code_hash: str = ""
    pipeline_yaml_hash: str = ""
    resolved_models: List[Any] = field(default_factory=list)
    # Master data layer: the run's
    # master version — the 64-hex snapshot id of the named master snapshot it read
    # (mirrors ``ExtractionProvenance.master_version``). ``None`` = the run read no
    # versioned master; it is then OMITTED from the ``_provenance`` block, never null.
    master_version: Optional[str] = None

    def __post_init__(self) -> None:
        """Mirror old-name and new-name hash fields.

        Migration shim: callers may set either the old name
        (``pipeline_version_hash``) or the new name (``core_code_hash``)
        — both end up populated with the same value. When a caller sets
        both with disagreeing values we trust the new name (the
        canonical), matching the contract on
        ``ExtractionProvenance._accept_legacy_field_names`` which
        rejects disagreement on input but, by the time we reach this
        dataclass, the validator-side check has already run.
        """
        # Old → new mirror (when only old was set).
        if self.pipeline_version_hash and not self.core_code_hash:
            self.core_code_hash = self.pipeline_version_hash
        if self.bundle_version_hash and not self.bundle_yaml_hash:
            self.bundle_yaml_hash = self.bundle_version_hash
        if self.installation_version_hash and not self.installation_yaml_hash:
            self.installation_yaml_hash = self.installation_version_hash
        # New → old mirror (when only new was set).
        if self.core_code_hash and not self.pipeline_version_hash:
            self.pipeline_version_hash = self.core_code_hash
        if self.bundle_yaml_hash and not self.bundle_version_hash:
            self.bundle_version_hash = self.bundle_yaml_hash
        if self.installation_yaml_hash and not self.installation_version_hash:
            self.installation_version_hash = self.installation_yaml_hash

    def to_dict(self) -> Dict[str, Any]:
        return {
            "extraction_bundle_version": self.extraction_bundle_version,
            "timestamp": self.timestamp.isoformat(),
            "source_document": self.source_document,
            "extractor_versions": self.extractor_versions,
            "h_module_version": self.h_module_version,
            "embedding_model": self.embedding_model,
            "embedding_model_hash": self.embedding_model_hash,
            "global_context": self.global_context.to_dict() if self.global_context else None,
            "total_entities": self.total_entities,
            "total_relationships": self.total_relationships,
            "total_derived": self.total_derived,
            "q_head_validations": self.q_head_validations,
            "tokens_used": self.tokens_used,
            "llm_calls": self.llm_calls,
            # Migration window — emit both old and new names for one
            # release. Consumers reading either keep working. See
            # kgspin-interface for the cross-repo cleanup plan.
            "pipeline_version_hash": self.pipeline_version_hash,
            "bundle_version_hash": self.bundle_version_hash,
            "installation_version_hash": self.installation_version_hash,
            "core_code_hash": self.core_code_hash,
            "bundle_yaml_hash": self.bundle_yaml_hash,
            "installation_yaml_hash": self.installation_yaml_hash,
            "interface_code_hash": self.interface_code_hash,
            "pipeline_yaml_hash": self.pipeline_yaml_hash,
            "resolved_models": [
                _resolved_model_to_dict(rm) for rm in self.resolved_models
            ],
        }


def _resolved_model_to_dict(rm: Any) -> Dict[str, Any]:
    """Serialize a :class:`ResolvedModelRef` (or duck-typed equivalent).

    Tolerates both the kgspin-interface Pydantic model (which has
    ``model_dump``) and a plain dataclass / dict — the on-the-wire shape
    is identical so consumers aren't sensitive to which we passed
    through.
    """
    if hasattr(rm, "model_dump"):
        return dict(rm.model_dump())
    if hasattr(rm, "to_dict"):
        return dict(rm.to_dict())
    if isinstance(rm, dict):
        return dict(rm)
    # Last resort: best-effort attribute pull
    return {
        k: getattr(rm, k)
        for k in ("task", "uri", "weight_hash", "training_manifest_uri")
        if hasattr(rm, k)
    }


@dataclass
class ExtractionResult:
    """
    Complete result of extracting a knowledge graph from a document.
    """
    entities: List[Entity]
    relationships: List[Relationship]
    derived_facts: List[DerivedFact]
    provenance: Provenance

    # Rejected extractions (for debugging/training)
    rejected_relationships: List[Dict[str, Any]] = field(default_factory=list)

    # Candidates awaiting Q-Head validation (transient, not serialized)
    needs_q_head_candidates: List[Any] = field(default_factory=list)

    #  Provenance data separated from semantic graph.
    # MENTIONED_IN edges and DOCUMENT entities are preserved here for lineage audit
    # but excluded from the primary entities/relationships lists.
    provenance_edges: List[Relationship] = field(default_factory=list)
    provenance_entities: List[Entity] = field(default_factory=list)

    # Per-anchor failure classification populated by the fan-out pass.
    anchor_diagnostics: List[Any] = field(default_factory=list)

    # The exact text view the
    # anchor scanner enumerated sentences from, after any in-pass
    # transformations the orchestrator applied (notably the
    # ``table_to_sentences`` preprocessor which inserts synthetic table
    # sentences at table positions in the doc). Downstream consumers
    # that need to look up sentences by ``anchor.sentence_index`` MUST
    # re-segment from this view, not from the orchestrator's input
    # ``text`` parameter — otherwise the chunker's per-chunk segmentation
    # of the unenriched text will disagree with the scanner's
    # enumeration. ``None`` when the orchestrator did not transform
    # the input text (i.e. the input text IS the scan view).
    text_used_for_anchor_scan: Optional[str] = None

    # Structured side-channel for non-graph signals. Populated by the
    # graph-aware postprocess (link_candidates + bridges).
    shadow_triples: List[Dict[str, Any]] = field(default_factory=list)

    # Sieve-registry execution status. Populated by the shared L-Module
    # post-dispatch tail. Default "ran" so un-upgraded writers appear
    # normal to new readers.
    #   - "ran":         sieve registry was configured and executed successfully
    #   - "failed": sieve registry was configured but raised. WS-B-beta-1 B5
    #     renamed this from "failed_open": the entities bypassed their
    #     suppression battery, which is a degradation recorded in the detection-errors
    #     ledger, not an open gate the payload should describe as benign.
    #   - "skipped":     sieve registry not configured on bundle or open-vocab disabled
    sieve_status: str = "ran"

    # Per-doc latency instrumentation
    # (deliverable 3). Populated by run_pipeline; keys: wall_clock_ms
    # (whole dispatch), extract_ms (extractor.extract only). DELIBERATELY
    # an attribute-only surface — NOT serialized by to_dict(): latency
    # varies run-to-run, so any latency field in the compared artifact would
    # break the experiment's byte-identity control gate. The tuning harness
    # reads ``result.run_latency`` in-process; the CLI mirrors it to stderr
    # (out-of-band of the JSON artifact).
    run_latency: Optional[Dict[str, float]] = None

    # Derived-protagonist binding measurement surface
    # (identification breakdown + binding records + scope events, the
    # tuning-harness contract for the P-arm experiments). None when the pass
    # did not run (flag off OR a metadata-supplied main entity won
    # precedence). Serialized into to_dict() ONLY when set, so the
    # default/control path stays byte-identical.
    protagonist_binding: Optional[Dict[str, Any]] = None

    # UNATTACHED MENTIONS: typed fan-out slugs that failed triple
    # participation and would otherwise be silently deleted at the zero-orphan site. Each record is
    # UNRESOLVED and extraction-pure — ``{surface, type, spans, provenance?}`` — no canonical ids,
    # no universe knowledge (resolution is loom's derived projection at incorporation).
    #
    # ``None`` when the ``fan_out_emit_unattached_mentions`` flag is off — the ABSENT-not-empty
    # contract: serialized into to_dict() ONLY when it is not None, so the default/control path is
    # byte-identical (an empty section would move bytes). A flag-on document with no failed slugs
    # carries ``[]`` (present-and-empty is meaningful: emission ran, nothing failed).
    unattached_mentions: Optional[List[Dict[str, Any]]] = None

    # Per-document genre-mask measurement surface (the
    # fail-closed ratification condition, per-document view). Keys: genre (the
    # document's tag, None when untagged), registry_builds, heads_built,
    # heads_skipped, untagged. Populated by run_pipeline from the delta of the
    # process-scoped counters in ``execution/_genre_mask.py``, whose totals are
    # the WORKER-level view of the same numbers.
    #
    # DELIBERATELY an attribute-only surface — NOT serialized by to_dict(),
    # exactly like ``run_latency``: any new key in the compared artifact would
    # break the byte-identity control gates the tuning experiments rely on.
    # ``None`` when no relationship registry was built for this document.
    genre_mask: Optional[Dict[str, Any]] = None

    # Swallowed detection failures for this document:
    # ``{exception_counts: {total, by_kind, by_stage}, entries: [...]}``.
    #
    # ``None`` on a clean run, under the same ABSENT-not-empty contract as
    # ``unattached_mentions`` above: serialized ONLY when not None, so a healthy
    # document is byte-identical to the ledger-less payload. That is not a
    # stylistic choice — a zeroed summary on every record would move the frozen
    # baseline for a field whose whole purpose is to be surprising.
    #
    # Present-at-all means something was swallowed. Before this field, a run
    # that lost half its records to a missing model wheel and a run over a thin
    # document produced payloads that were indistinguishable.
    detection_errors: Optional[Dict[str, Any]] = None

    def to_dict(self, verbosity: str = "minimal") -> Dict[str, Any]:
        # Provenance verbosity toggle. `minimal`
        # (default) reproduces pre-sprint output byte-identically;
        # `full` adds slug_bag (spatial primitives + nested
        # SlugCandidate audit trail) per entity. Validation here so
        # callers get a clear error before recursing into entities.
        if verbosity not in ("minimal", "full"):
            raise ValueError(
                "verbosity must be one of {'minimal', 'full'}; "
                f"got {verbosity!r}"
            )
        # Every
        # extraction artifact carries a normalized, gate-ready ``_provenance``
        # triple {code_sha, bundle_version, pipeline_version} at the top
        # level. Downstream comparison harnesses refuse to
        # compare artifacts whose triples disagree. Computed self-sufficiently
        # from the running checkout — see kgspin_core.provenance.envelope.
        # Function-local import keeps the models<->provenance edge lazy.
        from kgspin_core.provenance.envelope import build_provenance_block

        result = {
            "_provenance": build_provenance_block(self.provenance),
            "entities": [e.to_dict(verbosity=verbosity) for e in self.entities],
            "relationships": [r.to_dict() for r in self.relationships],
            "derived_facts": [d.to_dict() for d in self.derived_facts],
            "provenance": self.provenance.to_dict(),
            "rejected_relationships": self.rejected_relationships,
        }
        if self.provenance_edges:
            result["provenance_edges"] = [r.to_dict() for r in self.provenance_edges]
        if self.provenance_entities:
            result["provenance_entities"] = [
                e.to_dict(verbosity=verbosity) for e in self.provenance_entities
            ]
        if self.shadow_triples:
            result["metadata"] = result.get("metadata", {})
            result["metadata"]["shadow_triples"] = self.shadow_triples
        result["sieve_status"] = self.sieve_status
        # run_latency is deliberately NOT serialized (see field comment).
        # Emitted only when the derived-protagonist pass ran —
        # absent on the default/control path (byte-identity).
        if self.protagonist_binding is not None:
            result["protagonist_binding"] = self.protagonist_binding
        # ABSENT when the flag is off (None), so the default path is byte-identical.
        # A flag-on doc serializes the section even if empty ([]): "emission ran, nothing failed" is
        # distinct from "emission off".
        if self.unattached_mentions is not None:
            result["unattached_mentions"] = self.unattached_mentions
        # Same ABSENT-not-empty contract: only a document that
        # actually swallowed something carries the section.
        if self.detection_errors is not None:
            result["detection_errors"] = self.detection_errors
        return result

    def to_json(self, indent: int = 2, verbosity: str = "minimal") -> str:
        return json.dumps(
            self.to_dict(verbosity=verbosity), indent=indent, default=str
        )

    @property
    def statistics(self) -> Dict[str, int]:
        return {
            "total_entities": len(self.entities),
            "total_relationships": len(self.relationships),
            "total_derived": len(self.derived_facts),
            "total_rejected": len(self.rejected_relationships),
        }
