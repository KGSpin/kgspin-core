"""
H-Module: Entity Extraction and Registry for Knowledge Graph Construction.

This module provides:

1. Data structures for representing extracted entities with deduplication
2. Entity identifier generation for cross-document linking
3. Alias management for entity resolution
4. Cache loading/saving for .h_module.json files
5. SurrealDB-compatible output format

The H-Module supports two modes:
- Claude Code skill workflow: Claude extracts entities directly
- CLI --h-module flag: HModuleAgent (Claude API) extracts entities
"""

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

from ..h_module._constants import H_MODULE_VERSION
from ._slug_span import SlugSpan

logger = logging.getLogger(__name__)


def _utc_now() -> datetime:
    """Return current UTC time as timezone-aware datetime."""
    return datetime.now(timezone.utc)


def generate_identifier(name: str, entity_type: str) -> str:
    """
    Generate a deterministic identifier from name and type.

    The identifier is used for cross-document entity deduplication.
    Format: {type_prefix}-{normalized_name}

    Examples:
        generate_identifier("Northwind Micro Systems, Inc.", "ORGANIZATION")
        -> "org-advanced-micro-devices-inc"

        generate_identifier("Lina Ro", "PERSON")
        -> "per-lisa-su"

    Args:
        name: The entity's canonical name
        entity_type: The entity type (PERSON, ORGANIZATION, etc.)

    Returns:
        A normalized identifier string
    """
    # Normalize: lowercase, remove punctuation except hyphens
    clean = re.sub(r'[^\w\s-]', '', name.lower())
    # Replace whitespace with hyphens
    clean = re.sub(r'\s+', '-', clean.strip())
    # Remove consecutive hyphens
    clean = re.sub(r'-+', '-', clean)
    # Get type prefix (first 3 chars)
    type_prefix = entity_type.lower()[:3]
    return f"{type_prefix}-{clean}"


@dataclass
class EntityAlias:
    """An alias for an entity (alternative name/reference)."""

    identifier: str  # The alias text (e.g., "NMS", "the Company")
    source: Optional[str] = None  # Where this alias was discovered

    def to_dict(self) -> Dict[str, Any]:
        result = {"identifier": self.identifier}
        if self.source:
            result["source"] = self.source
        return result

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EntityAlias":
        if isinstance(data, str):
            return cls(identifier=data)
        return cls(
            identifier=data["identifier"],
            source=data.get("source"),
        )


@dataclass
class ExtractedEntity:
    """
    An entity extracted by the H-Module.

    Supports both legacy format (text/entity_type only) and new format
    with identifier, domain_type, and aliases for deduplication.
    """

    text: str  # The exact text span (canonical name)
    entity_type: str  # Base type: PERSON, ORGANIZATION, LOCATION, DATE, MONEY

    # New fields for deduplication and cross-document linking
    identifier: str = ""  # Unique ID for deduplication (e.g., "org-nms")
    domain_type: Optional[str] = None  # Domain type: Company, Executive, etc.
    aliases: List[EntityAlias] = field(default_factory=list)

    # Location in document.
    #
    # CONTRACT — units are SCOPE-DEPENDENT:
    #
    # * At H-Module backend emission (HModuleAgent, GLiNERBackend), these
    #   offsets are CHUNK-LOCAL — relative to the text passed to
    #   ``agent.extract()``. Backends only see one chunk's text and have no
    #   way to know the chunk's document-global position.
    # * Once aggregated into ``DocumentContext.entities`` by the per-chunk
    #   loop in ``execution.extractors.discovery_deep.DiscoveryDeepExtractor``,
    #   the loop translates them to DOCUMENT-GLOBAL by adding
    #   ``chunk.start_char``. All downstream consumers
    #   (``DocumentContext.get_entities_in_range``,
    #   ``KGOrchestrator._build_chunk_anchor_matrix``,
    #   ``execution.extractors._post_dispatch``) assume document-global.
    #
    # Default ``0`` is "not set by the backend" — discovery_deep still
    # translates ``0 → chunk.start_char`` so the entity stays bound to the
    # chunk it was extracted from, not to chunk_0.
    #
    # Bug history: before a fix, discovery_deep
    # did NOT translate at the seam. 86-95% of cached entities mis-bound to
    # chunk_0 because their chunk-local offsets trivially matched chunk_0's
    # global range filter.
    char_start: int = 0
    char_end: int = 0
    sentence_index: int = 0  # Which sentence this entity appears in

    # Section context (for document hierarchy)
    section_id: Optional[str] = None  # ID of containing section
    section_title: Optional[str] = None  # Title of containing section
    paragraph_id: Optional[str] = None  # ID of containing paragraph

    # Metadata
    confidence: float = 1.0  # Confidence score
    description: Optional[str] = None  # Optional entity description
    is_master: bool = False  # Whether this is the main entity of the document
    meta_data: Dict[str, Any] = field(default_factory=dict)

    #  Tiered extraction provenance
    # CORE = standard extraction, EXTENDED = zero-regret mode, RESCUED = DLQ rescue, SEED = domain seed
    recall_tier: str = "CORE"

    # Slug-collection invariant: append-only across creation phases.
    # Coalescer enforces single-entity-per-overlapping-span at phase boundaries.
    slug_bag: List[SlugSpan] = field(default_factory=list)

    def __post_init__(self):
        """Generate identifier if not provided."""
        if not self.identifier:
            self.identifier = generate_identifier(self.text, self.entity_type)

    def add_alias(self, alias: str, source: Optional[str] = None) -> None:
        """Add an alias if not already present."""
        existing = {a.identifier.lower() for a in self.aliases}
        if alias.lower() not in existing and alias.lower() != self.text.lower():
            self.aliases.append(EntityAlias(identifier=alias, source=source))

    def get_all_names(self) -> Set[str]:
        """Get all names including canonical and aliases."""
        names = {self.text}
        for alias in self.aliases:
            names.add(alias.identifier)
        return names

    def matches(self, text: str) -> bool:
        """Check if text matches this entity's name or any alias."""
        text_lower = text.lower()
        if self.text.lower() == text_lower:
            return True
        return any(a.identifier.lower() == text_lower for a in self.aliases)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary (legacy format compatible)."""
        result = {
            "text": self.text,
            "entity_type": self.entity_type,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "sentence_index": self.sentence_index,
            "confidence": self.confidence,
        }
        # Include new fields if present
        if self.identifier:
            result["identifier"] = self.identifier
        if self.domain_type:
            result["domain_type"] = self.domain_type
        if self.aliases:
            result["aliases"] = [a.to_dict() for a in self.aliases]
        if self.description:
            result["description"] = self.description
        if self.is_master:
            result["is_master"] = self.is_master
        if self.meta_data:
            result["meta_data"] = self.meta_data
        result["recall_tier"] = self.recall_tier
        # Section context fields
        if self.section_id:
            result["section_id"] = self.section_id
        if self.section_title:
            result["section_title"] = self.section_title
        if self.paragraph_id:
            result["paragraph_id"] = self.paragraph_id
        return result

    def to_surrealdb_format(self) -> Dict[str, Any]:
        """
        Convert to SurrealDB-compatible format.

        This format matches the KGen SurrealDB entity table schema.
        """
        return {
            "identifier": self.identifier,
            "name": self.text,
            "entity_type": f"entity_type:{self.domain_type.lower() if self.domain_type else self.entity_type.lower()}",
            "is_master": self.is_master,
            "description": self.description,
            "meta_data": self.meta_data,
            "aliases": [a.to_dict() for a in self.aliases],
            "recall_tier": self.recall_tier,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ExtractedEntity":
        """Create from dictionary (legacy format compatible)."""
        aliases = []
        if "aliases" in data:
            aliases = [EntityAlias.from_dict(a) for a in data["aliases"]]

        return cls(
            text=data["text"],
            entity_type=data["entity_type"],
            identifier=data.get("identifier", ""),
            domain_type=data.get("domain_type"),
            aliases=aliases,
            char_start=data.get("char_start", 0),
            char_end=data.get("char_end", 0),
            sentence_index=data.get("sentence_index", 0),
            section_id=data.get("section_id"),
            section_title=data.get("section_title"),
            paragraph_id=data.get("paragraph_id"),
            confidence=data.get("confidence", 1.0),
            description=data.get("description"),
            is_master=data.get("is_master", False),
            meta_data=data.get("meta_data", {}),
            recall_tier=data.get("recall_tier", "CORE"),
        )


@dataclass
class HarvestedSpan:
    """A text span harvested by the Greedy Harvester. No entity type — just text + position."""

    text: str
    char_start: int
    char_end: int


@dataclass
class HarvesterResult:
    """Output of the Greedy Harvester: all noun-like spans per sentence.

    Maps sentence_index → list of HarvestedSpan. No entity types —
    just raw text spans for maximum recall.
    """

    sentence_spans: Dict[int, List[HarvestedSpan]] = field(default_factory=dict)

    def all_texts(self) -> Set[str]:
        """Get all unique harvested text strings."""
        return {span.text for spans in self.sentence_spans.values() for span in spans}

    def spans_for_sentence(self, sent_idx: int) -> List[HarvestedSpan]:
        """Get harvested spans for a specific sentence."""
        return self.sentence_spans.get(sent_idx, [])

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dict."""
        return {
            str(k): [
                {"text": s.text, "char_start": s.char_start, "char_end": s.char_end}
                for s in v
            ]
            for k, v in self.sentence_spans.items()
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "HarvesterResult":
        """Deserialize from dict."""
        result = cls()
        for k, spans in data.items():
            result.sentence_spans[int(k)] = [
                HarvestedSpan(
                    text=s["text"],
                    char_start=s["char_start"],
                    char_end=s["char_end"],
                )
                for s in spans
            ]
        return result


@dataclass
class DocumentContext:
    """
    H-Module output: complete entity inventory for a document.

    This is created by Claude Code during the /kgen skill execution
    and passed to the L-Module for relationship extraction.
    """

    # Main entity (the company/organization the document is about)
    main_entity: Optional[str] = None
    main_entity_type: str = "ORGANIZATION"
    main_entity_identifier: Optional[str] = None  # Identifier for main entity

    # All entities found in the document
    entities: List[ExtractedEntity] = field(default_factory=list)

    # Coreference resolution map
    # e.g., {"we": "Northwind Micro Systems, Inc.", "the Company": "NMS"}
    coreference_map: Dict[str, str] = field(default_factory=dict)

    # Document structure (from document parser)
    # These are serialized as dicts to avoid circular imports
    sections: List[Dict[str, Any]] = field(default_factory=list)
    paragraphs: List[Dict[str, Any]] = field(default_factory=list)

    # Entity identifier lookup cache (built on demand)
    _identifier_map: Dict[str, ExtractedEntity] = field(
        default_factory=dict, repr=False
    )
    _alias_map: Dict[str, ExtractedEntity] = field(default_factory=dict, repr=False)

    # Greedy Harvester output ()
    harvester_result: Optional[HarvesterResult] = None

    #  GlobalDocumentMemory — full-document symbol resolution
    # VP Note: Memory is populated by the H-Module (full-doc LLM call),
    # GST dep-parse, and coreference map. The L-Module queries it for resolution.
    memory: Optional[Any] = None  # GlobalDocumentMemory (lazy import to avoid circular)

    # Metadata
    document_type: Optional[str] = None  # e.g., "10-K", "10-Q"
    domain: Optional[str] = None  # e.g., "financial", "legal"
    h_module_version: str = H_MODULE_VERSION
    extraction_timestamp: datetime = field(default_factory=_utc_now)
    model_used: str = "claude-code"

    def __post_init__(self):
        """Build lookup caches."""
        self._build_lookup_caches()
        # Generate main entity identifier if not set
        if self.main_entity and not self.main_entity_identifier:
            self.main_entity_identifier = generate_identifier(
                self.main_entity, self.main_entity_type
            )

    def _build_lookup_caches(self) -> None:
        """Build identifier and alias lookup caches."""
        self._identifier_map = {}
        self._alias_map = {}
        for entity in self.entities:
            if entity.identifier:
                self._identifier_map[entity.identifier] = entity
            # Add text as alias mapping
            self._alias_map[entity.text.lower()] = entity
            # Add all aliases
            for alias in entity.aliases:
                self._alias_map[alias.identifier.lower()] = entity

    def get_entity_by_identifier(
        self, identifier: str
    ) -> Optional[ExtractedEntity]:
        """Look up entity by its identifier."""
        return self._identifier_map.get(identifier)

    def get_entity_by_name(self, name: str) -> Optional[ExtractedEntity]:
        """Look up entity by name or alias."""
        return self._alias_map.get(name.lower())

    def get_entities_in_range(
        self, start_char: int, end_char: int
    ) -> List[ExtractedEntity]:
        """Get all entities within a character range (for chunk processing).

        Both ``start_char``/``end_char`` (chunk boundaries) and the
        entities' ``char_start``/``char_end`` are DOCUMENT-GLOBAL — see
        the contract on ``ExtractedEntity.char_start``. The caller passes
        ``chunk.start_char``/``chunk.end_char`` from the document chunker,
        which are document-global by construction; entities pooled into
        ``self.entities`` have been translated to document-global at the
        per-chunk extraction seam.
        """
        return [
            e
            for e in self.entities
            if e.char_start >= start_char and e.char_end <= end_char
        ]

    def get_entities_by_type(self, entity_type: str) -> List[ExtractedEntity]:
        """Get all entities of a specific type."""
        return [e for e in self.entities if e.entity_type == entity_type]

    def get_entities_by_domain_type(
        self, domain_type: str
    ) -> List[ExtractedEntity]:
        """Get all entities of a specific domain type."""
        return [e for e in self.entities if e.domain_type == domain_type]

    def resolve(self, token: str) -> Optional[str]:
        """Resolve a coreference token to its canonical entity."""
        # Try exact match first
        if token in self.coreference_map:
            return self.coreference_map[token]
        # Try lowercase match
        return self.coreference_map.get(token.lower())

    def resolve_to_identifier(self, token: str) -> Optional[str]:
        """Resolve a coreference token to an entity identifier."""
        resolved_text = self.resolve(token)
        if resolved_text:
            entity = self.get_entity_by_name(resolved_text)
            if entity:
                return entity.identifier
            # Fall back to generating identifier
            return generate_identifier(resolved_text, self.main_entity_type)
        return None

    def add_entity(self, entity: ExtractedEntity) -> None:
        """Add an entity and update caches."""
        self.entities.append(entity)
        if entity.identifier:
            self._identifier_map[entity.identifier] = entity
        self._alias_map[entity.text.lower()] = entity
        for alias in entity.aliases:
            self._alias_map[alias.identifier.lower()] = entity

    def rebuild_caches(self) -> None:
        """Rebuild the identifier/alias lookup maps from ``self.entities``.

        MUST be called after any bulk reassignment of ``self.entities``
        (e.g. the coalescence passes that replace the list with a survivor
        list) — otherwise the maps keep pointing at merged-away entity
        objects and ``get_entity_by_name``/``get_entity_by_identifier``/
        ``resolve_to_identifier`` silently return stale results.
        """
        self._build_lookup_caches()

    def check_cache_invariants(self) -> List[str]:
        """Return invariant violations between the lookup maps and
        ``self.entities`` (empty list = consistent).

        Invariant: every value in ``_alias_map``/``_identifier_map`` is an
        object currently present in ``self.entities``. Used by tests and
        debug assertions to catch the stale-cache class of bug.
        """
        problems: List[str] = []
        live = {id(e) for e in self.entities}
        for alias, ent in self._alias_map.items():
            if id(ent) not in live:
                problems.append(
                    f"_alias_map[{alias!r}] -> entity not in .entities"
                    f" (text={ent.text!r})"
                )
        for identifier, ent in self._identifier_map.items():
            if id(ent) not in live:
                problems.append(
                    f"_identifier_map[{identifier!r}] -> entity not in"
                    f" .entities (text={ent.text!r})"
                )
        return problems

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary format."""
        result = {
            "main_entity": self.main_entity,
            "main_entity_type": self.main_entity_type,
            "main_entity_identifier": self.main_entity_identifier,
            "entities": [e.to_dict() for e in self.entities],
            "coreference_map": self.coreference_map,
            "document_type": self.document_type,
            "domain": self.domain,
            "h_module_version": self.h_module_version,
            "extraction_timestamp": self.extraction_timestamp.isoformat(),
            "model_used": self.model_used,
        }
        # Include document structure if present
        if self.sections:
            result["sections"] = self.sections
        if self.paragraphs:
            result["paragraphs"] = self.paragraphs
        if self.harvester_result:
            result["harvester_result"] = self.harvester_result.to_dict()
        #  Serialize GlobalDocumentMemory if present
        if self.memory is not None and hasattr(self.memory, "to_dict"):
            result["memory"] = self.memory.to_dict()
        return result

    def to_surrealdb_format(self) -> Dict[str, Any]:
        """
        Convert to SurrealDB-compatible JSON format.

        This format can be directly imported into the KGen SurrealDB schema.
        """
        return {
            "_meta": {
                "extractor": f"h_module_agent_{self.h_module_version}",
                "extraction_date": self.extraction_timestamp.isoformat(),
                "model": self.model_used,
                "document_type": self.document_type,
                "domain": self.domain,
            },
            "main_entity": {
                "identifier": self.main_entity_identifier,
                "name": self.main_entity,
                "entity_type": f"entity_type:{self.main_entity_type.lower()}",
            },
            "entities": [e.to_surrealdb_format() for e in self.entities],
            "coreference_map": self.coreference_map,
        }

    def to_snapshot(self) -> dict:
        """Create a serializable snapshot for cross-process transfer (12).

        Delegates to to_dict() which already strips non-serializable fields.
        Memory definitions are serialized as plain dicts (callback stripped).
        """
        return self.to_dict()

    @classmethod
    def from_snapshot(cls, data: dict) -> "DocumentContext":
        """Reconstruct from serializable snapshot (12).

        Inverse of to_snapshot(). Memory._descriptor_fn must be re-wired
        by the caller after reconstruction.
        """
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DocumentContext":
        """Create from dictionary."""
        entities = [ExtractedEntity.from_dict(e) for e in data.get("entities", [])]
        timestamp = data.get("extraction_timestamp")
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)
        else:
            timestamp = _utc_now()

        # Deserialize harvester result if present
        harvester_data = data.get("harvester_result")
        harvester_result = (
            HarvesterResult.from_dict(harvester_data)
            if harvester_data
            else None
        )

        #  Deserialize GlobalDocumentMemory if present (backward compatible)
        memory = None
        memory_data = data.get("memory")
        if memory_data:
            from ..models.memory import GlobalDocumentMemory
            memory = GlobalDocumentMemory.from_dict(memory_data)

        return cls(
            main_entity=data.get("main_entity"),
            main_entity_type=data.get("main_entity_type", "ORGANIZATION"),
            main_entity_identifier=data.get("main_entity_identifier"),
            entities=entities,
            coreference_map=data.get("coreference_map", {}),
            sections=data.get("sections", []),
            paragraphs=data.get("paragraphs", []),
            harvester_result=harvester_result,
            memory=memory,
            document_type=data.get("document_type"),
            domain=data.get("domain"),
            h_module_version=data.get("h_module_version", "v1.0.0"),
            extraction_timestamp=timestamp,
            model_used=data.get("model_used", "claude-code"),
        )


def load_cached_h_module(
    input_file: Path,
    output_path: Path,
    main_entity_hint: Optional[str] = None,
) -> Optional[DocumentContext]:
    """
    Load cached H-Module output from a .h_module.json file.

    This is the primary method for the Claude Code skill workflow.
    Claude Code extracts entities and writes .h_module.json files,
    then the CLI loads them using this function.

     If main_entity_hint is provided, validates the cached
    coreference map. If a coreference token (e.g. "we") maps to an
    entity that conflicts with the main entity hint, the cache is
    considered stale and None is returned.

    Args:
        input_file: Path to the input document
        output_path: Directory where cache files are stored
        main_entity_hint: Optional main entity name for cache validation

    Returns:
        DocumentContext from cache, or None if not found or stale
    """
    cache_file = output_path / f"{input_file.stem}.h_module.json"

    if cache_file.exists():
        try:
            with open(cache_file) as f:
                data = json.load(f)
            context = DocumentContext.from_dict(data)

            #  Validate coreference map against main_entity_hint
            if main_entity_hint and context.coreference_map:
                from ..models.coreference import is_coreference_token
                main_norm = main_entity_hint.lower().strip()
                for token, target in context.coreference_map.items():
                    if is_coreference_token(token):
                        target_norm = target.lower().strip()
                        if (target_norm != main_norm
                                and main_norm not in target_norm
                                and target_norm not in main_norm):
                            logger.warning(
                                "[CACHE_INVALID] Stale cache: '%s' -> '%s' conflicts "
                                "with --main-entity '%s'. Invalidating.",
                                token, target, main_entity_hint,
                            )
                            return None

            return context
        except (json.JSONDecodeError, KeyError) as e:
            # Invalid cache file - return None to trigger error
            print(f"Warning: Invalid H-Module cache file {cache_file}: {e}")
            return None

    return None
