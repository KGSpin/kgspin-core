"""
GlobalDocumentMemory —  Full-document symbol resolution with provenance.

Solves the "Premature Chunking" problem: definitions (e.g., "<Name>, CEO")
live in one section while usages live in another,
separated by 50K+ characters. The H-Module ingests the FULL document and populates
this Memory with Definition Moments. The L-Module queries Memory for resolution
during extraction.

Three builders populate Memory with priority:
  1. H-Module LLM definitions (PRIMARY, confidence=1.0)
  2. GST dep-parse definitions (FALLBACK, confidence=0.8)
  3. Coreference map entries (BASELINE, confidence=0.7)

VP Note (): "Competitive Resolution" — LLM > GST > Coref priority
creates a true "Semantic Compilation" environment where high-reasoning LLM
output is the primary signal, with deterministic spaCy as safety net.
"""

import logging
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

from .lineage import Evidence

logger = logging.getLogger(__name__)

# evidence_sentence truncated to this length to keep memory lightweight.
# Full sentence available via chunk_id lookup if needed.
_MAX_EVIDENCE_SENTENCE_LEN = 200

#  Named confidence constants for pronoun protection.
# Coreference map entries enter Memory at this confidence level.
COREFERENCE_BASELINE = 0.7
# If an LLM definition_moment maps a coreference token (e.g., "we") to a non-main
# entity, demote its confidence to this value — below COREFERENCE_BASELINE so the
# correct coreference_map entry wins. Intent: prevent "Pronoun Hijacking."
PRONOUN_HIJACK_CONFIDENCE = COREFERENCE_BASELINE - 0.15  # 0.55


@dataclass
class DefinitionMoment:
    """A sentence where a symbol is explicitly linked to an entity.

    Example: "<Name> has served as our Chairman and CEO since 2019."
    links symbol="CEO" to entity_name="<Name>".
    """

    symbol: str  # "CEO", "Chairman", "the CFO"
    entity_name: str  # "<Name>"
    evidence: Evidence  # Reuses lineage.Evidence (chunk_id, sentence_text)
    section_title: Optional[str] = None  # "Item 10: Directors and Executive Officers"
    source: str = "h_module_llm"  # "h_module_llm" | "gst_dep_parse" | "coreference_map"
    confidence: float = 1.0  # 1.0 for LLM, 0.8 for dep-parse, 0.7 for coreference

    def to_dict(self) -> Dict[str, Any]:
        # Truncate evidence_sentence to keep serialization lightweight.
        evidence_dict = self.evidence.to_dict()
        sent = evidence_dict.get("sentence_text", "")
        if len(sent) > _MAX_EVIDENCE_SENTENCE_LEN:
            from kgspin_core.surface.refusal import record_cap
            record_cap('models.memory.to_dict', limit=_MAX_EVIDENCE_SENTENCE_LEN, observed=len(sent),
                       unit='chars')
            evidence_dict["sentence_text"] = sent[:_MAX_EVIDENCE_SENTENCE_LEN] + "..."
        return {
            "symbol": self.symbol,
            "entity_name": self.entity_name,
            "evidence": evidence_dict,
            "section_title": self.section_title,
            "source": self.source,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "DefinitionMoment":
        ev_data = data["evidence"]
        evidence = Evidence(
            source_document=ev_data.get("source_document", ""),
            chunk_id=ev_data.get("chunk_id", ""),
            sentence_index=ev_data.get("sentence_index", 0),
            sentence_text=ev_data.get("sentence_text", ""),
            character_span=ev_data.get("character_span"),
        )
        return cls(
            symbol=data["symbol"],
            entity_name=data["entity_name"],
            evidence=evidence,
            section_title=data.get("section_title"),
            source=data.get("source", "h_module_llm"),
            confidence=data.get("confidence", 1.0),
        )


@dataclass
class ResolutionResult:
    """Result of resolving a symbol. Carries full provenance chain."""

    resolved_name: str
    definition: DefinitionMoment
    entity: Optional[Any] = None  # Link to H-Module ExtractedEntity if available

    def to_dict(self) -> Dict[str, Any]:
        return {
            "resolved_name": self.resolved_name,
            "definition": self.definition.to_dict(),
        }


class GlobalDocumentMemory:
    """Single Source of Truth for document-level symbol resolution.

    Merges three sources with priority:
      1. H-Module LLM definitions (PRIMARY, confidence=1.0)
      2. GST dep-parse definitions (FALLBACK, confidence=0.8)
      3. Coreference map entries (BASELINE, confidence=0.7)

    VP Directive — "No Blind Trust": a caller-supplied descriptor check is the final
    arbiter. Even if gst_resolved=True, a title must NEVER become a node.
    The is_descriptor_fn callback can be set via set_descriptor_fn().
    """

    def __init__(self, main_entity: Optional[str] = None) -> None:
        # Dict[symbol_lower, List[DefinitionMoment]] — multiple defs per symbol allowed
        self._definitions: Dict[str, List[DefinitionMoment]] = {}
        # Optional callback: (text) -> bool. If the resolved name is itself a
        # descriptor, the resolution is rejected (prevents circular title-to-title).
        self._is_descriptor_fn: Optional[Callable[[str], bool]] = None
        #  Main entity for pronoun protection safety net.
        # When set, add_definition() demotes coreference tokens that map to
        # non-main-entity, preventing "Pronoun Hijacking" even if callers
        # forget the guard.
        self._main_entity = main_entity

    def set_descriptor_fn(self, fn: Callable[[str], bool]) -> None:
        """Set the descriptor-check callback (a callable the caller supplies; none is built in)."""
        self._is_descriptor_fn = fn

    def add_definition(
        self,
        symbol: str,
        entity_name: str,
        evidence: Evidence,
        section_title: Optional[str] = None,
        source: str = "h_module_llm",
        confidence: float = 1.0,
    ) -> None:
        """Register a Definition Moment linking symbol to entity_name.

        evidence_sentence truncated to 200 chars to keep memory lightweight.
        Full sentence available via chunk_id lookup if needed.
        """
        key = symbol.lower().strip()
        if not key or not entity_name.strip():
            return

        #  Pronoun protection safety net.
        # If this symbol is a coreference token (e.g., "we", "our") and it maps
        # to something OTHER than the main entity, demote confidence so the correct
        # coreference_map entry (at COREFERENCE_BASELINE) wins.
        if self._main_entity and confidence > COREFERENCE_BASELINE:
            from .coreference import is_coreference_token
            if is_coreference_token(symbol):
                if entity_name.lower().strip() != self._main_entity.lower().strip():
                    confidence = min(confidence, PRONOUN_HIJACK_CONFIDENCE)
                    logger.debug(
                        "[MEMORY] Pronoun safety net: demoted '%s' -> '%s' "
                        "(conf -> %.2f, main_entity='%s')",
                        symbol, entity_name, confidence, self._main_entity,
                    )

        dm = DefinitionMoment(
            symbol=symbol.strip(),
            entity_name=entity_name.strip(),
            evidence=evidence,
            section_title=section_title,
            source=source,
            confidence=confidence,
        )

        if key not in self._definitions:
            self._definitions[key] = []

        # .17c: Skip duplicate definitions from same source
        existing = self._definitions[key]
        entity_lower = entity_name.strip().lower()
        if any(d.entity_name.lower() == entity_lower and d.source == source for d in existing):
            return

        self._definitions[key].append(dm)

        logger.debug(
            "[MEMORY] Added definition: '%s' -> '%s' (source=%s, conf=%.1f)",
            symbol, entity_name, source, confidence,
        )

    def resolve(self, symbol: str) -> Optional[ResolutionResult]:
        """Resolve a symbol to its canonical entity name.

        Returns the highest-confidence definition. If the resolved name is itself
        a descriptor (per is_descriptor_fn), the resolution is REJECTED to prevent
        circular title-to-title mappings.

        VP Directive — "No Blind Trust": a caller-supplied descriptor check is the final
        arbiter. Even if gst_resolved=True, a title must NEVER become a node.
        """
        key = symbol.lower().strip()
        defs = self._definitions.get(key)
        if not defs:
            return None

        # Pick highest-confidence definition
        best = max(defs, key=lambda d: d.confidence)

        # VP Directive: reject if resolved name is itself a descriptor
        if self._is_descriptor_fn and self._is_descriptor_fn(best.entity_name):
            logger.debug(
                "[MEMORY] Rejected resolution: '%s' -> '%s' (resolved name is descriptor)",
                symbol, best.entity_name,
            )
            return None

        return ResolutionResult(
            resolved_name=best.entity_name,
            definition=best,
        )

    def has_resolution(self, symbol: str) -> bool:
        """Check if a symbol has any definition registered."""
        key = symbol.lower().strip()
        return key in self._definitions and len(self._definitions[key]) > 0

    def get_definitions_for_entity(self, entity_name: str) -> List[DefinitionMoment]:
        """Get all definitions that resolve to a specific entity name."""
        name_lower = entity_name.lower().strip()
        results: List[DefinitionMoment] = []
        for defs in self._definitions.values():
            for dm in defs:
                if dm.entity_name.lower() == name_lower:
                    results.append(dm)
        return results

    def get_context_snippet(self, entity_name: str) -> str:
        """For Q-Head: build a concise context string about entity definitions.

        Returns at most 2-3 definition sentences to avoid context bloat.
        Example: "CONTEXT: Document defines CEO as <Name> in Item 10."
        """
        defs = self.get_definitions_for_entity(entity_name)
        if not defs:
            return ""

        # Sort by confidence descending, take top 3
        defs_sorted = sorted(defs, key=lambda d: d.confidence, reverse=True)[:3]
        lines = []
        for dm in defs_sorted:
            section_info = f" in {dm.section_title}" if dm.section_title else ""
            lines.append(
                f"Document defines '{dm.symbol}' as '{dm.entity_name}'{section_info}."
            )
        return "CONTEXT: " + " ".join(lines)

    @property
    def definition_count(self) -> int:
        """Total number of definitions across all symbols."""
        return sum(len(defs) for defs in self._definitions.values())

    @property
    def symbol_count(self) -> int:
        """Number of unique symbols with definitions."""
        return len(self._definitions)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dict. Lightweight: only resolution metadata, not full entities.

        Memory must be lightweight.
        Only store resolution metadata, not full entity objects.
        Evidence sentences truncated to 200 chars to avoid bloating .h_module.json.
        """
        definitions_out: Dict[str, List[Dict[str, Any]]] = {}
        for key, defs in self._definitions.items():
            definitions_out[key] = [dm.to_dict() for dm in defs]
        return {
            "version": "sprint_26",
            "main_entity": self._main_entity,
            "symbol_count": self.symbol_count,
            "definition_count": self.definition_count,
            "definitions": definitions_out,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "GlobalDocumentMemory":
        """Deserialize from dict. Backward compatible: missing fields default safely."""
        memory = cls(main_entity=data.get("main_entity"))
        definitions_data = data.get("definitions", {})
        for key, defs_list in definitions_data.items():
            for dm_data in defs_list:
                dm = DefinitionMoment.from_dict(dm_data)
                if key not in memory._definitions:
                    memory._definitions[key] = []
                memory._definitions[key].append(dm)
        return memory

    def __repr__(self) -> str:
        return (
            f"GlobalDocumentMemory(symbols={self.symbol_count}, "
            f"definitions={self.definition_count})"
        )
