"""
kgspin-core Tools - Callable tools for agentic extraction.

This package provides tools that can be invoked by Claude to perform
knowledge extraction tasks:

- detect_entities: Detect named entities in text using GLiNER
- extract_triples: SVO triple extraction
- check_entailment: Cross-encoder entailment check

Example usage:
    from kgspin_core.tools import detect_entities

    entities = detect_entities("Jane Doe is CEO of Company X.")
"""

from .gliner_tool import detect_entities, get_gliner_tool, GLiNERTool
from .discovery_tool import extract_triples, get_discovery_tool, DiscoveryTool
from .nli_tool import check_entailment, get_nli_tool, NLITool

__all__ = [
    "detect_entities",
    "get_gliner_tool",
    "GLiNERTool",
    "extract_triples",
    "get_discovery_tool",
    "DiscoveryTool",
    "check_entailment",
    "get_nli_tool",
    "NLITool",
]
