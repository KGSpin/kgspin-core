"""
kgspin-core Tools - Callable tools for agentic extraction.

This package provides tools that can be invoked by Claude to perform
knowledge extraction tasks:

- GLiNERTool: Detect named entities in text using GLiNER
- extract_triples: SVO triple extraction
- NLITool: Cross-encoder entailment check

A model is always named by the caller, with its revision:
    from kgspin_core.tools import get_gliner_tool

    entities = get_gliner_tool("acme/names", "0123abcd").detect_entities("Jane Doe is CEO of Company X.", ["PERSON"])
"""

from .gliner_tool import get_gliner_tool, GLiNERTool
from .discovery_tool import extract_triples, get_discovery_tool, DiscoveryTool
from .nli_tool import get_nli_tool, NLITool

__all__ = [
    "get_gliner_tool",
    "GLiNERTool",
    "extract_triples",
    "get_discovery_tool",
    "DiscoveryTool",
    "get_nli_tool",
    "NLITool",
]
