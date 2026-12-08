"""NER provider registry — GLiNER + spaCy entity discovery for fan-out.

Wave D: extracted from execution/fan_out.py per Wave B blueprint.
Public interface preserved via re-export in execution/fan_out.py — all
existing `from kgspin_core.execution.fan_out import _gliner_extract_entities
| _spacy_extract_entities | _merge_entity_lists` paths continue to resolve.

Each provider is a free function that accepts a sentence and returns a
list of entity dicts in the format::

    {"text", "start", "end", "discovery_mode": "<provider>",
     "<provider>_type": "...", "<provider>_confidence": 0.0}

Providers are leaf modules — no dependencies on other execution modules.
"""

from .gliner import (
    _get_gliner_tool,
    _gliner_extract_entities,
)
from .spacy import (
    _spacy_extract_entities,
)
from .merge import _merge_entity_lists

__all__ = [
    "_get_gliner_tool",
    "_gliner_extract_entities",
    "_spacy_extract_entities",
    "_merge_entity_lists",
]
