"""Document-level context file loader.

Wave E carve (2026-04-22): relocated from ``cli/utils.py`` per the
Wave B blueprint's deferred split. Holds the two helpers that read a
per-document context JSON and lift it into a ``GlobalContext`` for
the extractor (main entity, main entity type, coreference map,
document type, domain).

Public surface is preserved via re-export from ``cli/utils.py``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

def load_context_file(filepath: Path) -> Dict[str, Any]:
    """
    Load a context file for document processing.

    Context files provide document-level metadata:
    - main_entity: The primary entity (e.g., company name)
    - main_entity_type: Type of main entity
    - coreference_map: Token -> entity resolution
    - document_type: e.g., "10-K", "10-Q"

    Args:
        filepath: Path to context JSON file

    Returns:
        Context dictionary
    """
    with open(filepath, "r") as f:
        return json.load(f)


def create_global_context(context_data: Dict[str, Any]):
    """
    Create a GlobalContext from context file data.

    Args:
        context_data: Dictionary from load_context_file()

    Returns:
        GlobalContext instance
    """
    from ..models.lineage import GlobalContext

    return GlobalContext(
        main_entity=context_data.get("main_entity", ""),
        main_entity_type=context_data.get("main_entity_type", "ORGANIZATION"),
        coreference_map=context_data.get("coreference_map", {}),
        document_type=context_data.get("document_type"),
        domain=context_data.get("domain"),
    )
