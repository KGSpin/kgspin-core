"""Which node types count in ``compute_health``: the types the run's own artifact declares.

Vocabulary review rule 7: no type name in code. The set is the union of the
compiled artifact's ``ontology.children_by_parent`` values (the domain types it declares). The former spaCy-label
fallback set and the scan of every ``.bundles/domains/*/type_registry.json`` on disk are deleted: a fallback named
labels no artifact declares (``ORGANIZATION``, ``LOCATION``), and the disk scan unioned every domain into one run.
"""

from __future__ import annotations

from typing import Any, Mapping


def actor_types_from_artifact(compiled: Mapping[str, Any]) -> frozenset[str]:
    """The domain types a COMPILED artifact declares (``ontology.children_by_parent`` values). Refuses (``ValueError``)
    an artifact that declares none: ``compute_health`` never runs on an empty or invented type set."""
    cbp = ((compiled or {}).get("ontology") or {}).get("children_by_parent") or {}
    types = frozenset(str(t) for kids in cbp.values() for t in (kids or ()) if str(t).strip())
    if not types:
        raise ValueError("actor_types_from_artifact: the artifact declares no domain type "
                         "(ontology.children_by_parent is absent or empty)")
    return types


def normalize_entity_text(text: str) -> str:
    """Minimal normalizer: strip + lowercase. Good-enough for Wave G;
    a richer normalizer is future work."""
    return text.strip().lower()
