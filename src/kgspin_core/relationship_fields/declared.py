"""What a compiled bundle declares for relationship fields and the mentions record (EXPERIMENTAL, schema 6.3.49).

Read through the bundle's own views (``NativeBundle.relationships[<REL>].fields``, ``NativeBundle.mentions_record``).
A bundle that declares no field and leaves the mentions record off makes every reader here return empty, and the
deterministic path then does nothing at all.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Tuple

__all__ = ["declared_fields", "mentions_settings"]


def declared_fields(bundle: Any) -> Dict[str, Mapping[str, bool]]:
    """``{predicate: {field: experimental marker}}`` for every predicate that declares at least one field."""
    relationships = bundle.relationships
    out: Dict[str, Mapping[str, bool]] = {}
    for name in relationships:
        fields = relationships[name].fields
        if fields:
            out[str(name)] = dict(fields)
    return out


def mentions_settings(bundle: Any) -> Tuple[bool, Tuple[str, ...]]:
    """``(enabled, kept labels)`` of the bundle's mentions record switch; ``(False, ())`` when the bundle leaves it
    unset (``NativeBundle.mentions_record`` is then empty)."""
    block = bundle.mentions_record
    if block.get("enabled") is not True:
        return False, ()
    return True, tuple(sorted(str(label) for label in block.get("labels") or ()))
