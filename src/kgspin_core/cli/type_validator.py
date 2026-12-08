"""Type hierarchy validator + ambiguity linter.

from ..execution.anchor_scanner import SEMANTIC_ANCHORS_KEY

Wave E carve (2026-04-22): relocated from ``cli/utils.py`` per the
Wave B blueprint's deferred split. Holds two validation passes that
run before bundle compilation:

* ``validate_type_hierarchy`` — ensure every ``parent_type``
  reference resolves.
* ``lint_type_ambiguity`` — flag anchor / deterministic-anchor /
  keyword overlap between types, distinguishing same-branch
  (WARNING) from cross-branch (STRONG_WARNING).

Public surface is preserved via re-export from ``cli/utils.py``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from ..models.type_registry import TypeRegistry

def validate_type_hierarchy(
    patterns: Dict[str, Any],
    registry: Optional[TypeRegistry] = None,
) -> Tuple[bool, List[str]]:
    """
    Validate that all parent_type references exist.

    Args:
        patterns: Pattern dictionary from load_*_patterns()
        registry: Optional existing TypeRegistry to validate against

    Returns:
        (is_valid, list of error messages)
    """
    errors = []
    defined_types = set()

    # Use existing registry types if provided
    if registry:
        defined_types.update(registry.types.keys())

    # Collect base types first
    for base_type in patterns.get("base_types", []):
        name = base_type.get("name")
        if name:
            defined_types.add(name)

    # Validate entity patterns
    for entity in patterns.get("entity_patterns", []):
        name = entity.get("name")
        parent = entity.get("parent_type")

        if name:
            defined_types.add(name)

        if parent and parent not in defined_types:
            errors.append(
                f"Entity '{name}' references undefined parent_type '{parent}'"
            )

    # Validate relationship patterns
    for rel in patterns.get("relationship_patterns", []):
        name = rel.get("name")
        source_types = rel.get("source_entity_types", [])
        target_types = rel.get("target_entity_types", [])

        for src in source_types:
            if src not in defined_types:
                errors.append(
                    f"Relationship '{name}' references undefined source type '{src}'"
                )

        for tgt in target_types:
            if tgt not in defined_types:
                errors.append(
                    f"Relationship '{name}' references undefined target type '{tgt}'"
                )

    return len(errors) == 0, errors


def lint_type_ambiguity(
    patterns: Dict[str, Any],
    keyword_overlap_threshold: float = 0.5,
) -> List[Dict[str, Any]]:
    """: Detect ambiguous type definitions in a bundle.

    Checks for:
    1. Anchor overlap — two types share the same anchor string
    2. Deterministic anchor overlap — two types share the same deterministic anchor
    3. Keyword overlap — two types share >threshold fraction of keywords

    Distinguishes same-branch (Warning) from cross-branch (Strong Warning) overlaps.

    Args:
        patterns: Pattern dictionary (v1 shape from load_*_patterns)
        keyword_overlap_threshold: Fraction overlap above which to warn (0.0-1.0)

    Returns:
        List of warning dicts with keys: severity, message, types, shared_items
    """
    warnings: List[Dict[str, Any]] = []

    # Build parent_type mapping for branch detection
    parent_map: Dict[str, Optional[str]] = {}
    for entity in patterns.get("entity_patterns", []):
        parent_map[entity["name"]] = entity.get("parent_type")
    for base in patterns.get("base_types", []):
        parent_map[base["name"]] = None

    def _get_root(type_name: str) -> str:
        """Walk parent chain to root."""
        visited = set()
        current = type_name
        while current in parent_map and parent_map[current] is not None:
            if current in visited:
                break
            visited.add(current)
            current = parent_map[current]  # type: ignore[assignment]
        return current

    def _same_branch(t1: str, t2: str) -> bool:
        return _get_root(t1) == _get_root(t2)

    def _severity(t1: str, t2: str) -> str:
        return "WARNING" if _same_branch(t1, t2) else "STRONG_WARNING"

    # Collect anchors, semantic_anchors, and keywords per type
    type_anchors: Dict[str, set] = {}
    type_det_anchors: Dict[str, set] = {}
    type_keywords: Dict[str, set] = {}

    # From entity_constraints.types (anchors)
    ec = patterns.get("entity_constraints", {})
    if isinstance(ec, dict):
        for type_name, type_info in ec.get("types", {}).items():
            anchors = type_info.get("anchors", [])
            if anchors:
                type_anchors.setdefault(type_name, set()).update(
                    a.lower() for a in anchors
                )

    # From entity_anchors (keywords)
    for type_name, anchor_info in patterns.get("entity_anchors", {}).items():
        kws = anchor_info.get("keywords", [])
        if kws:
            type_keywords.setdefault(type_name, set()).update(
                k.lower() for k in kws
            )

    # From types_hierarchy (semantic_anchors — renamed 2026-08-26)
    # Anchor items can be plain strings OR dicts with "pattern" key
    def _extract_anchor_strings(anchor_list: list) -> set:
        result = set()
        for item in anchor_list:
            if isinstance(item, str):
                result.add(item.lower())
            elif isinstance(item, dict) and "pattern" in item:
                result.add(item["pattern"].lower())
        return result

    types_hierarchy = ec.get("types_hierarchy", {}) if isinstance(ec, dict) else {}
    for type_name, type_config in types_hierarchy.items():
        da = type_config.get(SEMANTIC_ANCHORS_KEY, {})
        for anchor_list in da.values():
            if isinstance(anchor_list, list):
                type_det_anchors.setdefault(type_name, set()).update(
                    _extract_anchor_strings(anchor_list)
                )
        for sub_name, sub_config in type_config.get("subtypes", {}).items():
            sub_da = sub_config.get(SEMANTIC_ANCHORS_KEY, {})
            for anchor_list in sub_da.values():
                if isinstance(anchor_list, list):
                    type_det_anchors.setdefault(sub_name, set()).update(
                        _extract_anchor_strings(anchor_list)
                    )

    # Check anchor overlap between all type pairs
    all_types = sorted(
        set(list(type_anchors.keys()) + list(type_det_anchors.keys()) + list(type_keywords.keys()))
    )
    for i, t1 in enumerate(all_types):
        for t2 in all_types[i + 1:]:
            # Anchor overlap
            a1 = type_anchors.get(t1, set())
            a2 = type_anchors.get(t2, set())
            shared_anchors = a1 & a2
            if shared_anchors:
                warnings.append({
                    "severity": _severity(t1, t2),
                    "message": f"Anchor overlap between {t1} and {t2}: {sorted(shared_anchors)}",
                    "types": [t1, t2],
                    "shared_items": sorted(shared_anchors),
                    "overlap_type": "anchor",
                })

            # Deterministic anchor overlap
            da1 = type_det_anchors.get(t1, set())
            da2 = type_det_anchors.get(t2, set())
            shared_det = da1 & da2
            if shared_det:
                warnings.append({
                    "severity": _severity(t1, t2),
                    "message": f"Deterministic anchor overlap between {t1} and {t2}: {sorted(shared_det)}",
                    "types": [t1, t2],
                    "shared_items": sorted(shared_det),
                    "overlap_type": "deterministic_anchor",
                })

            # Keyword overlap
            k1 = type_keywords.get(t1, set())
            k2 = type_keywords.get(t2, set())
            if k1 and k2:
                shared_kw = k1 & k2
                min_size = min(len(k1), len(k2))
                if min_size > 0 and len(shared_kw) / min_size > keyword_overlap_threshold:
                    warnings.append({
                        "severity": _severity(t1, t2),
                        "message": (
                            f"Keyword overlap between {t1} and {t2}: "
                            f"{len(shared_kw)}/{min_size} "
                            f"({len(shared_kw)/min_size:.0%}) shared"
                        ),
                        "types": [t1, t2],
                        "shared_items": sorted(shared_kw),
                        "overlap_type": "keyword",
                    })

    return warnings
