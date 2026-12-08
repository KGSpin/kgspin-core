"""Greedy de-overlap merge across NER provider outputs.

Wave D: extracted from execution/fan_out.py per Wave B blueprint.

Wire-in #1: The merge already greedy-dedupes by start
offset (typed > untyped, longer > shorter). The optional
``main_entity_text`` kwarg adds an extra top-level priority so that
when an NER candidate's text matches the document's main_entity, it
wins overlap resolution unconditionally (above the type-signal
priority). Cross-phase coalescer running downstream at the fan-out
boundary then catches any residual overlaps that survive this merge
(e.g., spans that arrive on the slug_registry path from harvester or
greedy-noun-phrase mode but weren't seen by this merge call).

Type-rollup-
aware merging. When spaCy emits ``ORG`` on the same span GLiNER emits
``COMPANY`` (and the bundle taxonomy says ``COMPANY → ORG``), the two
records are about the SAME entity at different specificity levels.
We merge them into a single record at the LEAF (most specific) type
with provenance ``["spacy", "gliner"]``. When the types are
INCOMPATIBLE (e.g. spaCy ``PERSON`` + GLiNER ``COMPANY`` on the same
span), we do NOT merge — both pass through to the cross-phase
coalescer to be resolved at slug level. See ``reconcile_types``
below for the leaf-or-incompatible decision logic.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Set


def _is_ancestor_of(
    potential_ancestor: str,
    descendant: str,
    taxonomy: Dict[str, str],
) -> bool:
    """Return True iff ``potential_ancestor`` is reachable from
    ``descendant`` via the subtype→parent chain in ``taxonomy``.

    Cycle-safe: an entry like ``{"A": "B", "B": "A"}`` returns False
    rather than looping. (Bundle compilation should never produce a
    cycle, but defending against malformed input is cheap.)
    """
    if potential_ancestor == descendant:
        return False  # ancestor-of is strict (not reflexive)
    seen: Set[str] = set()
    current: Optional[str] = descendant
    while current is not None and current not in seen:
        seen.add(current)
        parent = taxonomy.get(current)
        if parent == potential_ancestor:
            return True
        current = parent
    return False


def reconcile_types(
    type_a: Optional[str],
    type_b: Optional[str],
    subtype_to_parent: Dict[str, str],
) -> Optional[str]:
    """Return the LEAF (most specific) type if ``type_a`` and ``type_b``
    are compatible per the taxonomy; ``None`` if incompatible.

    Compatibility rules:
      * equal types → return that type
      * one is an ancestor of the other → return the descendant (leaf)
      * sibling or unrelated → ``None`` (incompatible)
      * either is ``None`` → treat as "no constraint"; return the other
        (or ``None`` if both are ``None``)
    """
    if type_a is None and type_b is None:
        return None
    if type_a is None:
        return type_b
    if type_b is None:
        return type_a
    if type_a == type_b:
        return type_a
    if _is_ancestor_of(type_a, type_b, subtype_to_parent):
        return type_b  # b is descendant → more specific
    if _is_ancestor_of(type_b, type_a, subtype_to_parent):
        return type_a
    return None  # sibling or unrelated → incompatible


def _entity_type(ent: Dict[str, Any]) -> Optional[str]:
    """Best-effort: read whichever provider-specific type tag is set."""
    return ent.get("gliner_type") or ent.get("spacy_type")


def _entity_provenance(ent: Dict[str, Any]) -> List[str]:
    """Return a list-of-strings provenance from an entity record.

    Accepts both the legacy single-string ``discovery_mode`` field
    (``"gliner"``/``"spacy"``/``"greedy"``) and the new list-shaped
    ``provenance`` field (carried by records that already came out of
    a merge).
    """
    existing = ent.get("provenance")
    if isinstance(existing, list):
        return list(existing)
    mode = ent.get("discovery_mode")
    if mode:
        return [mode]
    return []


def _merge_two(
    a: Dict[str, Any],
    b: Dict[str, Any],
    leaf_type: str,
) -> Dict[str, Any]:
    """Merge two entity dicts onto the leaf type. The wider span wins
    on text bounds; the union of provenances is recorded; type-specific
    fields prefer the side whose type equals the leaf (so GLiNER's
    ``gliner_confidence`` for ``COMPANY`` survives when we roll up
    ``COMPANY → ORG`` from spaCy)."""
    # Prefer the wider span (start = min, end = max) — both records
    # claim the same entity, so taking the union of bounds is the
    # most-information answer.
    out_start = min(a["start"], b["start"])
    out_end = max(a["end"], b["end"])
    # Prefer the text from the record whose span equals (out_start, out_end);
    # fall back to the longer.
    if (a["start"], a["end"]) == (out_start, out_end):
        text = a["text"]
    elif (b["start"], b["end"]) == (out_start, out_end):
        text = b["text"]
    else:
        text = a["text"] if len(a["text"]) >= len(b["text"]) else b["text"]

    out: Dict[str, Any] = {
        "text": text,
        "start": out_start,
        "end": out_end,
    }
    # Record type-tag fields from whichever side declared the leaf type.
    for side in (a, b):
        side_type = _entity_type(side)
        if side_type == leaf_type:
            if "gliner_type" in side:
                out["gliner_type"] = side["gliner_type"]
            if "gliner_confidence" in side:
                out["gliner_confidence"] = side["gliner_confidence"]
            if "spacy_type" in side:
                out["spacy_type"] = side["spacy_type"]
    # Union the provenances; preserve first-seen order.
    prov: List[str] = []
    for p in _entity_provenance(a) + _entity_provenance(b):
        if p and p not in prov:
            prov.append(p)
    out["provenance"] = prov
    # Legacy discovery_mode tag — kept for back-compat with consumers
    # that haven't migrated to ``provenance``.
    out["discovery_mode"] = prov[0] if prov else "merged"
    return out


def _merge_entity_lists(
    *entity_lists: List[Dict[str, Any]],
    main_entity_text: Optional[str] = None,
    subtype_to_parent: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Merge entity lists from multiple discovery modes, deduplicating
    overlapping spans.

    Priority:
      1. main_entity_text match — entity whose text matches the
         document's main_entity wins above type signal.
      2. Type-rollup-aware merging — when two overlapping spans
         declare types compatible via the bundle's subtype→parent
         taxonomy, MERGE them at the leaf type with union provenance.
         Incompatible-type overlaps fall through to step 3.
      3. Has type signal (gliner_type / spacy_type) — prefers typed.
      4. Longer span — prefers longer text.
      5. Stable order (first-seen wins).

    The optional ``subtype_to_parent`` map enables step 2. When None
    (or empty), behaviour is identical to the pre-rollup implementation
    (step 2 is a no-op; sibling-and-equal types still merge via step 3).
    """
    all_entities = []
    for elist in entity_lists:
        all_entities.extend(elist)
    if not all_entities:
        return []

    main_norm = main_entity_text.lower().strip() if main_entity_text else None
    taxonomy: Dict[str, str] = subtype_to_parent or {}

    def _is_main(e: Dict[str, Any]) -> bool:
        return main_norm is not None and (
            e.get("text", "").lower().strip() == main_norm
        )

    def _sort_key(e):
        is_main = 1 if _is_main(e) else 0
        has_type = 1 if _entity_type(e) else 0
        return (e["start"], -is_main, -has_type, -(e["end"] - e["start"]))

    all_entities.sort(key=_sort_key)

    merged: List[Dict[str, Any]] = []
    for ent in all_entities:
        if not merged or ent["start"] >= merged[-1]["end"]:
            merged.append(ent)
            continue

        prev = merged[-1]
        prev_is_main = _is_main(prev)
        curr_is_main = _is_main(ent)

        # Priority 1: main_entity match
        if curr_is_main and not prev_is_main:
            merged[-1] = ent
            continue
        if prev_is_main and not curr_is_main:
            continue

        # Priority 2: type-rollup-aware merge
        leaf = reconcile_types(_entity_type(prev), _entity_type(ent), taxonomy)
        if leaf is not None and _entity_type(prev) is not None and _entity_type(ent) is not None:
            merged[-1] = _merge_two(prev, ent, leaf)
            continue

        # Priority 3: type signal
        prev_has_type = bool(_entity_type(prev))
        curr_has_type = bool(_entity_type(ent))
        if curr_has_type and not prev_has_type:
            merged[-1] = ent
        elif curr_has_type == prev_has_type and (
            (ent["end"] - ent["start"]) > (prev["end"] - prev["start"])
        ):
            merged[-1] = ent
    return merged
