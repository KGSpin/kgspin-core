"""GLiNER-private helper functions — prompt parsing, dedup, alias, main-entity.

extracted from the legacy ``backends.py`` god-file together
with ``GLiNERBackend``. These helpers are private to the GLiNER vendor
implementation; they are not part of any public API and should not be
imported by other vendor modules.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional


# Character proximity threshold for containment merge.
# Only merge entities whose char_start offsets are within this distance.
# Prevents merging a first name (an officer, para 1) with the same name
# (manager, para 50) in a 700KB 10-K filing.
_CONTAINMENT_PROXIMITY_CHARS = 100


def _extract_main_entity_hint_from_prompt(prompt: str) -> Optional[str]:
    """Extract main_entity_hint from the EXTRACTION_PROMPT template.

    The hint is embedded as:
        Hint: The main entity is likely 'Globex Pharma Inc.'. Look for this entity...

    Returns the entity name (e.g., "Globex Pharma Inc.") or None if no hint found.
    """
    match = re.search(r"Hint: The main entity is likely '([^']+)'", prompt)
    return match.group(1) if match else None


def _find_entity_by_hint(
    entities: List[Dict[str, Any]], hint: str,
) -> Optional[Dict[str, Any]]:
    """Find the entity matching the main_entity_hint.

    Tries exact match, then case-insensitive, then substring containment.
    Returns None if no match found (caller creates synthetic entry).
    """
    hint_lower = hint.lower().strip()
    # Exact match (case-insensitive)
    for ent in entities:
        if ent["text"].lower().strip() == hint_lower:
            return ent
    # Substring: hint contains entity text or vice versa
    for ent in entities:
        ent_lower = ent["text"].lower().strip()
        if ent_lower in hint_lower or hint_lower in ent_lower:
            return ent
    return None


def _extract_text_from_prompt(prompt: str) -> str:
    """Extract document text from the EXTRACTION_PROMPT template."""
    marker = "Document text:\n"
    idx = prompt.find(marker)
    if idx == -1:
        return prompt  # fallback: treat entire prompt as text
    return prompt[idx + len(marker):]


def _detect_domain_from_prompt(prompt: str) -> Optional[str]:
    """Detect domain from the EXTRACTION_PROMPT template (e.g., 'Domain: healthcare')."""
    for line in prompt.split("\n"):
        if line.startswith("Domain: "):
            return line.split("Domain: ", 1)[1].strip()
    return None


def _deduplicate_entities(
    entities: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Two-phase dedup: exact match, then proximity-aware containment merge.

    Phase 2 merges substring-contained entities of the same type,
    always preferring the longer form (VP Containment Bias).
    Only merges within _CONTAINMENT_PROXIMITY_CHARS of each other.
    """
    # Phase 1: exact case-insensitive dedup (existing logic, unchanged)
    seen: Dict[str, Dict[str, Any]] = {}
    for ent in entities:
        key = ent["text"].lower()
        if key not in seen:
            seen[key] = dict(ent)
            seen[key]["count"] = 1
        else:
            seen[key]["count"] += 1
            # Keep highest confidence but preserve earliest char_start
            if ent["confidence"] > seen[key]["confidence"]:
                earliest_start = min(seen[key].get("char_start", 0), ent.get("char_start", 0))
                count = seen[key]["count"]
                seen[key] = dict(ent)
                seen[key]["char_start"] = earliest_start
                seen[key]["count"] = count
    phase1 = list(seen.values())

    # Phase 2: containment merge with proximity guard
    return _containment_merge(phase1)


def _containment_merge(
    deduped: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Local Identity Resolution: merge substring-contained entities (same type).

    This is a LOCAL heuristic for cleaning up NER model noise within a single
    extraction run. The Global Registry (SurrealDB) will use a more robust
    N-Gram + Vector approach for cross-document identity resolution.

    VP Containment Bias: longer name always wins ("Thomas D. Avelin" over "Thomas D").
    Guards: same entity_type, min 3 chars, min 40% length ratio,
    char_start proximity within _CONTAINMENT_PROXIMITY_CHARS.

    VP "Bisection Regression" guard: earliest char_start is always preserved,
    even when the shorter entity has the earlier position. Critical for
    Provenance Time Machine UI.
    """
    deduped.sort(key=lambda e: len(e["text"]), reverse=True)
    absorbed: set = set()
    for i, longer in enumerate(deduped):
        if i in absorbed:
            continue
        for j in range(i + 1, len(deduped)):
            if j in absorbed:
                continue
            shorter = deduped[j]
            # Guard: same entity_type required
            if longer.get("entity_type") != shorter.get("entity_type"):
                continue
            s_text = shorter["text"].strip()
            l_text = longer["text"].strip()
            # Guard: minimum length + ratio
            if len(s_text) < 3 or len(s_text) / len(l_text) < 0.4:
                continue
            # VP Refinement: Character proximity guard
            char_dist = abs(
                longer.get("char_start", 0) - shorter.get("char_start", 0)
            )
            if char_dist > _CONTAINMENT_PROXIMITY_CHARS:
                continue
            # Containment check (case-insensitive)
            if s_text.lower() in l_text.lower():
                # Merge: longer absorbs shorter
                longer["count"] = longer.get("count", 1) + shorter.get("count", 1)
                longer["char_start"] = min(
                    longer.get("char_start", 0), shorter.get("char_start", 0)
                )
                longer["confidence"] = max(
                    longer.get("confidence", 0), shorter.get("confidence", 0)
                )
                # Merge aliases
                aliases = longer.get("aliases", [])
                if s_text not in aliases:
                    aliases.append(s_text)
                for a in shorter.get("aliases", []):
                    if a not in aliases:
                        aliases.append(a)
                longer["aliases"] = aliases
                absorbed.add(j)
    return [e for i, e in enumerate(deduped) if i not in absorbed]


def _is_acronym_of(short: str, long: str) -> bool:
    """Check if `short` is a plausible acronym of `long`."""
    if len(short) < 2 or len(short) >= len(long):
        return False
    words = long.replace("-", " ").replace("&", " ").split()
    # Classic first-letter acronym
    initials = "".join(w[0] for w in words if w[0].isupper())
    if short.upper() == initials.upper() and len(initials) >= 2:
        return True
    return False


def _attach_aliases(entities: List[Dict[str, Any]], text: str) -> None:
    """Attach alias lists to entities via substring + acronym matching.

    Modifies entities in-place.
    """
    for ent in entities:
        ent.setdefault("aliases", [])

    # Compare every pair
    n = len(entities)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            a, b = entities[i], entities[j]
            a_text, b_text = a["text"], b["text"]
            if a_text.lower() == b_text.lower():
                continue

            # Acronym match: b is acronym of a
            if _is_acronym_of(b_text, a_text):
                if b_text not in a["aliases"]:
                    a["aliases"].append(b_text)

            # Substring containment: b is a short form of a
            if (
                len(b_text) < len(a_text)
                and b_text.lower() in a_text.lower()
                and a["entity_type"] == b["entity_type"]
            ):
                if b_text not in a["aliases"]:
                    a["aliases"].append(b_text)

    # Possessive forms
    for ent in entities:
        possessive = ent["text"] + "'s"
        if possessive in text and possessive not in ent["aliases"]:
            ent["aliases"].append(possessive)


def _select_main_entity(
    entities: List[Dict[str, Any]], text: str
) -> Optional[Dict[str, Any]]:
    """Pick the main entity of the document using domain-agnostic signals.

    Heuristic: the subject of a document is the ORGANIZATION whose name
    is *repeated* earliest.  This naturally deprioritises:
    - One-off header entities (e.g. a regulatory body at the top of a
      filing that is never mentioned again).
    - Frequently-cited non-subject entities whose first *repeat* comes
      after the subject's.

    For each ORG we find the character position of its **second**
    occurrence in the full text.  The ORG with the lowest second-
    occurrence position wins.  If no ORG is mentioned twice, we fall
    back to earliest first occurrence.

    No entity names, domains, or keywords are hard-coded.
    """
    orgs = [e for e in entities if e["entity_type"] == "ORGANIZATION"]
    if not orgs:
        return entities[0] if entities else None

    text_lower = text.lower()

    best = None
    best_second_pos = float("inf")

    for org in orgs:
        name_lower = org["text"].lower()
        # Walk through occurrences to find the second one
        first = text_lower.find(name_lower)
        if first == -1:
            continue
        second = text_lower.find(name_lower, first + len(name_lower))
        if second != -1 and second < best_second_pos:
            best_second_pos = second
            best = org

    if best is not None:
        return best

    # Fallback: no ORG is mentioned twice — pick earliest first occurrence
    orgs.sort(key=lambda e: e.get("char_start", 0))
    return orgs[0]


def _build_gliner_coreference_map(
    main_entity_name: Optional[str],
    domain: str,
    bundle_tokens: Optional[List[str]] = None,
) -> Dict[str, str]:
    """Template-based coreference for common pronoun patterns.

    When bundle_tokens are provided,
    use them instead of hardcoded domain branches. Each token maps to
    the main entity name with both lower and title case variants.
    """
    if not main_entity_name:
        return {}

    # Use bundle-provided self-reference tokens when available
    if bundle_tokens:
        coref_map: Dict[str, str] = {}
        for token in bundle_tokens:
            coref_map[token.lower()] = main_entity_name
            coref_map[token.title()] = main_entity_name
            coref_map[token.capitalize()] = main_entity_name
        return coref_map

    # Backward-compat fallback for bundles declaring no protagonist.self_reference
    from ....models.coreference import get_self_reference
    tokens = get_self_reference(domain)
    coref_map = {}
    for token in tokens:
        coref_map[token] = main_entity_name
        coref_map[token.title()] = main_entity_name
        coref_map[token.capitalize()] = main_entity_name
    return coref_map


def _format_gliner_result(
    main: Optional[Dict[str, Any]],
    entities: List[Dict[str, Any]],
    coref: Dict[str, str],
) -> Dict[str, Any]:
    """Format GLiNER output into the schema HModuleAgent._parse_response() expects."""
    main_entity = {}
    if main:
        main_entity = {
            "name": main["text"],
            "entity_type": main["entity_type"],
            "aliases": main.get("aliases", []),
            "is_master": True,
        }

    other_entities = []
    for ent in entities:
        if main and ent["text"].lower() == main["text"].lower():
            continue
        entry = {
            "name": ent["text"],
            "entity_type": ent["entity_type"],
            "aliases": ent.get("aliases", []),
            "char_start": ent.get("char_start", 0),
            "char_end": ent.get("char_end", 0),
            "confidence": ent.get("confidence", 0.5),
        }
        # Carry extraction_context through to HModuleAgent
        if "extraction_context" in ent:
            entry["extraction_context"] = ent["extraction_context"]
        other_entities.append(entry)

    return {
        "main_entity": main_entity,
        "entities": other_entities,
        "coreference_map": coref,
    }
