"""CLI pattern loaders and YAML/JSON schema normalizers.

Wave E carve (2026-04-22): relocated from ``cli/utils.py`` per the
Wave B blueprint's deferred split. Owns the YAML/JSON ingestion
surface (``load_yaml_patterns`` / ``load_json_patterns`` /
``load_patterns_from_file`` / ``load_patterns_from_directory``) plus
the multi-schema normalizers (``_normalize_yaml_v2``,
``_normalize_yaml_legacy``, ``_normalize_yaml_subtypes``) and the
``_auto_color_for_type`` helper they depend on.

Public surface is preserved via re-export from ``cli/utils.py``.
"""

from __future__ import annotations
from kgspin_core.execution.anchor_head_gate import (
    ANCHOR_SIGNAL_STRENGTH_KEY,
    normalize_anchor_entry_keys,
)

import json
import logging
from pathlib import Path
from typing import Any, Dict, List


logger = logging.getLogger(__name__)


# Well-known entity type colors used by the demo UI.  During bundle
# compilation any base type that lacks an explicit ``color`` field is
# assigned one from this palette — first by name match, then by
# deterministic hash so the result is stable across runs.
_WELL_KNOWN_TYPE_COLORS: Dict[str, str] = {
    "ORG": "#E6855B",
    "ORGANIZATION": "#E6855B",
    "PERSON": "#5B9FE6",
    "PRODUCT": "#C45BE6",
    "GPE": "#7BE65B",
    "LOCATION": "#7BE65B",
    "LAW": "#E6D95B",
    "MONEY": "#FFE066",
    "DATE": "#E088E5",
    "EVENT": "#FF7F6B",
    "QUANTITY": "#FFB347",
    "CONCEPT": "#4DD4C0",
}

# Extended palette for types not in the well-known list.
_AUTO_COLOR_PALETTE = [
    "#5B9FE6", "#E6855B", "#C45BE6", "#7BE65B", "#E6D95B",
    "#FF7F6B", "#FFE066", "#4DD4C0", "#FFB347", "#E088E5",
    "#B8E986", "#6B8FFF", "#C49AFF", "#FF6B8A", "#81C784",
]


def _auto_color_for_type(type_name: str) -> str:
    """Return a deterministic color for *type_name*.

    Looks up well-known types first, then falls back to a hash-based
    palette index so every type gets a stable, non-grey color.
    """
    if type_name in _WELL_KNOWN_TYPE_COLORS:
        return _WELL_KNOWN_TYPE_COLORS[type_name]
    idx = hash(type_name) % len(_AUTO_COLOR_PALETTE)
    return _AUTO_COLOR_PALETTE[idx]


def load_yaml_patterns(filepath: Path) -> Dict[str, Any]:
    """
    Load patterns from a YAML file.

    Expected format:
        version: "v1.0.0"
        domain: "<domain-name>"
        description: "Pattern set description"

        base_types:
          - name: "PERSON"
            semantic_definition: "A human individual"

        entity_patterns:
          - name: "EXECUTIVE"
            parent_type: "PERSON"
            semantic_definition: "A person with executive authority"
            positive_examples: [...]
            negative_examples: [...]

        relationship_patterns:
          - name: "leads"
            semantic_definition: "Executive authority over organization"
            source_entity_types: ["PERSON"]
            target_entity_types: ["ORGANIZATION"]
            positive_examples: [...]
            negative_examples: [...]

    Args:
        filepath: Path to YAML file

    Returns:
        Parsed pattern dictionary
    """
    try:
        import yaml
    except ImportError:
        raise ImportError("PyYAML is required. Install with: pip install pyyaml")

    with open(filepath, "r") as f:
        data = yaml.safe_load(f)

    return data


def load_json_patterns(filepath: Path) -> Dict[str, Any]:
    """
    Load patterns from a JSON file.

    Same format as YAML but in JSON.

    Args:
        filepath: Path to JSON file

    Returns:
        Parsed pattern dictionary
    """
    with open(filepath, "r") as f:
        data = json.load(f)

    return data


def _coerce_bool_enabled(value: Any, *, where: str) -> bool:
    """Strict-bool coercion for per-entry ``enabled`` reads.

    YAML authors must declare ``enabled`` as a literal bool. Truthy non-bool
    values (1, ``"true"``) are rejected to match kgspin-interface's
    ``Optional[bool]`` field semantics (Pydantic strict) and the parallel
    blueprint propagator's contract — the type promise we hand to runtime
    consumers must be honest. ``where`` is a YAML-path fragment used in the
    diagnostic so operators can self-correct.
    """
    if not isinstance(value, bool):
        raise ValueError(
            f"{where}={value!r} must be a literal boolean (a "
            f"per-entry ``enabled``). Truthy non-bool values are rejected to "
            f"keep the type contract honest."
        )
    return value


# entity_constraints sub-keys that the schema normalizers BUILD from the
# `types:` / `global_specificity:` blocks. An author cannot hand-write these —
# the loader-built value is canonical and wins.
_LOADER_BUILT_EC_KEYS = frozenset({
    "descriptor_blocklist",
    "entity_stoplist",
    "entity_stoplist_by_type",
    "entity_type_rejects",
    "precision_pass",   # merged separately by _merge_authored_entity_constraints
    "types",
    "types_hierarchy",
})


def _merge_authored_entity_constraints(
    entity_constraints: Dict[str, Any],
    patterns: Dict[str, Any],
) -> None:
    """Merge YAML-authored ``entity_constraints`` into the loader-built dict.

    Loader side. Both schema normalizers REPLACE
    ``patterns["entity_constraints"]`` with a dict rebuilt from the ``types:``
    block, so anything an author wrote under a root ``entity_constraints:`` key
    was dropped before the compiler ever saw it. The subtype normalizer had a
    3-key passthrough allowlist and the legacy normalizer had none at all — so
    ``entity_constraints.precision_pass.anchor_phrase_scan_enabled``, the
    documented switch for multi-word anchor scanning, could not be authored at
    all. A named-key allowlist is the defect: every lever added later is inert
    until someone remembers to extend it.

    Contract: authored sub-keys pass through, EXCEPT the ones the normalizer
    derives from ``types:`` (``_LOADER_BUILT_EC_KEYS``), where the loader-built
    value wins and the collision is logged rather than silently resolved.

    ``precision_pass`` is the one merged key: the authored block and the
    top-level ``precision_pass:`` block are unioned, with the top-level block
    winning on conflict. Top-level was already honored before this fix, so a
    bundle that uses only that surface compiles byte-identically.

    Mutates ``entity_constraints`` in place.
    """
    authored = patterns.get("entity_constraints") or {}
    if not isinstance(authored, dict):
        if authored:
            logger.warning(
                "entity_constraints is %s, expected mapping — authored "
                "entity_constraints ignored", type(authored).__name__,
            )
        return

    for key, value in authored.items():
        if key in _LOADER_BUILT_EC_KEYS:
            if key != "precision_pass":
                logger.warning(
                    "entity_constraints.%s is built by the schema normalizer "
                    "from the `types:` block — the authored value is ignored. "
                    "Declare it under `types:` instead.", key,
                )
            continue
        entity_constraints[key] = value

    # precision_pass: authored block ∪ top-level block, top-level wins.
    merged_pp: Dict[str, Any] = {}
    authored_pp = authored.get("precision_pass") or {}
    if isinstance(authored_pp, dict):
        merged_pp.update(authored_pp)
    elif authored_pp:
        logger.warning(
            "entity_constraints.precision_pass is %s, expected mapping — "
            "ignored", type(authored_pp).__name__,
        )
    top_level_pp = patterns.get("precision_pass") or {}
    if isinstance(top_level_pp, dict):
        merged_pp.update(top_level_pp)
    if merged_pp:
        entity_constraints["precision_pass"] = merged_pp


def _is_v2_schema(patterns: Dict[str, Any]) -> bool:
    """Detect v2 YAML schema by presence of top-level `types` with nested semantic_definition."""
    types_block = patterns.get("types")
    if not isinstance(types_block, dict):
        return False
    # v2 types have nested dicts with semantic_definition
    for val in types_block.values():
        if isinstance(val, dict) and "semantic_definition" in val:
            return True
    return False


def _is_subtype_schema(patterns: Dict[str, Any]) -> bool:
    """Detect subtype schema: types use 'subtypes' instead of 'entity_patterns'."""
    types_block = patterns.get("types")
    if not isinstance(types_block, dict):
        return False
    for val in types_block.values():
        if isinstance(val, dict) and "subtypes" in val:
            return True
    return False


def _normalize_yaml_v2(patterns: Dict[str, Any]) -> Dict[str, Any]:
    """Dispatch v2+ YAML normalization based on schema version."""
    if _is_subtype_schema(patterns):
        return _normalize_yaml_subtypes(patterns)
    return _normalize_yaml_legacy(patterns)


def _declares_anchor(config: Any) -> bool:
    """Did the author declare anchor-ness on this type/subtype entry?

    ONE predicate, called by BOTH the type-level and subtype-level branches.
    They are a sibling pair over the same source shape, and they had already
    drifted once: the type branch was fixed for the fabrication collision while
    the subtype branch kept fabricating from bare ``keywords``. Since every
    financial type IS a subtype, the fix reached none of the bundles that
    mattered.

    A shared predicate is the structural answer. Two copies of a rule are two
    rules, and the second one is discovered by a bug report.

    ``keywords`` alone is NOT a declaration: at type/subtype level it is general
    type vocabulary (``type_scorer`` reads it for lexical cues), so promoting it
    into ``entity_anchors`` fabricates an anchor the author never wrote. The
    test is KEY PRESENCE, never value — an author who writes ``confidence: 0.0``
    has declared the anchor and deliberately set it to zero, which a value test
    cannot distinguish from the key being absent.
    """
    if not isinstance(config, dict):
        return False
    # Only ANCHOR-SPECIFIC keys count. ``keywords`` and
    # ``require_proper_modifier`` are general type properties — both are
    # modelled on EntitySubtype alongside stoplist/blocklist, and both merely
    # happen to be consumed by the anchor head. Counting either as a
    # declaration is what fabricates anchors nobody authored.
    #
    # This was measured, not reasoned: with ``require_proper_modifier`` in the
    # set, removing ``enabled`` from the real financial subtypes STILL emitted
    # all three entries and still failed compile — the reported symptom
    # uncured. Every financial subtype carries that key.
    return (
        "confidence" in config
        or ANCHOR_SIGNAL_STRENGTH_KEY in config
        or bool(config.get("capture_patterns"))
        or bool(config.get("anchors"))
        or "enabled" in config
    )


def _normalize_yaml_legacy(patterns: Dict[str, Any]) -> Dict[str, Any]:
    """: Shim v4.1.0 YAML schema to v1 flat layout.

    v4.1.0 consolidates entity management under a recursive `types` registry
    with `global_specificity`. This shim reconstructs the v1 fields that
    compile_bundle() and TypeRegistry expect:
      - base_types, entity_patterns, entity_constraints, entity_anchors,
        common_noun_overrides
    """
    types_block = patterns.get("types", {})
    global_spec = patterns.get("global_specificity", {})

    # ---- base_types ----
    base_types = []
    for type_name, type_config in types_block.items():
        base_types.append({
            "name": type_name,
            "semantic_definition": type_config.get("semantic_definition", ""),
        })

    # ---- entity_patterns (flattened from nested entity_patterns dicts) ----
    entity_patterns = []
    for type_name, type_config in types_block.items():
        for ep_name, ep_config in type_config.get("entity_patterns", {}).items():
            entity_patterns.append({
                "name": ep_name,
                "parent_type": ep_config.get("parent_type", type_name),
                "semantic_definition": ep_config.get("semantic_definition", ""),
                "positive_examples": ep_config.get("positive_examples", []),
                "negative_examples": ep_config.get("negative_examples", []),
            })

    # ---- entity_constraints ----
    # Merge global + type-scoped stoplists/blocklists
    entity_stoplist = list(global_spec.get("stoplist", []))
    entity_stoplist_by_type: Dict[str, List[str]] = {}
    descriptor_blocklist = list(global_spec.get("blocklist", []))
    spec_types: Dict[str, Dict[str, List]] = {}
    entity_type_rejects: Dict[str, Dict[str, List]] = {}

    for type_name, type_config in types_block.items():
        spec = type_config.get("specificity", {})

        # Merge stoplists
        type_stoplist = list(spec.get("stoplist", []))
        entity_stoplist.extend(type_stoplist)
        if type_stoplist:
            entity_stoplist_by_type[type_name] = type_stoplist

        # Merge blocklists
        type_blocklist = spec.get("blocklist", [])
        descriptor_blocklist.extend(type_blocklist)

        # Type-scoped anchors → entity_constraints.types
        # : Primary key is 'anchors'. Backward compat: merge 'prefixes' + 'suffixes'.
        type_keywords: Dict[str, List] = {}
        if spec.get("anchors"):
            type_keywords["anchors"] = spec["anchors"]
        elif spec.get("prefixes") or spec.get("suffixes"):
            type_keywords["anchors"] = list(spec.get("prefixes", [])) + list(spec.get("suffixes", []))
        if type_keywords:
            spec_types[type_name] = type_keywords

        # Type-scoped rejects → entity_type_rejects
        rejects = spec.get("rejects", {})
        if rejects:
            reject_entry: Dict[str, List] = {}
            if rejects.get("universal"):
                reject_entry["universal_rejects"] = rejects["universal"]
            if rejects.get("domain"):
                reject_entry["domain_rejects"] = rejects["domain"]
            if reject_entry:
                entity_type_rejects[type_name] = reject_entry

    entity_constraints: Dict[str, Any] = {
        "entity_stoplist": entity_stoplist,
        "descriptor_blocklist": descriptor_blocklist,
    }
    if entity_stoplist_by_type:
        entity_constraints["entity_stoplist_by_type"] = entity_stoplist_by_type
    if spec_types:
        entity_constraints["types"] = spec_types
    if entity_type_rejects:
        entity_constraints["entity_type_rejects"] = entity_type_rejects

    # : Precision pass config (proper noun gate, confidence floors) — read from
    # the top-level 'precision_pass' key AND from an authored
    # root `entity_constraints:` block, which this normalizer previously
    # discarded wholesale. See _merge_authored_entity_constraints.
    _merge_authored_entity_constraints(entity_constraints, patterns)

    # ---- entity_anchors ----
    entity_anchors: Dict[str, Any] = {}
    for type_name, type_config in types_block.items():
        anchors = type_config.get("anchors")
        if anchors:
            # Normalize to dict format expected by _extract_entity_anchors()
            if isinstance(anchors, list):
                entity_anchors[type_name] = {
                    "keywords": anchors,
                    "capture_patterns": [],
                    # v5 naming wave: assigned strength, not an estimate.
                    "signal_strength": 0.0,
                }
            else:
                # Pass-through variant of the renamed-key class. This branch previously
                # assigned the AUTHOR's dict straight into the compiled bundle,
                # so whatever spelling the YAML used survived into the artifact
                # — including the pre-rename ``confidence``, which
                # ``_extract_entity_anchors`` no longer reads.
                #
                # This is the variant that neither a grep NOR a call-site audit
                # of the consuming dict can see: there is no key literal here at
                # all, and no call site — the dict simply flows. The compile
                # boundary is where an authoring name must become the compiled
                # contract name, so it is normalized here and asserted in
                # ``validate_entity_anchor_entries``.
                entity_anchors[type_name] = normalize_anchor_entry_keys(anchors)

    # ---- common_noun_overrides (deprecated — empty in v2) ----
    common_noun_overrides: List[str] = []

    # ---- assignment_verbs ----
    assignment_verbs: Dict[str, List[str]] = {}
    for type_name, type_config in types_block.items():
        verbs = type_config.get("assignment_verbs", [])
        if verbs:
            assignment_verbs[type_name] = verbs

    # ---- spacy_type_rubric (: bundle-driven spaCy NER mappings) ----
    spacy_type_rubric: Dict[str, Dict[str, float]] = {}
    for type_name, type_config in types_block.items():
        for spacy_label, weight in type_config.get("spacy_ner_map", {}).items():
            spacy_type_rubric.setdefault(spacy_label, {})[type_name] = weight
        for ep_name, ep_config in type_config.get("entity_patterns", {}).items():
            for spacy_label, weight in ep_config.get("spacy_ner_map", {}).items():
                spacy_type_rubric.setdefault(spacy_label, {})[ep_name] = weight

    # ---- spacy_label_map (bundle-driven spaCy label→type SSOT) ----
    # Derived from TYPE-level spacy_ner_map (the deterministic base map that
    # replaces the deleted hardcoded _SPACY_FANOUT_TYPE_MAP / SPACY_TYPE_MAP).
    # {spacy_label: type}, highest declared weight wins. An explicit top-level
    # `spacy_label_map:` in YAML overrides/extends. Labels absent are dropped.
    spacy_label_map: Dict[str, str] = {}
    _spacy_label_weight: Dict[str, float] = {}
    for type_name, type_config in types_block.items():
        for spacy_label, weight in type_config.get("spacy_ner_map", {}).items():
            if weight >= _spacy_label_weight.get(spacy_label, float("-inf")):
                spacy_label_map[spacy_label] = type_name
                _spacy_label_weight[spacy_label] = weight
    explicit_label_map = patterns.get("spacy_label_map", {}) or {}
    if isinstance(explicit_label_map, dict):
        spacy_label_map.update({str(k): str(v) for k, v in explicit_label_map.items()})

    # ---- : type_entropy_thresholds from per-type entropy_threshold ----
    type_entropy_thresholds: Dict[str, float] = {}
    for type_name, type_config in types_block.items():
        et = type_config.get("entropy_threshold")
        if et is not None:
            type_entropy_thresholds[type_name] = float(et)
        for ep_name, ep_config in type_config.get("entity_patterns", {}).items():
            et = ep_config.get("entropy_threshold")
            if et is not None:
                type_entropy_thresholds[ep_name] = float(et)

    # ---- Reconstruct v1 patterns dict ----
    # Start with a copy, remove v2-only keys, inject v1 keys
    result = {k: v for k, v in patterns.items()
              if k not in ("types", "global_specificity")}
    result["base_types"] = base_types
    result["entity_patterns"] = entity_patterns
    result["entity_constraints"] = entity_constraints
    result["entity_anchors"] = entity_anchors
    result["common_noun_overrides"] = common_noun_overrides
    if assignment_verbs:
        result["assignment_verbs"] = assignment_verbs
    if spacy_type_rubric:
        result["spacy_type_rubric"] = spacy_type_rubric
    if spacy_label_map:
        result["spacy_label_map"] = spacy_label_map
    if type_entropy_thresholds:
        result["type_entropy_thresholds"] = type_entropy_thresholds
    return result


def _normalize_yaml_subtypes(patterns: Dict[str, Any]) -> Dict[str, Any]:
    """Shim subtype YAML schema to v1 flat layout.

    Subtype schema changes from legacy:
      - 'entity_patterns' → 'subtypes' (renamed, implicit parent_type)
      - No 'specificity:' / 'anchors:' wrappers (constraints flat at type level)
      - No 'global_specificity' (inlined into per-type constraints)
      - Subtypes carry full constraint sets (anchors, stoplist, etc.)
      - : 'anchors' replaces 'prefixes'/'suffixes' (backward compat preserved)
    """
    types_block = patterns.get("types", {})

    # ---- base_types ----
    base_types = []
    for type_name, type_config in types_block.items():
        bt: Dict[str, Any] = {
            "name": type_name,
            "semantic_definition": type_config.get("semantic_definition", ""),
        }
        # Auto-assign color if not explicitly set
        bt["color"] = type_config.get("color") or _auto_color_for_type(type_name)
        base_types.append(bt)

    # ---- entity_patterns (from subtypes block, parent_type implicit from nesting) ----
    entity_patterns = []
    for type_name, type_config in types_block.items():
        for sub_name, sub_config in type_config.get("subtypes", {}).items():
            ep: Dict[str, Any] = {
                "name": sub_name,
                "parent_type": type_name,
                "semantic_definition": sub_config.get("semantic_definition", ""),
                "positive_examples": sub_config.get("positive_examples", []),
                "negative_examples": sub_config.get("negative_examples", []),
            }
            # Subtypes inherit parent color, fall back to auto-assignment
            ep["color"] = (
                sub_config.get("color")
                or type_config.get("color")
                or _auto_color_for_type(type_name)
            )
            entity_patterns.append(ep)

    # ---- entity_constraints ----
    # Subtype schema: constraints are flat at type/subtype level (no wrappers)
    # : Top-level entity_stoplist for domain-wide header terms.
    entity_stoplist: List[str] = list(patterns.get("entity_stoplist", []))
    entity_stoplist_by_type: Dict[str, List[str]] = {}
    descriptor_blocklist: List[str] = []
    spec_types: Dict[str, Dict[str, List]] = {}
    entity_type_rejects: Dict[str, Dict[str, List]] = {}

    for type_name, type_config in types_block.items():
        # Type-level stoplists/blocklists
        type_stops = list(type_config.get("stoplist", []))
        entity_stoplist.extend(type_stops)
        if type_stops:
            entity_stoplist_by_type[type_name] = type_stops
        descriptor_blocklist.extend(type_config.get("blocklist", []))

        # Type-level anchors (: merged from prefixes/suffixes)
        type_keywords: Dict[str, List] = {}
        if type_config.get("anchors"):
            type_keywords["anchors"] = type_config["anchors"]
        elif type_config.get("prefixes") or type_config.get("suffixes"):
            type_keywords["anchors"] = list(type_config.get("prefixes", [])) + list(type_config.get("suffixes", []))
        # : master_only flag
        if type_config.get("master_only"):
            type_keywords["master_only"] = True
        # : admission_gate (Birth Certificate Protocol)
        if type_config.get("admission_gate"):
            type_keywords["admission_gate"] = type_config["admission_gate"]
        if type_keywords:
            spec_types[type_name] = type_keywords

        # Type-level rejects
        rejects = type_config.get("rejects", {})
        if rejects:
            reject_entry: Dict[str, List] = {}
            if rejects.get("universal"):
                reject_entry["universal_rejects"] = rejects["universal"]
            if rejects.get("domain"):
                reject_entry["domain_rejects"] = rejects["domain"]
            if reject_entry:
                entity_type_rejects[type_name] = reject_entry

        # Subtype-level constraints
        for sub_name, sub_config in type_config.get("subtypes", {}).items():
            sub_stops = list(sub_config.get("stoplist", []))
            entity_stoplist.extend(sub_stops)
            if sub_stops:
                entity_stoplist_by_type[sub_name] = sub_stops
            descriptor_blocklist.extend(sub_config.get("blocklist", []))

            # Subtype-level anchors (: merged from prefixes/suffixes)
            sub_keywords: Dict[str, List] = {}
            if sub_config.get("anchors"):
                sub_keywords["anchors"] = sub_config["anchors"]
            elif sub_config.get("prefixes") or sub_config.get("suffixes"):
                sub_keywords["anchors"] = list(sub_config.get("prefixes", [])) + list(sub_config.get("suffixes", []))
            # : master_only flag (subtype can override parent)
            if "master_only" in sub_config:
                sub_keywords["master_only"] = bool(sub_config["master_only"])
            # : admission_gate inheritance — subtype overrides or inherits from parent
            if sub_config.get("admission_gate"):
                sub_keywords["admission_gate"] = sub_config["admission_gate"]
                logger.debug("[YAML] %s: explicit admission_gate (mode=%s)", sub_name, sub_config["admission_gate"].get("mode"))
            elif type_config.get("admission_gate"):
                sub_keywords["admission_gate"] = type_config["admission_gate"]
                logger.debug("[YAML] %s: inheriting admission_gate from parent %s", sub_name, type_name)
            if sub_keywords:
                spec_types[sub_name] = sub_keywords

            sub_rejects = sub_config.get("rejects", {})
            if sub_rejects:
                sub_reject_entry: Dict[str, List] = {}
                if sub_rejects.get("universal"):
                    sub_reject_entry["universal_rejects"] = sub_rejects["universal"]
                if sub_rejects.get("domain"):
                    sub_reject_entry["domain_rejects"] = sub_rejects["domain"]
                if sub_reject_entry:
                    entity_type_rejects[sub_name] = sub_reject_entry

    entity_constraints: Dict[str, Any] = {
        "entity_stoplist": entity_stoplist,
        "descriptor_blocklist": descriptor_blocklist,
    }
    if entity_stoplist_by_type:
        entity_constraints["entity_stoplist_by_type"] = entity_stoplist_by_type
    if spec_types:
        entity_constraints["types"] = spec_types
    if entity_type_rejects:
        entity_constraints["entity_type_rejects"] = entity_type_rejects

    # : Preserve raw types hierarchy for deterministic anchor registry.
    # The normalizer destructures types into flat fields, but deterministic_anchors
    # need the original nested structure (type → subtypes → deterministic_anchors).
    entity_constraints["types_hierarchy"] = types_block

    # merge top-level YAML
    # entity_constraints sub-fields into the loader-built dict. Bundle authors
    # declare opaque entity_constraints knobs (main_entity_default_subtype,
    # financial_company_context_keywords, surface_normalization, …) at the YAML
    # root under `entity_constraints:`; the normalizer otherwise overwrites the
    # YAML key with its loader-built dict.
    #
    # This was a 3-key named allowlist, which made every knob added
    # later inert until someone remembered to extend the list —
    # `precision_pass.anchor_phrase_scan_enabled` never was. It is now a
    # pass-through that excludes only the loader-BUILT keys. Also covers the
    # top-level `precision_pass:` merge (unchanged precedence).
    _merge_authored_entity_constraints(entity_constraints, patterns)

    # ---- entity_anchors ----
    # Subtype schema: anchor fields are flat at type/subtype level
    #
    # The per-entry ``enabled``
    # flag is read directly here so kgspin-core's loader is the single
    # source of truth for entity-anchor propagation. The migration
    # retires the shadow-loader pass in
    # ``kgspin-blueprint/scripts/compile_bundle.py::propagate_per_entry_
    # anchor_enabled`` for the entity-anchors half; the blueprint
    # propagator may be deleted once the parallel
    # cleanup-wave2-20260514 stream lands. Only entries that explicitly
    # declared ``enabled`` in the source YAML carry the field on the
    # compiled bundle (absence = strict-deny at runtime); writing
    # absent-as-True would invent author
    # intent that wasn't declared.
    entity_anchors: Dict[str, Any] = {}
    for type_name, type_config in types_block.items():
        # Type-level anchors: emit an entry ONLY where the
        # author declared anchor-ness. The subtype branch below has always
        # worked this way; this branch did not, and synthesized an anchor entry
        # from bare ``keywords`` alone.
        #
        # ``keywords`` at type level is general type vocabulary — ``type_scorer``
        # reads it for lexical cues — so promoting it into ``entity_anchors``
        # fabricated an anchor the author never wrote. Every such entry across
        # the three shipped bundles had strength 0.0 and no capture_patterns,
        # i.e. could not fire even if enabled, and each was either explicitly
        # ``enabled: false`` or (under strict-deny) skipped for having
        # no ``enabled`` at all. They were inert on every path.
        #
        # Those phantoms are what collided with the explicit-``enabled``
        # validator: it demanded a declaration for entries the author never
        # authored. Not emitting them makes the entry ABSENT, and absence means
        # the anchor does not exist — which is a different statement from "an
        # anchor exists and is silently off", the case the validator is for.
        #
        # An entry is author-declared when the YAML states anchor-ness in any
        # of the four ways it can: an assigned strength, capture patterns, an
        # explicit ``enabled``, or a proper-modifier requirement.
        type_keywords_list = type_config.get("keywords", [])
        type_confidence = type_config.get("confidence", 0.0)
        # KEY PRESENCE, not value. An author who writes ``confidence: 0.0``
        # has declared the anchor and deliberately set it to zero — a value
        # test cannot tell that apart from the key being absent and defaulting
        # to 0.0, and dropping it would discard an explicit authoring choice.
        # The subtype branch below has always tested presence; this mirrors it.
        if _declares_anchor(type_config):
            # The EMITTED key is the compiled-bundle contract and
            # must match what ``_extract_entity_anchors`` reads. The SOURCE key
            # above is the authoring name, renamed by blueprint's v5 schema
            # render — the two are deliberately not renamed together here.
            entry: Dict[str, Any] = {
                "keywords": type_keywords_list,
                "capture_patterns": type_config.get("capture_patterns", []),
                ANCHOR_SIGNAL_STRENGTH_KEY: type_confidence,
                "require_proper_modifier": type_config.get("require_proper_modifier", False),
            }
            if "enabled" in type_config:
                entry["enabled"] = _coerce_bool_enabled(
                    type_config["enabled"], where=f"types.{type_name}.enabled"
                )
            entity_anchors[type_name] = entry

        # Subtype-level anchors (emit only when the
        # author declared the entry; do not synthesize empty placeholders
        # for every subtype regardless of whether the YAML mentions
        # anchor data). An entry counts as author-declared if the YAML
        # has at least one keyword OR explicitly set the confidence key.
        for sub_name, sub_config in type_config.get("subtypes", {}).items():
            # This branch once emitted on bare ``keywords`` while its type-
            # level sibling had been fixed to require an explicit declaration.
            # Every financial type is a subtype, so the earlier fix reached none
            # of the bundles it was written for. Both now call ``_declares_anchor``.
            if not _declares_anchor(sub_config):
                continue
            sub_keywords_list = sub_config.get("keywords", [])
            sub_has_confidence_key = "confidence" in sub_config
            sub_entry: Dict[str, Any] = {
                "keywords": sub_keywords_list,
                "capture_patterns": sub_config.get("capture_patterns", []),
                ANCHOR_SIGNAL_STRENGTH_KEY: (
                    float(sub_config["confidence"]) if sub_has_confidence_key else 0.0
                ),
                "require_proper_modifier": sub_config.get("require_proper_modifier", False),
            }
            if "enabled" in sub_config:
                sub_entry["enabled"] = _coerce_bool_enabled(
                    sub_config["enabled"],
                    where=f"types.{type_name}.subtypes.{sub_name}.enabled",
                )
            entity_anchors[sub_name] = sub_entry

    # ---- assignment_verbs ----
    assignment_verbs: Dict[str, List[str]] = {}
    for type_name, type_config in types_block.items():
        verbs = type_config.get("assignment_verbs", [])
        if verbs:
            assignment_verbs[type_name] = verbs

    # ---- spacy_type_rubric (: bundle-driven spaCy NER mappings) ----
    # Invert per-type/subtype spacy_ner_map into spaCy-label-keyed rubric:
    #   {spacy_label: {bundle_type: weight, ...}, ...}
    # : Subtypes inherit parent's spacy_ner_map (child wins on conflicts).
    spacy_type_rubric: Dict[str, Dict[str, float]] = {}
    for type_name, type_config in types_block.items():
        parent_ner_map = type_config.get("spacy_ner_map", {})
        # Type-level mappings
        for spacy_label, weight in parent_ner_map.items():
            spacy_type_rubric.setdefault(spacy_label, {})[type_name] = weight
        # Subtype-level mappings with inheritance
        for sub_name, sub_config in type_config.get("subtypes", {}).items():
            sub_ner_map = sub_config.get("spacy_ner_map", {})
            # : Merge parent → child (child wins on conflicts)
            merged_map = {**parent_ner_map, **sub_ner_map}
            for spacy_label, weight in merged_map.items():
                spacy_type_rubric.setdefault(spacy_label, {})[sub_name] = weight

    # ---- spacy_label_map (bundle-driven spaCy label→type SSOT) ----
    # The deterministic base map that replaces the two deleted hardcoded maps
    # (ner/spacy.py::_SPACY_FANOUT_TYPE_MAP and spacy_aligner.py::SPACY_TYPE_MAP).
    # Derived from PARENT-level spacy_ner_map: a parent type's spacy_ner_map
    # declares which spaCy labels roll up to it, so {spacy_label: parent_type}.
    # Highest declared weight wins when two parents claim the same spaCy label.
    # A spaCy label no parent declares (e.g. WORK_OF_ART) is absent → dropped at
    # discovery. An explicit top-level `spacy_label_map:` in YAML overrides/extends.
    spacy_label_map: Dict[str, str] = {}
    _spacy_label_weight: Dict[str, float] = {}
    for type_name, type_config in types_block.items():
        for spacy_label, weight in type_config.get("spacy_ner_map", {}).items():
            if weight >= _spacy_label_weight.get(spacy_label, float("-inf")):
                spacy_label_map[spacy_label] = type_name
                _spacy_label_weight[spacy_label] = weight
    explicit_label_map = patterns.get("spacy_label_map", {}) or {}
    if isinstance(explicit_label_map, dict):
        spacy_label_map.update({str(k): str(v) for k, v in explicit_label_map.items()})

    # ---- : type_entropy_thresholds from per-type entropy_threshold ----
    type_entropy_thresholds: Dict[str, float] = {}
    for type_name, type_config in types_block.items():
        et = type_config.get("entropy_threshold")
        if et is not None:
            type_entropy_thresholds[type_name] = float(et)
        for sub_name, sub_config in type_config.get("subtypes", {}).items():
            et = sub_config.get("entropy_threshold")
            if et is not None:
                type_entropy_thresholds[sub_name] = float(et)

    # ---- Reconstruct v1 patterns dict ----
    result = {k: v for k, v in patterns.items() if k != "types"}
    result["base_types"] = base_types
    result["entity_patterns"] = entity_patterns
    result["entity_constraints"] = entity_constraints
    result["entity_anchors"] = entity_anchors
    result["common_noun_overrides"] = []
    if assignment_verbs:
        result["assignment_verbs"] = assignment_verbs
    if spacy_type_rubric:
        result["spacy_type_rubric"] = spacy_type_rubric
    if spacy_label_map:
        result["spacy_label_map"] = spacy_label_map
    if type_entropy_thresholds:
        result["type_entropy_thresholds"] = type_entropy_thresholds
    return result


def load_patterns_from_file(filepath: Path) -> Dict[str, Any]:
    """
    Load patterns from a file (auto-detects YAML or JSON).

    Applies v2→v1 normalization if the file uses the v2 schema.

    Args:
        filepath: Path to pattern file

    Returns:
        Parsed pattern dictionary (always v1 shape)

    Raises:
        ValueError: If file extension is not supported
    """
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()

    if suffix in [".yaml", ".yml"]:
        data = load_yaml_patterns(filepath)
    elif suffix == ".json":
        data = load_json_patterns(filepath)
    else:
        raise ValueError(f"Unsupported file extension: {suffix}. Use .yaml, .yml, or .json")

    # : v2 → v1 shim
    if _is_v2_schema(data):
        data = _normalize_yaml_v2(data)

    return data


def load_patterns_from_directory(directory: Path) -> List[Dict[str, Any]]:
    """
    Load all pattern files from a directory.

    Args:
        directory: Directory containing pattern files

    Returns:
        List of parsed pattern dictionaries
    """
    directory = Path(directory)
    patterns = []

    for filepath in sorted(directory.iterdir()):
        if filepath.suffix.lower() in [".yaml", ".yml", ".json"]:
            try:
                data = load_patterns_from_file(filepath)
                data["_source_file"] = str(filepath)
                patterns.append(data)
            except Exception as e:
                from kgspin_core.surface.refusal import record_swallow
                record_swallow('cli.pattern_loaders.load_patterns_from_directory', e)
                print(f"Warning: Failed to load {filepath}: {e}")

    return patterns

