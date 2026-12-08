"""Canonical coreference token definitions — Single Source of Truth.

All components (Extractor, H-Module, Scoring Engine) import from here.
No other module should define its own coreference token lists.

 Coreference Centralization.
6: Domain terms moved to bundle entity_stoplist. Only universal
tokens remain here. Personal pronouns added.
"""

import logging
import re
from dataclasses import replace
from typing import Any, Optional, Sequence

logger = logging.getLogger(__name__)

# (audit B-4) — domain-keyed self-reference tokens DELETED
# 2026-04-17. Domain-specific self-reference vocabulary (the kind a
# securities, legal, or academic corpus would use) MUST come from the
# bundle's ``protagonist.self_reference`` field (no
# domain code in core).
#
# Core keeps only universal 1st-person-plural pronouns. Any bundle without
# ``protagonist.self_reference`` populated falls through to this universal set.
# Migration: operators whose bundles relied on the implicit "financial" /
# "legal" / "academic" defaults must now populate
# ``protagonist.self_reference`` explicitly.
SELF_REFERENCE_TOKENS: dict[str, frozenset[str]] = {}

# Universal default — 1st-person-plural only. Any caller requesting
# ``get_self_reference`` with an unknown domain and no bundle
# tokens gets this set.
_UNIVERSAL_SELF_REFS = frozenset(["we", "our", "us"])

# .6: Universal personal pronouns — linguistically universal, never graph nodes.
# These are reference tokens that GLiNER may extract as PERSON entities.
_PERSONAL_PRONOUNS = frozenset({
    "he", "she", "him", "her", "his", "they", "them", "their",
    "it", "its", "i", "me", "my", "you", "your",
})


# Universal coreference tokens (union of all domains + pronouns). Used for:
# 1. Filtering GLiNER false-positive entities
# 2. Evidence Hook Rule (identifying non-proper-noun candidates)
# 3. Scoring engine normalization
# NOTE: Domain-specific self-reference nouns (e.g. a corpus's "company" /
# "firm" style self-referents) are now in the bundle's entity_stoplist, NOT
# here. This keeps the core engine domain-agnostic. See
# TypeRegistry.is_stoplisted() for compositional matching.
ALL_COREFERENCE_TOKENS = _UNIVERSAL_SELF_REFS | _PERSONAL_PRONOUNS


def get_self_reference(
    domain: str = "",  # noqa: ARG001  # documented-api; callers pass domain
    bundle_tokens: list[str] | None = None,
) -> frozenset[str]:
    """Get self-reference tokens, preferring bundle-provided tokens.

    Bundle tokens take precedence
    over the static SELF_REFERENCE_TOKENS dict. This allows domain-specific
    coreference tokens to be defined in the YAML bundle rather than in
    core Python code.

    Args:
        domain: Domain key for fallback lookup (e.g., "financial", "academic")
        bundle_tokens: Optional list of tokens from the bundle YAML

    Returns:
        frozenset of self-reference token strings
    """
    if bundle_tokens:
        return frozenset(bundle_tokens)
    # no domain-keyed fallback. Universal 1st-person-plural only.
    return _UNIVERSAL_SELF_REFS


def is_coreference_token(text: str) -> bool:
    """Check if text is a known coreference token (any domain)."""
    return text.lower().strip() in ALL_COREFERENCE_TOKENS


#  Pre-compiled single-pass regex for coreference detection in sentences.
# VP Directive: "Don't loop over ALL_COREFERENCE_TOKENS in a regex. Compile a single
# regex pattern." Sorted longest-first so "the company" matches before "the".
COREFERENCE_PATTERN = re.compile(
    r"\b(" + "|".join(
        re.escape(t) for t in sorted(ALL_COREFERENCE_TOKENS, key=len, reverse=True)
    ) + r")\b",
    re.IGNORECASE,
)


def build_context_coreference_map(
    document_context: dict,
    main_entity: str = "",
    fallback_tokens: list[str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Build a coreference map from a structured document context dict.

     Multi-role contextual identity resolution.

    Each entry in document_context maps a role to a value with self-refs:
        {"sponsor": {"value": "Sanofi", "self_refs": ["the sponsor"]}}
    or a DocumentContextEntry dataclass with .value and .self_refs attrs.

    Merge order (Memo 09 — fallback_tokens are no longer silently dropped
    when document_context is non-empty):
        1. fallback_tokens are layered first → main_entity (universal
           background coverage from bundle ``protagonist.self_reference``).
        2. document_context role self_refs are layered on top. On collision
           with a fallback token, document_context wins (overwrite, append
           collision string with "Keeping second.").
        3. On collision between two document_context roles, the first role
           wins (existing behavior, "Keeping first.").

    Args:
        document_context: Dict of role → {value, self_refs} or DocumentContextEntry
        main_entity: Fallback main entity for the legacy flat self-reference tokens
        fallback_tokens: Legacy flat self-reference token list, layered
            UNDER document_context (pre-Memo-09 this list was dropped when
            document_context was non-empty).

    Returns:
        (coref_map, collisions) where coref_map is token→entity and
        collisions is a list of warning strings for ambiguous tokens.
    """
    coref_map: dict[str, str] = {}
    collisions: list[str] = []
    fallback_keys: set[str] = set()

    # Layer 1: fallback_tokens → main_entity (universal background).
    if fallback_tokens and main_entity:
        for token in fallback_tokens:
            token_lower = token.lower()
            coref_map[token_lower] = main_entity
            fallback_keys.add(token_lower)

    # Layer 2: document_context role self_refs override fallback on collision.
    if document_context:
        for role, entry in document_context.items():
            # Support both dict and dataclass forms
            if hasattr(entry, "value"):
                value = entry.value
                self_refs = entry.self_refs if hasattr(entry, "self_refs") else []
            elif isinstance(entry, dict):
                value = entry.get("value", "")
                self_refs = entry.get("self_refs", [])
            else:
                continue

            if not value:
                continue

            for token in self_refs:
                token_lower = token.lower()
                if token_lower in coref_map and coref_map[token_lower] != value:
                    if token_lower in fallback_keys:
                        # Fallback→document_context: document_context wins.
                        collisions.append(
                            f"Token '{token}' maps to both '{coref_map[token_lower]}' "
                            f"(existing) and '{value}' (role={role}). Keeping second."
                        )
                        coref_map[token_lower] = value
                        fallback_keys.discard(token_lower)
                    else:
                        # Inter-role collision: first role wins.
                        collisions.append(
                            f"Token '{token}' maps to both '{coref_map[token_lower]}' "
                            f"(existing) and '{value}' (role={role}). Keeping first."
                        )
                else:
                    coref_map[token_lower] = value
                    fallback_keys.discard(token_lower)

    return coref_map, collisions


def resolve_coref_subject(
    text: str,
    coref_map: "dict[str, str] | None",
) -> str:
    """Resolve a relationship-subject surface to the main entity.

    The L-Module relationship
    rule (``discovery_l_module/relationship_rule.py``) picks a subject entity
    from the sentence and emits it verbatim. When that surface is a
    *self-reference* token (e.g. ``the company`` / a bundle self-referent),
    the emitted subject reads as the token rather than the document's main
    entity, so the relationship cannot match gold (gold uses the real main
    entity as subject). This consumes the EXISTING document coreference map
    (the legacy ``_build_coref_map`` pass (DELETED 2026-09-07) →
    ``{bundle.protagonist.self_reference token: main_entity}``) to rewrite the
    surface to the main entity BEFORE emission.

    Domain-agnostic by construction: the keys in ``coref_map`` come from the
    bundle's ``protagonist.self_reference`` (+ the document's main-entity possessive
    variants) — never hardcoded here. A surface that is not a self-reference
    token (a legitimate non-self-referent entity like ``Chase`` or ``Walmart
    International``) is NOT a key in the map and is returned UNCHANGED. This is
    the both-direction contract the VP-Eng + VP-DS conditions pin in tests.

    Lookup matches the ``_build_coref_map`` storage contract (lowercase keys);
    we lowercase + strip the surface before the lookup. Returns the mapped
    main entity when the surface is a self-reference token, else ``text``
    verbatim. Empty ``text`` / empty map are no-ops.
    """
    if not coref_map or not text:
        return text
    resolved = coref_map.get(text.lower().strip())
    return resolved if resolved else text


def infer_main_entity_from_coref_map(coref_map: "dict[str, str] | None") -> Optional[str]:
    """Infer the main entity as the modal value of ``coref_map``.

    The legacy ``_build_coref_map`` pass (DELETED 2026-09-07) mapped every
    self-reference token
    to the single main entity, so the most-common value IS the main entity. This
    is the Single Source of Truth for that inference — the v2 dep-matcher
    (:mod:`...relationship_dep_matcher`) imports it rather than reimplementing it
    (consolidate, no second
    coref helper). Returns ``None`` for an empty/None map.
    """
    if not coref_map:
        return None
    counts: dict[str, int] = {}
    for v in coref_map.values():
        if v:
            counts[v] = counts.get(v, 0) + 1
    if not counts:
        return None
    return max(counts.items(), key=lambda kv: kv[1])[0]


# Back-compat: per-predicate direction-metadata role keys read the
# domain-neutral ``main_entity_role`` first, falling back to the deprecated
# securities-vocabulary ``registrant_role`` for one release so the live
# financial bundle (financial-v0.2.2) keeps working until blueprint renames
# the field (financial-v0.2.3).
_ROLE_KEY = "main_entity_role"
_ROLE_KEY_DEPRECATED = "registrant_role"
_role_deprecation_emitted = False


def get_main_entity_role(pred_meta: "dict | None", default: Optional[str] = None) -> Optional[str]:
    """Read a predicate's main-entity slot role from bundle direction metadata.

    Prefers the domain-neutral ``main_entity_role`` key; falls back to the
    deprecated ``registrant_role`` (financial-v0.2.2 and earlier). Behavior is
    identical for existing bundles (which carry only ``registrant_role``):
    the same value is returned. Emits a one-line ``DEPRECATION`` note the first
    time the legacy key is read (deduped to avoid log spam — logging only, no
    effect on emitted graph).
    """
    if not pred_meta:
        return default
    if _ROLE_KEY in pred_meta:
        return pred_meta.get(_ROLE_KEY, default)
    if _ROLE_KEY_DEPRECATED in pred_meta:
        global _role_deprecation_emitted
        if not _role_deprecation_emitted:
            _role_deprecation_emitted = True
            logger.warning(
                "DEPRECATION: bundle relationship_direction_metadata uses "
                "'registrant_role'; rename to 'main_entity_role' (read as a "
                "back-compat alias, removed after one release)."
            )
        return pred_meta.get(_ROLE_KEY_DEPRECATED, default)
    return default


def _rewrite_endpoint_to_main_entity(
    entity: Any,
    coref_map: "dict[str, str] | None",
) -> tuple[Any, bool]:
    """Resolve one relationship endpoint's self-reference surface to the main entity.

    Lineage-preserving by construction: the rewrite is an **annotation, not
    a destructive replacement**. The resolved Entity keeps its ``evidence``
    (source document + sentence text + character offsets) verbatim and records
    the ORIGINAL self-reference surface in ``coreference_source`` so the
    provenance of the rewrite is auditable. Erasing the original surface is the
    rejected case.

    Returns ``(entity, False)`` unchanged when the surface is not a
    self-reference token (a real non-self-referent entity like ``Chase`` is not
    a ``coref_map`` key — the both-direction contract) or when it is already
    resolved (idempotent: a surface that equals the main entity is not a map key).
    """
    if entity is None:
        return entity, False
    surface = getattr(entity, "text", "") or ""
    resolved = resolve_coref_subject(surface, coref_map)
    if resolved == surface:
        return entity, False
    new_entity = replace(
        entity,
        text=resolved,
        normalized_text=resolved,
        # Preserve the first-seen original surface (an endpoint already carrying
        # a coreference_source from an emission-time resolver keeps it).
        coreference_source=(getattr(entity, "coreference_source", None) or surface),
    )
    return new_entity, True


def resolve_self_reference_endpoints(
    relationships: Sequence[Any],
    coref_map: "dict[str, str] | None",
    *,
    main_entity: Optional[str] = None,
    direction_metadata: "dict[str, dict[str, str]] | None" = None,
) -> list:
    """THE single shared self-reference→main-entity resolution + direction pass.

    (WRITE ONCE, ALL TIERS
    + ALL EMISSION SOURCES). Applied exactly once at the pipeline choke-point
    (the legacy ``run_pipeline`` funnel, DELETED 2026-09-07, right after
    ``extractor.extract()`` returns) — the ONE path every extractor's emitted
    relationships flow through. Because it runs at that convergence point, a
    relationship emitted by ANY source — the keyword ``RelationshipRule``, the
    v2 dep-matcher, the core ``SEMANTIC_FINGERPRINT`` path, the fan-out
    ``PAIRWISE_GLIREL`` emergent path, or the anchor heads — has its
    self-reference endpoints resolved to the main entity IN THE EMITTED GRAPH,
    not just re-credited at scoring time (the "Correction at the Wrong Layer"
    BLOCKER this sprint closes). No per-tier fork, no per-rule cherry-pick.

    Three things, in order, per relationship:

    1. **Self-reference resolution (Task 1).** Any subject/object whose surface
       is a ``bundle.protagonist.self_reference`` entry (a key in ``coref_map``,
       e.g. ``company`` / ``co`` / a bundle self-referent) is rewritten to the
       main entity (``coref_map`` value), lineage-preserving (see
       :func:`_rewrite_endpoint_to_main_entity`). A legitimate non-self-referent
       entity is not a map key and is left UNCHANGED (both-direction contract).
       Idempotent over endpoints an emission-time resolver already resolved.

    2. **Main-entity-direction enforcement.** When the bundle
       declares ``relationship_direction_metadata[predicate].main_entity_role``
       (``"subject"`` or ``"object"``; the deprecated ``registrant_role`` key is
       still read as a back-compat alias) and the main entity is exactly one of
       the two endpoints, the main entity is moved to its declared side
       (``is_subsidiary_of`` ⇒ ``object`` ⇒ ``the Company's subsidiary Red
       River`` becomes ``Red River is_subsidiary_of Johnson & Johnson``, not the
       inverted positional reading). Domain-agnostic: the role map comes from the
       bundle. Endpoints that do not involve the main entity are untouched (the
       metadata constrains only the main entity's position).

    3. **Self-loop drop.** After (1)+(2) an edge whose subject and object resolve
       to the SAME entity is degenerate (you cannot acquire / be a subsidiary of
       yourself) and is dropped — the same posture as the emission-time guards,
       centralized here so every source is covered.

    Reuses :func:`resolve_coref_subject` (the canonical resolver — guardrail #3,
    no second resolver). ``coref_map=None`` / empty makes step (1) a no-op;
    ``direction_metadata=None`` makes step (2) a no-op. Returns a NEW list
    (self-loops filtered); input relationships are not mutated in place — changed
    relationships are rebuilt via :func:`dataclasses.replace` so the originals'
    identity is preserved for any caller still holding a reference.
    """
    if not relationships:
        return list(relationships or [])

    resolved_main_entity = main_entity or infer_main_entity_from_coref_map(coref_map)
    main_entity_lower = resolved_main_entity.strip().lower() if resolved_main_entity else None
    dm = direction_metadata or {}

    out: list = []
    for rel in relationships:
        subj = getattr(rel, "subject", None)
        obj = getattr(rel, "object", None)
        if subj is None or obj is None:
            out.append(rel)
            continue

        new_subj, subj_changed = _rewrite_endpoint_to_main_entity(subj, coref_map)
        new_obj, obj_changed = _rewrite_endpoint_to_main_entity(obj, coref_map)

        # --- main-entity-role direction enforcement ---
        swapped_role: Optional[str] = None
        predicate = str(getattr(rel, "predicate", "") or "")
        role = get_main_entity_role(dm.get(predicate)) if dm else None
        if role and main_entity_lower:
            subj_is_main_entity = (
                (getattr(new_subj, "text", "") or "").strip().lower() == main_entity_lower
            )
            obj_is_main_entity = (
                (getattr(new_obj, "text", "") or "").strip().lower() == main_entity_lower
            )
            # Only act when EXACTLY ONE endpoint is the main entity — the metadata
            # says nothing about pairs that exclude the main entity, and a
            # both-main-entity edge is a self-loop handled below.
            if subj_is_main_entity != obj_is_main_entity:
                if role == "object" and subj_is_main_entity:
                    new_subj, new_obj = new_obj, new_subj
                    swapped_role = role
                elif role == "subject" and obj_is_main_entity:
                    new_subj, new_obj = new_obj, new_subj
                    swapped_role = role

        # --- Task 3 prerequisite: drop post-resolution self-loops ---
        st = (getattr(new_subj, "text", "") or "").strip().lower()
        ot = (getattr(new_obj, "text", "") or "").strip().lower()
        if st and st == ot:
            continue

        if subj_changed or obj_changed or swapped_role:
            md = dict(getattr(rel, "metadata", {}) or {})
            if subj_changed or obj_changed:
                md["coref_resolved"] = True
            if swapped_role:
                md["direction_enforced"] = swapped_role
            rel = replace(rel, subject=new_subj, object=new_obj, metadata=md)
        out.append(rel)

    return out


def normalize_coreference(text: str, company_name: str) -> str:
    """Normalize coreference tokens to company name for fair comparison.

    Used by: scoring engine, System B post-processing.
    Returns lowered, whitespace-normalized text — with coreference tokens
    replaced by the company name.
    """
    norm = re.sub(r"\s+", " ", text.lower().strip())
    if norm in ALL_COREFERENCE_TOKENS:
        return re.sub(r"\s+", " ", company_name.lower().strip())
    return norm
