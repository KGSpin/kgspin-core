"""Entity filters for the extraction pipeline.

Only ``is_garbage_entity`` has a caller (an application's ``/api/scores`` display filter, through ``native/core_contract.py``);
``looks_like_proper_noun``, ``is_proper_noun_by_ratio``, ``has_intrinsic_casing_evidence``, ``is_conceptual_noun``,
``the_phrase_self_ref_exempts_from_bundle``, ``is_ixbrl_camelcase_residue``, ``person_shape_verdict``,
``corp_morphology_keep``, ``structural_sieve_verdict`` and ``is_valid_entity_span`` had none in core, scripts or the
fleet and are deleted with their constants. ``_STOPWORD_ENTITIES`` (R15) and ``MONTH_NAMES`` (``calendar_words``)
move to the pack in the vocabulary-review readers set.
"""

from typing import Optional

# Conservative blocklist of single-token entities that are common English
# stopwords, verbs, adverbs, or prepositions. These appear as false positive
# entities in the emergent pipeline because there is no POS filter at the
# entity admission layer.
_STOPWORD_ENTITIES = frozenset({
    # Adverbs/conjunctions
    "however", "also", "additionally", "furthermore", "moreover",
    "therefore", "thus", "hence", "meanwhile", "nevertheless",
    "nonetheless", "accordingly", "consequently", "otherwise",
    "similarly", "specifically", "subsequently", "alternatively",
    # Pronouns/determiners
    "this", "that", "these", "those", "each", "every", "such",
    "both", "either", "neither", "other", "another", "several",
    "various", "certain", "some", "any", "all", "most", "many",
    "few", "much", "more", "less",
    # Common verbs/verb forms
    "indicate", "indicates", "indicated", "include", "includes",
    "included", "including", "see", "noted", "described",
    "provide", "provides", "provided", "require", "requires",
    "required", "related", "based", "following", "resulting",
    "involving", "regarding", "concerning", "representing",
    # Adjectives that leak as entities
    "smaller", "larger", "greater", "emerging", "existing",
    "remaining", "additional", "significant", "substantial",
    "primary", "principal", "general", "total", "other",
    "solely", "approximately", "primarily", "generally",
    # Prepositions/articles (shouldn't be entities)
    "the", "a", "an", "of", "in", "on", "at", "by", "for",
    "with", "to", "from", "into", "through", "during", "before",
    "after", "above", "below", "between", "under", "over",
})

# Conceptual nouns — single-word abstract common nouns that appear
# capitalized (sentence-start, table cells) but are NOT named entities.
#
# EVACUATED: this was a ~120-term finance/SEC/pharma gazetteer: "amortization",
# "goodwill", "impairment", "dividend", "divestiture", "indemnification",
# "drug", "drugs", "patent", "patents", "shares" … Which abstract nouns are
# noise is a property of the CORPUS, not of extraction: "drug" is noise in a
# 10-K and the subject matter in a clinical protocol.
#
# Core default is now EMPTY. The terms are supplied per-bundle via
# ``entity_constraints.conceptual_noun_blocklist``, whose merge site already
# exists (kg_orchestrator reads it and threads it in as ``extra_blocklist``;
# see ``is_conceptual_noun``). The merge was always "merged, not overridden"
# — this change removes core's half of that union, not the mechanism.


# Month names — generic date-reference noise across all domains.
#
# R12 single-source: the canonical
# 12 English month names. ``type_scorer._MONTHS`` (adds abbreviations),
# ``linguistic_preprocessor._TEMPORAL_WORDS`` (adds fiscal-period words) and
# ``resolution_engine``'s proper-noun skip set (adds weekday names) all
# compose from this base via union so the shared core can no longer drift.
# ``entity_filters`` is a dependency-free leaf module, so importing this
# constant elsewhere introduces no import cycle.
MONTH_NAMES = frozenset({
    "january", "february", "march", "april", "may", "june",
    "july", "august", "september", "october", "november", "december",
})
_MONTH_NAMES = MONTH_NAMES  # back-compat alias for the in-module garbage filter


def is_garbage_entity(
    text: str,
    *,
    extra_blocklist: Optional[frozenset] = None,
) -> bool:
    """Return True if text is a garbage entity that should be excluded.

    Conservative blocklist approach. Checks:
    1. Single-token stopwords/verbs/adverbs/prepositions
    2. Month names
    3. Mostly-uppercase entities > 30 chars (boilerplate header text)
    4. Optional caller-supplied blocklist (``extra_blocklist``) — the
       slot where bundles plug in domain-specific cruft (e.g., SEC
       cover-page form-field labels). Wave-A (2026-04-22) removed the
       hardcoded "10-K form field labels" set; SEC plugins now supply
       their own via this kwarg (or handle it at the preprocessor).

    Args:
        text: Entity text to check.
        extra_blocklist: Optional additional lowercased terms from
            bundle config. Matched case-insensitively.
    """
    stripped = text.strip()
    if not stripped:
        return True

    lower = stripped.lower()

    # Single-token stopword/verb check
    if " " not in stripped and lower in _STOPWORD_ENTITIES:
        return True

    # Month names (single-token)
    if " " not in stripped and lower in _MONTH_NAMES:
        return True

    # Mostly-uppercase and > 30 chars → boilerplate header text
    # (e.g., "ANNUAL REPORT PURSUANT TO SECTION 13 OR 15(d)")
    if len(stripped) > 30:
        alpha_chars = [c for c in stripped if c.isalpha()]
        if alpha_chars and sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars) > 0.8:
            return True

    # Bundle-supplied per-domain blocklist.
    if extra_blocklist is not None and lower in extra_blocklist:
        return True

    return False
