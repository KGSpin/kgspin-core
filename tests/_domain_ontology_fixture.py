"""The ontology kgspin-core used to hardcode, as a bundle would now declare it.

FLEET-ADR-088 Rule 1 · the wave-2
evacuation's *no-behaviour-change proof*.

What this is
------------
Every value in :data:`LEGACY_ONTOLOGY` is the **exact literal** kgspin-core
carried in ``src/`` before this sprint, moved to the place FLEET-ADR-088 says
it belongs: a consumer's bundle. Nothing here is new, tuned, or invented — the
docstring on each section names the file and constant it came out of, so the
claim "a bundle that supplies the evacuated config gets the pre-sprint
behaviour" is checkable line by line rather than taken on trust.

That makes this file two things at once:

1. **The suite's shared fixture.** Roughly 190 tests pinned core's finance
   defaults — not deliberately, but because those defaults WERE the behaviour.
   With core carrying no ontology, each of those tests needs a bundle that
   declares one, and it must be the same one or the test is measuring a
   different engine.
2. **The migration template for the fleet.** kgspin-blueprint's serving
   bundles need exactly this block under ``domain_ontology:`` to keep today's
   output. It is mirrored as YAML in the sprint folder
   (``domain-ontology-todays-values.yaml``) for that purpose.

Why a test-lane file may hold domain literals
----------------------------------------------
FLEET-ADR-088 Rule 1 binds ``src/`` — code and behaviour. The wave-1 gate says
the same thing about its own scope: "``tests/`` — behavioural tests
legitimately use real-world instance data". A fixture that stands in for a
consumer's bundle is playing the consumer's part; it would be useless if it
could not.
"""

from __future__ import annotations

from typing import Any, Dict

# ---------------------------------------------------------------------------
# The sections, each traced to the src/ constant it replaces.
# ---------------------------------------------------------------------------

#: ``slug_fan_out.py:1490,1522`` (object-coreference and deictic-fallback
#: main-entity injection) and ``_self_ref_emission.py:45-48``
#: (``_DEFAULT_MAIN_ENTITY_TYPE_PRIORS``). Both carried this exact dict.
MAIN_ENTITY_TYPE_PRIORS: Dict[str, float] = {"COMPANY": 0.8, "ORGANIZATION": 0.2}

#: ``type_scorer.py:517,529-533,545+`` — the targets the four wave-1 lexical
#: cue vocabularies voted for. The person ladder is verbatim, most-specific
#: first, as the ``for candidate in (...)`` tuple had it.
LEXICAL_CUE_TARGET_TYPES: Dict[str, Any] = {
    "country_names": "GEOPOLITICAL_ENTITY",
    "corporate_suffixes": "COMPANY",
    "given_names": ["CORPORATE_LEADER", "PERSON", "EXECUTIVE", "EMPLOYEE"],
}

#: The type-membership gates, one key per site:
#:   person_like        — ``slugs/merger.py:34,49`` surname condensation
#:   organization_like  — ``entity_filters.py:684`` ``ORG_LIKE_TYPES``
#:   actor              — ``h_module_agent.py:236-238`` ``_ACTOR_TYPES``
#:   honorific_anchor   — ``sieve_registry.py:570`` (was ``PERSON``)
#:   title_anchor       — ``sieve_registry.py:578,583`` (was EXECUTIVE|EMPLOYEE)
#:   fuzzy_snap         — ``resolution_engine.py:1323`` master-data snap gate
TYPE_FAMILIES: Dict[str, Any] = {
    "person_like": ["PERSON", "EXECUTIVE", "EMPLOYEE"],
    "organization_like": ["COMPANY", "ORG", "ORGANIZATION", "PUBLIC_COMPANY"],
    "actor": [
        "PERSON", "ORGANIZATION", "LOCATION", "PRODUCT",
        "COMPANY", "EXECUTIVE", "EMPLOYEE", "REGULATOR",
    ],
    "honorific_anchor": ["PERSON"],
    "title_anchor": ["EXECUTIVE", "EMPLOYEE"],
    "fuzzy_snap": ["ORGANIZATION", "COMPANY"],
}

#: ``automata_coalescence.py:523-527``. Note ``COMPANY`` appears as a PARENT
#: here while ``kg_orchestrator._PARENT_TYPES`` had it as a CHILD of
#: ORGANIZATION — two hardcoded ontologies in one engine, disagreeing. Carried
#: verbatim rather than reconciled: this fixture's job is byte-identity, and
#: fixing the disagreement is a bundle-authoring decision for the consumer.
SELECTIVITY_TYPES: Dict[str, Any] = {
    "leaf": [
        "BRANDED_PRODUCT", "EXECUTIVE", "OFFICE", "REGULATOR",
        "EMPLOYEE", "MARKET",
    ],
    "parent": ["PERSON", "ORGANIZATION", "LOCATION", "PRODUCT", "COMPANY"],
}

#: ``resolution_engine.py:1199-1242`` — ``_EXECUTIVE_DOMAIN_TYPES``,
#: ``_COMPANY_DOMAIN_TYPES``, their two hardcoded targets, and the
#: ``known_organizations`` arm the 2026-08-15 fleet review called "a generic
#: field wired into a domain-hardcoded consumer".
TYPE_PROMOTION: Dict[str, Any] = {
    "rules": [
        {
            "from": "PERSON",
            "to": "EXECUTIVE",
            "when_domain_type_in": [
                "executive", "boardmember", "founder", "employee",
            ],
        },
        {
            "from": "ORGANIZATION",
            "to": "COMPANY",
            "when_domain_type_in": ["company", "exchange"],
        },
    ],
    "known_organizations": {"from": "ORGANIZATION", "to": "COMPANY"},
}

#: ``kg_orchestrator.py:3738`` — ``family_map.setdefault("ORG", "COMPANY")``.
MAIN_ENTITY_DECLARATION_SUBTYPE: Dict[str, str] = {
    "family": "ORG",
    "subtype": "COMPANY",
}

#: ``_subtype_refinement.py:73-127`` — the Path-3 promotion target, the
#: corporate-form suffix regex, the government-style anti-promotion regex and
#: the eleven Rule-C context phrases, all verbatim.
SUBTYPE_REFINEMENT: Dict[str, Any] = {
    "target_subtype": "COMPANY",
    "surface_suffix_pattern": (
        r"\b("
        r"Inc\.?|Incorporated|"
        r"Corp\.?|Corporation|"
        r"LLC|L\.L\.C\.|"
        r"Ltd\.?|Limited|"
        r"Co\.?|Company|"
        r"Holdings|Group|"
        r"plc|P\.L\.C\.|"
        r"S\.A\.|GmbH|AG|N\.V\."
        r")\s*$"
    ),
    "anti_promotion_pattern": (
        r"\b("
        r"Internal|"
        r"Department|"
        r"Bureau|"
        r"Commission|"
        r"Administration|"
        r"Service|"
        r"Office|"
        r"Agency|"
        r"Authority|"
        r"Council"
        r")\b"
    ),
    "context_keywords": [
        "operates in",
        "subsidiaries",
        "competitors",
        "subsidiaries held",
        "principal subsidiaries",
        "our subsidiary",
        "wholly-owned subsidiary",
        "competes with",
        "acquired by",
        "divested",
        "joint venture with",
    ],
}

#: ``offers_rule.py:37-39`` — the three module constants. The four-verb
#: ``_FALLBACK_TRIGGERS`` is deliberately NOT reproduced: it fired only for
#: bundles that did not declare the predicate, and a bundle declaring the rule
#: declares its triggers through ``relationships.<REL>.anchors`` like every other
#: predicate. Reproducing it here would re-create the defect in fixture form.
OFFERS_RULE: Dict[str, str] = {
    "predicate": "offers",
    "subject_type": "COMPANY",
    "object_type": "COMMERCIAL_OFFERING",
}

#: ``discovery_rapid_patterns.py:433-434,462,651-652,666,676`` — the two
#: structural sieves' role type sets, the type each stamps on its emitted end,
#: and the peer sieve's section headings.
SIEVE_ROLE_TYPES: Dict[str, Any] = {
    "signature_block": {
        "source_types": ["PERSON", "CORPORATE_LEADER", "EXECUTIVE"],
        "target_types": ["COMPANY", "ORGANIZATION", "ORG"],
        "subject_type": "PERSON",
    },
    "prose_peer": {
        "source_types": ["COMPANY", "ORGANIZATION", "ORG"],
        "target_types": ["COMPANY", "ORGANIZATION", "ORG"],
        "object_type": "ORGANIZATION",
        "section_keywords": ["Competition", "Competitors"],
    },
}

#: ``type_scorer.py:758,784,940-941`` — the three signature tiers whose target
#: type was hardcoded while every other tier read its target as a bundle key.
TYPE_SIGNATURE_TARGETS: Dict[str, str] = {
    "trademark_markers": "BRANDED_PRODUCT",
    "regulator_acronyms": "REGULATOR",
    "proper_noun_shape": "BRANDED_PRODUCT",
}

#: ``h_module/resolver.py:54-57`` — ``_COMPANY_NAME_PATTERNS``, verbatim.
MAIN_ENTITY_HEADER_PATTERNS = [
    r"^([A-Z][A-Z\s&,\.]+(?:INC|CORP|LLC|LTD|CO)\.?)\s*\n",
]

#: ``stitcher.py:232-245`` (``_ROLE_KEYWORDS``, a class-level gazetteer the
#: wave-1 module-level scanner could not see) plus ``stitcher.py:326-366``'s
#: literal ``('ORGANIZATION', 'COMPANY')`` company-scope gate.
COMMON_NOUN_ROLES: Dict[str, Any] = {
    "keywords": [
        "chairman", "chairwoman", "chair",
        "ceo", "cfo", "cto", "coo",
        "president", "auditor",
        "principal executive officer",
        "chief executive officer",
        "chief financial officer",
        "chief operating officer",
        "chief technology officer",
        "senior vice president",
        "executive vice president",
        "vice president",
    ],
    "scope_types": ["ORGANIZATION", "COMPANY"],
}

#: ``agents/pattern_compiler.py:755-780`` — the twenty default negative
#: TRAINING sentences, ten per pattern type. FLEET-ADR-088 Rule 1 names this
#: site by category: "Behavior-bearing 'examples' (default negative-training
#: sentences, fallback rubrics, priors) are NOT documentation and are
#: violations." They compile into the negative pole of every under-supplied
#: fingerprint, so byte-identity requires them verbatim.
PATTERN_NEGATIVES: Dict[str, Any] = {
    "relationship": [
        "The company reported quarterly earnings.",
        "Revenue increased by 15% year over year.",
        "The product launched in North America.",
        "Customers have been satisfied with the service.",
        "The office is located in California.",
        "Employment levels remained stable.",
        "The stock price fluctuated throughout the day.",
        "Market conditions continue to evolve.",
        "The technology sector showed growth.",
        "Investors expressed confidence in the market.",
    ],
    "entity": [
        "Revenue increased by 15%.",
        "The market showed signs of recovery.",
        "Growth was driven by strong demand.",
        "Fiscal year 2023 ended on December 31.",
        "The announcement was made yesterday.",
        "Operations continued without interruption.",
        "Performance exceeded expectations.",
        "The strategy proved successful.",
        "Results were in line with guidance.",
        "The transition progressed smoothly.",
    ],
}

#: ``spacy_aligner.py:90-97`` — ``_SPACY_TYPE_RUBRIC_DEFAULT``. Carried on the
#: bundle's own ``spacy_type_rubric`` field (which already existed; only the
#: in-code fallback was removed), so it is exported separately rather than as a
#: ``domain_ontology`` section.
SPACY_TYPE_RUBRIC: Dict[str, Dict[str, float]] = {
    "PERSON":  {"PERSON": 0.6, "EXECUTIVE": 0.3},
    "ORG":     {"COMPANY": 0.3, "BRANDED_PRODUCT": 0.3, "REGULATOR": 0.15},
    "GPE":     {"MARKET": 0.7, "COMPANY": 0.1},
    "LOC":     {"MARKET": 0.7},
    "PRODUCT": {"BRANDED_PRODUCT": 0.8},
    "FAC":     {"MARKET": 0.5, "COMPANY": 0.2},
    "NORP":    {"MARKET": 0.5, "COMPANY": 0.2},
}

#: ``kg_orchestrator.py:354-360`` — ``_PARENT_TYPES``, the three-ontology
#: fallback hierarchy. Carried on ``entity_parent_types`` (an existing bundle
#: field whose in-code fallback was removed), so also exported separately.
ENTITY_PARENT_TYPES: Dict[str, str] = {
    "EXECUTIVE": "PERSON", "EMPLOYEE": "PERSON",
    "COMPANY": "ORGANIZATION", "REGULATOR": "ORGANIZATION",
    "PHYSICIAN": "PERSON", "PATIENT": "PERSON", "NURSE": "PERSON",
    "HOSPITAL": "ORGANIZATION",
    "CONDITION": "CONCEPT", "MEDICATION": "PRODUCT",
    "PROCEDURE": "EVENT", "ANATOMY": "CONCEPT",
    "RESEARCHER": "PERSON", "AUTHOR": "PERSON",
    "UNIVERSITY": "ORGANIZATION", "RESEARCH_INSTITUTION": "ORGANIZATION",
    "PUBLICATION": "PRODUCT", "METHODOLOGY": "PRODUCT",
    "DATASET": "PRODUCT",
}

#: ``entity_filters.py:696`` — ``_CORP_SUFFIX_KEEP``. Carried under
#: ``entity_constraints`` (the existing carriage for sieve config).
CORP_SUFFIX_KEEP_PATTERN = (
    r"\b(Inc|LLC|L\.?L\.?C|PLC|Corp|Co|Ltd|L\.?P|N\.?A|GmbH|Oy|AG|NV|AB|"
    r"Holdings|Bancorp|Bank|Pharmaceuticals?|Securities|Capital|Partners|"
    r"Association|Company)\b\.?$"
)


# ---------------------------------------------------------------------------
# The assembled block
# ---------------------------------------------------------------------------

LEGACY_ONTOLOGY: Dict[str, Any] = {
    "main_entity_type_priors": MAIN_ENTITY_TYPE_PRIORS,
    "lexical_cue_target_types": LEXICAL_CUE_TARGET_TYPES,
    "type_families": TYPE_FAMILIES,
    "selectivity_types": SELECTIVITY_TYPES,
    "type_promotion": TYPE_PROMOTION,
    "main_entity_declaration_subtype": MAIN_ENTITY_DECLARATION_SUBTYPE,
    "subtype_refinement": SUBTYPE_REFINEMENT,
    "offers_rule": OFFERS_RULE,
    "sieve_role_types": SIEVE_ROLE_TYPES,
    "type_signature_targets": TYPE_SIGNATURE_TARGETS,
    "main_entity_header_patterns": MAIN_ENTITY_HEADER_PATTERNS,
    "common_noun_roles": COMMON_NOUN_ROLES,
    "pattern_negatives": PATTERN_NEGATIVES,
}


def with_legacy_ontology(patterns: Dict[str, Any]) -> Dict[str, Any]:
    """Give a test's bundle-YAML dict the ontology core used to supply.

    Merges rather than replaces, so a fixture that declares its own section
    keeps it — the point is to stop a pre-ADR-088 YAML failing for a reason
    that has nothing to do with what its test is about, not to overwrite
    deliberate configuration.
    """
    import copy

    ontology = patterns.setdefault("domain_ontology", {})
    for name, value in LEGACY_ONTOLOGY.items():
        ontology.setdefault(name, copy.deepcopy(value))
    return patterns


def compiler_for(patterns: Dict[str, Any], **kwargs: Any) -> Any:
    """A ``PatternCompilerAgent`` wired the way ``cli.commands.cmd_compile`` wires it.

    The negative TRAINING sentences a fingerprint is compiled against come from
    the bundle now (FLEET-ADR-088 Rule 1 names default negatives as behaviour,
    not documentation). Every test that compiles a bundle must construct the
    agent the same way the serving entrypoint does, or it is testing a
    different compiler.
    """
    from kgspin_core.agents.pattern_compiler import PatternCompilerAgent

    return PatternCompilerAgent(
        default_negatives=(patterns.get("domain_ontology") or {}).get(
            "pattern_negatives"
        )
        or {},
        **kwargs,
    )


def legacy_ontology() -> Dict[str, Any]:
    """A fresh deep-ish copy, so a mutating test cannot poison its neighbours.

    The shared-mutable-default hazard is not hypothetical here: the 2026-08-15
    fleet review filed exactly that shape against ``post_process.py:317`` in
    the same pass that filed this sprint's scope.
    """
    import copy

    return copy.deepcopy(LEGACY_ONTOLOGY)


__all__ = [
    "COMMON_NOUN_ROLES",
    "compiler_for",
    "with_legacy_ontology",
    "CORP_SUFFIX_KEEP_PATTERN",
    "ENTITY_PARENT_TYPES",
    "LEGACY_ONTOLOGY",
    "LEXICAL_CUE_TARGET_TYPES",
    "MAIN_ENTITY_DECLARATION_SUBTYPE",
    "MAIN_ENTITY_HEADER_PATTERNS",
    "MAIN_ENTITY_TYPE_PRIORS",
    "OFFERS_RULE",
    "PATTERN_NEGATIVES",
    "SELECTIVITY_TYPES",
    "SIEVE_ROLE_TYPES",
    "SPACY_TYPE_RUBRIC",
    "SUBTYPE_REFINEMENT",
    "TYPE_FAMILIES",
    "TYPE_PROMOTION",
    "TYPE_SIGNATURE_TARGETS",
    "legacy_ontology",
]
