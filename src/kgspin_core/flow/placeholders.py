"""The placeholder contract -- ONE grammar, THREE memberships, asymmetric rule.

Authority: ``placeholder-contract-v1.yaml`` (the v6.3 design set), restated by
MODEL s5: "the placeholder vocabulary is declared once and validated --
undeclared placeholder = compile failure".

    extraction  may use EXTRACTION and SHARED only.
    evaluation  may use ANY region.
    (Rule F4.)

The evaluation region is listed here even though evaluation prompts live in another
repo.  Not for completeness: a pipeline template that reaches for ``{rubric}``
should be told it grabbed an EVALUATION slot, which is a region violation with a
rule behind it, and not merely that the name is undeclared.  The difference is
the whole content of the asymmetric rule.

STATUS NOTE.  ``placeholder-contract-v1.yaml`` carries a self-contradictory
header -- line 1 says "RATIFIED v1 -- the single authority the
validators check", ``status:`` two lines later says "DRAFT -- staged, wired to
nothing".  MODEL s5 resolves it in favour of ratified ("The ratified placeholder
vocabulary is placeholder-contract-v1.yaml ... the artifact validators check"),
which is the reading implemented here.  Divergence ledger D-8.
"""

from __future__ import annotations

import re
from typing import Mapping, Tuple

__all__ = [
    "SLOT_DOCS",
    "SLOT_TYPES",
    "EXPERIMENT_ONLY_SLOTS",
    "EXPERIMENT_FLOW_DIR",
    "is_experiment_flow_path",
    "UNTRUSTED_SLOTS",
    "REGIONS",
    "EXTRACTION",
    "EVALUATION",
    "SHARED",
    "PLACEHOLDERS",
    "PLACEHOLDER_RE",
    "extract_placeholders",
    "region_of",
    "regions_visible_to",
]

EXTRACTION = "extraction"
EVALUATION = "evaluation"
SHARED = "shared"

#: A template DECLARES one of these as its ``region:``.  ``shared`` is a
#: membership for PLACEHOLDERS, not a region a template may declare -- a
#: template that used only shared slots is still an extraction or an evaluation
#: template, and the contract names only those two owners.
REGIONS: Tuple[str, ...] = (EXTRACTION, EVALUATION)

#: "{name} -- a bare lower_snake identifier in single braces."  ``{}``, ``{0}``
#: and ``{a.b}`` are NOT placeholders: "Counting those would manufacture
#: contract gaps."  Single-letter slots (``{i}``, ``{n}``) are declared by the
#: extraction region, so the pattern admits a bare letter.
PLACEHOLDER_RE = re.compile(r"\{([a-z][a-z0-9]*(?:_[a-z0-9]+)*)\}")

_EXTRACTION_SLOTS = {
    "persona_prompt": "The persona the model is asked to adopt.",
    "n": "Count slot.",
    "i": "Index slot.",
    "domain_field_definitions": "Compiler-enumerated definitions of the domain's fields.",
    "domain_schema": "The domain's schema, enumerated by the compiler.",
    "domain_pre_prompt": "Domain guardrail slot, before the payload.  Never inline.",
    "domain_post_prompt": "Domain guardrail slot, after the payload.  Never inline.",
    # The per-call payload of an
    # extraction prompt, so the whole layout is the template's, not the engine's
    # (the amendment the agentic_bindings module docstring anticipated).
    "chunk_text": "The text of the chunk being read.  Untrusted content.",
    "chunk_id": "Identifier of the chunk being read.",
    "entity_map": "The (name, type) pairs found so far, as JSON.",
    # The pre_module layout names who
    # kept the entity map (the model, or the engine from prior extractions).
    "entity_map_source": "Who maintained the entity map so far, in the template's words.",
    # The schema-repair attempt names
    # the top-level output keys the model's previous reply did not carry.
    "missing_output_keys": "The top-level output keys a model's previous reply did not carry (schema repair).",
    # Two extraction slots
    # that are admitted ONLY in a flow file under a ``flows/experiments/`` directory, and only
    # when the run carries a ledgered firewall record. See EXPERIMENT_ONLY_SLOTS.
    "gold_examples_block": "Worked examples drawn from gold facts of the dev partition (experiment flows only; "
                           "firewall-checked against the frame and the holdout).",
    "prior_extraction_block": "A prior extraction's triples with their located evidence, for a corrector pass "
                              "(experiment flows only).  Untrusted content.",
}

_SHARED_SLOTS = {
    "predicate_roster": "The roster of predicates offered to the model.",
    "relationship_class_roster": "Declared relationship-pattern names, as classes.",
    "relationship_patterns_block": "Each relationship with up to two positive examples.",
    "entity_type_roster": "The domain's entity types, as a roster.",
    "type_definition": "One declared type's domain-local semantic definition.",
    "domain_schema_yaml": "The domain schema rendered as YAML.",
    "main_entity": "The document's protagonist entity.",
    "domain_name": "The domain's name.",
    # The shared block renderers
    # (kgspin_core.prompting.blocks).  ONE rendering per block, whichever task.
    "type_definitions_block": "Each entity type with its definition, one line each.",
    "relationship_definitions_block": "Each relationship with its type signature and definition, one line each.",
    "examples_block": "The bundle's declared positive / negative examples.",
    "self_reference_block": "The declared self-reference tokens, quoted.",
    "self_reference_type": "The entity_type a self-reference member is emitted under.",
    "output_schema": "The JSON shape the reply must follow, for the task and toggles in force.",
    # The bundle's declared anchor / cue vocabulary,
    # split so a template can show the words without the numbers (M2) or with them (M1).
    "anchor_block": "Each type's and relationship's declared anchor, keyword and cue tokens, without "
                    "weights or thresholds, one line each.",
    "threshold_block": "The numeric thresholds the artifact declares (confidence floors, signal strength, "
                       "cue threshold and cue weights), one line each.",
}

_EVALUATION_SLOTS = {
    "judged_batch": "The rendered rows this call must adjudicate.",
    "batch_id": "Identifier of this batch.",
    "batch_footnotes": "Appendix explaining markers used in the batch body.",
    "output_path": "Where the judge is told to write its verdicts.",
    "rubric": "The rubric the judge applies.",
    "verdict_vocabulary": "The verdict tokens the judge must choose from.",
    "bundle_state": "The bundle's current state, as the judge's subject.",
    "gold_fact": "The gold fact a candidate is compared against.",
    "false_positives": "The FP set under review in a precision pass.",
    "max_mutations": "Cap on proposals the judge may return.",
    "evidence": "The evidence sentence/span supporting a claim.",
    "subject": "Triple subject.",
    "predicate": "Triple predicate.",
    "object": "Triple object.",
    "unit_id": "Identifier of the single row under judgement.",
    "surface_canonical": "The canonical surface form of a candidate.",
    "counterpart": "The other endpoint in a pairwise judgement.",
    "cluster": "The cluster a row belongs to.",
    "context": "Surrounding text given for disambiguation.",
    "entity_block": "Rendered entity candidates.",
    "rel_block": "Rendered relationship candidates.",
    "max_entities": "Cap on entities to return.",
    "max_relationships": "Cap on relationships to return.",
    "diversity_instruction": "Steering text asking for varied proposals.",
    "batch_size": "How many items are in this batch.",
    "pool_size": "How many rows are in the pool the batch is drawn from.",
    "registry_version": "Version of the reason-code registry in force.",
    "entity_count": "How many entities are shown.",
    "relationship_count": "How many relationships are shown.",
    "entity_truncation_notice": "Notice shown when the entity list is capped.",
    "relationship_truncation_notice": "Notice shown when the edge list is capped.",
    # The grader region's remaining slots.
    "passage": "The passage a candidate is graded against.  Untrusted content.",
    "step_budget": "The declared cap on reasoning steps for one verdict.",
    # The prospect task's relation seed, its date
    # window, the target corpus and the surrounding-domain hint.
    "subject_type": "The declared entity type of the triple subject.",
    "object_type": "The declared entity type of the triple object.",
    "seed_evidence": "The sentence a relation seed was extracted from.  Untrusted content.",
    "window_start": "First date (ISO) of a relation seed's date window.",
    "window_end": "Last date (ISO) of a relation seed's date window.",
    "target_corpus": "The name of the corpus a search is written for, from its genre record.",
    "target_corpus_description": "The description of that corpus, from its genre record.",
    "target_domain_block": "The target domain's entity types and relationships, one line each.",
    "max_queries": "Cap on the search queries to return.",
}

#: What each slot's VALUE is ("every slot
#: is declared, typed and documented").  ``text`` is one line, ``block`` is
#: multi-line rendered text, ``int`` a count, ``json`` a JSON document.
TEXT, BLOCK, INT, JSON = "text", "block", "int", "json"
_TYPE_OF = {
    INT: {"n", "i", "max_mutations", "max_entities", "max_relationships", "batch_size",
          "pool_size", "entity_count", "relationship_count", "step_budget", "max_queries"},
    JSON: {"domain_schema", "entity_map", "output_schema"},
    BLOCK: {"domain_field_definitions", "domain_schema_yaml", "relationship_patterns_block",
            "chunk_text", "type_definitions_block", "relationship_definitions_block",
            "examples_block", "judged_batch", "batch_footnotes", "rubric", "verdict_vocabulary",
            "bundle_state", "false_positives", "context", "entity_block", "rel_block", "passage",
            "domain_pre_prompt", "domain_post_prompt", "seed_evidence", "target_domain_block",
            "gold_examples_block", "prior_extraction_block", "anchor_block", "threshold_block"},
}

#: Slots whose value is CONTENT FROM OUTSIDE (a document, a passage, a model's
#: own earlier output), never instruction.  The renderer wraps these in the
#: template's trust-boundary delimiters when ``trust_boundary`` is on.
UNTRUSTED_SLOTS = frozenset({"chunk_text", "passage", "entity_map", "context", "seed_evidence",
                             "prior_extraction_block"})

#: These extraction
#: slots carry gold-derived content or a prior model output, which the asymmetric rule exists
#: to keep out of a production extraction prompt.  They are admitted ONLY in a flow file that
#: sits under a ``flows/experiments/`` directory (:func:`is_experiment_flow_path`); a package
#: template or any other flow naming one is refused at compile/load, exactly as the F4 rule
#: refuses an evaluation slot.  At run time the agentic step additionally refuses to render
#: one unless the run carries a firewall record (``agentic_bindings.EXPERIMENT_SLOTS``).
EXPERIMENT_ONLY_SLOTS = frozenset({"gold_examples_block", "prior_extraction_block"})

#: The consecutive path components a flow file must sit under to name an experiment-only slot.
EXPERIMENT_FLOW_DIR: Tuple[str, str] = ("flows", "experiments")


def is_experiment_flow_path(path) -> bool:
    """True when ``path`` lies under a ``flows/experiments/`` directory (any depth below it)."""
    if path is None:
        return False
    from pathlib import PurePath
    parts = PurePath(str(path)).parts[:-1]
    return any(parts[i:i + 2] == EXPERIMENT_FLOW_DIR for i in range(len(parts) - 1))


def _build() -> Mapping[str, str]:
    table: dict = {}
    for membership, slots in (
        (EXTRACTION, _EXTRACTION_SLOTS),
        (SHARED, _SHARED_SLOTS),
        (EVALUATION, _EVALUATION_SLOTS),
    ):
        for name in slots:
            if name in table:
                raise ValueError(
                    f"placeholder {name!r} declared in two regions -- "
                    f"'Every placeholder is declared here exactly once'"
                )
            table[name] = membership
    return table


#: placeholder name -> membership.
PLACEHOLDERS: Mapping[str, str] = _build()


def _types() -> Mapping[str, str]:
    table = {name: TEXT for name in PLACEHOLDERS}
    for kind, names in _TYPE_OF.items():
        for name in names:
            if name not in PLACEHOLDERS:
                raise ValueError(f"slot {name!r} is typed {kind!r} but declared in no region")
            table[name] = kind
    return table


#: placeholder name -> value type (text / block / int / json).
SLOT_TYPES: Mapping[str, str] = _types()

#: placeholder name -> its one-line documentation.
SLOT_DOCS: Mapping[str, str] = {**_EXTRACTION_SLOTS, **_SHARED_SLOTS, **_EVALUATION_SLOTS}

if not UNTRUSTED_SLOTS <= set(PLACEHOLDERS):  # pragma: no cover
    raise ValueError(f"untrusted slot(s) declared in no region: {sorted(UNTRUSTED_SLOTS - set(PLACEHOLDERS))}")


def region_of(name: str) -> str:
    return PLACEHOLDERS[name]


def regions_visible_to(template_region: str) -> frozenset:
    """Which memberships a template of this region may draw on (the F4 rule)."""
    if template_region == EXTRACTION:
        return frozenset({EXTRACTION, SHARED})
    if template_region == EVALUATION:
        return frozenset({EXTRACTION, SHARED, EVALUATION})
    raise ValueError(
        f"unknown template region {template_region!r}; a template declares one "
        f"of {list(REGIONS)} ('shared' is a membership for placeholders, not a "
        f"region a template may declare)"
    )


def extract_placeholders(text: str) -> Tuple[str, ...]:
    """Placeholders used by a template, in first-appearance order."""
    seen: dict = {}
    for match in PLACEHOLDER_RE.finditer(text):
        seen.setdefault(match.group(1), None)
    return tuple(seen)
