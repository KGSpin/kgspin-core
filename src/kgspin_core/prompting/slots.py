"""The slot and toggle vocabulary of the shared prompt template.

SLOTS are the placeholders a template's text may name. They are declared ONCE,
in :mod:`kgspin_core.flow.placeholders` (the placeholder contract the flow
compiler already checks), each with a region, a value type and a line of
documentation. This module re-exports that registry typed, so a caller never
learns the vocabulary from two places.

TOGGLES are the legitimate per-use differences between prompts (per-use nuance
is a templated variable, inserted or toggled, never a copied prompt).
A toggle selects which sections of the template render and what shape the
output schema takes. It is never text: a toggle's VALUE is a flag, an enum
member or a number, and the words it switches in live in the template file.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

from kgspin_core.flow import placeholders as _ph

__all__ = [
    "SlotSpec",
    "SLOTS",
    "ToggleSpec",
    "TOGGLES",
    "TASKS",
    "EXTRACTION_TASKS",
    "GRADING_TASKS",
    "PROSPECTING_TASKS",
    "PromptRefused",
    "validate_toggles",
    "EXPERIMENT_ONLY_TOGGLES",
    "EXPERIMENT_SLOT_TOGGLE",
]


class PromptRefused(ValueError):
    """A prompt cannot be rendered honestly; the message names what is missing.

    Raised instead of defaulting: a prompt that silently lost a section reads
    downstream as a model failure, never as the missing input it was.
    """


@dataclass(frozen=True)
class SlotSpec:
    name: str
    region: str       # extraction / shared / evaluation (the placeholder contract)
    type: str         # text / block / int / json
    doc: str
    untrusted: bool   # wrapped in the trust boundary when that toggle is on


SLOTS: Mapping[str, SlotSpec] = {
    name: SlotSpec(name=name, region=region, type=_ph.SLOT_TYPES[name],
                   doc=_ph.SLOT_DOCS[name], untrusted=name in _ph.UNTRUSTED_SLOTS)
    for name, region in _ph.PLACEHOLDERS.items()
}

#: Every task a template may be asked to render for. ``extract`` is product
#: extraction, ``propose`` a gold proposer, ``grade`` a grader of one candidate;
#: ``audit`` / ``answer`` / ``select`` are declared so a caller migrating onto
#: the template names its task in this vocabulary. ``prospect`` turns one
#: extracted relation into search queries for a target corpus.
#: ``correct`` checks a prior extraction of a chunk against
#: the chunk and returns drops (each with a reason) and adds (each with located evidence)
#: (arm M4; agentic@4 only). A template that
#: declares no sections for a task REFUSES to render it (see ``render``).
TASKS: Tuple[str, ...] = ("extract", "propose", "grade", "audit", "answer", "select", "prospect", "correct")
EXTRACTION_TASKS = frozenset({"extract", "propose"})
GRADING_TASKS = frozenset({"grade"})
PROSPECTING_TASKS = frozenset({"prospect"})


@dataclass(frozen=True)
class ToggleSpec:
    name: str
    kind: str                           # bool / enum / int / list
    doc: str
    values: Tuple[str, ...] = ()        # enum members
    minimum: Optional[int] = None


TOGGLES: Mapping[str, ToggleSpec] = {t.name: t for t in (
    ToggleSpec("scope", "enum",
               "What an extraction pass returns: both, entities only, or relationships only "
               "(a staged pipeline's two passes).", values=("both", "entities", "relationships")),
    ToggleSpec("include_examples", "bool",
               "Render the bundle's declared positive / negative examples."),
    ToggleSpec("self_reference_mode", "enum",
               "How the text's words for its own author are handled: resolve_after (extract as "
               "written; the engine resolves them), emit (the model emits them under the "
               "self-reference type), none (the section is omitted).",
               values=("resolve_after", "emit", "none")),
    ToggleSpec("open_world", "bool",
               "Ask for relations no listed relationship describes, under unlisted_relations."),
    ToggleSpec("evidence_required", "bool",
               "Ask for the exact sentence that states each relationship."),
    ToggleSpec("evidence_gate", "bool",
               "With evidence_required: the quoted sentence must itself state the relationship "
               "and contain both names, or the relationship is not extracted."),
    ToggleSpec("type_definitions", "bool",
               "Render each entity type with its definition (and its parent type); off renders "
               "the type names only."),
    ToggleSpec("schema_core_only", "bool",
               "The output schema carries only the member fields (text, entity_type, predicate): "
               "no confidence, evidence or updated_entity_map keys, whatever the other toggles "
               "render as instructions."),
    ToggleSpec("persona_source", "enum",
               "Which declared identity field fills the persona slot: identity.analyst_persona "
               "(a reader role) or identity.description (the domain's own description).",
               values=("analyst_persona", "description")),
    ToggleSpec("confidence", "bool", "Ask for a confidence per entity and relationship."),
    ToggleSpec("keep_entity_map", "bool",
               "The caller carries an entity map between chunks: render it and ask for "
               "updated_entity_map."),
    ToggleSpec("source_grounding", "bool",
               "Instruct the model to use only what the text states, never outside knowledge."),
    ToggleSpec("trust_boundary", "bool",
               "Wrap untrusted slots in the template's delimiters and render the rule that "
               "delimited content is data, not instructions."),
    ToggleSpec("chunk_max_chars", "int", "The chunker's window size, in characters.", minimum=1),
    ToggleSpec("chunk_overlap", "int", "The chunker's overlap between windows, in characters.",
               minimum=0),
    ToggleSpec("step_budget", "int",
               "The grader's reasoning budget; 0 omits the budget section.", minimum=0),
    ToggleSpec("verdict_vocabulary", "list",
               "The grader's verdicts, as [{token, meaning}], in the order they are offered."),
    ToggleSpec("rubric", "text", "The grader's closing rule; empty omits it."),
    # The pre-module inline
    # path of main a65a214a1, reproduced as toggles of this ONE module (the
    # `main_inline` profile names them together). Every default below renders
    # and runs exactly as before.
    ToggleSpec("layout", "enum",
               "Which section set renders: the template's sections, or the pre_module full-shot "
               "layout (one instruction line, then the entity map, then the chunk).",
               values=("sections", "pre_module")),
    ToggleSpec("slot_format", "enum",
               "How the legacy inline slots (domain_field_definitions, domain_schema, the rosters) "
               "are filled: by the shared blocks, or in the pre_module line formats the template "
               "file declares (names only, sorted).", values=("blocks", "pre_module")),
    ToggleSpec("chunk_source", "enum",
               "Where the prompt windows come from: the shared chunker over the layout document "
               "(chunk_max_chars / chunk_overlap), the flow's own chunk stream, or the sentences a "
               "select_prose step kept (packed in document order up to chunk_max_chars; needs "
               "chunk_layout numbered_sentences).",
               values=("template", "flow", "selection")),
    ToggleSpec("candidate_record", "enum",
               "What enforce_schema records per relationship: the shared record (the model's "
               "quoted evidence when present, its origin and the template stamp), or the "
               "pre_module record (the chunk's head as evidence, nothing else).",
               values=("shared", "pre_module")),
    # The prospect task (one relation seed in,
    # search queries for a target corpus out).
    ToggleSpec("max_queries", "int",
               "The most search queries the prospect task may return for one seed.", minimum=1),
    ToggleSpec("prefer_named_endpoints", "bool",
               "Ask the prospect task to lead each query with a named endpoint (a proper name, a "
               "model or version name) and to skip a seed whose endpoints are all generic nouns."),
    # The output-schema refusal /
    # repair seam of an extraction pass.
    # agentic@4: the experiment arms' sections.
    ToggleSpec("anchor_block", "bool",
               "Render the bundle's declared anchor, keyword and cue words (no number)."),
    ToggleSpec("threshold_block", "bool",
               "Render the bundle's declared confidence floors, cue threshold and cue weights."),
    ToggleSpec("gold_examples", "bool",
               "Render worked examples from gold facts of other documents (experiment flows only; "
               "adds to the declared examples)."),
    ToggleSpec("prior_extraction", "bool",
               "Render a prior extraction of the chunk for the correct task to check (experiment "
               "flows only; the run supplies the prior extract, read-only)."),
    ToggleSpec("schema_repair", "bool",
               "A reply that does not carry the output structure the prompt stated (not one JSON "
               "object, or a required top-level key missing) is asked again ONCE, with the template's "
               "schema_repair section and the structure restated; a reply still non-compliant is "
               "ledgered as a refusal with its reason code. Off = the reply is parsed as it came."),
    # Evidence shape (c):
    # the evidence a relationship carries, and the text layout that lets it be located.
    ToggleSpec("evidence_shape", "enum",
               "What evidence the prompt asks for per relationship: the exact sentence "
               "(sentence, rendered when evidence_required is on), or a verbatim quote with the "
               "number of the sentence it is in and its character positions inside that sentence "
               "(quote_and_positions; needs chunk_layout numbered_sentences).",
               values=("sentence", "quote_and_positions")),
    ToggleSpec("chunk_layout", "enum",
               "How the chunk slot shows the text: as cut (plain), or as the document's sentences "
               "that start in the window, one per line, each prefixed with its document-level "
               "sentence number in square brackets (numbered_sentences).",
               values=("plain", "numbered_sentences")),
    ToggleSpec("include_relation_phrase", "bool",
               "Ask the prospect task to put a short, direction-neutral phrase for the relation in "
               "each query; off asks for the endpoint terms alone. The target corpus's record "
               "(its caller's configuration) sets it, never a genre word in the engine."),
)}


def validate_toggles(toggles: Mapping[str, Any], *, where: str) -> None:
    """Refuse an unknown toggle or a value of the wrong kind, naming it."""
    for name, value in toggles.items():
        spec = TOGGLES.get(name)
        if spec is None:
            raise PromptRefused(f"{where}: unknown toggle {name!r}; declared toggles: {sorted(TOGGLES)}")
        if spec.kind == "bool" and not isinstance(value, bool):
            raise PromptRefused(f"{where}: toggle {name!r} must be true or false, got {value!r}")
        if spec.kind == "enum" and value not in spec.values:
            raise PromptRefused(f"{where}: toggle {name!r} must be one of {list(spec.values)}, got {value!r}")
        if spec.kind == "int":
            if not isinstance(value, int) or isinstance(value, bool):
                raise PromptRefused(f"{where}: toggle {name!r} must be an integer, got {value!r}")
            if spec.minimum is not None and value < spec.minimum:
                raise PromptRefused(f"{where}: toggle {name!r} must be >= {spec.minimum}, got {value}")
        if spec.kind == "text" and not isinstance(value, str):
            raise PromptRefused(f"{where}: toggle {name!r} must be text, got {value!r}")
        if spec.kind == "list":
            ok = isinstance(value, (list, tuple)) and all(
                isinstance(v, Mapping) and isinstance(v.get("token"), str) and v.get("token")
                and isinstance(v.get("meaning"), str) for v in value)
            if not ok:
                raise PromptRefused(f"{where}: toggle {name!r} must be a list of {{token, meaning}}, got {value!r}")


#: Toggles the flow compiler admits ON only in a flow
#: file under ``flows/experiments/`` (``placeholders.is_experiment_flow_path``), and the slot
#: each one gates in a package template.
EXPERIMENT_SLOT_TOGGLE: Mapping[str, str] = {"gold_examples_block": "gold_examples",
                                             "prior_extraction_block": "prior_extraction"}
EXPERIMENT_ONLY_TOGGLES = frozenset(EXPERIMENT_SLOT_TOGGLE.values())
