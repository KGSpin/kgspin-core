"""The list fields core reads, and the one accessor every reader reads them through (FLEET-ADR-114).

**PINNED TO THE SCHEMA**: blueprint's bundle schema 6.3.48, kgspin-blueprint
``e9a673ba4467ff82d3181c52e2b58e25ae6a8799`` (6.3.47 was eaaa008d). Every field the schema
declares under ``vocabulary`` (and ``ner_models.dependency_roles``) is a row here with the schema's path and entry type, and nothing
else is; ``tests/unit/test_list_fields_schema_20261124.py`` checks it against the fixture extracted from that commit
(``tests/fixtures/list_fields/schema-v6.3.48-list-fields.json``). A row's KEY is the field's name inside
``vocabulary`` (``function_words``); its ``path`` is the schema path (``vocabulary.function_words``). A map field's fixed
keys are the schema's and are enforced at compile (``compile.includes.FieldType.map_of``); core holds no copy of them.
The readers and steps are core's own inventory of its read sites
(``docs/sprints//artifacts/pack-read-sites.md``, written at 1320c20c7; row ids such as
``G1`` cite it). A reader the inventory placed by a name-based caller walk is marked ``inferred``.

**Settings are single fields.** The schema declares a list-level setting as its own single-value field
(``corporate_legal_forms_position``, ``office_titles_adjacency_requires``): a row with ``setting_of = (list, key)``;
:meth:`ListFieldsView.settings` reads them into the one ``{list: {key: value}}`` view its readers take.

**One shape** (sprint bundle-includes P3). Core reads the declared list fields only (``list_fields``, the
list layer's output). An old-shape bundle (``linguistic_packs`` / ``linguistic_pack``, or a schema below 6.3.47) is
refused by the bundle's own schema check at load (``NativeBundle``), naming the key; a historical replay runs on its
own engine sha. Nothing is required at load (ADR-114 §7): the SHAPE of what is present is checked
(:func:`read_declared_lists`), and the cross-list checks run when both lists are present ((n) legal form vs function
word, (j)/(k) anchor sources).

**Rows.** One :class:`ListField` per field: its schema path, its ONE entry type (``words``, ``pattern``,
``legal_form``, ``map``, ``single``; ADR-114 §4) and the readers that read it, each with the flow steps it runs
under. :data:`RUN` marks a reader that reads at every run's entry; :data:`SURFACE_V2` one that reads when the flow
runs surface v2. A reader is ``optional`` when it reads the field only if present (``get``), and ``conditional`` when
it reads only on a branch the flow's steps do not decide (an enabled bundle block, a declared sieve); a conditional
reader is not required at run entry, and its ``require`` at the read is the refusal.

**The accessor.** :class:`ListFieldsView` (``bundle.lists``). ``require(field, reader=...)`` returns the field's
value, and refuses by name (:class:`ListFieldMissing`, naming the field and the reader) when it is absent.
``get(field, reader=...)`` returns ``None`` when absent, and only a reader the table declares optional may call it.
"Absent" and "declared empty ``[]``" are distinct: an empty field reads empty.

An absent field a running reader reads is refused by name, at run entry (:meth:`ListFieldsView.check_run_entry`)
and again at the read.

**Retired lists**: a list with no read site in core is retired by code proof, not declared
(:data:`RETIRED_LISTS`).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.compile.includes import ORIGINS_SUFFIX, REMOVED_SUFFIX
from kgspin_core.surface.legal_forms import (
    BLOCK as LEGAL_BLOCK,
    CONTRACT_ATTRIBUTES,
    CUE_BLOCK,
    LegalForms,
    LegalFormsRefusal,
    PackBlockMissing,
    PackShapeRefusal,
    form_key,
    validate_block,
)

__all__ = ["LIST_FIELDS", "RETIRED_LISTS", "ListField", "FieldReader", "ListFieldMissing", "ListFieldUndeclared",
           "ListFieldsView", "ListRead", "NEW_SHAPE_KEY", "NEW_SHAPE", "MIN_SCHEMA", "OLD_SHAPE_KEYS", "RUN",
           "SURFACE_V2", "read_declared_lists", "fields_read", "required_at_run_entry", "surface_pack_source",
           "old_shape_key", "schema_below_minimum"]

# -- entry types (ADR-114 §4) ----------------------------------------------------------------------------------------
WORDS = "words"
PATTERN = "pattern"
LEGAL_FORM = "legal_form"
MAP = "map"
SINGLE = "single"
ENTRY_TYPES = (WORDS, PATTERN, LEGAL_FORM, MAP, SINGLE)

#: a reader that reads at every run's entry (any flow)
RUN = "@run"
#: the schema path of the vocabulary lists (schema 6.3.47); a field outside it is a top-level bundle field
VOCABULARY_PREFIX = "vocabulary."
#: a reader that reads when the flow runs surface v2 (the default; ``surface/dispatch.py``)
SURFACE_V2 = "@surface_v2"

#: the one compiled shape core reads (recorded in the run header's list-field record)
NEW_SHAPE = "declared"
#: the top-level key of a compiled bundle that carries the declared list fields (``{field: value}``), the list
#: layer's output (``compile.list_layer.LIST_FIELDS_KEY``)
NEW_SHAPE_KEY = "list_fields"
#: the top-level keys of the retired pack shape: a bundle carrying one is refused at load, naming it
OLD_SHAPE_KEYS = ("linguistic_packs", "linguistic_pack")
#: the first schema at which a compiled bundle carries the declared list fields (6.3.47)
MIN_SCHEMA = (6, 3, 47)
#: the compiled artifact format core reads
ARTIFACT_FORMAT = 4


class ListFieldMissing(PackBlockMissing):
    """A list field a running reader reads is absent from the bundle. Names the field, the reader and (at run
    entry) the step. A subclass of the ``[m]`` refusal, so a caller that caught an absent block still catches it."""

    def __init__(self, field: str, reader: str, *, step: str = "", flow: str = "") -> None:
        where = f" at step {step}" if step else ""
        of_flow = f" of flow {flow!r}" if flow else ""
        super().__init__(
            f"[m] {field} (read by {reader}{where}{of_flow}): list field absent from the bundle; a mechanism the "
            f"flow runs reads it, and core never reads an absent field as empty (FLEET-ADR-114 §7). Declare the "
            f"field (inline, or by an include) and recompile; declare it [] for a language that has none")
        self.field = field
        self.reader = reader
        self.step = step


class ListFieldUndeclared(ValueError):
    """A read the table does not declare: an unknown field, a reader not listed for the field, or ``get`` by a
    reader the table does not mark optional. A defect in core, never in the bundle."""


@dataclass(frozen=True)
class FieldReader:
    """One reader of one field (a mechanism, a step handler or the function that reads it)."""
    reader: str
    steps: Tuple[str, ...]
    optional: bool = False
    conditional: bool = False
    inferred: bool = False
    #: the inventory rows (``pack-read-sites.md``)
    sites: str = ""


@dataclass(frozen=True)
class ListField:
    field: str
    #: the field's schema path (``vocabulary.<field>``; ``dependency_roles`` at the top level), schema 6.3.47
    path: str
    entry_type: str
    readers: Tuple[FieldReader, ...]
    #: a list-level setting declared as its own single field: ``(list, key)`` (old shape: ``attributes.<list>.<key>``)
    setting_of: Optional[Tuple[str, str]] = None

    def reader(self, name: str) -> FieldReader:
        for r in self.readers:
            if r.reader == name:
                return r
        raise ListFieldUndeclared(f"{self.field}: reader {name!r} is not declared in flow/list_fields.LIST_FIELDS "
                                  f"(it declares {[r.reader for r in self.readers]})")


def _r(reader: str, steps: Sequence[str], sites: str = "", *, optional: bool = False,
       conditional: bool = False, inferred: bool = False) -> FieldReader:
    return FieldReader(reader=reader, steps=tuple(steps), optional=optional, conditional=conditional,
                       inferred=inferred, sites=sites)


# -- the step sets the inventory gives (FSM = docs/architecture/contracts/field-step-map.json) ----------------------
_ANCHOR_STOP = ("discover_relationship_candidates", "extract_relationships_trigger", "scan_relationship_signals")
_SPAN_POLICY = ("admit", "bind_relationships", "sieve_relationships")
_BIND_SIEVE = ("bind_relationships", "sieve_relationships")
_ITEM_LEADS = ("bind_relationships", "discover_relationship_candidates", "enrich_relation_model",
               "extract_relationships_hmodule", "extract_relationships_trigger")
_STRIP = ("birth_slugs", "claim_spans", "coalesce_slugs", "detect_entities", "discover_relationship_candidates",
          "evidence_anchors", "evidence_model_ner", "extract_relationships_trigger", "observe_type",
          "register_doc_aliases")
_DEICTIC = ("bind_relationships", "claim_spans", "discover_relationship_candidates", "evidence_anchors",
            "extract_relationships_trigger", "register_doc_aliases")
_G3_STEPS = ("admit", "bind_relationships", "claim_spans", "coalesce_slugs", "detect_entities",
              "discover_relationship_candidates", "enrich_relation_model", "evidence_anchors", "evidence_model_ner",
              "extract_relationships_hmodule", "extract_relationships_trigger", "observe_type", "register_doc_aliases")
_KEYWORD_MARKERS = ("claim_spans", "discover_relationship_candidates", "evidence_keywords")
_POSITIONAL = ("claim_spans", "discover_relationship_candidates", "evidence_anchors", "evidence_keywords")
_ANCHOR_PROPOSALS = ("claim_spans", "detect_entities", "discover_relationship_candidates", "evidence_anchors")
_STOPLIST_VETO = ("claim_spans", "detect_entities", "discover_relationship_candidates", "evidence_anchors",
                  "extract_relationships_trigger")
_ANCHOR_EVIDENCE = ("claim_spans", "discover_relationship_candidates", "evidence_anchors")
_BIRTH_GATE = ("detect_entities", "discover_relationship_candidates", "evidence_model_ner")
_DECORATIONS = ("coalesce_slugs", "detect_entities", "evidence_model_ner", "observe_type")
_LIST_UNITS = ("discover_relationship_candidates", "extract_relationships_trigger")
_PERSON_SEAT = ("admit", "claim_spans", "discover_relationship_candidates", "evidence_anchors")
_PROMPT = ("agentic_consensus", "agentic_correct", "agentic_extract")
_EVIDENCE_VALIDATION = ("agentic_correct", "enforce_schema")
_SEGMENTATION = ("agentic_extract", "enforce_schema")
_B1_STEPS = ("preprocess_layout", "discover_relationship_candidates", "extract_relationships_trigger",
                    "bind_relationships")
_NAME_CASE = ("preprocess_layout", "detect_entities", "discover_relationship_candidates", "evidence_anchors",
              "extract_relationships_trigger", "bind_relationships", "claim_spans", "coalesce_slugs",
              "sieve_relationships", "agentic_extract", "enforce_schema")
_B5_STEPS = ("preprocess_layout", "detect_entities", "discover_relationship_candidates",
                       "evidence_anchors", "evidence_model_ner", "extract_relationships_trigger",
                       "bind_relationships", "coalesce_slugs", "observe_type", "register_doc_aliases",
                       "scan_relationship_signals")

#: the readers of the abbreviation mask (dot-less = ``abbreviations`` + ``honorifics``, V1-V6): both fields
_MASK_READERS = (
    _r("preprocess_layout", ("preprocess_layout",), "V1"),
    _r("_Prompt", _PROMPT, "V2"),
    _r("_EvidenceValidation", _EVIDENCE_VALIDATION, "V3"),
    _r("select_prose", ("select_prose",), "V4"),
    _r("span_completion", _SPAN_POLICY, "V5"),
    _r("_list_abbreviations", _ITEM_LEADS, "V6"),
)
#: surface v2 (``surface/folds``, ``lists``, ``index``, ``cuts``; the ``brand_symbols`` mark pattern) reads its run pack
_SURFACE = _r("surface_v2", (SURFACE_V2,), "E1 S1-S6 G31", inferred=True)
_PARSER_FACTS = _r("parser_facts.binding", (RUN,), "E2")


def _field(name: str, entry_type: str, *readers: FieldReader, path: Optional[str] = None,
           setting_of: Optional[Tuple[str, str]] = None) -> ListField:
    return ListField(field=name, path=path or f"vocabulary.{name}", entry_type=entry_type, readers=tuple(readers),
                     setting_of=setting_of)


#: THE TABLE (provisional; module docstring). Field -> its entry type and readers.
LIST_FIELDS: Mapping[str, ListField] = {f.field: f for f in (
    _field("function_words", WORDS,
           _r("anchor_scanner", _ANCHOR_STOP, "Q1"),
           _r("span_completion", _SPAN_POLICY, "Q2", conditional=True),
           _r("sieve:sentence_initial_function_word", ("clean_candidates",), "R1", conditional=True),
           _r("anchor_matcher_from_bundle", _DEICTIC, "G1"),
           _r("generic_endpoint_sieve", _BIND_SIEVE, "G2"),
           _r("_positional_context", _POSITIONAL, "G6"),
           _r("_anchor_proposals", _ANCHOR_PROPOSALS, "G7"),
           _r("_anchor_evidence", _ANCHOR_EVIDENCE, "G9"),
           _r("_birth_gate_words", _BIRTH_GATE, "G13"),
           _r("extract_relationships_trigger", ("extract_relationships_trigger",), "G20"),
           _r("_with_item_leads", _ITEM_LEADS, "G21"),
           _r("_instance_shape_refusal", _LIST_UNITS, "G24"),
           _r("_form_list_units", _LIST_UNITS, "G26"),
           _r("_list_maker_gate", ("admit",), "G28"),
           _SURFACE),
    _field("definite_determiners", WORDS,
           _r("anchor_matcher_from_bundle", _DEICTIC, "G1"),
           _r("_keyword_markers", _KEYWORD_MARKERS, "G5"),
           _r("_positional_context", _POSITIONAL, "G6"),
           _r("_protagonist_stoplist_veto", _STOPLIST_VETO, "G8"),
           _r("_anchor_evidence", _ANCHOR_EVIDENCE, "G9"),
           _r("register_doc_aliases", ("register_doc_aliases",), "G10"),
           _r("_birth_gate_words", _BIRTH_GATE, "G13"),
           _r("_decoration_context", ("coalesce_slugs", "detect_entities"), "G16"),
           _r("_embedded_master_discovery", ("detect_entities",), "G17"),
           _r("_with_item_leads", _ITEM_LEADS, "G21"),
           _r("_person_seat_vocabulary", _PERSON_SEAT, "G22"),
           _r("_instance_shape_refusal", _LIST_UNITS, "G24"),
           _r("_born_member_suppressions", _LIST_UNITS, "G25"),
           _r("_form_list_units", _LIST_UNITS, "G26")),
    _field("indefinite_determiners", WORDS,
           _r("anchor_matcher_from_bundle", _DEICTIC, "G1"),
           _r("_keyword_markers", _KEYWORD_MARKERS, "G5"),
           _r("_positional_context", _POSITIONAL, "G6"),
           _r("register_doc_aliases", ("register_doc_aliases",), "G10", conditional=True),
           _r("_decoration_context", ("coalesce_slugs", "detect_entities"), "G16"),
           _r("_embedded_master_discovery", ("detect_entities",), "G17"),
           _r("_with_item_leads", _ITEM_LEADS, "G21")),
    # read by one sieve (zero_determiner, declared by no flow of record), a declared field like any other
    _field("determiners", WORDS,
           _r("sieve:zero_determiner", ("clean_candidates",), "R1", conditional=True)),
    _field("abbreviations", WORDS, *_MASK_READERS,
           _r("_abbreviation_words", ("detect_entities",), "G12"),
           _r("detect_entities", ("detect_entities",), "G19"),
           _r("segment_sentences", _SEGMENTATION, "G32", inferred=True),
           _SURFACE),
    _field("honorifics", WORDS, *_MASK_READERS,
           _r("get_bundle_honorifics", _G3_STEPS, "G3"),
           _SURFACE),
    _field("list_delimiters", WORDS,
           _r("licensing_clause_window", _BIND_SIEVE, "Q3", conditional=True),
           _r("object_enumeration", _ITEM_LEADS, "Q4", conditional=True),
           _r("birth_slugs", ("birth_slugs",), "G4"),
           _r("register_doc_aliases", ("register_doc_aliases",), "G10"),
           _r("_tag_co_member", ("enrich_relation_model", "extract_relationships_hmodule"), "G11"),
           _r("detect_entities", ("detect_entities",), "G18"),
           _r("_detected_lists", ("bind_relationships", "extract_relationships_trigger"), "G23"),
           _r("_form_list_units", _LIST_UNITS, "G26"),
           _r("_index_list_units", ("discover_relationship_candidates",), "G27"),
           _r("_list_maker_gate", ("admit",), "G28"),
           _r("_enforce_provenance_invariants", ("admit",), "G29"),
           _SURFACE),
    # surface v2 reads it when present (surface/lists.py:5, "optional block")
    _field("list_introducers", WORDS,
           _r("surface_v2", (SURFACE_V2,), "S6", optional=True, inferred=True)),
    _field("name_connectives", WORDS,
           _r("birth_slugs", ("birth_slugs",), "Q5", inferred=True)),
    # absent: the reader falls back to every type's `position: adjacent` anchor tokens (spine_bindings _declared_role_titles)
    _field("office_titles", WORDS,
           _r("_declared_role_titles", _DECORATIONS, "G14 G15", optional=True),
           # BUG-968: the adjacency requirement tells an anchor entry's list by its value (compile.anchor_lists)
           _r("_adjacency_requirements", _ANCHOR_EVIDENCE, "T1", optional=True)),
    _field("agent_markers", WORDS,
           _r("extract_relationships_trigger", ("extract_relationships_trigger",), "G20")),
    _field("copulas", WORDS,
           _r("_form_list_units", _LIST_UNITS, "G26")),
    _field("brand_symbols", WORDS,
           _r("_stamp_rule_provenance", ("admit",), "G30", inferred=True),
           _SURFACE),
    _field(LEGAL_BLOCK, LEGAL_FORM,
           _r("span_completion", _SPAN_POLICY, "P1"),
           _r("layout_lexicon_from_bundle", ("preprocess_layout",), "P2"),
           _r("surface_strip", _STRIP, "P3"),
           _r("_abbreviation_words", ("detect_entities",), "P4"),
           _r("detect_entities", ("detect_entities",), "P5"),
           _r("_list_abbreviations", _ITEM_LEADS, "P6"),
           _r("_list_maker_gate", ("admit",), "P7"),
           _r("surface_v2", (SURFACE_V2,), "P8", inferred=True)),
    _field("proper_noun_patterns", PATTERN,
           _r("preprocess_layout", _B1_STEPS, "B1", inferred=True),
           _r("birth_slugs", ("birth_slugs",), "B2", inferred=True),
           _r("signature_blocks", _B5_STEPS, "B5", inferred=True),
           _r("span_completion", _BIND_SIEVE, "B6", inferred=True),
           _r("is_proper_noun_shaped", (RUN,), "B7", inferred=True),
           _r("segment_sentences", _SEGMENTATION, "B8", inferred=True)),
    _field("non_terminal_period_patterns", PATTERN,
           _r("preprocess_layout", _B1_STEPS, "B1", inferred=True),
           _r("segment_sentences", _SEGMENTATION, "B8", inferred=True)),
    _field("name_token_patterns", PATTERN,
           _r("name_case", _NAME_CASE, "B3", inferred=True),
           _r("signature_blocks", _B5_STEPS, "B5", inferred=True)),
    _field("all_capitals_patterns", PATTERN,
           _r("name_case", _NAME_CASE, "B4", inferred=True)),
    # the parser facts (surface/parser_facts.PARSER_FACT_BLOCKS), read whole at run entry (E2); consumers C1-C14
    # schema 6.3.48 (kgspin-blueprint e9a673ba): under the model declaration
    _field("dependency_roles", MAP, _PARSER_FACTS, path="ner_models.dependency_roles"),
    _field("clause_punctuation", MAP, _PARSER_FACTS),
    _field("possessive_clitics", WORDS, _PARSER_FACTS),
    _field("word_order", SINGLE, _PARSER_FACTS),
    _field("past_participle", MAP, _PARSER_FACTS),
    _field("relative_pronoun", MAP, _PARSER_FACTS),
    # the two list-level settings the schema declares as single fields (6.3.47)
    _field("corporate_legal_forms_position", SINGLE,
           # read where the legal forms are parsed: only when the bundle carries them, so never required at run entry
           _r("read_legal_forms", (RUN,), "P1-P8", conditional=True), setting_of=(LEGAL_BLOCK, "position")),
    _field("office_titles_adjacency_requires", SINGLE,
           _r("_adjacency_requirements", _ANCHOR_EVIDENCE, "T1", optional=True),
           setting_of=("office_titles", "adjacency_requires")),
)}

#: setting (list, key) -> the single field that declares it
SETTING_FIELDS: Mapping[Tuple[str, str], str] = {f.setting_of: f.field for f in LIST_FIELDS.values() if f.setting_of}

#: Lists core no longer reads, with the code proof. Not fields; a declared-shape bundle carrying one is
#: refused at load as an unknown field.
RETIRED_LISTS: Mapping[str, str] = {
    CUE_BLOCK: ("no flow read site in src (summary row company_cue_words): the view "
                "property LinguisticPackView.cue_words had no caller in src (removed); mechanism anchor_assert "
                "declared it, but anchor tokens arrive compiler-inlined in ontology anchors with the provenance "
                "string 'linguistic/vocabulary/<block>' (spine_bindings _anchor_evidence), which core reads as a "
                "source string only. Retired as a field. The old-shape cross-list read went "
                "with the old shape; the off-flow API eval_disjointness_normalize.cue_words_from_compiled "
                "now refuses by name"),
    # inlined in every round fixture, read by nothing: no name match in src at 1320c20c7 (`grep -rlw <name> src`
    # finds only unrelated identifiers); their anchor/stoplist `source` strings are provenance only. Stream B's
    # finding beyond the inventory, retired by code proof (confirmed). Blueprint
    # keeps them as reference-target lists in its pack files, never as fields (schema 6.3.47)
    **{name: "no read site in src at 1320c20c7 (stream B grep); provenance strings only"
       for name in ("agreement_pronouns", "anaphora_tokens", "auxiliaries", "category_heads",
                    "corporate_industry_nouns", "corporate_name_components", "definition_markers", "function_verbs",
                    "interrogatives", "mutations", "name_particles", "negation_markers", "statute_terms")},
}

#: the six parser-fact fields, in ``surface/parser_facts.PARSER_FACT_BLOCKS`` order
PARSER_FACT_FIELDS = ("dependency_roles", "clause_punctuation", "possessive_clitics", "word_order",
                      "past_participle", "relative_pronoun")


def _field_of(name: str) -> ListField:
    try:
        return LIST_FIELDS[name]
    except KeyError:
        raise ListFieldUndeclared(f"{name!r} is not a list field core reads (flow/list_fields.LIST_FIELDS)") from None


def _runs(r: FieldReader, steps: Iterable[str], surface: str) -> Optional[str]:
    """The step under which reader ``r`` runs in a flow of ``steps`` (``RUN`` / ``SURFACE_V2`` for those), or None."""
    step_set = set(steps)
    for s in r.steps:
        if s == RUN:
            return RUN
        if s == SURFACE_V2:
            if surface == "v2":
                return SURFACE_V2
            continue
        if s in step_set:
            return s
    return None


def fields_read(steps: Iterable[str], *, surface: str = "v2") -> Dict[str, List[Tuple[str, str]]]:
    """field -> [(reader, step)] for every reader (optional and conditional included) a flow of ``steps`` runs."""
    steps = tuple(steps)
    out: Dict[str, List[Tuple[str, str]]] = {}
    for f in LIST_FIELDS.values():
        for r in f.readers:
            step = _runs(r, steps, surface)
            if step is not None:
                out.setdefault(f.field, []).append((r.reader, step))
    return out


def required_at_run_entry(steps: Iterable[str], *, surface: str = "v2") -> Dict[str, Tuple[str, str]]:
    """field -> the first (reader, step) that requires it: readers neither optional nor conditional (ADR-114 §7)."""
    steps = tuple(steps)
    out: Dict[str, Tuple[str, str]] = {}
    for f in LIST_FIELDS.values():
        for r in f.readers:
            if r.optional or r.conditional:
                continue
            step = _runs(r, steps, surface)
            if step is not None:
                out[f.field] = (r.reader, step)
                break
    return out


def _canonical_sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                     default=str).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ListRead:
    """What the loader keeps of a compiled bundle's lists (:func:`read_declared_lists`)."""
    #: words fields: lists of strings, in entry order
    vocabulary: Dict[str, List[str]]
    #: the parsed legal-form list, or ``None`` when the bundle declares none
    legal_forms: Optional[LegalForms]
    #: list-level settings ``{list: {setting: value}}``
    attributes: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    #: pattern, map and single values, whole
    structured: Dict[str, Any] = field(default_factory=dict)


def _schema_tuple(v: Any) -> Optional[Tuple[int, ...]]:
    try:
        return tuple(int(p) for p in str(v).strip().lstrip("v").split("."))
    except (TypeError, ValueError):
        return None


def old_shape_key(compiled: Mapping[str, Any]) -> Optional[str]:
    """The retired pack-shape key a compiled bundle carries (``linguistic_packs``, ``linguistic_pack``), or None."""
    return next((k for k in OLD_SHAPE_KEYS if k in compiled), None)


def schema_below_minimum(compiled: Mapping[str, Any]) -> bool:
    """Is the bundle's ``bundle_schema_version`` absent, unreadable or below :data:`MIN_SCHEMA`?"""
    v = _schema_tuple(compiled.get("bundle_schema_version"))
    return v is None or v < MIN_SCHEMA


def _refuse(code: str, msg: str) -> PackShapeRefusal:
    return PackShapeRefusal(f"[{code}] {msg}")


def check_format(compiled: Mapping[str, Any]) -> None:
    """(i): ``artifact_format`` is the one core reads. The schema version and the old shape are the bundle's schema
    check (``NativeBundle``), before this."""
    fmt = compiled.get("artifact_format")
    if not isinstance(fmt, int) or isinstance(fmt, bool) or fmt != ARTIFACT_FORMAT:
        raise _refuse("i", f"artifact_format {fmt!r}: this engine reads artifact_format {ARTIFACT_FORMAT}")


def check_anchors(types: Mapping[str, Any], legal: Any = None) -> None:
    """Refusals (j) and (k), over ``ontology.effective_lists`` (``{TYPE: {anchors: [...]}}``).

    Which list an anchor came from is told BY CONTENT (``compile.anchor_lists``, BUG-968): its ``source`` name, else
    the legal-form list (``legal``, the parsed field) when the entry's tokens are its spellings. So an inline bundle
    (``source: literal``) is refused as a referencing one is. The cue words have no field: told by name."""
    from kgspin_core.compile.anchor_lists import anchor_lists, legal_form_spellings
    candidates = {LEGAL_BLOCK: legal_form_spellings(legal)} if legal is not None else {}
    for type_name, spec in (types or {}).items():
        if not isinstance(spec, Mapping):
            continue
        for i, entry in enumerate(spec.get("anchors") or ()):
            if not isinstance(entry, Mapping):
                continue
            told = anchor_lists(entry, candidates)
            if LEGAL_BLOCK in told:
                position = str(entry.get("position", "trailing")).strip().lower()
                if position not in ("trailing", "end_of_name"):
                    raise _refuse("j", f"{type_name}.anchors[{i}] sourced from {LEGAL_BLOCK} declares position "
                                       f"{position!r}; a legal form is matched only at the end of a name "
                                       f"(list setting position: end_of_name)")
            surface = str(entry.get("surface", "")).strip().lower()
            if CUE_BLOCK in told and surface in ("strip", "replace"):
                raise _refuse("k", f"{type_name}.anchors[{i}] sourced from {CUE_BLOCK} declares surface: {surface}; "
                                   f"a cue word types COMPANY only and never changes a name's surface (contract "
                                   f"§6: the hop writes surface: keep, and the compile refuses strip or replace)")


#: the list of the language's function words
FUNCTION_WORDS_BLOCK = "function_words"


def check_one_block(legal: LegalForms, others: Mapping[str, Sequence[str]]) -> None:
    """Refusal (n): R5, a word is in one list only. An ENABLED legal-form spelling whose :func:`form_key` equals the
    key of a member of another list in ``others`` (``function_words``) is refused at load, naming the entry, the
    spelling, the list and the member. No word is written here: both sides come from the artifact."""
    for block, members in others.items():
        for member in members:
            key = form_key(member)
            entry = legal.entry(member) if key else None
            if entry is None:
                continue
            spelling = next((s for s in entry.spellings if form_key(s) == key), entry.form)
            raise _refuse("n", f"{LEGAL_BLOCK} entry {entry.form!r} (spelling {spelling!r}) and {block} member "
                               f"{member!r} share the key {key!r}: a word is in one list only (R5). Disable the "
                               f"legal-form entry and recompile")


def read_legal_forms(entries: Any, attributes: Any) -> LegalForms:
    """The declared legal-form list, parsed (a pure parse: (c) malformed entry, (d) single letter, (g) one key, (h) a
    setting core does not implement). Nothing enabled reads empty."""
    try:
        parsed = validate_block(entries, attributes if isinstance(attributes, Mapping) else CONTRACT_ATTRIBUTES)
    except LegalFormsRefusal as exc:          # the letter is set where the refusal is raised (exc.code)
        raise _refuse(exc.code, str(exc)) from exc
    cf = attributes.get("consolidated_from") if isinstance(attributes, Mapping) else None
    return LegalForms(parsed, consolidated_from=tuple(str(x) for x in (cf or ())))


class ListFieldsView:
    """``bundle.lists``: every list field core reads, through :data:`LIST_FIELDS` (module docstring).

    Built over the loader's read (:class:`ListRead`): its words lists (``vocabulary``), its pattern, map and single
    values kept whole (``structured``), and the parsed legal-form list."""

    __slots__ = ("_read", "_cache")

    def __init__(self, read: Any) -> None:
        self._read = read
        self._cache: Dict[Any, Any] = {}

    @classmethod
    def of(cls, values: Mapping[str, Any], *,
           settings: Optional[Mapping[str, Mapping[str, Any]]] = None) -> "ListFieldsView":
        """A view over plain values ``{field: value}`` (a library caller or a unit double that holds no compiled
        bundle): words fields as lists of strings, the legal-form list as a ``LegalForms``, pattern and map values
        whole. An absent field is refused by name at the read, as on a loaded bundle."""
        words: Dict[str, List[str]] = {}
        structured: Dict[str, Any] = {}
        legal: Optional[LegalForms] = None
        for name, value in values.items():
            kind = LIST_FIELDS[name].entry_type if name in LIST_FIELDS else None
            if kind == LEGAL_FORM:
                # a parsed list, or a raw entry list read under the contract settings
                from kgspin_core.surface.legal_forms import legal_forms_of
                legal = value if isinstance(value, LegalForms) else legal_forms_of({LEGAL_BLOCK: value})
            elif (kind == WORDS or kind is None) and isinstance(value, (list, tuple)) \
                    and not any(isinstance(v, Mapping) for v in value):
                words[str(name)] = [str(v) for v in value]
            else:
                structured[str(name)] = value
        return cls(ListRead(vocabulary=words, legal_forms=legal,
                            attributes={k: dict(v) for k, v in (settings or {}).items()}, structured=structured))

    @property
    def shape(self) -> str:
        """The compiled shape (one: :data:`NEW_SHAPE`), as the run header records it."""
        return NEW_SHAPE

    def _absent(self, f: ListField, r: FieldReader) -> Any:
        """An absent field a reader requires: refused by name (FLEET-ADR-114 §7)."""
        raise ListFieldMissing(f.field, r.reader)

    # -- reads -------------------------------------------------------------------------------------------------------

    def _raw(self, f: ListField) -> Any:
        """The field's value as the loader kept it, or ``None`` when absent."""
        read = self._read
        if f.entry_type == LEGAL_FORM:
            return read.legal_forms
        if f.field in read.vocabulary:
            return read.vocabulary[f.field]
        if f.entry_type != WORDS and f.field in read.structured:
            return read.structured[f.field]
        return None

    def has(self, field: str) -> bool:
        """Is the field present (declared, possibly empty)? A table field only."""
        return self._raw(_field_of(field)) is not None

    def require(self, field: str, *, reader: str) -> Any:
        """The field's value for ``reader``: a fresh ``list`` of strings (words), the parsed ``LegalForms``
        (legal_form), the compiled ``PatternBlock`` (pattern), the value whole (map, single). Absent: refused by
        name; a declared ``[]`` reads empty."""
        f = _field_of(field)
        r = f.reader(reader)
        raw = self._raw(f)
        if raw is None:
            return self._absent(f, r)
        return self._value(f, raw)

    def get(self, field: str, *, reader: str) -> Any:
        """The field's value, or ``None`` when absent: ONLY for a reader the table declares optional."""
        f = _field_of(field)
        r = f.reader(reader)
        if not r.optional:
            raise ListFieldUndeclared(f"{field}: reader {reader!r} is not declared optional in LIST_FIELDS; it reads "
                                      f"the field with require()")
        raw = self._raw(f)
        return None if raw is None else self._value(f, raw)

    def _value(self, f: ListField, raw: Any) -> Any:
        if f.entry_type == WORDS:
            return [str(v) for v in raw]
        if f.entry_type == PATTERN:
            key = "\0pattern:" + f.field
            if key not in self._cache:
                from kgspin_core.surface.patterns import PatternBlock
                self._cache[key] = PatternBlock.from_entries(f.field, raw)
            return self._cache[key]
        return raw

    def abbreviation_masks(self, *, reader: str) -> Tuple[frozenset, frozenset]:
        """The sentence splitter's period masks (``dotless``, ``dotted``): dot-less members of ``abbreviations`` plus
        ``honorifics``, and the dotted ``abbreviations``. Legal forms are not here."""
        abbr = self.require("abbreviations", reader=reader)
        values = abbr + self.require("honorifics", reader=reader)
        dotless = frozenset(v.rstrip(".") for v in values if "." not in v.rstrip("."))
        dotted = frozenset(v.rstrip(".") for v in abbr if "." in v.rstrip("."))
        return dotless, dotted

    def named_words(self, field: str) -> List[str]:
        """A words list named by its caller, not by the table: a cue ``{ref: linguistic/vocabulary/<field>}``
        resolved against the bundle's lists (any words list, as the compiler inlined it), and the off-flow
        compiled-artifact API (``eval_disjointness_normalize.pack_block_from_compiled``). ``[]`` when absent: both
        callers refuse that by name themselves (the cue compiler at load, the API with ``[m]``)."""
        return [str(v) for v in (self._read.vocabulary.get(field) or ())]

    def settings(self, *, reader: str) -> Dict[str, Dict[str, Any]]:
        """``{field: {setting: value}}``: the list-level settings (the single setting fields). A fresh copy per
        read; ``{}`` when none is declared."""
        del reader      # every list-level setting is read whole by its reader; the name documents the call site
        return {str(k): dict(v) for k, v in (getattr(self._read, "attributes", None) or {}).items()}

    def flat_fields(self) -> List[str]:
        """The flat word lists the bundle carries, sorted (a refusal message names them)."""
        return sorted(str(k) for k in self._read.vocabulary)

    def surface_pack(self, *, reader: str = "surface_v2") -> Dict[str, Any]:
        """The surface-v2 run pack (``surface/dispatch._pack_of``): every flat word list but the retired cue words,
        plus the parsed legal-form list under its name. Every field surface v2 requires is required here, at bind."""
        out: Dict[str, Any] = {str(k): [str(v) for v in vals] for k, vals in self._read.vocabulary.items()}
        out.pop(CUE_BLOCK, None)
        for name, f in LIST_FIELDS.items():
            r = next((x for x in f.readers if x.reader == reader), None)
            if r is not None and not r.optional and self._raw(f) is None:
                self._absent(f, r)
        out[LEGAL_BLOCK] = self.require(LEGAL_BLOCK, reader=reader)
        return out

    def parser_facts(self, *, reader: str = "parser_facts.binding") -> Any:
        """The language's parser facts (``surface/parser_facts.ParserFacts``), read once per bundle."""
        key = "\0parser_facts"
        if key not in self._cache:
            from kgspin_core.surface.parser_facts import facts_from_blocks
            blocks: Dict[str, Any] = {}
            for name in PARSER_FACT_FIELDS:
                value = self.require(name, reader=reader)
                blocks[name] = [value] if isinstance(value, str) else value
            self._cache[key] = facts_from_blocks(blocks)
        return self._cache[key]

    # -- run entry (ADR-114 §7, §8) ---------------------------------------------------------------------------------

    def check_run_entry(self, steps: Iterable[str], *, surface: str = "v2", flow: str = "") -> None:
        """Refuse, before the first document, a field a non-optional, unconditional reader of the flow's steps reads
        and the bundle lacks, naming the field, the reader and the step."""
        for field, (reader, step) in sorted(required_at_run_entry(steps, surface=surface).items()):
            if self._raw(LIST_FIELDS[field]) is None:
                raise ListFieldMissing(field, reader, step=step, flow=flow)

    def header(self, steps: Iterable[str], *, surface: str = "v2") -> Dict[str, Any]:
        """The run header's list-field record: the shape, and per field the flow's readers read (sorted): path, entry
        type, entry count, sha256 of the value, and its source. Absent fields are listed as absent."""
        steps = tuple(steps)
        key = ("\0header", steps, surface)
        if key in self._cache:
            return json.loads(self._cache[key])
        fields: Dict[str, Any] = {}
        for field, readers in sorted(fields_read(steps, surface=surface).items()):
            f = LIST_FIELDS[field]
            raw = self._raw(f)
            if raw is None:
                fields[field] = {"path": f.path, "entry_type": f.entry_type, "absent": True}
                continue
            value = raw.digest_payload() if isinstance(raw, LegalForms) else raw
            fields[field] = {"path": f.path, "entry_type": f.entry_type,
                             "entries": len(value) if isinstance(value, (list, tuple, Mapping)) else 1,
                             "sha256": _canonical_sha(value),
                             "source": NEW_SHAPE_KEY if f.path.startswith(VOCABULARY_PREFIX) else f.path,
                             "readers": sorted({rd for rd, _ in readers})}
        out = {"shape": self.shape, "fields": fields}
        self._cache[key] = json.dumps(out)
        return out


# -- the loader ------------------------------------------------------------------------------------------------------

def read_declared_lists(compiled: Mapping[str, Any]) -> ListRead:
    """Read a compiled bundle's declared list fields under :data:`NEW_SHAPE_KEY` (or no list at all). The bundle's
    schema check (old shape, schema version) ran before this (``NativeBundle``); a direct caller gets it here too.

    Nothing is required at load (ADR-114 §7). The SHAPE of what is present is checked: each field is one the table
    declares (a retired or unknown field is refused, ADR-114 §4), and its value has the field's entry type (words:
    strings only; pattern: the pattern record; legal_form: the legal-form record; map: a mapping; single: a string
    or a one-entry list). The cross-list checks run when both lists are present: (n) a legal form against
    a function word, and (j)/(k) over the ontology anchors."""
    old = old_shape_key(compiled)
    if old is not None:
        raise _refuse("i", f"the artifact carries `{old}`, the retired pack shape; this engine reads "
                           f"{NEW_SHAPE_KEY} only. Recompile at schema >= 6.3.47; a historical replay runs on its own "
                           f"engine sha")
    if schema_below_minimum(compiled):
        raise _refuse("i", f"bundle_schema_version {compiled.get('bundle_schema_version')!r} is below "
                           f"{'.'.join(map(str, MIN_SCHEMA))}, the first schema with declared list fields")
    check_format(compiled)
    # a bundle that declares no list field at all reads none (ADR-114 §7: nothing is demanded up front)
    lists = compiled.get(NEW_SHAPE_KEY, {})
    if not isinstance(lists, Mapping):
        raise PackShapeRefusal(f"[i] {NEW_SHAPE_KEY}: must be a mapping {{field: value}}, got {type(lists).__name__}")
    # the list-level settings are single fields (schema 6.3.47): read first, so a list's parse sees its settings
    settings: Dict[str, Dict[str, Any]] = {}
    for name, value in lists.items():
        f = LIST_FIELDS.get(str(name))
        if f is not None and f.setting_of is not None:
            one = value[0] if isinstance(value, (list, tuple)) and len(value) == 1 else value
            if not isinstance(one, str):
                raise PackShapeRefusal(f"[c] {NEW_SHAPE_KEY}.{name}: a single-value field holds one string, got "
                                       f"{value!r}")
            settings.setdefault(f.setting_of[0], {})[f.setting_of[1]] = one
    words: Dict[str, List[str]] = {}
    structured: Dict[str, Any] = {}
    legal: Optional[LegalForms] = None
    # T1b (schema 6.3.47 row `dependency_roles`, read_site `dependency_roles`): a field whose
    # schema path is not under `vocabulary` is the bundle's own top-level field, beside the model declaration
    # (`ner_models`), and is read there, never from the vocabulary lists
    for f in LIST_FIELDS.values():
        if f.path.startswith(VOCABULARY_PREFIX):
            continue
        if f.field in lists:
            raise PackShapeRefusal(f"[i] {NEW_SHAPE_KEY}.{f.field}: declared at the top level as `{f.path}` (beside "
                                   f"the model declaration, schema 6.3.47), not among the vocabulary lists")
        top = _at_path(compiled, f.path)
        bare = f.path.rsplit(".", 1)[-1]
        if "." in f.path and bare in compiled:
            raise PackShapeRefusal(f"[i] {bare}: declared at `{f.path}` (schema 6.3.48: beside the parser in the model "
                                   f"declaration), not at the top level")
        if top is not None:
            if f.entry_type == MAP and not isinstance(top, Mapping):
                raise PackShapeRefusal(f"[c] {f.path}: a map field holds a mapping, got {type(top).__name__}")
            structured[f.field] = top
    # I20: the compiled lists are the resolver's output, flat by field name: `F`, `F__origins`,
    # `F__removed` (I19). A suffix key is accepted beside its declared field only; any other undeclared key is refused
    suffixed = {str(n): v for n, v in lists.items() if str(n).endswith((ORIGINS_SUFFIX, REMOVED_SUFFIX))}
    for key, value in sorted(suffixed.items()):
        _check_origin_key(key, value, lists)
    _check_list_record(compiled)
    for name, value in lists.items():
        name = str(name)
        if name in suffixed:
            continue
        if name in RETIRED_LISTS:
            raise PackShapeRefusal(f"[i] {NEW_SHAPE_KEY}.{name}: a retired list (no reader in core): "
                                   f"{RETIRED_LISTS[name]}")
        if name not in LIST_FIELDS:
            raise PackShapeRefusal(f"[i] {NEW_SHAPE_KEY}.{name}: not a list field core reads (it reads "
                                   f"{sorted(LIST_FIELDS)}); a field no reader reads is refused")
        kind = LIST_FIELDS[name].entry_type
        where = f"{NEW_SHAPE_KEY}.{name}"
        if kind == WORDS:
            if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
                raise PackShapeRefusal(f"[c] {where}: a words field accepts strings only, got {value!r}")
            words[name] = [v for v in value if v.strip()]
        elif kind == PATTERN:
            from kgspin_core.surface.patterns import PatternBlock
            PatternBlock.from_entries(name, value)          # refuses (l) by name
            structured[name] = value
        elif kind == LEGAL_FORM:
            legal = read_legal_forms(value, settings.get(name) or CONTRACT_ATTRIBUTES)
        elif kind == MAP:
            if not isinstance(value, Mapping):
                raise PackShapeRefusal(f"[c] {where}: a map field holds a mapping, got {type(value).__name__}")
            structured[name] = value
        else:
            if not (isinstance(value, str) or (isinstance(value, (list, tuple)) and len(value) == 1
                                               and isinstance(value[0], str))):
                raise PackShapeRefusal(f"[c] {where}: a single-value field holds one string, got {value!r}")
            structured[name] = value
    if legal is not None:
        check_one_block(legal, {FUNCTION_WORDS_BLOCK: tuple(words.get(FUNCTION_WORDS_BLOCK, ()))})
    check_anchors(((compiled.get("ontology") or {}).get("effective_lists") or {}), legal)
    return ListRead(vocabulary=words, legal_forms=legal, attributes={str(k): dict(v) for k, v in settings.items()},
                    structured=structured)


def _at_path(doc: Mapping[str, Any], path: str) -> Any:
    """The value at a dotted schema path of the compiled bundle (``ner_models.dependency_roles``), or None."""
    node: Any = doc
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


#: where kind-list origin records may sit when a bundle carries no ``entry_effects`` header: none are accepted there
_LEGACY_KIND_PARENTS = (("ontology", "effective_lists"), ("relationships",))


def _suffixed(node: Mapping[str, Any]) -> List[str]:
    return [k for k in node if isinstance(k, str) and k.endswith((ORIGINS_SUFFIX, REMOVED_SUFFIX))]


def _check_kind_key(parent: Mapping[str, Any], key: str, where: str, kinds_here: Sequence[str]) -> None:
    suffix = ORIGINS_SUFFIX if key.endswith(ORIGINS_SUFFIX) else REMOVED_SUFFIX
    base, value, at = key[: -len(suffix)], parent[key], f"{where}.{key}" if where else key
    if base not in kinds_here:
        raise PackShapeRefusal(f"[i] {at}: an origin key beside {base!r}, which is not a kind list the bundle's "
                               f"entry_effects names here ({', '.join(kinds_here) or 'none'})")
    entries = parent.get(base)
    if not isinstance(entries, list):
        raise PackShapeRefusal(f"[i] {at}: beside no kind list {base!r} (an origin record describes a list present "
                               "beside it)")
    if not isinstance(value, list):
        raise PackShapeRefusal(f"[c] {at}: an array, got {type(value).__name__}")
    if suffix == ORIGINS_SUFFIX and len(value) != len(entries):
        raise PackShapeRefusal(f"[c] {at}: {len(value)} origin record(s) for {len(entries)} entr(y/ies) of {base}; "
                               "the array is parallel to the list (I19)")


def strip_kind_origins(compiled: Mapping[str, Any]) -> Dict[str, Any]:
    """Rulings I52 and I57: the compiled bundle with every kind list's ``__origins`` / ``__removed`` checked (I20's
    rules: beside a kind list present in the same mapping, an array, origins parallel to the list) and REMOVED, so no
    reader ever meets them and extraction is what it was without them.

    The kind lists are the ones the bundle's own ``entry_effects`` header names (``compile.kind_lists``), so a kind
    a later schema adds is stripped with no change here. In a mapping that holds a kind list, an origin key beside
    anything else is refused. A bundle with no ``entry_effects`` accepts no origin key under
    ``ontology.effective_lists.<T>`` or ``relationships.<R>``. A bundle without origin keys is returned as a copy of
    the top level (no nested copy)."""
    from kgspin_core.compile.kind_lists import EntryEffectsMalformed, kind_parents
    out: Dict[str, Any] = dict(compiled)
    parents: Dict[Tuple[str, ...], Tuple[Mapping[str, Any], List[str]]] = {}
    if "entry_effects" in compiled:
        try:
            reached = list(kind_parents(compiled))
        except EntryEffectsMalformed as exc:
            raise PackShapeRefusal(f"[i] entry_effects: {exc}") from exc
        for _kind, path, parent, leaf in reached:
            leaves = parents.setdefault(path, (parent, []))[1]
            if leaf not in leaves:
                leaves.append(leaf)
    else:
        for base in _LEGACY_KIND_PARENTS:
            node: Any = compiled
            for seg in base:
                node = node.get(seg) if isinstance(node, Mapping) else None
            if isinstance(node, Mapping):
                for k, v in node.items():
                    if isinstance(v, Mapping):
                        parents[base + (str(k),)] = (v, [])
    for path, (parent, kinds_here) in parents.items():
        keys = _suffixed(parent)
        if not keys:
            continue
        for key in keys:
            _check_kind_key(parent, key, ".".join(path), kinds_here)
        # copy each mapping on the way down to this parent (the input is never mutated)
        at: Dict[str, Any] = out
        for seg in path:
            at[seg] = dict(at[seg])
            at = at[seg]
        for key in keys:
            del at[key]
    return out


def _check_origin_key(key: str, value: Any, lists: Mapping[str, Any]) -> None:
    """I20: ``F__origins`` / ``F__removed`` beside the declared field ``F`` (I19's shape; the interface's
    ``kgspin_interface.compiled_lists`` is the full model). Checked here: the field is declared and present, and the
    arrays are parallel to it (``__origins``: one record per entry, per map key; one record for a single), so a
    reader never meets an origin array that does not describe its field."""
    suffix = ORIGINS_SUFFIX if key.endswith(ORIGINS_SUFFIX) else REMOVED_SUFFIX
    base = key[: -len(suffix)]
    where = f"{NEW_SHAPE_KEY}.{key}"
    f = LIST_FIELDS.get(base)
    if f is None or not f.path.startswith(VOCABULARY_PREFIX):
        raise PackShapeRefusal(f"[i] {where}: an origin key for {base!r}, which is not a vocabulary list field core "
                               f"reads (I20: only a declared field's two suffix keys sit beside it)")
    if base not in lists:
        raise PackShapeRefusal(f"[i] {where}: beside no field {base!r} (an origin record describes a field present in "
                               f"{NEW_SHAPE_KEY})")
    field = lists[base]
    if f.entry_type == SINGLE:
        if suffix == REMOVED_SUFFIX:
            raise PackShapeRefusal(f"[i] {where}: a single-value field has no removed record (I19)")
        if not isinstance(value, Mapping):
            raise PackShapeRefusal(f"[c] {where}: a single field's origin is ONE record, got {type(value).__name__}")
        return
    if f.entry_type == MAP:
        if not isinstance(value, Mapping) or not isinstance(field, Mapping):
            raise PackShapeRefusal(f"[c] {where}: a map field's {suffix} is {{key: array}}")
        if suffix == ORIGINS_SUFFIX:
            for k, arr in value.items():
                if not isinstance(arr, (list, tuple)) or len(arr) != len(field.get(k) or ()):
                    raise PackShapeRefusal(f"[c] {where}.{k}: not parallel to {base}.{k}")
        return
    if not isinstance(value, (list, tuple)):
        raise PackShapeRefusal(f"[c] {where}: an array, got {type(value).__name__}")
    if suffix == ORIGINS_SUFFIX and len(value) != len(field):
        raise PackShapeRefusal(f"[c] {where}: {len(value)} origin record(s) for {len(field)} entr(y/ies) of {base}; "
                               f"the array is parallel to the field (I2)")


def _check_list_record(compiled: Mapping[str, Any]) -> None:
    """I20: the resolver's record (``files`` with sha256, ``includes``, ``resolver``) sits at
    ``compile_provenance.list_fields``. It is not required (a hand-written compiled bundle may carry none); when
    present it is a record of those three keys."""
    rec = (compiled.get("compile_provenance") or {}).get(NEW_SHAPE_KEY)
    if rec is None:
        return
    if not isinstance(rec, Mapping) or set(rec) - {"files", "includes", "resolver"}:
        raise PackShapeRefusal(f"[i] compile_provenance.{NEW_SHAPE_KEY}: the resolver record {{files, includes, "
                               f"resolver}} (I20), got {sorted(rec) if isinstance(rec, Mapping) else rec!r}")
    for ident, entry in (rec.get("files") or {}).items():
        sha = entry.get("sha256") if isinstance(entry, Mapping) else None
        if not (isinstance(sha, str) and len(sha) == 64):
            raise PackShapeRefusal(f"[i] compile_provenance.{NEW_SHAPE_KEY}.files.{ident}: no sha256")


def surface_pack_source(compiled: Mapping[str, Any]) -> Mapping[str, Any]:
    """The RAW lists a surface-v2 state-export cut key hashes (``flow/state_export``): the declared fields' content
    only (the origin records beside them, I20, are provenance, not content of a cut key)."""
    return {k: v for k, v in (compiled.get(NEW_SHAPE_KEY) or {}).items()
            if not str(k).endswith((ORIGINS_SUFFIX, REMOVED_SUFFIX))}
