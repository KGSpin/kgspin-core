"""ONE output schema per task family, shaped by the toggles in force.

Extraction (``extract`` / ``propose``) is ONE superset: nested
``subject{text, entity_type}`` / ``predicate`` / ``object{…}``, plus
``confidence`` and ``evidence`` when toggled, ``unlisted_relations`` when
``open_world``, and ``updated_entity_map`` when the caller keeps a map (core
parsed that field for a year without ever asking for it). ``schema_core_only``
drops confidence, evidence and ``updated_entity_map`` from the schema alone. Grading is
``{truth, reason}`` over the declared verdict vocabulary. Prospecting is
``{queries: [...], skip, skip_reason}``.

The schema is STRUCTURE: its keys are the parser's contract, so they live beside
the parser's owner and not in template prose. The values are type hints built
from the bundle's own rosters.
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Optional, Sequence

from kgspin_core.prompting.fields import PromptFields

__all__ = ["extraction_schema", "grading_schema", "pre_module_schema", "prospecting_schema", "PARSED_KEYS",
           "PROSPECT_KEYS", "PROSPECT_QUERY_KEYS", "SPECIFICITY", "RELATION_EVIDENCE_KEYS",
           "ENTITY_EVIDENCE_KEYS"]

#: The top-level keys an extraction reply may carry (the parser's contract).
PARSED_KEYS = ("entities", "relationships", "unlisted_relations", "updated_entity_map")
#: The keys a prospecting reply carries, and each query's keys (the parser's contract,
#: ``kgspin_core.prompting.prospect.parse_prospect_reply``).
PROSPECT_KEYS = ("queries", "skip", "skip_reason")
PROSPECT_QUERY_KEYS = ("text", "rationale", "terms", "window", "target_corpus", "specificity")
#: The keys
#: a relation's OPTIONAL ``evidence`` object may carry — a verbatim quote and/or
#: character positions into the window the model was shown. A bare string
#: ``evidence`` (the ``evidence_required`` rendering below) is read as the quote.
#: Declared here because they are the parser's contract; the engine renders no
#: prompt text for them (prompts = template + bundle definitions).
#: ``sentence_index`` (evidence shape (c))
#: names a line of the ``numbered_sentences`` layout; with it, ``char_start`` /
#: ``char_end`` are offsets inside THAT sentence, not the window.
RELATION_EVIDENCE_KEYS = ("quote", "sentence_index", "char_start", "char_end")
#: The keys an entity's OPTIONAL ``evidence`` object may carry (window offsets
#: of the surface as written). Declared only: no step reads it yet (entity-side
#: validation is a declared follow-on, not this sprint).
ENTITY_EVIDENCE_KEYS = ("surface_start", "surface_end")
#: How specific a query's leading term is.
SPECIFICITY = ("named", "category")


def _one_of(names: Sequence[str]) -> str:
    return "<one of: " + ", ".join(names) + ">"


def extraction_schema(fields: PromptFields, toggles: Mapping[str, Any],
                      *, self_reference_type: Optional[str] = None) -> str:
    types = list(fields.type_names)
    if toggles.get("self_reference_mode") == "emit" and self_reference_type:
        types.append(self_reference_type)
    member = {"text": "<name exactly as written>", "entity_type": _one_of(types)}
    entity: dict = dict(member)
    rel: dict = {"subject": dict(member), "predicate": _one_of(list(fields.relationship_names)),
                 "object": dict(member)}
    extras = not toggles.get("schema_core_only")
    if extras and toggles.get("confidence"):
        entity["confidence"] = 0.9
        rel["confidence"] = 0.8
    if extras and toggles.get("evidence_shape") == "quote_and_positions":
        # Evidence shape (c): the keys the template's evidence_positions section names
        rel["evidence"] = {"quote": "<the exact sentence, without its number>", "sentence_index": 0,
                           "char_start": 0, "char_end": 0}
    elif extras and toggles.get("evidence_required"):
        rel["evidence"] = "<the exact sentence from the text>"
    scope = toggles.get("scope", "both")
    out: dict = {
        "entities": [entity],
        "relationships": [] if scope == "entities" else [rel],
    }
    if toggles.get("open_world") and scope != "entities":
        out["unlisted_relations"] = [{"subject": {"text": "<name>"}, "label": "<short label of your own>",
                                      "object": {"text": "<name>"},
                                      **({"evidence": "<the exact sentence from the text>"}
                                         if extras and toggles.get("evidence_required") else {})}]
    if extras and toggles.get("keep_entity_map"):
        out["updated_entity_map"] = [["<name>", "<entity_type>"]]
    return json.dumps(out, ensure_ascii=False)


def grading_schema(vocabulary) -> str:
    return json.dumps({"truth": _one_of([v["token"] for v in vocabulary]),
                       "reason": "<one sentence, at most 30 words>"}, ensure_ascii=False)


def pre_module_schema(types: Sequence[str], relationships: Sequence[str]) -> str:
    """Main a65a214a1's inline extraction schema (the ``pre_module`` slot format):
    the rosters as given (the caller sorts them), no confidence, evidence or
    entity-map keys. The parser reads the same member fields as the superset."""
    return json.dumps({
        "entities": [{"text": "<surface as written>", "entity_type": _one_of(list(types))}],
        "relationships": [{"subject": {"text": "<surface>", "entity_type": "<type>"},
                           "predicate": _one_of(list(relationships)),
                           "object": {"text": "<surface>", "entity_type": "<type>"}}],
    }, ensure_ascii=False)


def correction_schema(fields: PromptFields) -> str:
    """The correct task's reply: the prior
    relationships to drop, each with its reason, and the relationships to add, each with
    located evidence (quote, sentence number, positions inside that sentence)."""
    member = {"text": "<name exactly as the text writes it>", "entity_type": _one_of(list(fields.type_names))}
    return json.dumps({
        "drop": [{"subject": "<as listed>", "predicate": "<as listed>", "object": "<as listed>",
                  "reason": "<one sentence: what the text states instead>"}],
        "add": [{"subject": member, "predicate": _one_of(list(fields.relationship_names)), "object": member,
                 "evidence": {"quote": "<the exact sentence that states it, without its number>",
                              "sentence_index": 0, "char_start": 0, "char_end": 0}}],
    }, ensure_ascii=False)


def prospecting_schema() -> str:
    """The prospect task's reply: up to ``max_queries`` queries, or a skip with its reason."""
    query = {"text": "<the search query>",
             "rationale": "<one sentence: why these terms find documents about the relation>",
             "terms": ["<a search term the query is built from>"],
             "window": {"start": "<YYYY-MM-DD, not before the date window's start>",
                        "end": "<YYYY-MM-DD, not after the date window's end>"},
             "target_corpus": "<the target corpus name, exactly as given>",
             "specificity": _one_of(list(SPECIFICITY))}
    return json.dumps({"queries": [query], "skip": False,
                       "skip_reason": "<empty, or why the relation cannot be searched for>"},
                      ensure_ascii=False)
