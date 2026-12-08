"""The shared block renderers — ONE rendering of each block, whichever task.

A block is a list rendered from bundle fields: the entity-type definitions, the
relationship definitions, the examples and the self-reference tokens. Each has
exactly one line format (the inventory found three relationship-line formats in
three repos; this is the one). The prose AROUND a block lives in the template
file; a block renders data only.

    type line          - NAME: definition
                       - NAME (a kind of PARENT): definition     (parent is a declared type)
                       - NAME                                    (``type_definitions`` off: names only)
    relationship line  - name (SUBJ | SUBJ -> OBJ): definition
                       - name (A <-> B): definition              (direction: undirected)
                       - name (any -> OBJ): definition           (a seat that names no type)
    anchor line        - NAME: anchors "a", "b"; keywords "c"    (type; parts it declares)
                       - name: anchors "a"; cues "b", "c"        (relationship)
    threshold line     - NAME: confidence_floor 0.5              (type)
                       - name: confidence_floor model_proposal 0.4, cue_claim 0.1; signal_strength 0.3;
                         cue_threshold 1; cue_weights "b" 0.5, "c" 0.5   (relationship; parts it declares)
"""
from __future__ import annotations

import json
from typing import Iterable, Optional, Sequence

from kgspin_core.prompting.fields import CueFields, PromptFields, RelationshipField, TypeField
from kgspin_core.prompting.slots import PromptRefused

__all__ = [
    "type_line",
    "relationship_line",
    "type_definitions_block",
    "relationship_definitions_block",
    "examples_block",
    "self_reference_block",
    "verdict_vocabulary_block",
    "signature_types",
    "anchor_block",
    "threshold_block",
]


def _seat(types: Sequence[str]) -> str:
    return " | ".join(types) if types else "any"


def type_line(t: TypeField, fields: PromptFields, *, definitions: bool = True) -> str:
    if not definitions:
        return f"- {t.name}"
    parent = fields.domain_parent.get(t.name)
    kind = f" (a kind of {parent})" if parent else ""
    return f"- {t.name}{kind}: {t.definition}"


def relationship_arrow(r: RelationshipField) -> str:
    """The arrow a prompt draws for a predicate: derived from its declared
    ``direction`` — ``<->`` undirected, ``->`` directed."""
    return "<->" if r.direction == "undirected" else "->"


def relationship_line(r: RelationshipField) -> str:
    arrow = relationship_arrow(r)
    return f"- {r.name} ({_seat(r.subject_types)} {arrow} {_seat(r.object_types)}): {r.definition}"


def signature_types(fields: PromptFields, predicate: str) -> list:
    """The declared types a predicate's seats name, subject seat first, each once."""
    rel = fields.relationship(predicate)
    return list(dict.fromkeys(list(rel.subject_types) + list(rel.object_types)))


def type_definitions_block(fields: PromptFields, only: Optional[Iterable[str]] = None,
                           *, definitions: bool = True) -> str:
    """Every type, in the artifact's order; ``only`` restricts to those names (a
    grader shows the types of one signature). A name ``only`` asks for that the
    artifact does not declare REFUSES. ``definitions=False`` renders the names only."""
    if only is None:
        chosen = list(fields.types)
    else:
        chosen = [fields.type(name) for name in only]
    return "\n".join(type_line(t, fields, definitions=definitions) for t in chosen)


def relationship_definitions_block(fields: PromptFields, only: Optional[Iterable[str]] = None) -> str:
    chosen = list(fields.relationships) if only is None else [fields.relationship(n) for n in only]
    return "\n".join(relationship_line(r) for r in chosen)


def _quoted(values: Iterable[str]) -> str:
    return ", ".join(json.dumps(v, ensure_ascii=False) for v in values)


def _pair(p) -> str:
    note = f" ({p['note']})" if p.get("note") else ""
    return f"{json.dumps(p['subject'], ensure_ascii=False)} -> {json.dumps(p['object'], ensure_ascii=False)}{note}"


def examples_block(fields: PromptFields, *, types: Optional[Iterable[str]] = None,
                   relationships: Optional[Iterable[str]] = None) -> str:
    """The declared examples, one line per type / relationship that has any.

    REFUSES when the artifact declares none at all: a prompt that asked for
    examples and silently got an empty section would read as a toggle that did
    nothing.
    """
    tlist = list(fields.types) if types is None else [fields.type(n) for n in types]
    rlist = list(fields.relationships) if relationships is None else [fields.relationship(n) for n in relationships]
    lines = []
    for t in tlist:
        parts = []
        if t.positive_examples:
            parts.append(f"is: {_quoted(t.positive_examples)}")
        if t.negative_examples:
            parts.append(f"is not: {_quoted(t.negative_examples)}")
        if parts:
            lines.append(f"- {t.name} " + "; ".join(parts))
    for r in rlist:
        parts = []
        if r.positive_examples:
            parts.append("is: " + "; ".join(_pair(p) for p in r.positive_examples))
        if r.negative_examples:
            parts.append("is not: " + "; ".join(_pair(p) for p in r.negative_examples))
        if parts:
            lines.append(f"- {r.name} " + " | ".join(parts))
    if not lines:
        raise PromptRefused("include_examples is on but the artifact declares no positive_examples "
                            "or negative_examples on any type or relationship in scope")
    return "\n".join(lines)


def self_reference_block(tokens: Sequence[str]) -> str:
    """The declared self-reference tokens, quoted, or '' when there are none."""
    toks = [str(t) for t in tokens if str(t).strip()]
    return _quoted(toks)


def verdict_vocabulary_block(vocabulary) -> str:
    return "\n".join(f"- {v['token']}: {v['meaning']}" for v in vocabulary)


def _num(value: float) -> str:
    return format(float(value), "g")


def anchor_block(cues: CueFields) -> str:
    """The declared anchor, keyword and cue TOKENS, one line per type / relationship that
    declares any; no weight, threshold or floor (M2 shows the words without the numbers).

    REFUSES when nothing in the artifact declares a token: a template that asked for the
    anchors and silently got an empty section would read as an arm that changed nothing."""
    lines = []
    for t in cues.types:
        parts = []
        if t.anchors:
            parts.append(f"anchors {_quoted(t.anchors)}")
        if t.keywords:
            parts.append(f"keywords {_quoted(t.keywords)}")
        if parts:
            lines.append(f"- {t.name}: " + "; ".join(parts))
    for r in cues.relationships:
        parts = []
        if r.anchors:
            parts.append(f"anchors {_quoted(r.anchors)}")
        if r.cue_tokens:
            parts.append(f"cues {_quoted(r.cue_tokens)}")
        if parts:
            lines.append(f"- {r.name}: " + "; ".join(parts))
    if not lines:
        raise PromptRefused("the template names {anchor_block} but the artifact declares no anchor, "
                            "keyword or cue token on any type or relationship")
    return "\n".join(lines)


def threshold_block(cues: CueFields) -> str:
    """The numeric thresholds the artifact declares, one line per type / relationship that
    declares any. REFUSES when the artifact declares none."""
    lines = []
    for t in cues.types:
        if t.confidence_floor is not None:
            lines.append(f"- {t.name}: confidence_floor {_num(t.confidence_floor)}")
    for r in cues.relationships:
        parts = []
        if r.confidence_floor:
            parts.append("confidence_floor " + ", ".join(f"{k} {_num(v)}" for k, v in r.confidence_floor))
        if r.signal_strength is not None:
            parts.append(f"signal_strength {_num(r.signal_strength)}")
        if r.cue_threshold is not None:
            parts.append(f"cue_threshold {_num(r.cue_threshold)}")
            parts.append("cue_weights " + ", ".join(
                f"{json.dumps(tok, ensure_ascii=False)} {_num(w)}" for tok, w in zip(r.cue_tokens, r.cue_weights)))
        if parts:
            lines.append(f"- {r.name}: " + "; ".join(parts))
    if not lines:
        raise PromptRefused("the template names {threshold_block} but the artifact declares no "
                            "confidence floor, signal strength or cue threshold")
    return "\n".join(lines)
