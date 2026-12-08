"""THE renderer — one mechanism for every prompt.

``str.format_map`` over a slot dictionary whose missing-hook records every slot
the text names and nobody supplied; the render then REFUSES naming them
(ported from ``flow/agentic_bindings._Slots``; the condition: "every
declared placeholder rendered, asserted through this hook, never by counting
braces").

:func:`render` renders a package template for one task: the toggles in force
pick the sections, the shared blocks fill the domain's slots from ONE
:class:`~kgspin_core.prompting.fields.PromptFields`, and the caller supplies the
per-call slots (the chunk, the entity map, the candidate). :func:`slot_values`
is the same slot filling for a flow's INLINE template (the transition window),
so an inline template and a package template draw on one reader and one set of
blocks.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

from kgspin_core.flow import placeholders as _ph
from kgspin_core.prompting import blocks
from kgspin_core.prompting.fields import PromptFields
from kgspin_core.prompting.schemas import (correction_schema, extraction_schema, grading_schema,
                                           pre_module_schema, prospecting_schema)
from kgspin_core.prompting.slots import PromptRefused, validate_toggles
from kgspin_core.prompting.templates import Section, Template

__all__ = ["Slots", "format_slots", "RenderedPrompt", "render", "effective_toggles", "slot_values",
           "neutralize_delimiters"]


class Slots(dict):
    """The rendering dictionary; ``missing`` records every slot nobody supplied."""

    def __init__(self, values: Mapping[str, Any]):
        super().__init__(values)
        self.missing: List[str] = []

    def __missing__(self, key):
        self.missing.append(key)
        return "{" + key + "}"


def format_slots(text: str, values: Mapping[str, Any], *, where: str = "prompt template") -> str:
    """``text.format_map(values)``; a slot the text names and ``values`` lacks REFUSES."""
    slots = Slots(values)
    rendered = text.format_map(slots)
    if slots.missing:
        raise PromptRefused(f"{where} uses placeholder(s) the caller supplied no value for: "
                            f"{sorted(set(slots.missing))} — every declared placeholder must render")
    return rendered


@dataclass(frozen=True)
class RenderedPrompt:
    text: str
    template_id: str
    template_version: int
    template_sha256: str
    task: str
    toggles: Mapping[str, Any]
    sections: Sequence[str]
    fields_digest: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def prompt_sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    def stamp(self) -> Dict[str, Any]:
        """What the run ledger records for this prompt."""
        return {"template_id": self.template_id, "template_version": self.template_version,
                "template_sha256": self.template_sha256, "task": self.task,
                "toggles": dict(self.toggles), "sections": list(self.sections),
                "fields_digest": self.fields_digest, "prompt_sha256": self.prompt_sha256}


def effective_toggles(template: Template, task: str, overrides: Optional[Mapping[str, Any]] = None,
                      *, profile: Optional[str] = None) -> Dict[str, Any]:
    """The task's defaults, then the named ``profile``'s toggles, then ``overrides``."""
    if task not in template.tasks:
        raise PromptRefused(
            f"prompt template {template.ref} declares no sections for task {task!r} (it renders "
            f"{sorted(template.tasks)}); a caller migrating a {task!r} prompt adds them in a new "
            f"template version")
    toggles = dict(template.tasks[task].defaults)
    if profile:
        spec = template.profiles.get(profile)
        if spec is None:
            raise PromptRefused(f"prompt template {template.ref} declares no profile {profile!r} "
                                f"(declared: {sorted(template.profiles)})")
        if task not in spec.tasks:
            raise PromptRefused(f"profile {profile!r} of {template.ref} is declared for tasks "
                                f"{list(spec.tasks)}, not {task!r}")
        toggles.update(dict(spec.toggles))
    toggles.update(dict(overrides or {}))
    validate_toggles(toggles, where=f"prompt template {template.ref} task {task!r}")
    # Evidence shape (c): a sentence number names a line of the numbered layout,
    # so the shape without that layout would ask for a number the model was never shown
    if (toggles.get("evidence_shape") == "quote_and_positions"
            and toggles.get("chunk_layout", "plain") != "numbered_sentences"):
        raise PromptRefused(f"prompt template {template.ref} task {task!r}: evidence_shape "
                            f"quote_and_positions asks for sentence numbers, so it needs chunk_layout "
                            f"numbered_sentences (got {toggles.get('chunk_layout', 'plain')!r})")
    return toggles


def _pre_module_values(fields: PromptFields, fmt: Mapping[str, Any],
                       guardrails: Optional[Mapping[str, str]]) -> Dict[str, str]:
    """Main a65a214a1's inline slot filling, in the line formats the template
    file declares (``formats.pre_module``): every type and relationship sorted
    by name, types by name only, and the pre-module schema. The persona slot is
    filled by the caller's ``persona_source`` as for any other format.

    ``{arrow}`` in ``relationship_line`` (agentic@2) is
    :func:`blocks.relationship_arrow` — the relationship's declared ``direction``;
    a line format that names no ``{arrow}`` (agentic@1, main's words) ignores it."""
    types = sorted(fields.type_names)
    rels = sorted(fields.relationships, key=lambda r: r.name)
    joiner, any_seat = str(fmt["seat_joiner"]), str(fmt["any_seat"])
    lines = [str(fmt["type_line"]).format(name=t) for t in types]
    for r in rels:
        lines.append(str(fmt["relationship_line"]).format(
            name=r.name, arrow=blocks.relationship_arrow(r),
            subject_types=joiner.join(r.subject_types) or any_seat,
            object_types=joiner.join(r.object_types) or any_seat,
            definition=str(fmt["definition"]).format(definition=r.definition) if r.definition else ""))
    names = ", ".join(r.name for r in rels)
    return {
        "domain_field_definitions": "\n".join(lines),
        "domain_schema": pre_module_schema(types, [r.name for r in rels]),
        "domain_pre_prompt": str((guardrails or {}).get("pre_prompt") or ""),
        "domain_post_prompt": str((guardrails or {}).get("post_prompt") or ""),
        "predicate_roster": names,
        "entity_type_roster": ", ".join(types),
        "relationship_class_roster": names,
        "domain_schema_yaml": "",
        "relationship_patterns_block": "",
        "type_definition": "",
    }


def slot_values(fields: PromptFields, toggles: Mapping[str, Any], *, task: str,
                self_reference_type: str = "", predicate: Optional[str] = None,
                guardrails: Optional[Mapping[str, str]] = None,
                formats: Optional[Mapping[str, Mapping[str, Any]]] = None,
                endpoint_types: Sequence[str] = ()) -> Dict[str, str]:
    """Every domain-filled slot, from ONE reader and ONE set of blocks.

    For a grading task ``predicate`` names the candidate's relationship; the
    relationship and type blocks then show that relationship and the types its
    seats name. ``guardrails`` carries the legacy ``domain_pre_prompt`` /
    ``domain_post_prompt`` slot values an inline flow template may still name.
    For a prospecting task ``predicate`` names the seed's relationship, as for
    grading, and ``endpoint_types`` adds the seed's own endpoint types (a child
    of a seat's type) to the type block; an undeclared one REFUSES by name.
    """
    grading = task == "grade"
    prospecting = task == "prospect"
    if grading or prospecting:
        if not predicate:
            raise PromptRefused(f"a {'grading' if grading else 'prospecting'} prompt needs the "
                                f"{'candidate' if grading else 'seed'}'s predicate")
        rel_names: Optional[List[str]] = [predicate]
        type_names: Optional[List[str]] = list(dict.fromkeys(
            blocks.signature_types(fields, predicate) + [str(t) for t in endpoint_types if t]))
    else:
        rel_names = type_names = None
    type_block = blocks.type_definitions_block(fields, type_names,
                                               definitions=toggles.get("type_definitions") is not False)
    rel_block = blocks.relationship_definitions_block(fields, rel_names)
    values: Dict[str, str] = {
        "persona_prompt": (fields.description if toggles.get("persona_source") == "description"
                           else fields.persona) or "",
        "domain_name": fields.domain,
        "entity_type_roster": ", ".join(fields.type_names),
        "predicate_roster": ", ".join(fields.relationship_names),
        "relationship_class_roster": ", ".join(fields.relationship_names),
        "type_definitions_block": type_block,
        "relationship_definitions_block": rel_block,
        "self_reference_block": blocks.self_reference_block(fields.self_reference),
        "self_reference_type": self_reference_type,
        "examples_block": (blocks.examples_block(fields, types=type_names, relationships=rel_names)
                           if toggles.get("include_examples") else ""),
    }
    if prospecting:
        values["max_queries"] = str(int(toggles.get("max_queries") or 0))
        values["output_schema"] = prospecting_schema()
    elif grading:
        vocab = toggles.get("verdict_vocabulary") or ()
        if not vocab:
            raise PromptRefused("a grading prompt needs a verdict_vocabulary")
        values["verdict_vocabulary"] = blocks.verdict_vocabulary_block(vocab)
        values["rubric"] = str(toggles.get("rubric") or "")
        values["step_budget"] = str(int(toggles.get("step_budget") or 0))
        values["output_schema"] = grading_schema(vocab)
    elif task == "correct":
        # Arm M4: drops with reasons, adds with evidence
        values["output_schema"] = correction_schema(fields)
    else:
        schema = extraction_schema(fields, toggles, self_reference_type=self_reference_type)
        values["output_schema"] = schema
        # The transition window: the legacy slots an inline flow template names
        # are filled by the SAME blocks — the definitions now carry definitions.
        values["domain_field_definitions"] = (
            "Entity types:\n" + type_block + "\nRelationships:\n" + rel_block)
        values["domain_schema"] = schema
        values["domain_pre_prompt"] = str((guardrails or {}).get("pre_prompt") or "")
        values["domain_post_prompt"] = str((guardrails or {}).get("post_prompt") or "")
        if toggles.get("slot_format", "blocks") != "blocks":
            fmt = (formats or {}).get(toggles["slot_format"])
            if fmt is None:
                raise PromptRefused(f"slot_format {toggles['slot_format']!r} needs the template's "
                                    f"formats.{toggles['slot_format']} block")
            values.update(_pre_module_values(fields, fmt, guardrails))
    return values


def _holds(section: Section, toggles: Mapping[str, Any], values: Mapping[str, Any]) -> bool:
    for key, want in section.when.items():
        if key == "present":
            if any(not str(values.get(s, "") or "").strip() for s in (want if isinstance(want, list) else [want])):
                return False
        elif key == "absent":
            if any(str(values.get(s, "") or "").strip() for s in (want if isinstance(want, list) else [want])):
                return False
        elif key == "positive":
            if any(int(toggles.get(t) or 0) <= 0 for t in (want if isinstance(want, list) else [want])):
                return False
        else:
            allowed = want if isinstance(want, list) else [want]
            if toggles.get(key) not in allowed:
                return False
    return True


def _stem(delimiter: str) -> str:
    return delimiter.split("{slot}")[0].strip()


def neutralize_delimiters(template: Template, value: str) -> str:
    """``value`` with every occurrence of the template's trust-boundary open or
    close stem replaced, so untrusted text can never close (or re-open) the
    boundary it is wrapped in.
    Text that carries no delimiter is returned unchanged, byte for byte."""
    for stem in sorted({_stem(template.trust_close), _stem(template.trust_open)}, key=len, reverse=True):
        if stem and stem.lower() in value.lower():
            value = re.sub(re.escape(stem), "[delimiter removed]", value, flags=re.IGNORECASE)
    return value


def _wrap(template: Template, name: str, value: str) -> str:
    return (template.trust_open.replace("{slot}", name) + "\n" + neutralize_delimiters(template, value) + "\n"
            + template.trust_close.replace("{slot}", name))


def render(template: Template, fields: PromptFields, *, task: str,
           toggles: Optional[Mapping[str, Any]] = None, values: Optional[Mapping[str, Any]] = None,
           predicate: Optional[str] = None, profile: Optional[str] = None,
           guardrails: Optional[Mapping[str, str]] = None) -> RenderedPrompt:
    """Render ``template`` for ``task``.

    ``toggles`` override the task's defaults; ``values`` are the per-call slots
    (``chunk_text``, ``i``, ``n``, ``entity_map`` for extraction; ``subject``,
    ``predicate``, ``object``, ``passage`` for grading). A slot an active
    section names that nobody supplied REFUSES by name.
    """
    effective = effective_toggles(template, task, toggles, profile=profile)
    filled = slot_values(fields, effective, task=task, self_reference_type=template.self_reference_type,
                         predicate=predicate or (values or {}).get("predicate"),
                         guardrails=guardrails, formats=template.formats,
                         endpoint_types=([(values or {}).get("subject_type"), (values or {}).get("object_type")]
                                         if task == "prospect" else ()))
    for key, value in (values or {}).items():
        filled[key] = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    layout = effective.get("layout", "sections")
    active = [s for s in template.sections
              if task in s.tasks and s.layout == layout and _holds(s, effective, filled)]
    render_values = dict(filled)
    if effective.get("trust_boundary"):
        for name in _ph.UNTRUSTED_SLOTS:
            if name in render_values and any(name in s.slots for s in active):
                render_values[name] = _wrap(template, name, str(render_values[name]))
    parts: List[str] = []
    for section in active:
        text = format_slots(section.text, render_values,
                            where=f"prompt template {template.ref} section {section.id!r}")
        parts.append(text if not parts else section.joiner + text)
    return RenderedPrompt(text="".join(parts), template_id=template.id, template_version=template.version,
                          template_sha256=template.sha256, task=task, toggles=effective,
                          sections=tuple(s.id for s in active), fields_digest=fields.digest())
