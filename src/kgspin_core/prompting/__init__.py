"""ONE shared prompt template for every agentic prompt.

The templates are the same and never copied: where tuning and judging need different
nuance, that nuance is a templated variable, inserted or toggled.

A package of cohesive submodules, one responsibility each:

=============  =================================================================
``slots``      the slot vocabulary (declared in ``flow/placeholders.py``) and the toggles
``fields``     ONE bundle field reader over ``NativeBundle``; a missing definition refuses
``blocks``     ONE rendering of each shared block (types, relationships, examples, self-reference)
``schemas``    ONE output schema per task family, shaped by the toggles
``templates``  the versioned template files and their loader (id, version, sha256)
``render``     THE renderer: ``format_map`` with missing-slot refusal
``chunk``      ONE chunker: paragraph, then line, then sentence
``enforce``    ONE enforcer: type / predicate / seat (+ parents), optional filters; refuses
``prospect``   the prospect task's inputs (seed, target corpus) and its reply contract
=============  =================================================================

ADR: docs/architecture/decisions/ADR-*-one-shared-prompt-template.md.
"""
from kgspin_core.prompting.chunk import Window, chunk_windows
from kgspin_core.prompting.enforce import Enforcer, EnforcerConfig, Refusal
from kgspin_core.prompting.fields import MissingField, PromptFields, read_fields
from kgspin_core.prompting.prospect import (ProspectReply, ProspectReplyRefused, ProspectSeed, ProspectTarget,
                                            parse_prospect_reply, render_prospect, target_from_genre)
from kgspin_core.prompting.render import RenderedPrompt, format_slots, render, slot_values
from kgspin_core.prompting.slots import SLOTS, TASKS, TOGGLES, PromptRefused
from kgspin_core.prompting.templates import Template, is_template_ref, load_template

__all__ = [
    "Enforcer", "EnforcerConfig", "MissingField", "PromptFields", "PromptRefused", "ProspectReply",
    "ProspectReplyRefused", "ProspectSeed", "ProspectTarget", "Refusal",
    "RenderedPrompt", "SLOTS", "TASKS", "TOGGLES", "Template", "Window", "chunk_windows",
    "format_slots", "is_template_ref", "load_template", "parse_prospect_reply", "read_fields", "render",
    "render_prospect", "slot_values", "target_from_genre",
]
