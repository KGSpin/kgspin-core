"""Unified entity-detection package — TYPES ONLY.

Phase A delivered the contract + types + collapse machinery; Phases B–E
ported the 6 zero-LLM pipelines onto it. Those six pipelines were the legacy
extractor path, which has since been deleted.

What this ``__init__`` re-exported was the legacy DISPATCH surface: the
producers/enrichers (``adapters``), the per-tier ``plans``, the collapse
driver (``quantum_collapse``), ``detect_entities``, ``span_reconciliation``
and the L-Module rule. Every one of them was reachable ONLY from an
``execution.extractors.*`` entrypoint, and re-exporting them here was what
kept them alive to a fixed-point deletion — nothing in ``src/`` imported this
package root at all.

The types stay: they are the entity-detection vocabulary, and the v6.3 flow engine's
detection bindings speak it.
"""

from .types import (
    AnchorBinding,
    AnchorContext,
    CollapseContext,
    CollapseRule,
    CollapseRuleSet,
    CrossSourceAlgebraError,
    Decision,
    EnricherSpec,
    EntityDetectionPlan,
    GLiNERHint,
    GSTHint,
    HarvesterHint,
    NLIHint,
    ProducerSpec,
    ProtoEntity,
    SpacyHint,
)

__all__ = [
    "AnchorBinding",
    "AnchorContext",
    "CollapseContext",
    "CollapseRule",
    "CollapseRuleSet",
    "CrossSourceAlgebraError",
    "Decision",
    "EnricherSpec",
    "EntityDetectionPlan",
    "GLiNERHint",
    "GSTHint",
    "HarvesterHint",
    "NLIHint",
    "ProducerSpec",
    "ProtoEntity",
    "SpacyHint",
]
