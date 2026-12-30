"""What the zero-shot name detector is asked for, and how its answers are read.

The detector finds what its labels say, so the labels are the bundle's words: each type's declared
``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.model_label``, asked together in one call, every hit mapped back to its type.
A type that declares no ``model_label`` is not asked about; anchors, keywords, master data and spaCy still type it.

A plan may be restricted to some types: a span claimed for one relationship is evidence about that relationship's
seats only, so the detector is asked for those types alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Tuple

__all__ = [
    "GLINER_LABELS_MECHANISM",
    "LabelPlan",
    "gliner_hits",
    "gliner_hits_batch",
    "label_plan",
]

#: The R10 mechanism this module's decision is ledgered under.
GLINER_LABELS_MECHANISM = "gliner_labels"

#: Where the labels came from.
SOURCE_MODEL_LABELS = "model_labels"


@dataclass(frozen=True)
class LabelPlan:
    """What the detector is asked for, and how to read what it answers."""

    labels: Tuple[str, ...] = ()
    #: label -> the ontology type it stands for
    type_of: Mapping[str, str] = field(default_factory=dict)
    source: str = SOURCE_MODEL_LABELS
    #: how many of the types asked about declare a definition (reported, never asked with)
    defined: int = 0

    @property
    def armed(self) -> bool:
        return bool(self.labels)

    def resolve(self, returned: str) -> str:
        """The ONTOLOGY TYPE for a label the detector returned, or ``""`` for a label the plan did not ask for: such
        a label names no declared type and casts no vote."""
        return self.type_of.get(returned, "")

    def ledger(self) -> Dict[str, Any]:
        return {"source": self.source, "n": len(self.labels), "types_with_definition": self.defined,
                "labels": list(self.labels), "label_types": dict(self.type_of)}


def label_plan(bundle: Any, types: Any = None) -> LabelPlan:
    """The labels of the bundle's types, or of the named ``types`` only (``None`` = every type)."""
    keep = None if types is None else {str(t) for t in types}
    asked = [str(t) for t in bundle.ontology if keep is None or str(t) in keep]
    # A sub-type of the reserved parent OTHER is typed by anchors, a structured field, a rule or the agentic path
    # only; it is never a zero-shot label. Recorded once per type per step.
    from kgspin_core.capabilities.vocabularies import OTHER_PARENT
    other = {str(t) for t in bundle.ontology.children_by_parent.get(OTHER_PARENT, ())}
    if other:
        from kgspin_core.surface.refusal import record_suppression
        record_suppression(
            "gliner_label_plan",
            "a sub-type of the reserved parent OTHER is never a GLiNER zero-shot label "
            "(typed by anchors, a structured field, a rule or the agentic path only)",
            [{"label": t, "rule": "ontology.children_by_parent.OTHER",
              "reason_code": "other_subtype_not_asked"} for t in sorted(other & set(asked))],
            dedupe=True)
    declared = bundle.gliner_model_labels
    type_of = {declared[t]: t for t in sorted(asked) if t in declared}
    return LabelPlan(labels=tuple(type_of), type_of=type_of,
                     defined=sum(1 for t in type_of.values() if str(bundle.ontology[t].definition or "").strip()))


def _known(hits: Iterable[Any], plan: LabelPlan) -> List[Any]:
    """The hits whose label the plan asked for (a hit with no label at all is the caller's malformed-hit case)."""
    return [h for h in hits if not isinstance(h, Mapping) or "gliner_type" not in h or plan.resolve(h["gliner_type"])]


def gliner_hits(text: str, plan: LabelPlan) -> List[Dict[str, Any]]:
    """The detector over one text under ``plan``."""
    from kgspin_core.execution.ner.gliner import _gliner_extract_entities

    return _known(_gliner_extract_entities(text, list(plan.labels)), plan)


def gliner_hits_batch(texts: List[str], plan: LabelPlan) -> List[List[Dict[str, Any]]]:
    """Batched sibling of :func:`gliner_hits`, positionally aligned."""
    from kgspin_core.execution.ner.gliner import _gliner_extract_entities_batch

    return [_known(hits, plan) for hits in _gliner_extract_entities_batch(texts, list(plan.labels))]
