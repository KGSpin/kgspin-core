"""Bundle-driven spaCy NER label → type plan.

The SSOT rule: *the NER label→type
mapping is bundle-declared.* GLiNER already complied
(:mod:`gliner_label_aliases`); spaCy did not — it carried TWO hardcoded,
mutually-divergent maps in code:

  * ``ner/spacy.py::_SPACY_FANOUT_TYPE_MAP`` — the fan-out discovery map,
    which mapped ``WORK_OF_ART → PRODUCT`` (the document-FP bug: a 10-K's
    "Consolidated Financial Statements" is tagged ``WORK_OF_ART`` by
    ``en_core_web_sm`` and was routed straight into the PRODUCT taxonomy,
    re-surfacing as a COMMERCIAL_OFFERING).
  * the legacy spaCy aligner's ``SPACY_TYPE_MAP`` — the alignment map, which
    instead mapped ``GPE → LOCATION`` and omitted ``WORK_OF_ART``.

Two maps, two different verdicts for the same spaCy label, neither
declared by the bundle. This module deletes both and replaces them with a
single bundle-declared map, exactly mirroring how
:func:`gliner_label_aliases.build_gliner_label_plan` works.

THE SSOT. ``bundle.ontology.label_projection`` is a ``{spaCy raw label →
((TYPE_ID, prior), …)}`` distribution, derived from the artifact's own two
tiers (``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>``: the spaCy parent reaches a
domain type through its children — see ``OntologyView.label_projection``) and,
from schema 6.3.27, the children's ``evidence_weights.spacy.subtype_prior``.
The labels live in the bundle, never in this code.

THE DISTRIBUTION. A label
whose distribution is ONE type at 1.0 — every label of a bundle that declares
no prior, and every legacy-shaped row of one that does — is served exactly as
before, as a plain ``TYPE_ID`` (``label_to_type``), so the hit, its markers and
its ledger lines are byte-identical. Only a label spread over several types,
or over one at a prior below 1, carries ``distribution``; the casting sites
read it with :func:`spacy_votes` and cast one marker per type at
``raw_score = prior``.

THE BUG DISSOLVES BY CONSTRUCTION. A spaCy label the bundle does not
declare (``WORK_OF_ART``, ``NORP``, ``FAC``, ``CARDINAL``, …) is NOT in
``ontology.label_projection`` and is therefore **dropped** at discovery — it is
never routed to any type. ``WORK_OF_ART → PRODUCT`` cannot happen unless a
bundle explicitly opts into it.

NON-HARM. A bundle whose ``ontology.label_projection`` reproduces the values a
former hardcoded map used produces byte-identical discovery to the old
code (unit-tested). A bundle that declares no spaCy mapping at all yields
an empty plan — every spaCy label is dropped, loudly (Tenet 1: no silent
fallback to an in-code default).

Loud-failure discipline (Tenet 1). A malformed ``ontology.label_projection``
(non-dict, empty label key, empty/blank type value) raises ``ValueError``
at plan construction so operators see the misconfiguration instead of a
silently-degraded NER stage.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = [
    "SpacyLabelPlan",
    "build_spacy_label_plan",
    "spacy_votes",
]


@dataclass(frozen=True)
class SpacyLabelPlan:
    """The spaCy NER label vocabulary for one bundle.

    ``label_to_type`` — spaCy raw NER label (e.g. ``PERSON``, ``ORG``,
    ``GPE``) → canonical bundle TYPE_ID (e.g. ``PERSON``, ``ORG``,
    ``GPE``). A label absent from this map is dropped at discovery.
    """

    label_to_type: Mapping[str, str] = field(default_factory=dict)
    #: spaCy label -> ((TYPE_ID, prior), …), ONLY for a label that is not one
    #: type at 1.0. ``label_to_type`` names its FIRST type.
    distribution: Mapping[str, Tuple[Tuple[str, float], ...]] = field(default_factory=dict)

    def get(self, label: Optional[str]) -> Optional[str]:
        """Canonical type for a spaCy label, or ``None`` if undeclared."""
        if label is None:
            return None
        return self.label_to_type.get(label)

    def label_map(self) -> Dict[str, Any]:
        """The map :func:`~kgspin_core.execution.ner.spacy._spacy_extract_entities`
        reads: a plain ``TYPE_ID`` per label, or the label's distribution."""
        return {label: self.distribution.get(label, type_id)
                for label, type_id in self.label_to_type.items()}


def spacy_votes(ent: Mapping[str, Any], absent_score: float) -> Tuple[Tuple[str, float], ...]:
    """The ``(type, raw_score)`` votes ONE spaCy hit casts.

    A hit carrying a ``spacy_distribution`` casts one per type at its prior;
    any other hit casts its one ``spacy_type`` at
    ``absent_score`` — the vote it has always cast."""
    dist = ent.get("spacy_distribution")
    if dist:
        return tuple((str(t), float(p)) for t, p in dist)
    return ((str(ent["spacy_type"]), absent_score),)


def build_spacy_label_plan(bundle: Any) -> SpacyLabelPlan:
    """Build the bundle-driven spaCy label→type plan.

    Reads ``bundle.ontology.label_projection`` (a view over the artifact's two
    ontology tiers). Validates internal
    consistency and returns an immutable plan. A bundle with no declared
    spaCy mapping yields an empty plan (every label dropped) — there is no
    in-code default map (the deleted ``_SPACY_FANOUT_TYPE_MAP`` /
    ``SPACY_TYPE_MAP`` are gone).
    """
    raw = bundle.ontology.label_projection or {}
    if not raw:
        return SpacyLabelPlan(label_to_type={})
    if not isinstance(raw, dict):
        raise ValueError(
            f"ontology.label_projection must be a mapping of spaCy-label -> "
            f"((TYPE_ID, prior), ...); got {type(raw).__name__}"
        )
    label_to_type: Dict[str, str] = {}
    distribution: Dict[str, Tuple[Tuple[str, float], ...]] = {}
    for label, row in raw.items():
        label = str(label).strip()
        if not label:
            raise ValueError("ontology.label_projection: empty spaCy-label key")
        pairs = []
        for type_id, prior in (row or ()):
            type_id = str(type_id).strip()
            if not type_id:
                raise ValueError(
                    f"ontology.label_projection[{label!r}] maps to an empty TYPE_ID — "
                    f"every declared spaCy label must name a canonical type"
                )
            pairs.append((type_id, float(prior)))
        if not pairs:
            raise ValueError(
                f"ontology.label_projection[{label!r}] names no type — a label the "
                f"bundle drops is absent from the projection, never empty"
            )
        label_to_type[label] = pairs[0][0]
        if len(pairs) > 1 or pairs[0][1] != 1.0:
            distribution[label] = tuple(pairs)
    return SpacyLabelPlan(label_to_type=label_to_type, distribution=distribution)
