"""The eligible child-type set -- the observation's ontology input (K-9).

Decision K-9, Option A:

    Extend the observation step's inputs with the ELIGIBLE CHILD-TYPE SET,
    supplied by the COMPILER from the bundle's two-tier ontology (the children
    nested under the candidate's asserted parent family -- for PERSON:
    CORPORATE_LEADER, LEGAL_REPRESENTATIVE).  "Considered" = every eligible
    child was weighed; zero-evidence children get a truthful
    refused-for-no-evidence event.  No marker-array change, no gate relocation
    (Option B rejected: promotion is typing arithmetic and belongs at
    observation; the rel-binding step contributes EVIDENCE, not verdicts).

WHAT THIS FIXES.  Probe P02 asserts that the record shows a promotion was
CONSIDERED AND REFUSED, not merely absent.  Before this input, the pool could
only report on types it had weighed -- and in P02's document the promoting type
has no evidence at all, so it was never a candidate and reporting it as
"refused" would have been a false event.  With the eligible set, "considered"
becomes a statement the pool can make truthfully: it knows which children were
in scope, so it can say of each one whether it had evidence.

THE ENGINE HOLDS NO ONTOLOGY.  This is a shape, filled by the compiler from the
bundle.  MODEL §3 is the source of the shape: TWO-LEVEL HIERARCHY ONLY, spaCy
parent -> domain type, all domain types FLAT, each declaring ``parent:
spacy.<LABEL>``.  There is nothing to nest, so this is two flat maps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Tuple

from kgspin_core.capabilities.vocabularies import SPACY_PARENT_VOCABULARY

__all__ = ["OntologyEligibility"]


@dataclass(frozen=True)
class OntologyEligibility:
    """The two-tier ontology, as the observation needs to see it.

    ``children_by_parent`` maps a spaCy parent to the domain types declared
    under it.  ``parent_of`` is its inverse and is derived, not authored -- one
    authority, and a child that disagreed with its own parent map would be a
    defect this shape cannot express.
    """

    children_by_parent: Mapping[str, Tuple[str, ...]]
    parent_of: Mapping[str, str] = field(default_factory=dict)
    #: Parents beyond the static vocabulary that the bundle's declared NER
    #: models derive (``execution.ner_models.declared_model_parents``); never literals
    model_parents: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        derived: Dict[str, str] = {}
        for parent, children in self.children_by_parent.items():
            if parent not in SPACY_PARENT_VOCABULARY and parent not in self.model_parents:
                raise ValueError(
                    f"ontology parent {parent!r} is not in the closed spaCy "
                    f"vocabulary (F11) and no declared NER model derives it.  "
                    f"'Arbitrary parents (e.g. HUMAN) are a compile error.'"
                )
            for child in children:
                if child in derived and derived[child] != parent:
                    raise ValueError(
                        f"domain type {child!r} is declared under two parents "
                        f"({derived[child]!r} and {parent!r}); the hierarchy is "
                        f"TWO-LEVEL and a type has one parent"
                    )
                derived[child] = parent
        object.__setattr__(self, "parent_of", derived)

    @classmethod
    def empty(cls) -> "OntologyEligibility":
        """The no-ontology case.

        Legitimate: the agentic family runs no observation, and a caller
        exercising the algebra directly may have no bundle.  With no ontology
        the pool reports only on types it actually weighed -- which is what it
        did before K-9, and is honest, just less complete.
        """
        return cls(children_by_parent={})

    def parent(self, type_name: str) -> str:
        """The parent of a type.  A parent is its own family's head."""
        if type_name in self.children_by_parent:
            return type_name
        return self.parent_of.get(type_name, "")

    def eligible_children(self, observed_types: Iterable[str]) -> Tuple[str, ...]:
        """Every child type in scope for a candidate that showed these types.

        The union across the parents the candidate's markers assert.  A
        candidate whose honorific asserted PERSON has the whole person family in
        scope, which is what lets the pool say "CORPORATE_LEADER was considered"
        about a document that offers it no evidence.
        """
        families: Dict[str, None] = {}
        for observed in observed_types:
            parent = self.parent(observed)
            if parent:
                families.setdefault(parent, None)
        eligible: Dict[str, None] = {}
        for parent in families:
            for child in self.children_by_parent.get(parent, ()):
                eligible.setdefault(child, None)
        return tuple(eligible)
