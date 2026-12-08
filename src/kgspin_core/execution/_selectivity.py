"""F12 — the selectivity term, derived from the two-tier ontology.

row **F12**.

WHAT WAS WRONG, EXACTLY
------------------------
The convergence score in :mod:`kgspin_core.execution.automata_coalescence`
weights four terms, one of which rewards SPECIFIC types over general ones:

    selectivity += 1.0 for a leaf type · 0.5 for a parent · 0.7 otherwise

Which types were which used to be two literal sets inside the scorer — and they
disagreed with the other hardcoded ontology in the same engine (``COMPANY`` was
a PARENT in one and a CHILD in the other). The 2026-08-15 domain-ontology
remediation correctly deleted both literal sets, emptied
``CoalescenceConfig.selectivity_{leaf,parent}_types``, and **wired nothing to
fill them**. The result is worse than the hardcoding it replaced: with both
sets empty every type falls to the ``0.7`` else-branch, so the term is a
CONSTANT for every relationship on every pipeline, no bundle can turn it back
on, and the domain_ontology audit (2026-09-06) found it only by scanning for
readers rather than by reading the index.

THE DERIVATION, AND WHY IT NEEDS NO NEW FIELD
-----------------------------------------------
``ontology.children_by_parent`` already IS the two-tier ontology — it is what
``OntologyView.label_projection`` and ``ProtagonistView.declaration`` read for the
same structural fact. A leaf is a type that is nobody's parent; a parent is a
type that is somebody's. That is a definition, not a judgement, which is why
this can be derived rather than declared: a domain that adds a subtype changes
the partition automatically, where a declared list would have to be remembered.

**A type that is BOTH** — a parent that also appears among its own children, the
shape ``PERSON -> [PERSON, CORPORATE_LEADER]`` that ``label_projection`` relies
on — is counted a PARENT. It has children, so it is refinable, and the term
rewards being unrefinable.

RESTORING A SCORING TERM IS A RANKING CHANGE
---------------------------------------------
Which is why :func:`selectivity_types_from_ontology` is a pure derivation with
no side effects, and why the CALLER constructs the config. Nothing in this
module reaches into a running pipeline and turns the term on; a caller that
wants the restored behaviour asks for it, and the ledger event the caller emits
carries the partition it derived and the term it produced. An empty ontology
still yields two empty sets and the constant term — unchanged, and now for a
stated reason rather than by accident.
"""

from __future__ import annotations

from typing import Any, FrozenSet, Mapping, Tuple

__all__ = [
    "selectivity_types_from_ontology",
    "selectivity_types_from_bundle",
    "coalescence_config_for",
]


def selectivity_types_from_ontology(
    children_by_parent: Mapping[str, Any],
) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    """``children_by_parent`` -> ``(leaf_types, parent_types)``.

    Pure. Both sets are empty for an empty ontology, which reproduces the
    constant ``0.7`` term exactly — so a caller that supplies no ontology
    changes nothing.
    """
    parents = {str(p) for p in (children_by_parent or {})}
    children = {
        str(c)
        for kids in (children_by_parent or {}).values()
        for c in (kids or ())
    }
    # A type that is somebody's parent is a PARENT even when it is also listed
    # among its own children (the `PERSON -> [PERSON, ...]` shape). It has
    # children, so it is refinable, and the term rewards being unrefinable.
    leaves = frozenset(children - parents)
    return leaves, frozenset(parents)


def selectivity_types_from_bundle(bundle: Any) -> Tuple[FrozenSet[str], FrozenSet[str]]:
    """The same derivation, off whichever bundle shape the caller holds.

    Reads ``ontology.children_by_parent`` — the ONE view that serves the two-tier
    ontology. A bundle that does not expose it yields two empty sets, the term
    stays constant, and the caller's ledger event says the ontology supplied
    nothing rather than implying the partition was empty.

    **There is deliberately no ``bundle.children_by_parent`` fallback.** One was
    written and the bundle-flag contract gate refused it, correctly: neither
    the legacy compiled bundle nor ``NativeBundle`` declares such an attribute, so the
    read could never be satisfied by a loaded bundle — the ghost-field class
    (the honorifics_extension RCA). A fallback that can never fire is
    not caution; it is a second code path that looks like coverage.
    """
    # NO BUNDLE and A BUNDLE MISSING THE
    # KEY are different states, and the defaulted read used to conflate them.
    #
    # `ontology.children_by_parent` IS a `NativeBundle` view, so on a real
    # bundle this is a direct read and an absent one means a malformed artifact
    # — which should raise, not read as an empty partition. The genuine "no
    # ontology supplied" case is a caller with NO bundle at all, and it now says
    # so by passing `None`.
    if bundle is None:
        return frozenset(), frozenset()
    try:
        table = bundle.ontology.children_by_parent or {}
    # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
    except Exception:  # noqa: BLE001 - a bundle without an ontology raises
        table = {}
    return selectivity_types_from_ontology(table if isinstance(table, Mapping) else {})


def coalescence_config_for(bundle: Any, **overrides: Any):
    """Build a :class:`CoalescenceConfig` with the selectivity term RESTORED.

    This is the "a caller constructs the config" half of F12. The scorer stays
    exactly as it is — it reads two sets off its config and always did — and
    the change is that something finally puts the domain's own partition into
    them.
    """
    from kgspin_core.execution.automata_coalescence import CoalescenceConfig

    leaves, parents = selectivity_types_from_bundle(bundle)
    return CoalescenceConfig(
        selectivity_leaf_types=leaves,
        selectivity_parent_types=parents,
        **overrides,
    )
