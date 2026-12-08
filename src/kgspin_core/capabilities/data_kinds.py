"""The data kinds that flow between steps -- the alphabet of the R1 I/O contracts.

A "kind" names an artifact class the engine passes forward, never a Python type:
the registry is a contract table, and binding a kind to a concrete class is the
executor's job (:mod:`kgspin_core.flow.state`).

The roster is CLOSED.  A capability that consumes or emits a kind not declared
here fails at registry construction, not at run time -- an undeclared kind is the
mechanism by which an ordering rule silently stops constraining anything.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

__all__ = [
    "ATTRIBUTE_ALIASES",
    "AttributeAlias",
    "DATA_KINDS",
    "OBJECT_ATTRIBUTES",
    "resolve_attribute",
    "FLOW_INPUT_KINDS",
    "ATTRIBUTE_OBLIGATIONS",
    "obligations_for",
    "is_declared",
]

#: kind -> what it is.  Sourced from the eight ratified flows plus the pipeline
#: schema's step descriptions; each entry names the flow text it was read from.
DATA_KINDS: Mapping[str, str] = {
    "document": (
        "The raw input document.  Supplied by the flow's caller, not by any "
        "step -- this is the only kind a flow may consume without a producer."
    ),
    "layout_document": (
        "The document after layout preprocessing.  Emitted by preprocess_layout "
        "('sections toggles from the domain apply here')."
    ),
    "chunk": (
        "A bounded span of the layout document.  Emitted by chunk_text "
        "(max_chars/overlap); consumed by the detection and agentic heads."
    ),
    "rel_signal": (
        "A relationship signal located in the text before any entity exists -- "
        "the rel-first family's opening move (scan_relationship_signals)."
    ),
    "anchor_window": (
        "A per-anchor sentence window with the anchor's expected endpoint types "
        "(re-test E1, 2026-09-02).  Emitted by scan_relationship_signals ONLY "
        "when the flow declares fan_window; birth, model-NER evidence and rel "
        "binding then operate inside the windows.  Absent = whole-document, "
        "the pre-E1 behaviour, byte-identical."
    ),
    "entity_window": (
        "The ent-first mirror of anchor_window (re-test E7, 2026-09-02): the "
        "union of +/- entity_window sentences around EVERY recorded mention of "
        "a detected candidate. Emitted by detect_entities only when the flow "
        "declares entity_window; the relationship steps then score that set "
        "only. Absent = whole document, byte-identical."
    ),
    "slug_candidate": (
        "An untyped slug candidate.  birth_slugs: 'whole-doc text in; untyped "
        "slug candidates out'."
    ),
    "span_claim": (
        "One sentence a "
        "predicate's declared `cues` CLAIMED, with the cues present, the sum, "
        "the threshold and the vector's maximum. Emitted by `claim_spans` and "
        "read by `bind_relationships`'s seat half.\n\n"
        "It is a WIRE KIND rather than a recomputation because the score is "
        "computed ONCE: two derivations of one score is how two steps come to "
        "disagree about which sentences were claimed, and the seat quotes the "
        "cues and the sum in its own events.\n\n"
        "A record carrying `basis: possessive` is a POSSESSIVE FIXED "
        "POINT claim instead — the construction, the possessor and possessed "
        "object ids and spans, and whether the possessed was born — seated by "
        "`bind_relationships` and skipped by the cue seat."
    ),
    "entity_candidate": (
        "A coalesced candidate object carrying its marker array.  Emitted by "
        "coalesce_slugs (rel-first) or detect_entities (ent-first) or "
        "enforce_schema (agentic).  Carries the ATTRIBUTE OBLIGATIONS below."
    ),
    "doc_alias": (
        "A document-scoped short form registered against an established entity "
        "(register_doc_aliases; anchor-object SPEC s4's dynamic half)."
    ),
    "relationship_candidate": (
        "A proposed relationship with its endpoint bindings."
    ),
    "agentic_extraction": (
        "Raw model output from an agentic_extract pass, before the "
        "enforce_schema vocabulary filter.  Treated as a black box."
    ),
    "prose_selection": (
        "The sentences a select_prose step kept (index, start, end), with its knobs and the "
        "sha256 of the state export it read; "
        "agentic_extract reads it under chunk_source: selection."
    ),
    "correction_record": (
        "An agentic_correct pass's record: the prior "
        "extract's path and sha256 (unchanged across the run), drops with reasons, adds with located "
        "evidence and their evidence-validation verdicts, and every refused item by reason. Never a mutated "
        "extract; nothing enters a store."
    ),
    "admitted_entity": (
        "An entity that cleared admission (entityhood vetoes land at admit)."
    ),
    "admitted_relationship": (
        "A relationship that cleared admission's graduation rules."
    ),
    "suppression_record": (
        "An end-of-flow (surface, type) suppression entry."
    ),
    "children_by_parent": (
        "The two-tier ontology as the observation needs it: which domain types "
        "are eligible children of which spaCy parent.  Supplied by the COMPILER "
        "from the bundle, not produced by any step."
    ),
}

#: OBJECT ATTRIBUTES -- carried ON an entity_candidate, not flowing between
#: steps as kinds of their own.
#:
#: Registry amendment. The completeness matrix's first run found
#: the registry claiming a step-to-step channel for markers and verdicts that the
#: implementation does not have: it hangs both on the candidate and passes that.
#: The amendment took the implementation's side -- "the honest shape; markers are
#: per-candidate" -- and the C5 attribute-modelling pattern already ratified the
#: mechanism.
#:
#: NOTHING ELSE MOVED. The marker-array invariants (never pre-merged, never
#: destroyed, raw survives) and the R10 mechanism events are transport-
#: independent: they are properties of the array and of the gates, not of how the
#: array reaches a step.
OBJECT_ATTRIBUTES: Mapping[str, str] = {
    "evidence_markers": (
        "The candidate's MarkerArray -- (source_id, family, type, RAW score, "
        "derivation) markers.  MODEL s4: arrays, never pre-merged, never "
        "destroyed; birth labels are ordinary first markers.  Written by every "
        "evidence-contributing step; read by the observation."
    ),
    "type_verdict": (
        "The selection an observation made over this candidate's marker array.  "
        "The verdict selects; the array survives (keep_distribution invariant)."
    ),
    # SPEC-feature-parity-v632 DELIBERATELY DECLARES NOTHING HERE for F4's
    # `sieve_verdicts` or F1's `precision_verdicts`, and the reason is a
    # precedent already in the engine: `suppressions`, `resolves_to`,
    # `resolved_by` and `is_protagonist` are all per-run RECORDS written into
    # `TypedObject.attributes` and declared in none of these tables.
    #
    # The distinction the tables draw is real. A declared OBJECT ATTRIBUTE is a
    # CHANNEL: something a later step REQUIRES, which is why ordering validity
    # reads it and why an attribute nothing requires is "a claim no step
    # depends on". `admit` consults both of these when they are present and
    # runs identically when they are not — a flow with no `clean_candidates`
    # step must still compile — so declaring them would assert a dependency
    # that does not exist, and requiring them would make every such flow
    # uncompilable.
    #
    # They are records ABOUT a candidate, on the same route and under the same
    # adjudication rule as the suppression grades beside them.
}


#: Kinds the flow's caller supplies.  Everything else needs a producing step
#: earlier in the ordered list, or the flow fails to compile.
#:
#: ``children_by_parent`` is here rather than emitted by a step because that is
#: what the K-9 decision makes it: "supplied by the COMPILER from the bundle's
#: two-tier ontology".  No step produces it, so no ordering constrains it, and a
#: flow that consumes it says so in its contract rather than reaching for a
#: global.
FLOW_INPUT_KINDS: frozenset = frozenset({"document", "children_by_parent"})


#: Attributes an emitted object of a kind MUST carry, beyond the kind itself.
#:
#: C5: the calibration log locates a marker
#: emission by SPAN, and a marker carries none -- it is
#: ``(source_id, family, type, raw_score, derivation)`` and nothing else, which
#: is also what lets two families emit on one span.  So the location comes from
#: the candidate, and every capability emitting one owes it.
#:
#: Declared here rather than written in a docstring so K-7's nineteen unbound
#: capabilities inherit it as a REQUIREMENT.  The executor checks it; see
#: ``Executor._check_attribute_obligations`` for the scope, which is narrower
#: than "always" and says why.
ATTRIBUTE_OBLIGATIONS: Mapping[str, tuple] = {
    "entity_candidate": ("surface", "span"),
}


def obligations_for(kind: str) -> tuple:
    return ATTRIBUTE_OBLIGATIONS.get(kind, ())


def is_declared(kind: str) -> bool:
    return kind in DATA_KINDS


# ---------------------------------------------------------------------------
# The alias table -- registry name -> python object model
# ---------------------------------------------------------------------------
#
# Declared for the completeness matrix's last unchecked
# dimension. Blueprint refused to guess it, correctly: core owns the object
# model, so core declares the mapping.
#
# THE PART WORTH DECLARING IS NOT THE NAMES. It is that there are TWO ACCESS
# ROUTES. ``evidence_markers`` and ``type_verdict`` are dataclass FIELDS on
# TypedObject; ``surface`` and ``span`` are KEYS INSIDE its ``attributes``
# mapping. A consumer given only names would write ``getattr(obj, "surface")``
# and get an AttributeError -- or, with a default, a silent ``None`` that reads
# as "this candidate has no surface" rather than "I looked in the wrong place".
#
# The table is LOAD-BEARING, not documentation: ``resolve_attribute`` below is
# what the executor's C5 obligation check uses, so a wrong entry here breaks
# core's own tests rather than only blueprint's matrix.


#: How an attribute is reached on the object.
ACCESS_FIELD = "field"                  # a dataclass attribute
ACCESS_ATTRIBUTES_KEY = "attributes_key"  # a key in the ``attributes`` mapping


@dataclass(frozen=True)
class AttributeAlias:
    """One registry attribute name, and how to read it off a TypedObject."""

    obligation: str
    python_name: str
    access: str
    holder: str
    note: str = ""


ATTRIBUTE_ALIASES: Mapping[str, AttributeAlias] = {
    a.obligation: a
    for a in (
        AttributeAlias(
            obligation="evidence_markers",
            python_name="markers",
            access=ACCESS_FIELD,
            holder="kgspin_core.algebra.objects.TypedObject",
            note=(
                "A MarkerArray, not a list. Append-only by design -- it has no "
                "remove/pop/clear/merge, which is how 'never destroyed' is "
                "structural rather than a convention. Iterate it, do not rebuild it."
            ),
        ),
        AttributeAlias(
            obligation="type_verdict",
            python_name="verdict",
            access=ACCESS_FIELD,
            holder="kgspin_core.algebra.objects.TypedObject",
            note=(
                "Optional[Verdict]. None means no observation has run on this "
                "candidate yet -- which is the normal state for the agentic "
                "family, not an error."
            ),
        ),
        AttributeAlias(
            obligation="surface",
            python_name="surface",
            access=ACCESS_ATTRIBUTES_KEY,
            holder="kgspin_core.algebra.objects.TypedObject.attributes",
            note="Same name, DIFFERENT route: a mapping key, not a field.",
        ),
        AttributeAlias(
            obligation="span",
            python_name="span",
            access=ACCESS_ATTRIBUTES_KEY,
            holder="kgspin_core.algebra.objects.TypedObject.attributes",
            note=(
                "Same name, DIFFERENT route. (start, end) character offsets, "
                "document-absolute."
            ),
        ),
    )
}


def resolve_attribute(obj: Any, obligation: str) -> Any:
    """Read an attribute off an object by its REGISTRY name.

    One resolver, used by core's own obligation check, so the alias table cannot
    drift from the object model without breaking core first.
    """
    try:
        alias = ATTRIBUTE_ALIASES[obligation]
    except KeyError:
        raise KeyError(
            f"no alias declared for attribute {obligation!r}; declared: "
            f"{sorted(ATTRIBUTE_ALIASES)}"
        ) from None
    if alias.access == ACCESS_FIELD:
        return getattr(obj, alias.python_name, None)
    holder = getattr(obj, "attributes", None)
    if not isinstance(holder, Mapping):
        return None
    return holder.get(alias.python_name)
