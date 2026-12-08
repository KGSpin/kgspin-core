"""Enumerated rejection codes for relationship-level filtering.

Rationale codes for ``rejected_relationships``
MUST be defined as a discrete enum so downstream tooling can aggregate
by enum value without parsing free-text strings.

This module is the source of truth for the relationship-rejection
vocabulary. New rejection sites that emit into the
``KnowledgeGraph.rejected_relationships`` channel SHOULD use one of
these codes (or extend the enum with a precise label). Existing
entity-level rejection codes in :mod:`kgspin_core.execution.cleaning_sieve`
remain unchanged — that surface is broader and out of this sprint's
scope; a follow-up sprint can fold those strings into the enum without
breaking callers (the string values match by construction).

The enum's ``str`` form is the wire format. ``RejectionCode.foo.value``
is what lands in the rejected-rel JSON record's ``reason_code`` field;
``str(RejectionCode.foo)`` and ``RejectionCode.foo.value`` are
interchangeable for tooling that aggregates by code.
"""

from __future__ import annotations

from enum import Enum


class RejectionCode(str, Enum):
    """Reason codes for a rejected relationship candidate.

    Inherits from ``str`` so an instance compares equal to its string
    value (``RejectionCode.no_valid_pair == "no_valid_pair"``); this
    keeps downstream string-comparison call sites working as the
    rejection sites migrate to the enum.

    Naming convention: snake_case nouns / noun-phrases describing the
    reason. Avoid leading verbs ("dropped_*", "filtered_*") — the
    fact that the record IS a rejection is conveyed by the channel.
    """

    # --- Anchor-scan / index-resolution rejections ------------------------

    no_valid_pair = "no_valid_pair"
    """The anchor produced no (subject, object) pair satisfying the
    bundle's relationship_constraints for the predicate."""

    missing_predicate_or_sentence_text = "missing_predicate_or_sentence_text"
    """The anchor record lacked a predicate or sentence text — usually
    a malformed anchor that should have been filtered earlier."""

    missing_offset_lookup = "missing_offset_lookup"
    """The anchor's sentence_index is out of bounds vs the chunker's
    flat sentence list. This bucket should be near-zero."""

    index_drift_detected = "index_drift_detected"
    """The chunker's sentence at the anchor's index has text content
    that doesn't match the anchor's recorded sentence_text. This
    bucket should be near-zero."""

    # --- Entity-binding rejections ---------------------------------------

    zero_entities_in_window = "zero_entities_in_window"
    """Fewer than two entities resolved into the anchor's sentence
    window — no candidate pair available for the predicate."""

    binding_failed = "binding_failed"
    """Both the offset-based and text-based entity binding paths
    returned no subject/object pair for a GLiREL emission."""

    direction_dropped = "direction_dropped"
    """The candidate (subject, object) pair violates the bundle's
    relationship_constraints for the predicate's allowed source/target
    types."""

    # --- Model / extractor failure modes ---------------------------------

    relation_model_predict_failed = "relation_model_predict_failed"
    """GLiREL ``predict_relations_from_sentence`` raised; the anchor
    is recorded but no candidate emitted."""

    relation_model_returned_empty = "relation_model_returned_empty"
    """GLiREL returned zero candidates above threshold for the
    anchor's predicate."""

    # --- Sieve-level rejections (CleaningSieve channel) -------------------
    # These mirror the existing string literals in cleaning_sieve.py so
    # call sites can migrate without changing the wire format. Adding
    # the strings here makes them discoverable from one place; the
    # migration of cleaning_sieve.py call sites is OUT of this sprint's
    # scope (it's a broader refactor that would touch ~15 call sites).

    dead_zone_section = "dead_zone_section"
    none_type_unconfirmed = "none_type_unconfirmed"
    ambiguous_type_unconfirmed = "ambiguous_type_unconfirmed"
    entity_stoplist = "entity_stoplist"
    self_reference_surface_token = "self_reference_surface_token"
    type_saw_constraint = "type_saw_constraint"
    type_saw_conceptual_noun = "type_saw_conceptual_noun"
    self_canonical_symmetric = "self_canonical_symmetric"
    direction_collapse_symmetric = "direction_collapse_symmetric"
    direction_collapse_legacy = "direction_collapse_legacy"
    antonym_lower_confidence = "antonym_lower_confidence"


__all__ = ["RejectionCode"]
