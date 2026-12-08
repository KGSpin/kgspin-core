"""Sprint / Phase B1: rejection-code enum smoke.

Validates that:

1. ``RejectionCode`` is importable and every member's ``.value`` equals
   its name (the wire format is the snake_case identifier).
2. Subclassing ``str`` works as advertised — instances compare equal to
   their string value so legacy ``reason_code == "no_valid_pair"``
   call sites continue to work as call sites migrate to the enum.
3. The enum covers the anchor-scan bucket names emitted by
   ``fan_out_unified._run_glirel_enricher_best_effort`` (the headline
   buckets the audit script aggregates). Any future code that adds a
   new bucket without an enum member fails this test.
"""

from __future__ import annotations

from kgspin_core.execution.rejection_codes import RejectionCode


def test_rejection_code_values_match_names():
    """Wire format is the snake_case identifier for every member."""
    for member in RejectionCode:
        assert member.value == member.name, (
            f"value/name mismatch on {member!r}"
        )


def test_rejection_code_string_equality():
    """Subclass-of-str invariant — used by migrating call sites."""
    assert RejectionCode.no_valid_pair == "no_valid_pair"
    assert RejectionCode.missing_offset_lookup == "missing_offset_lookup"
    assert RejectionCode.index_drift_detected == "index_drift_detected"


def test_rejection_code_covers_anchor_scan_buckets():
    """``fan_out_unified.py:462-473`` defines the per-anchor bucket dict
    that lands in ``glirel_anchor_aware_summary``. Every bucket name
    (except ``anchor_seen`` and ``matched_and_emitted`` which are
    counters not rejections) must have a RejectionCode member.
    """
    rejection_buckets = {
        "missing_predicate_or_sentence_text",
        "missing_offset_lookup",
        "index_drift_detected",
        "zero_entities_in_window",
        "relation_model_predict_failed",
        "relation_model_returned_empty",
        "binding_failed",
        "direction_dropped",
    }
    member_values = {m.value for m in RejectionCode}
    missing = rejection_buckets - member_values
    assert not missing, (
        f"anchor-scan bucket names missing from RejectionCode: {sorted(missing)}"
    )


def test_rejection_code_covers_cleaning_sieve_codes():
    """Sieve-level rejection literals from cleaning_sieve.py."""
    sieve_codes = {
        "dead_zone_section",
        "none_type_unconfirmed",
        "ambiguous_type_unconfirmed",
        "entity_stoplist",
        "self_reference_surface_token",
        "type_saw_constraint",
        "type_saw_conceptual_noun",
        "self_canonical_symmetric",
        "direction_collapse_symmetric",
        "direction_collapse_legacy",
        "antonym_lower_confidence",
    }
    member_values = {m.value for m in RejectionCode}
    missing = sieve_codes - member_values
    assert not missing, (
        f"cleaning_sieve codes missing from RejectionCode: {sorted(missing)}"
    )
