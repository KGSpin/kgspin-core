"""Sprint Phase B1 — RejectionCode
enum exists, exports the codes Phase B1's diagnostic surface needs, and
the str-equality property holds so downstream string-comparison
aggregators keep working as call sites migrate to the enum.
"""

from __future__ import annotations

from kgspin_core.execution.rejection_codes import RejectionCode


def test_anchor_scan_codes_present():
    """The anchor-scan / index-resolution buckets that Phase B1's
    discovery diagnostic emits must each have an enum member."""
    expected = {
        "no_valid_pair",
        "missing_predicate_or_sentence_text",
        "missing_offset_lookup",
        "index_drift_detected",
        "zero_entities_in_window",
        "binding_failed",
        "direction_dropped",
        "relation_model_predict_failed",
        "relation_model_returned_empty",
    }
    actual = {m.value for m in RejectionCode}
    assert expected <= actual, (
        f"Missing rejection codes: {expected - actual}"
    )


def test_str_equality_holds():
    """Inheriting from ``str`` keeps the enum comparable to its value
    so legacy aggregators that grouped by string code continue to
    work as call sites migrate."""
    assert RejectionCode.no_valid_pair == "no_valid_pair"
    assert RejectionCode.binding_failed == "binding_failed"


def test_enum_values_are_snake_case_strings():
    """Naming convention guard — the wire format is snake_case nouns
    (no leading verbs, no spaces, no uppercase). Aggregators key on
    these strings, so a drift in convention silently fragments the
    diagnostic dashboards."""
    for member in RejectionCode:
        value = member.value
        assert value == value.lower(), f"{member.name!r} value not lowercase"
        assert " " not in value, f"{member.name!r} value has whitespace"
        assert not value.startswith(("drop", "filter")), (
            f"{member.name!r} starts with a verb — convention is nouns"
        )


def test_sieve_codes_match_existing_cleaning_sieve_literals():
    """The enum includes the existing CleaningSieve string literals so
    callers can migrate without changing the wire format. If a
    cleaning_sieve.py reason_code drifts from the enum, downstream
    aggregators that join across the two surfaces fragment."""
    expected_legacy_codes = {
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
    actual = {m.value for m in RejectionCode}
    missing = expected_legacy_codes - actual
    assert not missing, (
        f"Legacy CleaningSieve codes missing from enum: {missing}"
    )
