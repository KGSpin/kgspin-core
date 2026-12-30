"""Calibration at observation, and the re-entry pass mechanics."""

from __future__ import annotations

import pytest

from kgspin_core.algebra import (
    STATE_TYPED,
    STATE_UNKNOWN,
    CalibrationBasis,
    CalibrationError,
    CalibrationTable,
    Calibrator,
    Derivation,
    EvidenceMarker,
    MarkerArray,
    TypedObject,
    observe,
    re_observe,
)
from kgspin_core.capabilities.contracts import ObservationPolicy, ReEntryLeashes

POLICY = ObservationPolicy(2, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
ONE_PASS = ReEntryLeashes(1, "strictly_improving", "derived_markers", 2)
THREE_PASS = ReEntryLeashes(3, "strictly_improving", "derived_markers", 2)

WEIGHTS = {
    "COMPANY": {"spacy": 0.8, "keyword": 0.5, "anchor": 0.9, "gliner": 0.7, "master_data": 1.0},
    "PERSON": {"spacy": 0.8, "keyword": 0.5, "anchor": 0.9, "gliner": 0.7, "master_data": 1.0},
}


# --- calibration ------------------------------------------------------------


def test_raw_survives_calibration():
    """MODEL s4: 'raw survives in the marker'."""
    marker = EvidenceMarker("spacy", "spacy", "COMPANY", 0.9)
    calibrated = Calibrator(WEIGHTS).calibrate(marker)
    assert calibrated.calibrated == pytest.approx(0.72)
    assert calibrated.marker.raw_score == 0.9
    assert marker.raw_score == 0.9


def test_a_scalar_weight_says_it_is_a_one_bin_fallback():
    """'scalar weights are the thin-data fallback and say so.'"""
    entry = Calibrator(WEIGHTS).calibrate(
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9)
    ).to_ledger()
    assert entry["calibration_basis"] == CalibrationBasis.SCALAR_ONE_BIN.value
    assert "thin-data fallback" in entry["calibration_caveat"]


def _always(table):
    """A resolver that returns one table.  Named rather than a lambda so ruff can
    see the unused-parameter is deliberate."""
    return lambda _ref: table


def test_a_measured_table_reports_itself_as_measured():
    table = CalibrationTable(
        ref="calib/typing/v3",
        version="3.1.0",
        bins={("spacy", "COMPANY"): [(0.5, 0.31), (1.0, 0.88)]},
    )
    calibrator = Calibrator(
        {"COMPANY": {"spacy": {"table": "calib/typing/v3"}}},
        table_resolver=_always(table),
    )
    entry = calibrator.calibrate(EvidenceMarker("spacy", "spacy", "COMPANY", 0.9))
    assert entry.basis is CalibrationBasis.MEASURED_TABLE
    assert entry.calibrated == 0.88
    assert entry.to_ledger()["calibration_ref"] == "calib/typing/v3@3.1.0"
    assert "calibration_caveat" not in entry.to_ledger()


def test_a_measured_uri_without_a_resolver_fails_rather_than_degrading():
    calibrator = Calibrator({"COMPANY": {"spacy": {"table": "calib/typing/v3"}}})
    with pytest.raises(CalibrationError, match="silently downgrade"):
        calibrator.calibrate(EvidenceMarker("spacy", "spacy", "COMPANY", 0.9))


def test_a_bare_string_weight_is_refused_rather_than_read_as_a_table():
    """The amended dictionary declares two forms: a float, or ``{table: uri}``.

    The object form exists to disambiguate a value-that-is-a-ref from the
    rubric's address-by-URI, so silently accepting a bare string would resolve
    the exact ambiguity the form was introduced to remove.
    """
    calibrator = Calibrator({"COMPANY": {"spacy": "calib/typing/v3"}})
    with pytest.raises(CalibrationError, match="bare string"):
        calibrator.calibrate(EvidenceMarker("spacy", "spacy", "COMPANY", 0.9))


def test_a_version_pinned_calibration_uri_parses():
    """F8 ruled calib URIs lower_snake; the pin is part of the reference."""
    table = CalibrationTable(
        ref="calib/leader_md", version="2026_09",
        bins={("master_data", "COMPANY"): [(1.0, 0.77)]},
    )
    calibrator = Calibrator(
        {"COMPANY": {"master_data": {"table": "calib/leader_md@2026_09"}}},
        table_resolver=_always(table),
    )
    entry = calibrator.calibrate(
        EvidenceMarker("md", "master_data", "COMPANY", 0.9)
    )
    assert entry.calibrated == 0.77


def test_an_uncalibratable_marker_fails_rather_than_defaulting_to_one():
    calibrator = Calibrator({"COMPANY": {"spacy": 0.8}})
    with pytest.raises(CalibrationError, match="no evidence_weights for type"):
        calibrator.calibrate(EvidenceMarker("spacy", "spacy", "OFFERING", 0.9))
    with pytest.raises(CalibrationError, match="declares no evidence weight for family"):
        calibrator.calibrate(EvidenceMarker("kw", "keyword", "COMPANY", 0.9))


def test_a_marker_outside_the_unit_interval_is_refused_at_construction():
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        EvidenceMarker("spacy", "spacy", "COMPANY", 1.4)


def test_a_marker_with_an_unknown_family_is_refused():
    with pytest.raises(ValueError, match="unknown evidence family"):
        EvidenceMarker("gaz", "gazetteer", "COMPANY", 0.9)


# --- re-entry ---------------------------------------------------------------


def calibrator():
    return Calibrator(WEIGHTS)


def test_derivation_stale_markers_are_retracted_in_the_pass():
    """``retraction: derived_markers`` -- and the retraction is recorded."""
    source = TypedObject("src", MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.9),
    ]))
    cal = calibrator()
    source.verdict = observe(source.markers, POLICY, cal)
    assert source.verdict.generation == 0

    # A marker on `dependent` that saw generation 1 of `src` -- but src is at 0.
    dependent = TypedObject("dep", MarkerArray([
        EvidenceMarker("spacy", "spacy", "PERSON", 0.9),
        EvidenceMarker("kw:mr", "keyword", "PERSON", 0.9),
        EvidenceMarker("anc:x", "anchor", "COMPANY", 0.9,
                       derivation=Derivation("cross", (("src", 1),))),
    ]))
    dependent.verdict = observe(dependent.markers, POLICY, cal)

    result = re_observe([source, dependent], POLICY, ONE_PASS, cal)
    record = next(r for r in result.records if r.object_id == "dep")
    assert record.retracted, "the stale cross-object marker was retracted"
    assert len(dependent.markers) == 3, "retraction annotates; it never deletes"
    assert sum(1 for m in dependent.markers if m.retracted) == 1


def test_cross_object_reinforcement_needs_the_declared_number_of_sources():
    """A11: a marker that exists only because another object's verdict says so
    does not count until that verdict is backed by >= N independent sources."""
    thin = TypedObject("thin", MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
    ]))
    # THE FIXTURE MOVED (build 1) and the A11
    # contract did not.  `dep` used to carry exactly two markers voting for two
    # DIFFERENT types, which under the AGREEMENT quorum is one agreeing family
    # and therefore UNKNOWN before re-entry even begins — and an object whose
    # verdict cannot fall has nothing for the bar to show.  The second COMPANY
    # voter restores what the fixture was for: a TYPED incumbent that the bar
    # knocks down when it withholds the cross-object marker.
    dependent = TypedObject("dep", MarkerArray([
        EvidenceMarker("kw:a", "keyword", "PERSON", 0.9),
        EvidenceMarker("spacy:c", "spacy", "COMPANY", 0.9),
        EvidenceMarker("anc:b", "anchor", "COMPANY", 1.0,
                       derivation=Derivation("cross", (("thin", 0),))),
    ]))
    cal = calibrator()
    thin.verdict = observe(thin.markers, POLICY, cal)
    dependent.verdict = observe(dependent.markers, POLICY, cal)

    result = re_observe([thin, dependent], POLICY, ONE_PASS, cal)
    record = next(r for r in result.records if r.object_id == "dep")
    barred = record.verdict.to_ledger()["barred_markers"]
    assert barred and "min_independent_sources_not_met" in barred[0]["reason"]
    assert len(dependent.markers) == 3, "barring withholds; it does not retract"


def test_re_entry_stops_early_once_nothing_moves():
    """'never a fixpoint loop' -- and no wasted passes either."""
    obj = TypedObject("x", MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.9),
    ]))
    cal = calibrator()
    obj.verdict = observe(obj.markers, POLICY, cal)
    result = re_observe([obj], POLICY, THREE_PASS, cal)
    assert result.passes_run == 1
    assert result.moves == 0


def test_the_pass_count_is_a_hard_bound():
    leashes = ReEntryLeashes(2, "strictly_improving", "derived_markers", 2)
    obj = TypedObject("x", MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.9),
    ]))
    cal = calibrator()
    obj.verdict = observe(obj.markers, POLICY, cal)
    result = re_observe([obj], POLICY, leashes, cal)
    assert result.passes_run <= leashes.passes


def test_a_verdict_falls_to_abstention_when_its_evidence_is_retracted():
    """The abstention envelope's direction of travel: honesty raises UNKNOWN."""
    source = TypedObject("src", MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.9),
    ]))
    dependent = TypedObject("dep", MarkerArray([
        EvidenceMarker("kw:a", "keyword", "PERSON", 0.9),
        EvidenceMarker("anc:b", "anchor", "PERSON", 0.9,
                       derivation=Derivation("cross", (("src", 7),))),
    ]))
    cal = calibrator()
    source.verdict = observe(source.markers, POLICY, cal)
    dependent.verdict = observe(dependent.markers, POLICY, cal)
    assert dependent.verdict.state == STATE_TYPED

    re_observe([source, dependent], POLICY, ONE_PASS, cal)
    assert dependent.verdict.state == STATE_UNKNOWN
    assert dependent.verdict.reason == "quorum_not_met"


def test_an_abstention_is_rescued_when_new_evidence_clears_the_leashes():
    """K-4, RULED 2026-08-29: abstention is RESCUABLE, not absorbing.

    "'Abstention is the fixed point' means: absent new independent evidence it
    persists -- never that it cannot be lifted. ABSORBING would make re_observe
    dead code for abstained candidates and gut the re-entry design."

    The rescue is not an exemption from the leashes: reaching ``typed`` means
    quorum AND dominance were satisfied in the rescoring pool.
    """
    obj = TypedObject("x", MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
    ]))
    cal = calibrator()
    obj.verdict = observe(obj.markers, POLICY, cal, object_id="x")
    assert obj.verdict.state == STATE_UNKNOWN, "one family cannot satisfy quorum"

    obj.markers.append(EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.9))
    result = re_observe([obj], POLICY, ONE_PASS, cal)

    assert obj.verdict.state == STATE_TYPED and obj.verdict.type_name == "COMPANY"
    assert result.moves == 1
    assert result.to_ledger()["abstention"].startswith("rescuable")


def test_an_abstention_persists_when_no_new_evidence_arrives():
    """The other half of the decision: "absent new independent evidence it
    persists". Nothing special enforces this -- the rescore simply reproduces
    the same abstention, which is why the decision costs no mechanism."""
    obj = TypedObject("x", MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
    ]))
    cal = calibrator()
    obj.verdict = observe(obj.markers, POLICY, cal, object_id="x")
    result = re_observe([obj], POLICY, THREE_PASS, cal)
    assert obj.verdict.state == STATE_UNKNOWN
    assert result.moves == 0


def test_a_rescue_still_obeys_the_reinforcement_floor():
    """A11 is not waived by K-4: cross-object evidence that has not cleared the
    floor is barred BEFORE the rescoring pool sees it, so it cannot rescue."""
    thin = TypedObject("thin", MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
    ]))
    dependent = TypedObject("dep", MarkerArray([
        EvidenceMarker("kw:a", "keyword", "PERSON", 0.9),
        EvidenceMarker("anc:b", "anchor", "PERSON", 1.0,
                       derivation=Derivation("cross", (("thin", 0),))),
    ]))
    cal = calibrator()
    thin.verdict = observe(thin.markers, POLICY, cal, object_id="thin")
    dependent.verdict = observe(dependent.markers, POLICY, cal, object_id="dep")

    re_observe([thin, dependent], POLICY, ONE_PASS, cal)
    assert dependent.verdict.state == STATE_UNKNOWN, (
        "the only second family was a cross-object marker that never cleared "
        "the A11 floor"
    )
