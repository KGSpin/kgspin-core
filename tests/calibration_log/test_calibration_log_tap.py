"""The calibration-log tap — the tuner's calibration chain's feedstock.

Sources: `PRD-STUB-typing-calibration-log.md` (mechanism) and
`typing-calibration-log.SCHEMA-DRAFT.yaml` (record shape).

The properties asserted here are the ones the harness's arithmetic depends on:
one row per marker, the RAW score in every row, a reproducible sample with its
parameters recorded, and — the default — nothing at all.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kgspin_core.algebra import (
    Calibrator,
    CalibrationTable,
    EvidenceMarker,
    MarkerArray,
    observe,
)
from kgspin_core.calibration_log import (
    ADJUDICATION_UNADJUDICATED,
    CalibrationLogConfig,
    CalibrationLogTap,
)
from kgspin_core.capabilities.contracts import ObservationPolicy

POLICY = ObservationPolicy(2, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"),
                           ("identity_confirmed_entropy_lock",), 5)
WEIGHTS = {
    "COMPANY": {"spacy": 0.8, "keyword": 0.5, "anchor": 0.9},
    "PERSON": {"spacy": 0.8, "keyword": 0.5, "anchor": 0.9},
}


def cal():
    return Calibrator(WEIGHTS)


def markers():
    return MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.8),
        EvidenceMarker("anc:mr", "anchor", "PERSON", 0.2),
    ])


def tap(tmp_path: Path, **kw) -> CalibrationLogTap:
    config = CalibrationLogConfig(output_path=tmp_path / "calib.jsonl", **kw)
    return CalibrationLogTap(
        config=config, run_id="run-1", schedule_id="discovery_rapid@6.3.0",
        domain="probe_domain",
    )


# --- OFF by default ---------------------------------------------------------


def test_no_configuration_means_no_tap():
    """The gate is the tap's ABSENCE, not a flag inside it."""
    assert CalibrationLogConfig.from_env({}) is None
    assert CalibrationLogConfig.from_env({"SOMETHING_ELSE": "1"}) is None


def test_a_declared_path_is_what_turns_it_on():
    config = CalibrationLogConfig.from_env({"KGSPIN_CALIBRATION_LOG": "/tmp/x.jsonl"})
    assert config is not None and config.output_path == Path("/tmp/x.jsonl")
    assert config.sampling_rate == 1.0


def test_an_impossible_sampling_rate_is_refused():
    with pytest.raises(ValueError, match="outside"):
        CalibrationLogConfig(output_path=Path("/tmp/x"), sampling_rate=1.5)


# --- one row per marker -----------------------------------------------------


def test_one_row_per_marker_not_per_entity_and_not_per_verdict(tmp_path):
    """'An entity typed from four markers writes four rows, which is what makes
    P(correct | source, type, score) a measurable rate rather than an
    attribution guess.'"""
    array = markers()
    verdict = observe(array, POLICY, cal(), object_id="Acme")
    logger = tap(tmp_path)
    rows = logger.record_observation(
        doc_id="doc-1", verdict=verdict, policy=POLICY,
        span=(0, 10), surface="Acme Corp.",
    )
    assert len(rows) == 3 == len(array)


def test_losing_markers_are_logged_too(tmp_path):
    """A log of winners only could measure nothing about how often a family is
    wrong, which is half of P(correct)."""
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    rows = tap(tmp_path).record_observation(doc_id="d", verdict=verdict, policy=POLICY)
    won = {r.source_id: r.marker_won for r in rows}
    assert won["spacy"] is True and won["anc:mr"] is False


def test_every_row_carries_the_raw_score(tmp_path):
    """'a log that stored only the calibrated value could never re-fit, because
    it would be fitting on its own prior output.'"""
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    rows = tap(tmp_path).record_observation(doc_id="d", verdict=verdict, policy=POLICY)
    raw = {r.source_id: r.raw_score for r in rows}
    assert raw == {"spacy": 0.9, "kw:inc": 0.8, "anc:mr": 0.2}
    # and the calibrated value beside it, not instead of it
    assert all(r.calibrated_value_used is not None for r in rows)
    assert rows[0].calibrated_value_used != rows[0].raw_score


def test_the_row_carries_the_draft_field_set(tmp_path):
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    row = tap(tmp_path).record_observation(
        doc_id="doc-1", verdict=verdict, policy=POLICY, span=(3, 14), surface="Acme",
    )[0].to_json()
    for key in (
        "run_id", "schedule_id", "doc_id", "span", "surface", "emission_seq",
        "source_id", "family", "type", "raw_score", "derivation",
        "verdict", "policy_inputs", "calibrated_value_used",
        "calibration_table_version", "marker_won",
        "adjudication", "adjudicated_by", "adjudication_ref",
        "adjudicated_at", "adjudicator_agreement",
    ):
        assert key in row, f"draft field {key!r} missing"
    assert row["span"] == [3, 14]
    assert row["adjudication"] == ADJUDICATION_UNADJUDICATED


def test_emission_seq_is_per_document_and_reproducible(tmp_path):
    """E1: it comes from the marker's array position, so a document's sequence
    does not depend on what the process did before it."""
    first = observe(markers(), POLICY, cal(), object_id="A")
    second = observe(markers(), POLICY, cal(), object_id="B")
    logger = tap(tmp_path)
    a = logger.record_observation(doc_id="d1", verdict=first, policy=POLICY)
    b = logger.record_observation(doc_id="d2", verdict=second, policy=POLICY)
    assert [r.emission_seq for r in a] == [1, 2, 3]
    assert [r.emission_seq for r in b] == [1, 2, 3]


# --- the four coordination items --------------------------------------------


def test_c1_a_scalar_cell_records_its_basis_and_no_table_version(tmp_path):
    """C1: the draft requires a table version whenever the calibrated value is
    non-null, which no SCALAR cell can satisfy — and scalar is every cell until
    the first curve is fitted, which is what this log exists to enable."""
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    row = tap(tmp_path).record_observation(doc_id="d", verdict=verdict, policy=POLICY)[0]
    assert row.calibrated_value_used is not None
    assert row.calibration_table_version is None
    assert row.calibration_basis == "scalar_one_bin"


def test_c1_a_measured_cell_records_its_table_version(tmp_path):
    table = CalibrationTable(
        ref="calib/typing", version="1.0.0",
        bins={("spacy", "COMPANY"): [(1.0, 0.91)]},
    )
    calibrator = Calibrator(
        {"COMPANY": {"spacy": {"table": "calib/typing@1_0_0"}, "keyword": 0.5}},
        table_resolver=lambda _ref: table,
    )
    array = MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.8),
    ])
    verdict = observe(array, POLICY, calibrator, object_id="Acme")
    rows = tap(tmp_path).record_observation(doc_id="d", verdict=verdict, policy=POLICY)
    measured = next(r for r in rows if r.source_id == "spacy")
    assert measured.calibration_basis == "measured_table"
    assert measured.calibration_table_version == "calib/typing@1.0.0"


def test_c2_the_domain_key_is_present(tmp_path):
    """The draft's dimensionality block requires family x DOMAIN x type x score,
    and 'collapsing at write is irreversible'."""
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    row = tap(tmp_path).record_observation(doc_id="d", verdict=verdict, policy=POLICY)[0]
    assert row.domain == "probe_domain"


def test_c3_policy_inputs_carry_the_dominance_threshold(tmp_path):
    """Two runs at 1.25 and 1.6 are two populations, by the draft's own
    schedule_id argument."""
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    row = tap(tmp_path).record_observation(doc_id="d", verdict=verdict, policy=POLICY)[0]
    assert row.policy_inputs["dominance_threshold"] == 1.25
    for key in ("quorum_min_families", "dominance_test", "protection_rules", "k_truncation"):
        assert key in row.policy_inputs


def test_c4_derivation_is_the_mechanism_string(tmp_path):
    from kgspin_core.algebra import Derivation

    array = MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("anc", "anchor", "COMPANY", 0.8,
                       derivation=Derivation("rel_endpoint", (("other", 0),))),
    ])
    verdict = observe(array, POLICY, cal(), object_id="Acme")
    rows = tap(tmp_path).record_observation(doc_id="d", verdict=verdict, policy=POLICY)
    assert {r.derivation for r in rows} == {"direct", "rel_endpoint"}


# --- sampling ---------------------------------------------------------------


def test_sampling_is_reproducible_under_a_fixed_seed(tmp_path):
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    kept = []
    for _ in range(2):
        logger = tap(tmp_path, sampling_rate=0.5, sampling_seed="probe-seed")
        rows = logger.record_observation(doc_id="d", verdict=verdict, policy=POLICY)
        kept.append([r.emission_seq for r in rows])
    assert kept[0] == kept[1], "the same seed and rows must sample identically"


def test_sampling_does_not_depend_on_what_came_before(tmp_path):
    """Hash-based, not RNG-based: re-running one document alone must sample it
    the same way as running it inside a corpus."""
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")

    alone = tap(tmp_path, sampling_rate=0.5, sampling_seed="s")
    solo = [r.emission_seq for r in alone.record_observation(
        doc_id="d2", verdict=verdict, policy=POLICY)]

    in_corpus = tap(tmp_path, sampling_rate=0.5, sampling_seed="s")
    in_corpus.record_observation(doc_id="d1", verdict=verdict, policy=POLICY)
    later = [r.emission_seq for r in in_corpus.record_observation(
        doc_id="d2", verdict=verdict, policy=POLICY)]

    assert solo == later


def test_rate_zero_keeps_nothing_and_rate_one_keeps_everything(tmp_path):
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    assert tap(tmp_path, sampling_rate=0.0).record_observation(
        doc_id="d", verdict=verdict, policy=POLICY) == ()
    assert len(tap(tmp_path, sampling_rate=1.0).record_observation(
        doc_id="d", verdict=verdict, policy=POLICY)) == 3


def test_the_denominator_is_counted_even_when_rows_are_dropped(tmp_path):
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    logger = tap(tmp_path, sampling_rate=0.0)
    logger.record_observation(doc_id="d", verdict=verdict, policy=POLICY)
    assert logger.considered == 3 and logger.rows == []


# --- the file ---------------------------------------------------------------


def test_the_file_carries_the_required_sampling_record(tmp_path):
    """'A sampled log without its rate is unusable for rate estimation — the
    denominator is unknown, and every downstream CI would be wrong in a
    direction nobody can compute.'"""
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    logger = tap(tmp_path, sampling_rate=0.5, sampling_seed="s", sampling_frame="probe corpus")
    logger.record_observation(doc_id="d", verdict=verdict, policy=POLICY)
    path = logger.flush()

    lines = [json.loads(line) for line in path.read_text().splitlines()]
    header = lines[0]
    assert header["_record"] == "calibration_log_header"
    for key in ("sampling_rate", "sampling_seed", "sampling_frame"):
        assert key in header
    assert header["markers_considered"] == 3
    assert header["rows_written"] == len(lines) - 1


def test_a_fully_sampled_out_file_still_records_that_it_sampled(tmp_path):
    """Zero rows with no header would read as 'this family emitted nothing',
    which is a different and much worse claim."""
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    logger = tap(tmp_path, sampling_rate=0.0, sampling_frame="mass extraction")
    logger.record_observation(doc_id="d", verdict=verdict, policy=POLICY)
    lines = [json.loads(x) for x in logger.flush().read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["sampling_rate"] == 0.0 and lines[0]["markers_considered"] == 3


def test_rows_are_jsonl_and_round_trip(tmp_path):
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    logger = tap(tmp_path)
    logger.record_observation(doc_id="doc-1", verdict=verdict, policy=POLICY,
                              span=(0, 10), surface="Acme Corp.")
    lines = logger.flush().read_text().splitlines()
    rows = [json.loads(x) for x in lines[1:]]
    assert len(rows) == 3
    assert {r["doc_id"] for r in rows} == {"doc-1"}
    assert {r["schedule_id"] for r in rows} == {"discovery_rapid@6.3.0"}
