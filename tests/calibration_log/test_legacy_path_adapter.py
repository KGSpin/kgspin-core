"""The LEGACY-path tap adapter — same schema, stamped, separately keyed.

Production filings were measured to run
through the legacy `KnowledgeGraphExtractor`, which never constructs a v6.3 tap:
they set the env var, ran JNJ.html, got 4 entities and no log. The structural
off-by-default was working exactly as designed — and the DS chain still needs
LEGACY score distributions, because that is the path production actually takes.

So the adapter emits the SAME row schema at the point the legacy extractor
consumes per-source confidences: `_score_entity_type`'s technique pool, where
every `TechniqueVote` carries its RAW signal before the credibility weight is
applied.

Rows are stamped `legacy_path: true` AND separated by `schedule_id`. Both
populations are real; neither is a proxy for the other; nothing pools them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from kgspin_core.calibration_log import (
    LEGACY_FAMILY_OF,
    CalibrationLogConfig,
    CalibrationLogTap,
    legacy_family,
)
from kgspin_core.algebra import Calibrator, EvidenceMarker, MarkerArray, observe
from kgspin_core.capabilities.contracts import ObservationPolicy

#: Stand-ins for the legacy pool's vote and credibility matrix (those modules were removed
#: from the engine); the sink reads both by attribute only.


@dataclass(frozen=True)
class TechniqueVote:
    """A technique's vote, in the shape the legacy sink reads (duck-typed)."""

    technique: str
    type_name: str
    raw_signal: float = 1.0


@dataclass(frozen=True)
class _Cell:
    weight: float


class _CredibilityMatrix:
    """A scalar weight per technique, in the shape the legacy sink reads."""

    _WEIGHT = {"keyword": 0.9, "gliner": 0.6, "semantic_anchor": 0.8}

    def cell_for(self, technique: str, type_name: str) -> _Cell:  # noqa: ARG002
        return _Cell(self._WEIGHT[technique])


CREDIBILITY = _CredibilityMatrix()

POLICY = ObservationPolicy(2, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)


def tap(tmp_path: Path, **kw) -> CalibrationLogTap:
    return CalibrationLogTap(
        config=CalibrationLogConfig(output_path=tmp_path / "legacy.jsonl", **kw),
        run_id="legacy-run-1",
        schedule_id="legacy_kg_extractor@fan_out",
        domain="probe_domain",
    )


#: A v6.3 observation, used by the shard tests to produce rows through the
#: non-legacy path — the shard contract is about the FILE, not about which
#: producer filled it.
_WEIGHTS = {"COMPANY": {"spacy": 0.8, "keyword": 0.5, "anchor": 0.9},
            "PERSON": {"spacy": 0.8, "keyword": 0.5, "anchor": 0.9}}


def cal():
    return Calibrator(_WEIGHTS)


def markers():
    return MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.8),
        EvidenceMarker("anc:mr", "anchor", "PERSON", 0.2),
    ])


def votes():
    return [
        TechniqueVote("keyword", "COMPANY", 1.0),
        TechniqueVote("gliner", "COMPANY", 0.83),
        TechniqueVote("semantic_anchor", "PERSON", 1.0),
    ]


# --- the family mapping -----------------------------------------------------


def test_legacy_techniques_map_to_r4_families():
    assert legacy_family("semantic_anchor") == "anchor"
    assert legacy_family("keyword") == "keyword"
    assert set(LEGACY_FAMILY_OF.values()) <= {
        "spacy", "gliner", "keyword", "anchor", "master_data", "fingerprint",
    }


def test_an_unmapped_technique_is_refused_not_defaulted():
    """Filing it under a guess would corrupt the very distribution this feeds."""
    with pytest.raises(ValueError, match="no declared R4 family"):
        legacy_family("some_new_voter")


# --- the rows ---------------------------------------------------------------


def test_the_legacy_pool_produces_one_row_per_vote(tmp_path):
    rows = tap(tmp_path).record_legacy_pool(
        doc_id="jnj-1", votes=votes(), credibility=CREDIBILITY,
        type_scores={"COMPANY": 0.7, "PERSON": 0.3}, policy=POLICY,
        surface="Acme Corp.", span=(0, 10),
    )
    assert len(rows) == 3


def test_rows_carry_the_raw_signal_before_the_credibility_weight(tmp_path):
    """The DS chain needs the RAW score; the weighted product is recorded beside
    it as what the legacy pool actually used."""
    rows = tap(tmp_path).record_legacy_pool(
        doc_id="d", votes=votes(), credibility=CREDIBILITY,
        type_scores={"COMPANY": 0.7}, policy=POLICY,
    )
    gliner = next(r for r in rows if r.source_id == "gliner")
    assert gliner.raw_score == 0.83
    cell = CREDIBILITY.cell_for("gliner", "COMPANY")
    assert gliner.calibrated_value_used == pytest.approx(cell.weight * 0.83)
    assert gliner.raw_score != gliner.calibrated_value_used


def test_every_row_is_stamped_legacy(tmp_path):
    rows = tap(tmp_path).record_legacy_pool(
        doc_id="d", votes=votes(), credibility=CREDIBILITY,
        type_scores={"COMPANY": 0.7}, policy=POLICY,
    )
    assert all(r.legacy_path for r in rows)
    assert all(r.schedule_id == "legacy_kg_extractor@fan_out" for r in rows)


def test_the_credibility_matrix_reports_itself_as_a_one_bin_scalar(tmp_path):
    """It IS a scalar per (technique, type) — the same thin-data fallback the
    v6.3 path declares, so it declares it the same way."""
    rows = tap(tmp_path).record_legacy_pool(
        doc_id="d", votes=votes(), credibility=CREDIBILITY,
        type_scores={"COMPANY": 0.7}, policy=POLICY,
    )
    assert all(r.calibration_basis == "scalar_one_bin" for r in rows)
    assert all(r.calibration_table_version is None for r in rows)
    assert rows[0].calibration_ref.startswith("credibility_weights.")


def test_marker_won_is_relative_to_the_pool_top(tmp_path):
    rows = tap(tmp_path).record_legacy_pool(
        doc_id="d", votes=votes(), credibility=CREDIBILITY,
        type_scores={"COMPANY": 0.7, "PERSON": 0.3}, policy=POLICY,
    )
    won = {r.source_id: r.marker_won for r in rows}
    assert won["keyword"] is True and won["semantic_anchor"] is False
    assert all(r.verdict == "COMPANY" for r in rows)


def test_a_modern_row_and_a_legacy_row_are_distinguishable(tmp_path):
    """The whole point of the stamp: nobody conflates the populations."""
    import numpy as np  # noqa: F401  (kept out of the import path above)

    from kgspin_core.algebra import Calibrator, EvidenceMarker, MarkerArray, observe

    legacy = tap(tmp_path).record_legacy_pool(
        doc_id="d", votes=votes(), credibility=CREDIBILITY,
        type_scores={"COMPANY": 0.7}, policy=POLICY,
    )[0]

    modern_tap = CalibrationLogTap(
        config=CalibrationLogConfig(output_path=tmp_path / "m.jsonl"),
        run_id="r", schedule_id="discovery_rapid@6.3.0",
    )
    array = MarkerArray([
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("kw", "keyword", "COMPANY", 0.8),
    ])
    verdict = observe(array, POLICY, Calibrator(
        {"COMPANY": {"spacy": 0.8, "keyword": 0.5}}), object_id="x")
    modern = modern_tap.record_observation(doc_id="d", verdict=verdict, policy=POLICY)[0]

    assert legacy.legacy_path is True and modern.legacy_path is False
    assert legacy.schedule_id != modern.schedule_id
    # Same schema, though — one reader, one row type.
    assert set(legacy.to_json()) == set(modern.to_json())


# --- the sink in the scorer -------------------------------------------------


def test_the_production_sink_is_built_from_config_not_by_a_caller(tmp_path):
    """CR-16: core owns sink injection. Off is the ABSENCE of an instrument."""
    from kgspin_core.calibration_log import sink_from_config

    assert sink_from_config(None, run_id="r", schedule_id="s") is None

    sink = sink_from_config(
        CalibrationLogConfig(output_path=tmp_path / "c.jsonl"),
        run_id="r", schedule_id="legacy@fan_out", domain="dom", doc_id="d1",
    )
    assert sink is not None
    sink(
        votes=votes(), credibility=CREDIBILITY,
        type_scores={"COMPANY": 0.7}, surface="Acme Corp.", span=(0, 10),
    )
    rows = sink.tap.rows
    assert len(rows) == 3
    assert all(r.legacy_path and r.doc_id == "d1" for r in rows)
    assert rows[0].span == (0, 10) and rows[0].surface == "Acme Corp."


def test_the_legacy_policy_vector_does_not_fake_a_policy_it_lacks(tmp_path):
    """The legacy pool has a credibility matrix and an argmax — no quorum, no
    abstention. Recording zeros as if they were settings would be a lie shaped
    like data; the fields that have no legacy meaning are explicitly empty."""
    from kgspin_core.calibration_log import LEGACY_POLICY_VECTOR, sink_from_config

    sink = sink_from_config(
        CalibrationLogConfig(output_path=tmp_path / "c.jsonl"),
        run_id="r", schedule_id="legacy@fan_out",
    )
    sink(votes=votes(), credibility=CREDIBILITY,
         type_scores={"COMPANY": 0.7})
    inputs = sink.tap.rows[0].policy_inputs
    assert inputs["dominance_test"] == "argmax", "not one of the v6.3 tests"
    assert inputs["protection_rules"] == []
    assert LEGACY_POLICY_VECTOR.abstention == ()


# --- CR-16: per-process shards ----------------------------------------------


def test_the_shard_name_carries_the_run_and_the_pid(tmp_path):
    """CR-16, as ruled: run_id so shards from different runs never merge, pid so
    two workers never race on one file handle."""
    import os

    logger = tap(tmp_path)
    shard = logger.shard_path()
    assert shard.parent == tmp_path
    assert "legacy-run-1" in shard.name
    assert str(os.getpid()) in shard.name
    assert shard.suffix == ".jsonl"


def test_two_runs_do_not_share_a_shard(tmp_path):
    from kgspin_core.calibration_log import CalibrationLogConfig, CalibrationLogTap

    config = CalibrationLogConfig(output_path=tmp_path / "calib.jsonl")
    a = CalibrationLogTap(config=config, run_id="run-a", schedule_id="s")
    b = CalibrationLogTap(config=config, run_id="run-b", schedule_id="s")
    assert a.shard_path() != b.shard_path()


def test_the_header_names_the_shard_and_its_process(tmp_path):
    """Each shard carries its OWN markers_considered — the denominators are
    per-process and must be summed, not assumed equal."""
    import os

    logger = tap(tmp_path)
    header = logger.header()
    assert header["pid"] == os.getpid()
    assert header["shard"] == logger.shard_path().name
    assert "markers_considered" in header


def test_the_reader_concatenates_every_shard(tmp_path):
    """The reader's half of the contract. Simulates two workers by writing two
    shards with different run/pid-shaped names."""
    from kgspin_core.calibration_log import CalibrationLogConfig, CalibrationLogTap

    base = tmp_path / "calib.jsonl"
    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    written = 0
    for run in ("run-a", "run-b"):
        logger = CalibrationLogTap(
            config=CalibrationLogConfig(output_path=base), run_id=run, schedule_id="s"
        )
        logger.record_observation(doc_id="d", verdict=verdict, policy=POLICY)
        logger.flush()
        written += len(logger.rows)

    records = CalibrationLogTap.read_shards(base)
    headers = [r for r in records if r.get("_record") == "calibration_log_header"]
    rows = [r for r in records if r.get("_record") != "calibration_log_header"]
    assert len(headers) == 2, "one header per shard"
    assert len(rows) == written
    assert {h["run_id"] for h in headers} == {"run-a", "run-b"}


def test_sampling_is_shard_independent(tmp_path):
    """'deterministic sampling already makes shard rows consistent' — a row's
    inclusion must not depend on which worker drew it, or the concatenation
    would not be the sample a single-process run produced."""
    from kgspin_core.calibration_log import CalibrationLogConfig, CalibrationLogTap

    verdict = observe(markers(), POLICY, cal(), object_id="Acme")
    picked = []
    for _ in range(2):
        logger = CalibrationLogTap(
            config=CalibrationLogConfig(
                output_path=tmp_path / "c.jsonl", sampling_rate=0.5, sampling_seed="s"
            ),
            run_id="same-run", schedule_id="s",
        )
        picked.append([
            r.emission_seq for r in logger.record_observation(
                doc_id="d", verdict=verdict, policy=POLICY
            )
        ])
    assert picked[0] == picked[1]
