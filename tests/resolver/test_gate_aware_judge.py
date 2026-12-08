"""Tests for the gate-aware calibrated-confidence decision.

Covers sprint tasks 1-4 and binding revisions A (handshake), C (load-once),
D (fail-fast startup vs fail-closed runtime), E (power floor), F (optional
DTO fields).
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest
import yaml

from kgspin_core.resolver.candidate_retriever import CandidateRetriever
from kgspin_core.resolver.config import (
    CalibratedThresholdsDoc,
    GateAwareJudgeConfig,
    GateVerdictDoc,
)
from kgspin_core.resolver.types import (
    ResolutionDecision,
    ResolutionResponse,
)

from tests.resolver.eval_data import build_semantic_embedder, masters

_FIXTURES = Path(__file__).parent / "fixtures"
_THRESHOLDS = _FIXTURES / "calibrated_thresholds.yaml"
_VERDICTS = _FIXTURES / "gate-verdict.json"

# Matches the fixtures + MockJudge default model_id.
_MODEL_ID = "mock-judge-v0"
_MODEL_HASH = "87e1622878e91b9a"
_MAP_ID = "calib-20260615-7f3a9c"
_CASCADE_VERSION = "resolver-cascade-v2"


def _gate_config() -> GateAwareJudgeConfig:
    return GateAwareJudgeConfig.from_files(_THRESHOLDS, _VERDICTS)


def _retriever() -> CandidateRetriever:
    return CandidateRetriever(masters(), embed_fn=build_semantic_embedder())


# --------------------------------------------------------------------------
# Task 1 + revision F — ResolutionResponse carries the new optional fields
# --------------------------------------------------------------------------


def test_resolution_response_has_optional_calibration_fields_defaulted() -> None:
    """New fields are Optional/defaulted — old payloads still construct."""
    resp = ResolutionResponse(
        decision=ResolutionDecision.DEFERRED, surface="x", stage_id="model_judge"
    )
    assert resp.cascade_version is None
    assert resp.calibration_map_id is None
    assert resp.n_graded is None


def test_resolution_response_serializes_new_fields() -> None:
    """cascade_version + calibration_map_id survive (de)serialization so the
    loom MergeReceipt can bind them."""
    resp = ResolutionResponse(
        decision=ResolutionDecision.RESOLVED,
        surface="NVIDIA",
        stage_id="model_judge",
        master_id="CO:NVDA",
        cascade_version=_CASCADE_VERSION,
        calibration_map_id=_MAP_ID,
        n_graded=412,
    )
    payload = dataclasses.asdict(resp)
    assert payload["cascade_version"] == _CASCADE_VERSION
    assert payload["calibration_map_id"] == _MAP_ID
    assert payload["n_graded"] == 412
    # round-trips through JSON (decision is a str-enum)
    round_tripped = json.loads(json.dumps(payload, default=str))
    assert round_tripped["calibration_map_id"] == _MAP_ID


# --------------------------------------------------------------------------
# Task 2 + revision D — fail-FAST at startup
# --------------------------------------------------------------------------


def test_config_loads_once_from_files() -> None:
    cfg = _gate_config()
    assert cfg.calibration_map_id == _MAP_ID
    assert cfg.cascade_version == _CASCADE_VERSION
    assert cfg.model_id == _MODEL_ID
    assert cfg.model_hash == _MODEL_HASH
    assert cfg.min_n_graded == 30


def test_missing_thresholds_file_fails_fast() -> None:
    with pytest.raises(FileNotFoundError):
        GateAwareJudgeConfig.from_files(_FIXTURES / "nope.yaml", _VERDICTS)


def test_missing_verdict_file_fails_fast() -> None:
    with pytest.raises(FileNotFoundError):
        GateAwareJudgeConfig.from_files(_THRESHOLDS, _FIXTURES / "nope.json")


def test_malformed_thresholds_schema_fails_fast(tmp_path: Path) -> None:
    bad = tmp_path / "bad_thresholds.yaml"
    # thresholds must be master_type -> float; a missing required field crashes
    bad.write_text(yaml.safe_dump({"thresholds": {"ORG": 0.5}}))
    with pytest.raises(ValueError, match="schema mismatch"):
        GateAwareJudgeConfig.from_files(bad, _VERDICTS)


def test_malformed_verdict_json_fails_fast(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text("{ this is not json")
    with pytest.raises(ValueError, match="unparseable"):
        GateAwareJudgeConfig.from_files(_THRESHOLDS, bad)


def test_artifacts_disagreeing_on_map_id_fail_fast(tmp_path: Path) -> None:
    thr = CalibratedThresholdsDoc.model_validate(yaml.safe_load(_THRESHOLDS.read_text()))
    verd_raw = json.loads(_VERDICTS.read_text())
    verd_raw["calibration_map_id"] = "calib-DIFFERENT"
    verd = GateVerdictDoc.model_validate(verd_raw)
    with pytest.raises(ValueError, match="calibration_map_id mismatch"):
        GateAwareJudgeConfig(thr, verd)


def test_artifacts_disagreeing_on_model_signature_fail_fast() -> None:
    thr = CalibratedThresholdsDoc.model_validate(yaml.safe_load(_THRESHOLDS.read_text()))
    verd_raw = json.loads(_VERDICTS.read_text())
    verd_raw["model_hash"] = "deadbeefdeadbeef"
    verd = GateVerdictDoc.model_validate(verd_raw)
    with pytest.raises(ValueError, match="model signature mismatch"):
        GateAwareJudgeConfig(thr, verd)


# --------------------------------------------------------------------------
# Task 3 — calibrated-threshold decision (replaces raw conformal binary)
# --------------------------------------------------------------------------


def test_write_when_confidence_above_threshold_and_pass() -> None:
    cfg = _gate_config()
    gate = cfg.evaluate(
        master_type="ORG",
        calibrated_confidence=0.99,  # > 0.50 threshold
        running_model_id=_MODEL_ID,
        running_model_hash=_MODEL_HASH,
    )
    assert gate.decision == ResolutionDecision.RESOLVED
    assert gate.allow_write is True
    assert gate.reason == "WRITE_AUTHORIZED"


def test_defer_when_confidence_below_threshold_despite_pass() -> None:
    cfg = _gate_config()
    gate = cfg.evaluate(
        master_type="ORG",
        calibrated_confidence=0.416,  # < 0.50 threshold
        running_model_id=_MODEL_ID,
        running_model_hash=_MODEL_HASH,
    )
    assert gate.decision == ResolutionDecision.DEFERRED
    assert gate.allow_write is False
    assert gate.reason == "BELOW_CALIBRATED_THRESHOLD"


# --------------------------------------------------------------------------
# Task 4 — gate-aware live-write: non-PASS forces DEFERRED, score-independent
# --------------------------------------------------------------------------


def test_underpowered_hitl_forces_defer_even_at_high_confidence() -> None:
    cfg = _gate_config()
    gate = cfg.evaluate(
        master_type="PRODUCT",  # UNDERPOWERED_HITL in fixture
        calibrated_confidence=0.99,
        running_model_id=_MODEL_ID,
        running_model_hash=_MODEL_HASH,
    )
    assert gate.decision == ResolutionDecision.DEFERRED
    assert gate.allow_write is False
    assert gate.reason == "GATE_UNDERPOWERED_HITL"


def test_fail_verdict_forces_defer_even_at_high_confidence() -> None:
    cfg = _gate_config()
    gate = cfg.evaluate(
        master_type="PERSON",  # FAIL in fixture
        calibrated_confidence=0.99,
        running_model_id=_MODEL_ID,
        running_model_hash=_MODEL_HASH,
    )
    assert gate.decision == ResolutionDecision.DEFERRED
    assert gate.allow_write is False
    assert gate.reason == "GATE_FAIL"


# --------------------------------------------------------------------------
# Revision A — statistical handshake against the running model
# --------------------------------------------------------------------------


def test_handshake_mismatch_fails_closed() -> None:
    cfg = _gate_config()
    gate = cfg.evaluate(
        master_type="ORG",
        calibrated_confidence=0.99,
        running_model_id="some-other-model-v9",  # signature mismatch
        running_model_hash="ffffffffffffffff",
    )
    assert gate.decision == ResolutionDecision.DEFERRED
    assert gate.allow_write is False
    assert gate.reason == "HANDSHAKE_MISMATCH"


# --------------------------------------------------------------------------
# Revision D — runtime master-type miss fails CLOSED (not a crash)
# --------------------------------------------------------------------------


def test_unknown_master_type_fails_closed_deferred() -> None:
    cfg = _gate_config()
    gate = cfg.evaluate(
        master_type="GPE",  # absent from config
        calibrated_confidence=0.99,
        running_model_id=_MODEL_ID,
        running_model_hash=_MODEL_HASH,
    )
    assert gate.decision == ResolutionDecision.DEFERRED
    assert gate.allow_write is False
    assert gate.reason == "MASTER_TYPE_NOT_IN_CONFIG"


# --------------------------------------------------------------------------
# Revision E — power floor: a PASS below n_graded floor is not a write
# --------------------------------------------------------------------------


def test_pass_below_power_floor_is_downgraded_to_deferred() -> None:
    cfg = _gate_config()
    gate = cfg.evaluate(
        master_type="DRUG",  # PASS but n_graded=18 < 30 floor
        calibrated_confidence=0.99,
        running_model_id=_MODEL_ID,
        running_model_hash=_MODEL_HASH,
    )
    assert gate.decision == ResolutionDecision.DEFERRED
    assert gate.allow_write is False
    assert gate.reason == "GATE_UNDERPOWERED_HITL"
    assert gate.effective_verdict == "UNDERPOWERED_HITL"
    assert gate.n_graded == 18


# --------------------------------------------------------------------------
# Cascade integration — gate config wired through the executor end to end
# --------------------------------------------------------------------------














