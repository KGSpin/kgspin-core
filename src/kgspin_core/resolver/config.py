"""Gate-aware calibrated-confidence config for the resolver cascade.

This module loads the two artifacts the external tuning tier produces and
turns them into a single in-memory, immutable decision oracle the cascade's
``model_judge`` stage consults:

* ``calibrated_thresholds.yaml`` — per-master-type calibrated thresholds the
  learned tier's ``calibrated_confidence`` must clear, plus the calibration
  map's identity and the model signature it was fit against.
* ``gate-verdict.json`` — per-master-type gate verdict (``PASS`` /
  ``UNDERPOWERED_HITL`` / ``FAIL``) and the statistical power behind it
  (``n_graded``, ``wilson_lb``).

Two failure regimes, kept strictly separate:

* **Fail-FAST at startup.** A missing, unparseable, or schema-mismatched
  artifact raises (Pydantic ``ValidationError`` / ``ValueError``) the moment
  the config is built. It is NEVER swallowed into a silent default — a
  broken config contract must crash the worker at init, not degrade quietly.
* **Fail-CLOSED at runtime.** A *specific* ``master_type`` that is absent
  from a correctly-loaded config resolves to ``DEFERRED`` (never a live
  write) at evaluation time.

Statistical handshake (sprint revision A — vp-datascience BLOCKER). A
threshold is only honored when the calibration map's model signature
(``model_id`` / ``model_hash``) matches the RUNNING model that produced the
``calibrated_confidence``. A threshold fit on a different / older model is
statistically invalid; on mismatch the gate fails CLOSED to ``DEFERRED`` —
never a live write.

Power floor (sprint revision E — vp-datascience). A ``PASS`` verdict whose
``n_graded`` is below the configured floor is NOT honored as a write
authorization: it is treated as ``UNDERPOWERED_HITL`` and deferred. A
high-confidence point estimate on a handful of samples is not evidence.

Hot-path discipline (sprint revision C — vp-eng MAJOR). The artifacts are
parsed exactly ONCE, at construction. :meth:`GateAwareJudgeConfig.evaluate`
is pure in-memory dict lookups + comparisons — no disk I/O per resolution.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Literal, Optional, Union

import yaml
from pydantic import BaseModel, Field, ValidationError

from .types import ResolutionDecision

logger = logging.getLogger(__name__)


GateVerdictValue = Literal["PASS", "UNDERPOWERED_HITL", "FAIL"]


# --- artifact schemas (fail-FAST at load) ----------------------------------


class MasterTypeVerdict(BaseModel):
    """One master-type's gate verdict plus the statistical power behind it."""

    verdict: GateVerdictValue
    n_graded: int = Field(ge=0)
    """Count of graded samples the verdict rests on (revision E power field)."""
    wilson_lb: float = Field(ge=0.0, le=1.0)
    """Wilson lower bound of the graded accuracy (revision E power field)."""


class GateVerdictDoc(BaseModel):
    """Parsed ``gate-verdict.json``.

    Carries the calibration-map identity + model signature so the cascade can
    perform the revision-A handshake against the running model, and a
    per-master-type verdict map.
    """

    calibration_map_id: str
    model_id: str
    model_hash: str
    verdicts: Dict[str, MasterTypeVerdict]


class CalibratedThresholdsDoc(BaseModel):
    """Parsed ``calibrated_thresholds.yaml``.

    The threshold map plus the calibration-map identity, model signature, and
    the power floor below which a ``PASS`` is not honored.
    """

    calibration_map_id: str
    model_id: str
    model_hash: str
    cascade_version: str
    min_n_graded: int = Field(default=30, ge=0)
    """Power floor (revision E): a PASS on fewer graded samples than this is
    downgraded to UNDERPOWERED_HITL and deferred."""
    thresholds: Dict[str, float]


# --- evaluation result -----------------------------------------------------


@dataclass(frozen=True)
class GateDecision:
    """Outcome of a single gate-aware evaluation. Pure value object."""

    decision: ResolutionDecision
    """``RESOLVED`` when a live write is authorized; otherwise ``DEFERRED``."""
    allow_write: bool
    """True iff the terminal live write is authorized (PASS + powered +
    handshake-valid + confidence over threshold)."""
    reason: str
    """Machine-readable reason code, e.g. ``WRITE_AUTHORIZED`` /
    ``GATE_FAIL`` / ``BELOW_CALIBRATED_THRESHOLD`` / ``HANDSHAKE_MISMATCH``."""
    effective_verdict: Optional[str] = None
    """The verdict actually applied (may be a power-floor downgrade of the
    raw verdict to ``UNDERPOWERED_HITL``)."""
    threshold: Optional[float] = None
    n_graded: Optional[int] = None
    wilson_lb: Optional[float] = None


class GateAwareJudgeConfig:
    """Immutable, pre-loaded oracle for the gate-aware ``model_judge`` stage.

    Build it once at worker init via :meth:`from_files` (or directly from
    already-parsed docs) and inject it into the cascade. The cross-artifact
    integrity handshake (both artifacts must describe the SAME calibration
    map + model signature) runs at construction and fails fast.
    """

    def __init__(
        self, thresholds: CalibratedThresholdsDoc, verdicts: GateVerdictDoc
    ) -> None:
        # Cross-artifact handshake — both artifacts must describe the same
        # calibration map AND the same model signature, else the pair is
        # internally inconsistent. Fail FAST: this is a config-contract break.
        if thresholds.calibration_map_id != verdicts.calibration_map_id:
            raise ValueError(
                "calibration_map_id mismatch between artifacts: "
                f"thresholds={thresholds.calibration_map_id!r} vs "
                f"gate-verdict={verdicts.calibration_map_id!r}. The threshold "
                "set and the gate verdicts must come from the same calibration run."
            )
        if (thresholds.model_id, thresholds.model_hash) != (
            verdicts.model_id,
            verdicts.model_hash,
        ):
            raise ValueError(
                "model signature mismatch between artifacts: thresholds="
                f"({thresholds.model_id!r},{thresholds.model_hash!r}) vs "
                f"gate-verdict=({verdicts.model_id!r},{verdicts.model_hash!r})."
            )
        self._thresholds = thresholds
        self._verdicts = verdicts

    # -- identity (stamped onto the ResolutionResponse) ---------------------

    @property
    def calibration_map_id(self) -> str:
        return self._thresholds.calibration_map_id

    @property
    def cascade_version(self) -> str:
        return self._thresholds.cascade_version

    @property
    def model_id(self) -> str:
        return self._thresholds.model_id

    @property
    def model_hash(self) -> str:
        return self._thresholds.model_hash

    @property
    def min_n_graded(self) -> int:
        return self._thresholds.min_n_graded

    # -- construction (fail-FAST) -------------------------------------------

    @classmethod
    def from_files(
        cls,
        thresholds_path: Union[str, Path],
        verdict_path: Union[str, Path],
    ) -> "GateAwareJudgeConfig":
        """Load + parse + validate both artifacts ONCE. Fail-fast on any error.

        Raises
        ------
        FileNotFoundError
            If either artifact path does not exist.
        ValidationError / ValueError
            If either artifact is malformed, schema-mismatched, or the two
            artifacts disagree on calibration map / model signature.
        """
        thresholds = cls._load_thresholds(Path(thresholds_path))
        verdicts = cls._load_verdicts(Path(verdict_path))
        cfg = cls(thresholds, verdicts)
        logger.info(
            "GateAwareJudgeConfig loaded: calibration_map_id=%s cascade_version=%s "
            "model=%s/%s master_types=%d min_n_graded=%d",
            cfg.calibration_map_id,
            cfg.cascade_version,
            cfg.model_id,
            cfg.model_hash,
            len(thresholds.thresholds),
            cfg.min_n_graded,
        )
        return cfg

    @staticmethod
    def _load_thresholds(path: Path) -> CalibratedThresholdsDoc:
        if not path.is_file():
            raise FileNotFoundError(f"calibrated_thresholds artifact not found: {path}")
        try:
            raw = yaml.safe_load(path.read_text()) or {}
        except yaml.YAMLError as exc:  # malformed YAML -> fail FAST
            raise ValueError(f"calibrated_thresholds YAML is unparseable ({path}): {exc}") from exc
        try:
            return CalibratedThresholdsDoc.model_validate(raw)
        except ValidationError as exc:
            raise ValueError(
                f"calibrated_thresholds schema mismatch ({path}): {exc}"
            ) from exc

    @staticmethod
    def _load_verdicts(path: Path) -> GateVerdictDoc:
        if not path.is_file():
            raise FileNotFoundError(f"gate-verdict artifact not found: {path}")
        try:
            raw = json.loads(path.read_text())
        except json.JSONDecodeError as exc:  # malformed JSON -> fail FAST
            raise ValueError(f"gate-verdict JSON is unparseable ({path}): {exc}") from exc
        try:
            return GateVerdictDoc.model_validate(raw)
        except ValidationError as exc:
            raise ValueError(f"gate-verdict schema mismatch ({path}): {exc}") from exc

    # -- evaluation (pure in-memory, hot path) ------------------------------

    def evaluate(
        self,
        *,
        master_type: str,
        calibrated_confidence: float,
        running_model_id: Optional[str],
        running_model_hash: Optional[str],
    ) -> GateDecision:
        """Decide WRITE vs DEFERRED for one resolution. No I/O.

        Order of guards (each is a hard fail-closed to DEFERRED):

        1. **Handshake** (revision A) — calibration map's model signature must
           match the running model that produced ``calibrated_confidence``.
        2. **Master-type presence** (revision D) — a type absent from either
           artifact fails closed (config-miss, NOT a startup crash).
        3. **Power floor** (revision E) — a ``PASS`` below ``min_n_graded`` is
           downgraded to ``UNDERPOWERED_HITL``.
        4. **Gate verdict** (task 4) — only ``PASS`` survives; everything else
           forces DEFERRED regardless of confidence.
        5. **Calibrated threshold** (task 3) — confidence must clear the
           per-type threshold to authorize the write.
        """
        # 1. Statistical handshake against the RUNNING model (revision A).
        if (running_model_id, running_model_hash) != (self.model_id, self.model_hash):
            logger.warning(
                "gate handshake mismatch: calibration map %s fit on %s/%s but "
                "running model is %s/%s -> fail-closed DEFERRED",
                self.calibration_map_id,
                self.model_id,
                self.model_hash,
                running_model_id,
                running_model_hash,
            )
            return GateDecision(
                decision=ResolutionDecision.DEFERRED,
                allow_write=False,
                reason="HANDSHAKE_MISMATCH",
            )

        # 2. Master-type lookup miss -> fail-closed DEFERRED (revision D).
        verdict = self._verdicts.verdicts.get(master_type)
        threshold = self._thresholds.thresholds.get(master_type)
        if verdict is None or threshold is None:
            logger.info(
                "master_type %r absent from gate config (verdict=%s threshold=%s) "
                "-> fail-closed DEFERRED",
                master_type,
                verdict is not None,
                threshold is not None,
            )
            return GateDecision(
                decision=ResolutionDecision.DEFERRED,
                allow_write=False,
                reason="MASTER_TYPE_NOT_IN_CONFIG",
            )

        # 3. Power floor (revision E): an under-powered PASS is not a write.
        effective = verdict.verdict
        if effective == "PASS" and verdict.n_graded < self.min_n_graded:
            effective = "UNDERPOWERED_HITL"
            logger.info(
                "master_type %r PASS but n_graded=%d < floor %d -> downgraded "
                "to UNDERPOWERED_HITL",
                master_type,
                verdict.n_graded,
                self.min_n_graded,
            )

        # 4. Gate check (task 4): non-PASS forces DEFERRED, score-independent.
        if effective != "PASS":
            return GateDecision(
                decision=ResolutionDecision.DEFERRED,
                allow_write=False,
                reason=f"GATE_{effective}",
                effective_verdict=effective,
                threshold=threshold,
                n_graded=verdict.n_graded,
                wilson_lb=verdict.wilson_lb,
            )

        # 5. Calibrated-threshold comparison (task 3) replaces the raw binary.
        if calibrated_confidence >= threshold:
            return GateDecision(
                decision=ResolutionDecision.RESOLVED,
                allow_write=True,
                reason="WRITE_AUTHORIZED",
                effective_verdict=effective,
                threshold=threshold,
                n_graded=verdict.n_graded,
                wilson_lb=verdict.wilson_lb,
            )
        return GateDecision(
            decision=ResolutionDecision.DEFERRED,
            allow_write=False,
            reason="BELOW_CALIBRATED_THRESHOLD",
            effective_verdict=effective,
            threshold=threshold,
            n_graded=verdict.n_graded,
            wilson_lb=verdict.wilson_lb,
        )
