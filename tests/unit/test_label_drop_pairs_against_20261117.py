"""The dropped-label vote AGAINST a type, per pair (ported from /d2 without the
contradiction row): the calibrator's keyed row and the observation's arithmetic.

`model_label_drop` is the AGAINST family (`SIGN_AGAINST`), its cell keyed by the dropped model label
(`evidence_weights.<T>.model_label_drop.<LABEL>`): a marker naming LABEL calibrates to that row; the family subtracts
its ONE vote (its strongest calibrated marker for the type) from that type's pooled mass and from its agreeing mass,
is never an agreeing family and never an active one. A type whose pooled mass reaches <= 0 leaves the distribution
(the zero-mass rule), so the next type can lead. Model-free; lorem-shaped names.
"""

from __future__ import annotations

import pytest

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.observation import (
    AGAINST_FAMILIES, STATE_TYPED, STATE_UNKNOWN, agreeing_votes, observe, pooled_masses)
from kgspin_core.capabilities.contracts import ObservationPolicy
from kgspin_core.capabilities.evidence_families import (
    EVIDENCE_FAMILIES, MODEL_LABEL_DROP, MODEL_LABEL_DROP_KEY, SIGN_AGAINST, bootstrap_family_ids)
from kgspin_core.algebra.calibration import CalibrationError

POLICY = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
FLOORS = {"ALPHA": 0.5, "BETA": 0.5}


def _weights(w_drop: float, label: str = "LAW", other: float = 0.0):
    """Every type: the LAW row at ``w_drop`` (and a DATE row at ``other``)."""
    return {t: {"anchor": 1.0, "keyword": 1.0, "spacy": {"value": 0.7, "normalization": 0.5},
                MODEL_LABEL_DROP: {label: w_drop, "DATE": other}} for t in FLOORS}


def _m(arr, family, type_name, source=None, label="LAW"):
    detail = {MODEL_LABEL_DROP_KEY: label} if family == MODEL_LABEL_DROP else {}
    arr.append(EvidenceMarker(source_id=source or f"{family}:{type_name}", family=family, type_name=type_name,
                              raw_score=1.0, derivation=Derivation("lorem", detail=detail)))


def _observe(arr, w_drop, other=0.0):
    return observe(arr, POLICY, Calibrator(_weights(w_drop, other=other)), object_id="default:lorem",
                   type_confidence_floor=FLOORS)


def _gate(verdict):
    return next(e for e in verdict.events if e.mechanism == "quorum_gate")


def test_the_family_is_registered_against_keyed_and_absent_safe():
    assert AGAINST_FAMILIES == {MODEL_LABEL_DROP}, "the contradiction row is out (ledger item 3)"
    spec = EVIDENCE_FAMILIES[MODEL_LABEL_DROP]
    assert spec.sign == SIGN_AGAINST and spec.cell_key == MODEL_LABEL_DROP_KEY
    assert MODEL_LABEL_DROP not in bootstrap_family_ids(), "an absent-safe family is never a bootstrap requirement"


def test_the_calibrator_reads_the_marker_labels_row():
    cal = Calibrator(_weights(0.75, other=0.25))
    arr = MarkerArray()
    _m(arr, MODEL_LABEL_DROP, "ALPHA", label="LAW")
    _m(arr, MODEL_LABEL_DROP, "ALPHA", "x", label="DATE")
    got = [cal.calibrate(m).calibrated for m in arr]
    assert got == pytest.approx([0.75, 0.25])
    assert ("ALPHA", "model_label_drop.LAW") in cal.consumed_cells


def test_a_label_with_no_row_has_no_weight_to_read():
    """No marker is cast for a pair the bundle writes no row for; one built by hand is refused."""
    arr = MarkerArray()
    _m(arr, MODEL_LABEL_DROP, "ALPHA", label="GPE")
    with pytest.raises(CalibrationError):
        Calibrator(_weights(0.5)).calibrate(list(arr)[0])


def test_a_keyed_marker_naming_no_label_is_refused():
    arr = MarkerArray()
    arr.append(EvidenceMarker(source_id="d", family=MODEL_LABEL_DROP, type_name="ALPHA", raw_score=1.0,
                              derivation=Derivation("lorem", detail={})))
    with pytest.raises(CalibrationError):
        Calibrator(_weights(0.5)).calibrate(list(arr)[0])


def test_a_scalar_cell_on_the_keyed_family_is_refused():
    arr = MarkerArray()
    _m(arr, MODEL_LABEL_DROP, "ALPHA")
    with pytest.raises(CalibrationError):
        Calibrator({"ALPHA": {"keyword": 1.0, MODEL_LABEL_DROP: 0.5}}).calibrate(list(arr)[0])


@pytest.mark.parametrize("w, state", [(0.0, STATE_TYPED), (0.4, STATE_TYPED), (0.5, STATE_UNKNOWN),
                                      (1.0, STATE_UNKNOWN)])
def test_a_drop_vote_subtracts_from_the_agreeing_mass_the_floor_reads(w, state):
    """A keyword-only ALPHA (mass 1.0) with a dropped label on its span: it stands while 1.0 - w > 0.5."""
    arr = MarkerArray()
    _m(arr, "keyword", "ALPHA")
    _m(arr, MODEL_LABEL_DROP, "ALPHA")
    v = _observe(arr, w)
    assert v.state == state
    by_family, _votes = agreeing_votes(v.counted, "ALPHA")
    assert sum(by_family.values()) == pytest.approx(1.0 - w)


def test_the_vote_is_never_an_agreeing_or_active_family():
    arr = MarkerArray()
    _m(arr, "keyword", "ALPHA")
    _m(arr, MODEL_LABEL_DROP, "ALPHA")
    v = _observe(arr, 0.3)
    assert MODEL_LABEL_DROP not in v.active_families
    assert _gate(v).inputs["agreeing_families"] == ["keyword"]


def test_one_vote_per_family_however_many_mentions():
    arr = MarkerArray()
    _m(arr, "keyword", "ALPHA")
    _m(arr, MODEL_LABEL_DROP, "ALPHA", "model_label_drop:ALPHA:a")
    _m(arr, MODEL_LABEL_DROP, "ALPHA", "model_label_drop:ALPHA:b")
    v = _observe(arr, 0.3)
    assert sum(agreeing_votes(v.counted, "ALPHA")[0].values()) == pytest.approx(0.7)
    assert dict(v.distribution)["ALPHA"] == pytest.approx(0.7)


def test_weight_zero_markers_change_nothing():
    """A cast marker at weight 0 calibrates to 0 and is skipped (the producer casts none at 0 anyway)."""
    arr = MarkerArray()
    _m(arr, "keyword", "ALPHA")
    base = _observe(arr, 0.0)
    _m(arr, MODEL_LABEL_DROP, "ALPHA")
    with_zero = _observe(arr, 0.0)
    assert with_zero.state == base.state and with_zero.distribution == base.distribution


def test_pooled_masses_reads_the_same_subtraction():
    arr = MarkerArray()
    _m(arr, "keyword", "ALPHA")
    _m(arr, MODEL_LABEL_DROP, "ALPHA")
    got = pooled_masses(arr, POLICY, Calibrator(_weights(0.25)))
    assert got["ALPHA"] == pytest.approx(0.75)
