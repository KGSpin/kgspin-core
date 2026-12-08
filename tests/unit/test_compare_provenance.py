"""FLEET-ADR-108 §6.2 (T5) — the four-axis comparison gate, a published seam."""

from __future__ import annotations

import inspect

import pytest

from kgspin_core.provenance import COMPARISON_AXES, COMPARISON_TRIPLE, compare_provenance

A = {"code_sha": "x", "bundle_version": "b", "pipeline_version": "p", "master_version": "1" * 64}


def test_axes_are_the_triple_plus_master_and_the_triple_is_unchanged():
    assert COMPARISON_TRIPLE == ("code_sha", "bundle_version", "pipeline_version")
    assert COMPARISON_AXES == (*COMPARISON_TRIPLE, "master_version")


def test_published_signature():
    params = list(inspect.signature(compare_provenance).parameters)
    assert params == ["a", "b", "frame"]
    out = compare_provenance(A, dict(A), "same")
    assert set(out) == {"comparable", "frame", "differing_axes", "refusal"}


def test_same_refuses_a_cross_master_comparison():
    out = compare_provenance(A, dict(A, master_version="2" * 64), "same")
    assert out["comparable"] is False and out["differing_axes"] == ["master_version"]
    assert "master_version" in out["refusal"]


def test_axis_frame_permits_exactly_that_axis():
    b = dict(A, master_version="2" * 64)
    assert compare_provenance(A, b, "axis:master_version")["comparable"] is True
    out = compare_provenance(A, b, "axis:code_sha")
    assert out["comparable"] is False and "master_version" in out["refusal"]
    both = dict(b, code_sha="y")
    out = compare_provenance(A, both, "axis:master_version")
    assert out["comparable"] is False and out["differing_axes"] == ["code_sha", "master_version"]


def test_drift_allows_and_labels():
    out = compare_provenance(A, dict(A, master_version="2" * 64, code_sha="y"), "drift")
    assert out == {"comparable": True, "frame": "drift",
                   "differing_axes": ["code_sha", "master_version"], "refusal": None}


def test_absent_master_on_one_side_is_a_master_difference():
    unversioned = {k: v for k, v in A.items() if k != "master_version"}
    assert compare_provenance(unversioned, A, "same")["differing_axes"] == ["master_version"]
    assert compare_provenance(unversioned, dict(A, master_version=None), "same")["comparable"]


def test_equal_artifacts_are_comparable_under_same():
    assert compare_provenance(A, dict(A), "same") == {
        "comparable": True, "frame": "same", "differing_axes": [], "refusal": None}


@pytest.mark.parametrize("frame", ["", "axis:", "axis:nonsense", "SAME", "axis_master_version"])
def test_unknown_frame_raises(frame):
    with pytest.raises(ValueError):
        compare_provenance(A, A, frame)
