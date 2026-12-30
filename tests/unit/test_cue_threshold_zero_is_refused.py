"""A cue threshold of 0 or below is cleared by a sentence carrying no cue at all, so it would claim every sentence.
It is refused when the bundle is loaded, and the refusal names the field."""
import copy

import pytest

from kgspin_core.execution._cue_claim import compile_cue_block
from kgspin_core.flow.native_bundle import MalformedArtifact
from tests.fixtures.unread_levers.synthetic import build_artifact
from tests._starting_values import complete_bundle

_TOKENS = [{"token": "sells", "weight": 1.0}]


@pytest.mark.parametrize("threshold", [0, 0.0, -0.5])
def test_a_threshold_at_or_below_zero_is_refused(threshold):
    with pytest.raises(ValueError, match=r"relationships\.offers\.cues\.threshold"):
        compile_cue_block({"threshold": threshold, "tokens": _TOKENS}, where="relationships.offers.cues")


def test_a_positive_threshold_still_compiles():
    cue_set = compile_cue_block({"threshold": 0.01, "tokens": _TOKENS}, where="relationships.offers.cues")
    assert cue_set.threshold == 0.01


def test_the_bundle_load_refuses_a_zero_threshold():
    artifact = copy.deepcopy(build_artifact())
    artifact["relationships"]["offers"]["cues"]["threshold"] = 0
    with pytest.raises(MalformedArtifact, match=r"relationships\.offers\.cues\.threshold"):
        complete_bundle(artifact)


def test_the_bundle_with_a_positive_threshold_loads():
    complete_bundle(copy.deepcopy(build_artifact()))


@pytest.mark.parametrize("threshold", [0, 0.0, -0.0, -0.5, -1])
def test_zero_and_negative_thresholds_get_the_threshold_message(threshold):
    with pytest.raises(ValueError) as caught:
        compile_cue_block({"threshold": threshold, "tokens": _TOKENS}, where="relationships.offers.cues")
    message = str(caught.value)
    assert "relationships.offers.cues.threshold" in message
    assert "must be above 0" in message
    assert "weight" not in message


@pytest.mark.parametrize("threshold", [True, False])
def test_a_boolean_threshold_is_refused(threshold):
    with pytest.raises(ValueError, match=r"relationships\.offers\.cues\.threshold is (True|False), a boolean"):
        compile_cue_block({"threshold": threshold, "tokens": _TOKENS}, where="relationships.offers.cues")


@pytest.mark.parametrize("threshold", [None, "abc", [1], {}])
def test_a_threshold_that_is_not_a_number_is_refused(threshold):
    with pytest.raises(ValueError, match=r"relationships\.offers\.cues\.threshold is .*not a number"):
        compile_cue_block({"threshold": threshold, "tokens": _TOKENS}, where="relationships.offers.cues")


@pytest.mark.parametrize("threshold", [float("nan"), "nan"])
def test_a_nan_threshold_is_refused(threshold):
    with pytest.raises(ValueError, match=r"relationships\.offers\.cues\.threshold is nan, which is not a number"):
        compile_cue_block({"threshold": threshold, "tokens": _TOKENS}, where="relationships.offers.cues")


@pytest.mark.parametrize("threshold", [float("inf"), 100.5, 1000])
def test_a_threshold_above_100_is_refused(threshold):
    with pytest.raises(ValueError, match=r"relationships\.offers\.cues\.threshold is .*above 100"):
        compile_cue_block({"threshold": threshold, "tokens": _TOKENS}, where="relationships.offers.cues")


def test_a_negative_infinite_threshold_gets_the_above_zero_message():
    with pytest.raises(ValueError, match=r"relationships\.offers\.cues\.threshold is -inf\..*must be above 0"):
        compile_cue_block({"threshold": float("-inf"), "tokens": _TOKENS}, where="relationships.offers.cues")


@pytest.mark.parametrize("threshold, value", [(100, 100.0), ("0.5", 0.5), (1, 1.0)])
def test_thresholds_up_to_100_and_numeric_strings_still_compile(threshold, value):
    cue_set = compile_cue_block({"threshold": threshold, "tokens": _TOKENS}, where="relationships.offers.cues")
    assert cue_set.threshold == value
