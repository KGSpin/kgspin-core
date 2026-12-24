"""A declared value the engine cannot read is refused when the bundle loads, with its key named; none is skipped.

Each case used to load. A negation window written as a word switched the negation off, a bad seat choice stopped the
run in the middle of a document (or, not a number, was used), and a bare-string suppress entry was dropped.
"""
from __future__ import annotations

import copy

import pytest

from kgspin_core.flow.native_bundle import MalformedArtifact, NativeBundle
from tests.fixtures.unread_levers.synthetic import build_artifact

NEGATION = {"tokens": ["has not", "never"], "position": "preceding", "window": 5}


def _with(change):
    art = copy.deepcopy(build_artifact())
    change(art)
    return art


def _negation(**over):
    def change(art):
        art["relationships"]["acquired"]["negation"] = [{**NEGATION, **over}]
    return change


def _seat_choice(value):
    def change(art):
        art["relationships"]["acquired"]["seat_choice"] = value
    return change


def test_a_readable_negation_loads():
    NativeBundle(_with(_negation()))
    NativeBundle(_with(_negation(position="following", window=2)))


@pytest.mark.parametrize("over, named", [
    ({"window": "five"}, "five"), ({"window": 0}, "window"), ({"window": 2.5}, "2.5"), ({"window": True}, "window"),
    ({"position": "preceeding"}, "preceeding"), ({"windw": 5}, "windw"),
    ({"tokens": ["has not yet"], "window": 2}, "has not yet.*3 tokens.*window of 2"), ({"tokens": [7]}, "cue 7"),
    ({"tokens": ["never", ""]}, "cue ''"), ({"tokens": [","]}, "cue ','"), ({"tokens": []}, "no cue")])
def test_an_unreadable_negation_is_refused(over, named):
    with pytest.raises(MalformedArtifact, match=named):
        NativeBundle(_with(_negation(**over)))


@pytest.mark.parametrize("over", [{"window": "five"}, {"position": "preceeding"}])
def test_the_negation_reader_refuses_too(over):
    from kgspin_core.execution._type_negation import cue_tokens
    with pytest.raises(ValueError):
        cue_tokens([{**NEGATION, **over}])


@pytest.mark.parametrize("value, named", [
    ({"weights": {"roel": 0.5}}, "roel"), ({"passive_voice": "swap"}, "swap"),
    ({"weights": {"role": -1.0}}, "role"), ({"weights": {"role": float("nan")}}, "role"),
    ({"wieghts": {"role": 0.5}}, "wieghts"), ({"weights": [1]}, r"weights: a mapping.*\[1\]"),
    ([1], r"seat_choice: a mapping.*\[1\]")])
def test_an_unreadable_seat_choice_is_refused(value, named):
    with pytest.raises(MalformedArtifact, match=named):
        NativeBundle(_with(_seat_choice(value)))


def test_a_bare_string_suppress_entry_is_read():
    bundle = NativeBundle(_with(lambda a: a["ontology"].update(suppress=["Quenby Works"])))
    assert [e["tokens"] for e in bundle.ontology.suppress] == [["Quenby Works"]]


def test_a_suppress_entry_of_another_shape_is_refused():
    with pytest.raises(MalformedArtifact, match="suppress"):
        NativeBundle(_with(lambda a: a["ontology"].update(suppress=[7])))


def test_a_bare_string_of_tokens_is_one_token():
    from kgspin_core.flow.spine_bindings import _strip_anchor_tokens

    def change(art):
        art["ontology"]["effective_lists"]["COMPANY"]["anchors"] = [
            {"tokens": "Works", "surface": "strip", "position": "trailing"}]
    _leading, trailing = _strip_anchor_tokens(NativeBundle(_with(change)), str)
    assert "Works" in trailing and "W" not in trailing


def test_a_type_under_a_parent_no_model_derives_is_refused():
    def change(art):
        tiers = art["ontology"]["children_by_parent"]
        tiers["MOLECULE"] = tiers.pop("ORG")
    with pytest.raises(MalformedArtifact, match="MOLECULE"):
        NativeBundle(_with(change))


def _type_entry(kind, **entry):
    def change(art):
        art["ontology"]["effective_lists"]["COMPANY"][kind] = [{"tokens": ["Works"], **entry}]
    return change


@pytest.mark.parametrize("change, named", [
    (_type_entry("anchors", match="word_bondary"), r"COMPANY.anchors\[0\].*word_bondary"),
    (_type_entry("anchors", case="sensitve"), "sensitve"), (_type_entry("anchors", position="trailng"), "trailng"),
    (_type_entry("anchors", mach="exact"), "mach"), (_type_entry("keywords", match="exat"), r"keywords\[0\].*exat"),
    (_type_entry("stoplist", match="whole"), r"stoplist\[0\].*whole"),
    (lambda a: a["ontology"].update(suppress=[{"tokens": ["Works"], "match": "whole"}]), r"suppress\[0\].*whole"),
    (lambda a: a["relationships"]["acquired"].update(anchors=[{"tokens": ["acquired"], "match": "exat"}]),
     r"acquired.anchors\[0\].*exat")])
def test_a_misspelled_setting_of_an_entry_is_refused(change, named):
    with pytest.raises(MalformedArtifact, match=named):
        NativeBundle(_with(change))


@pytest.mark.parametrize("floor", ["0.5", "high", True, float("nan")])
def test_a_floor_that_is_no_number_is_refused(floor):
    with pytest.raises(MalformedArtifact, match="COMPANY.confidence_floor"):
        NativeBundle(_with(lambda a: a["ontology"]["effective_lists"]["COMPANY"].update(confidence_floor=floor)))
    with pytest.raises(MalformedArtifact, match="acquired.confidence_floor"):
        NativeBundle(_with(lambda a: a["relationships"]["acquired"].update(confidence_floor=floor)))
