"""A declared value the engine cannot read is refused when the bundle loads, with its key named; none is skipped.

Each case used to load. A negation window written as a word switched the negation off, a bad seat choice stopped the
run in the middle of a document (or, not a number, was used), and a bare-string suppress entry was dropped.
"""
from __future__ import annotations

import copy

import pytest

from kgspin_core.flow.native_bundle import MalformedArtifact
from tests.fixtures.unread_levers.synthetic import build_artifact
from tests._starting_values import complete_bundle

NEGATION = {"tokens": ["has not", "never"], "window": 5}


def _with(change):
    art = copy.deepcopy(build_artifact())
    change(art)
    return art


def _negation(**over):
    def change(art):
        art["ontology"]["effective_lists"]["COMPANY"]["negation"] = [{**NEGATION, **over}]
    return change


def _seat_choice(value):
    def change(art):
        art["relationships"]["acquired"]["seat_choice"] = value
    return change


def test_a_readable_negation_loads():
    complete_bundle(_with(_negation()))
    complete_bundle(_with(_negation(window=2)))


@pytest.mark.parametrize("over, named", [
    ({"window": "five"}, "five"), ({"window": 0}, "window"), ({"window": 2.5}, "2.5"), ({"window": True}, "window"),
    ({"position": "preceding"}, r"does not declare: .*negation\.0\.position"), ({"windw": 5}, "windw"),
    ({"tokens": ["has not yet"], "window": 2}, "has not yet.*3 tokens.*window of 2"), ({"tokens": [7]}, "cue 7"),
    ({"tokens": ["never", ""]}, "cue ''"), ({"tokens": [","]}, "cue ','"), ({"tokens": []}, "no cue")])
def test_an_unreadable_negation_is_refused(over, named):
    with pytest.raises(MalformedArtifact, match=named):
        complete_bundle(_with(_negation(**over)))


@pytest.mark.parametrize("over", [{"window": "five"}, {"position": "preceeding"}])
def test_the_negation_reader_refuses_too(over):
    from kgspin_core.execution._type_negation import cue_tokens
    with pytest.raises(ValueError):
        cue_tokens([{"position": "preceding", **NEGATION, **over}])


@pytest.mark.parametrize("value, named", [
    ({"weights": {"roel": 0.5}}, "roel"), ({"passive_voice": "swap"}, "swap"),
    ({"weights": {"role": -1.0}}, "role"), ({"weights": {"role": float("nan")}}, "role"),
    ({"wieghts": {"role": 0.5}}, "wieghts"), ({"weights": [1]}, r"weights: a mapping.*\[1\]"),
    ([1], r"seat_choice: a mapping.*\[1\]")])
def test_an_unreadable_seat_choice_is_refused(value, named):
    with pytest.raises(MalformedArtifact, match=named):
        complete_bundle(_with(_seat_choice(value)))


def test_a_bare_string_suppress_entry_is_read():
    bundle = complete_bundle(_with(lambda a: a["ontology"].update(suppress=["Quenby Works"])))
    assert [e["tokens"] for e in bundle.ontology.suppress] == [["Quenby Works"]]


def test_a_suppress_entry_of_another_shape_is_refused():
    with pytest.raises(MalformedArtifact, match="suppress"):
        complete_bundle(_with(lambda a: a["ontology"].update(suppress=[7])))


def test_a_bare_string_of_tokens_is_one_token():
    from kgspin_core.flow.spine_bindings import _strip_anchor_tokens

    def change(art):
        art["ontology"]["effective_lists"]["COMPANY"]["anchors"] = [
            {"tokens": "Works", "surface": "strip", "position": "trailing"}]
    _leading, trailing = _strip_anchor_tokens(complete_bundle(_with(change)), str)
    assert "Works" in trailing and "W" not in trailing


def test_a_type_under_a_parent_no_model_derives_is_refused():
    def change(art):
        tiers = art["ontology"]["children_by_parent"]
        tiers["MOLECULE"] = tiers.pop("ORG")
    with pytest.raises(MalformedArtifact, match="MOLECULE"):
        complete_bundle(_with(change))


def _type_entry(kind, **entry):
    def change(art):
        art["ontology"]["effective_lists"]["COMPANY"][kind] = [{"tokens": ["Works"], **entry}]
    return change


def _group(**entry):
    def change(art):
        art["ontology"]["effective_lists"]["COMPANY"]["stoplist"]["compositional"] = [{"tokens": ["Works"], **entry}]
    return change


def _matching(kind, key, value):
    def change(art):
        art["entry_matching"] = {kind: {key: value}}
    return change


def _entry_of(*path, **entry):
    def change(art):
        node = art
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = [{"tokens": ["Works"], **entry}]
    return change


@pytest.mark.parametrize("change, named", [
    # written once for the list, in `entry_matching`
    (_type_entry("anchors", match="word_boundary"), r"COMPANY\.anchors\.0\.match"),
    (_type_entry("anchors", case="insensitive"), r"COMPANY\.anchors\.0\.case"),
    (_type_entry("keywords", match="exact"), r"keywords\.0\.match"),
    (_group(case="sensitive"), r"stoplist\.compositional\.0\.case"),
    (_entry_of("ontology", "suppress", match="whole_surface"), r"suppress\.0\.match"),
    (_entry_of("protagonist", "self_reference", case="sensitive"), r"self_reference\.0\.case"),
    # nothing reads these
    (_type_entry("anchors", surface="keep"), "surface: 'keep'"), (_type_entry("anchors", surface="replace"), "'replace'"),
    (_type_entry("anchors", position="trailng"), "trailng"), (_type_entry("anchors", mach="exact"), "mach"),
    (_type_entry("anchors", bind={"subject": []}), "bind"),
    (_type_entry("anchors", surface="strip"), "names no side"),
    (_type_entry("keywords", require_proper_modifier=True), "require_proper_modifier"),
    (_type_entry("keywords", use="capture"), "use"), (_group(match="exact"), r"compositional\.0\.match"),
    (_group(zero_determiner=True), "zero_determiner"), (_entry_of("ontology", "suppress", use="suppress"), "use"),
    *((_entry_of("protagonist", "self_reference", **{key: value}), key) for key, value in (
        ("match", "whole_surface"), ("referent", "protagonist"), ("use", "resolve"))),
    *((_entry_of("relationships", "acquired", "anchors", **{key: value}), rf"acquired\.anchors\.0\.{key}")
      for key, value in (("match", "word_boundary"), ("case", "insensitive"), ("position", "leading"),
                         ("surface", "strip"), ("role", "delimiter"))),
    # a value of the block that no reader knows, one kind of list at a time
    (_matching("type_anchors", "match", "word_bondary"), "entry_matching.type_anchors.match is 'word_bondary'"),
    (_matching("suppress", "match", "exact"), "entry_matching.suppress.match is 'exact'"),
    (_matching("self_reference", "case", "positional"), "entry_matching.self_reference.case is 'positional'"),
    (_matching("negation", "position", "leading"), "entry_matching.negation.position is 'leading'"),
    (_matching("stoplist", "match", "exact"), "entry_matching.stoplist.match")])
def test_a_setting_an_entry_may_not_write_or_no_reader_knows_is_refused(change, named):
    with pytest.raises(MalformedArtifact, match=named):
        complete_bundle(_with(change))


def test_a_stoplist_that_is_one_list_is_refused():
    with pytest.raises(MalformedArtifact, match="COMPANY.stoplist"):
        complete_bundle(_with(_type_entry("stoplist")))


@pytest.mark.parametrize("floor", ["0.5", "high", True, float("nan")])
def test_a_floor_that_is_no_number_is_refused(floor):
    with pytest.raises(MalformedArtifact, match="COMPANY.confidence_floor"):
        complete_bundle(_with(lambda a: a["ontology"]["effective_lists"]["COMPANY"].update(confidence_floor=floor)))
    with pytest.raises(MalformedArtifact, match="acquired.confidence_floor"):
        complete_bundle(_with(lambda a: a["relationships"]["acquired"].update(confidence_floor=floor)))
