"""The precision settings stand at two levels: once for every relationship, and what one relationship writes itself."""

import copy

import pytest

from kgspin_core.execution import _citation_shape_sieve as citation
from kgspin_core.execution import _generic_endpoint_sieve as generic
from kgspin_core.execution import _licensing_clause_window as licence
from kgspin_core.execution._native_precision import any_edge_lever_enabled
from kgspin_core.execution._precision_levers import refusal_bundle_key
from kgspin_core.flow import _assertion as assertion
from kgspin_core.flow.native_bundle import MalformedArtifact, NativeBundle
from kgspin_core.replay.fields import deltas
from tests._starting_values import with_starting_values
from tests.fixtures.unread_levers.synthetic import build_artifact

ET_AL = {"key": "et_al", "pattern": r"\bet\s+al\b\.?", "meaning": "a citation", "enabled": True}
SHARED = {
    "generic_endpoint_sieve": {"generic_noun_lexicon": ["memory", "model"]},
    "licensing_cue": {"inversion_cues": ["rather than", "without"],
                      "weight": 0.5, "refuse_cross_clause": True, "require_cue_in_clause": True,
                      "clause_separators": [], "bare_and_is_a_boundary": False, "contrast_weight": 1.0},
    "assertion": {"denial_words": [], "denial_weight": 1.0, "speculation_words": [],
                  "speculation_weight": 1.0, "marker_links": 1, "statement_links": 1},
    "citation_shape_sieve": {"reject_pattern": [ET_AL]},
}
ONE = "acquired"
#: the keys one relationship may write itself; every other key of the block is written once for all
OWN = {("generic_endpoint_sieve", "generic_noun_lexicon"), *(("licensing_cue", key) for key in (
    "weight", "refuse_cross_clause", "require_cue_in_clause", "bare_and_is_a_boundary"))}
KEYS = [(lever, key) for lever, body in SHARED.items() for key in body]


def _art(own=None, shared=SHARED):
    """A bundle that writes ``shared`` for every relationship and ``own`` on one of two."""
    art = with_starting_values(build_artifact())
    art["relationships"] = {name: copy.deepcopy(art["relationships"][ONE]) for name in (ONE, "other")}
    for spec in art["relationships"].values():
        del spec["precision"]
    # what only one relationship may say: the type pair it owns, the cues scored for it, its label
    other = art["relationships"]["other"]
    other["formation"]["type_signature"] = False
    other.pop("cues", None)
    other["model_label"] = "other"
    if own is not None:
        art["relationships"][ONE]["precision"] = own
    art["relationship_defaults"] = {"precision": copy.deepcopy(shared)}
    return art


def test_every_relationship_reads_the_block_written_once():
    bundle = NativeBundle(_art())
    assert bundle.relationships[ONE].precision == bundle.relationships["other"].precision
    assert generic.policy_from_bundle(bundle, ONE).lexicon == {"memory", "model"}
    assert licence.policy_from_bundle(bundle, ONE).weight == 0.5
    assert citation.matched_pattern("Orvik et al.", citation.policy_from_bundle(bundle, ONE)) == ET_AL["pattern"]


def test_only_the_key_a_relationship_writes_is_its_own():
    bundle = NativeBundle(_art({"licensing_cue": {"weight": 1.0}}))
    one, other = (licence.policy_from_bundle(bundle, name) for name in (ONE, "other"))
    assert (one.weight, other.weight) == (1.0, 0.5)
    assert one.inversion_markers == other.inversion_markers == ("rather than", "without")
    assert generic.policy_from_bundle(bundle, ONE) == generic.policy_from_bundle(bundle, "other")


def test_a_list_a_relationship_writes_replaces_the_shared_one_an_empty_one_too():
    for words in (["platform"], []):
        bundle = NativeBundle(_art({"generic_endpoint_sieve": {"generic_noun_lexicon": words}}))
        assert generic.policy_from_bundle(bundle, ONE).lexicon == set(words)
        assert generic.policy_from_bundle(bundle, "other").lexicon == {"memory", "model"}


def test_refuse_takes_the_place_of_a_shared_number():
    bundle = NativeBundle(_art({"licensing_cue": {"weight": "refuse"}}))
    assert licence.policy_from_bundle(bundle, ONE).weight is None
    assert licence.policy_from_bundle(bundle, "other").weight == 0.5


def test_an_empty_list_and_a_cost_of_nothing_ask_nothing():
    quiet = copy.deepcopy(SHARED)
    quiet["generic_endpoint_sieve"]["generic_noun_lexicon"] = quiet["citation_shape_sieve"]["reject_pattern"] = []
    quiet["licensing_cue"].update(inversion_cues=[], weight=0.0)
    quiet["assertion"].update(denial_weight=0.0, speculation_weight=0.0)
    for shared, asks in ((SHARED, True), (quiet, False)):
        bundle = NativeBundle(_art(shared=shared))
        assert any_edge_lever_enabled(bundle, ONE) is generic.generic_endpoint_sieve_enabled(bundle, ONE) is asks
        assert citation.citation_shape_sieve_enabled(bundle, ONE) is asks
        assert licence.policy_from_bundle(bundle, ONE).asks_licence is asks
        assert assertion.policy_from_bundle(bundle, ONE).asks is asks


@pytest.mark.parametrize("lever, key", KEYS)
def test_a_key_that_is_not_written_is_refused_naming_it(lever, key):
    shared = copy.deepcopy(SHARED)
    value = shared[lever].pop(key)
    names = [f"relationships.{name}" for name in (ONE, "other")] if (lever, key) in OWN else ["relationship_defaults"]
    with pytest.raises(MalformedArtifact) as refused:
        NativeBundle(_art(shared=shared))
    assert all(f"{name}.precision.{lever}.{key}" in str(refused.value) for name in names)
    if (lever, key) in OWN:
        with pytest.raises(MalformedArtifact) as refused:
            NativeBundle(_art({lever: {key: value}}, shared))
        assert f"1 setting(s) are not written: relationships.other.precision.{lever}.{key}" in str(refused.value)


@pytest.mark.parametrize("lever, key", KEYS)
def test_a_relationship_writes_only_what_can_differ_by_relationship(lever, key):
    own = _art({lever: {key: copy.deepcopy(SHARED[lever][key])}})
    if (lever, key) in OWN:
        NativeBundle(own)
        return
    with pytest.raises(MalformedArtifact, match=rf"relationships\.{ONE}\.precision\S*{key if lever == 'licensing_cue' else lever}"):
        NativeBundle(own)


@pytest.mark.parametrize("level", ["shared", "own"])
@pytest.mark.parametrize("lever, key", [*((lever, "enabled") for lever in SHARED), ("licensing_cue", "cue_window_tokens")])
def test_a_switch_and_a_cue_window_are_refused_by_name(level, lever, key):
    shared, own = copy.deepcopy(SHARED), {lever: {key: "enabled"}}
    if level == "shared":
        shared[lever][key], own = "enabled", None
    with pytest.raises(MalformedArtifact, match=rf"precision\.{lever}(\.{key})?\b"):
        NativeBundle(_art(own, shared))


@pytest.mark.parametrize("level", ["shared", "own"])
@pytest.mark.parametrize("lever", SHARED)
def test_a_lever_written_as_one_word_is_refused(level, lever):
    art = _art({lever: "disabled"}) if level == "own" else _art(shared={**SHARED, lever: "disabled"})
    with pytest.raises(MalformedArtifact, match=rf"precision\.{lever}"):
        NativeBundle(art)


@pytest.mark.parametrize("level", ["shared", "own"])
def test_a_block_that_is_no_mapping_is_refused(level):
    with pytest.raises(MalformedArtifact, match="precision is 'enabled', not a mapping"):
        NativeBundle(_art("enabled") if level == "own" else _art(shared="enabled"))


def test_the_ledger_names_the_level_the_value_is_written_at():
    bundle = NativeBundle(_art({"licensing_cue": {"refuse_cross_clause": True}}))
    own, shared = "relationships.acquired.precision.", "relationship_defaults.precision."
    assert refusal_bundle_key(bundle, ONE, "cross_clause") == own + "licensing_cue.refuse_cross_clause"
    assert refusal_bundle_key(bundle, "other", "cross_clause") == shared + "licensing_cue.refuse_cross_clause"
    assert refusal_bundle_key(bundle, ONE, "citation_shape") == shared + "citation_shape_sieve.reject_pattern"


def test_a_change_of_the_shared_block_is_a_change_of_the_bundle():
    moved = _art()
    moved["relationship_defaults"]["precision"]["licensing_cue"]["weight"] = 0.7
    assert [d.path for d in deltas(_art(), moved)] == ["relationship_defaults.precision.licensing_cue.weight"]


def test_the_compilers_records_beside_a_list_are_not_settings():
    art = _art()
    art["relationship_defaults"]["precision"]["licensing_cue"]["inversion_cues__origins"] = []
    assert "inversion_cues__origins" not in NativeBundle(art).relationships[ONE].precision["licensing_cue"]


def test_a_pattern_switched_off_matches_nothing_and_a_bare_string_is_refused():
    def patterns(entry):
        shared = {**SHARED, "citation_shape_sieve": {"reject_pattern": [entry]}}
        return citation.policy_from_bundle(NativeBundle(_art(shared=shared)), ONE).patterns
    assert patterns({**ET_AL, "enabled": False}) == ()
    with pytest.raises(citation.CitationPatternError, match="record"):
        patterns(ET_AL["pattern"])
