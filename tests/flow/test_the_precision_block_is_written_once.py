"""The precision settings stand at two levels: once for every relationship, and what one relationship writes itself."""

import copy

import pytest

from kgspin_core.execution import _citation_shape_sieve as citation
from kgspin_core.execution import _generic_endpoint_sieve as generic
from kgspin_core.execution import _licensing_clause_window as licence
from kgspin_core.execution._precision_levers import refusal_bundle_key
from kgspin_core.flow.native_bundle import MalformedArtifact, NativeBundle
from kgspin_core.replay.fields import deltas
from tests._starting_values import with_starting_values
from tests.fixtures.unread_levers.synthetic import build_artifact

ET_AL = {"key": "et_al", "pattern": r"\bet\s+al\b\.?", "meaning": "a citation", "enabled": True}
SHARED = {
    "generic_endpoint_sieve": {"enabled": "enabled", "generic_noun_lexicon": ["memory", "model"]},
    "licensing_cue": {"enabled": "enabled", "cue_window_tokens": 4, "inversion_cues": ["rather than", "without"],
                      "weight": 0.5, "refuse_cross_clause": True, "require_cue_in_clause": True,
                      "clause_separators": [], "bare_and_is_a_boundary": False, "contrast_weight": 1.0},
    "assertion": {"enabled": "enabled", "denial_words": [], "denial_weight": 1.0, "speculation_words": [],
                  "speculation_weight": 1.0, "marker_links": 1, "statement_links": 1},
    "citation_shape_sieve": {"enabled": "enabled", "reject_pattern": [ET_AL]},
}
ONE = "acquired"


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


def test_a_list_a_relationship_writes_replaces_the_shared_one():
    bundle = NativeBundle(_art({"licensing_cue": {"inversion_cues": ["instead of"]}}))
    assert licence.policy_from_bundle(bundle, ONE).inversion_markers == ("instead of",)
    assert licence.policy_from_bundle(bundle, "other").inversion_markers == ("rather than", "without")


def test_an_empty_list_a_relationship_writes_is_a_value():
    bundle = NativeBundle(_art({"licensing_cue": {"inversion_cues": []}}))
    assert licence.policy_from_bundle(bundle, ONE).inversion_markers == ()


def test_refuse_takes_the_place_of_a_shared_number():
    bundle = NativeBundle(_art({"licensing_cue": {"weight": "refuse"}}))
    assert licence.policy_from_bundle(bundle, ONE).weight is None
    assert licence.policy_from_bundle(bundle, "other").weight == 0.5


@pytest.mark.parametrize("off", ["disabled", {"enabled": "disabled"}])
def test_one_relationship_switches_a_lever_off_in_either_spelling(off):
    bundle = NativeBundle(_art({"licensing_cue": off}))
    assert not licence.policy_from_bundle(bundle, ONE).enabled
    assert licence.policy_from_bundle(bundle, "other").enabled


@pytest.mark.parametrize("lever, key", [(lever, key) for lever, body in SHARED.items() for key in body])
def test_a_key_written_at_neither_level_is_refused_naming_it_and_the_relationship(lever, key):
    shared = copy.deepcopy(SHARED)
    value = shared[lever].pop(key)
    with pytest.raises(MalformedArtifact) as refused:
        NativeBundle(_art(shared=shared))
    for name in (ONE, "other"):
        assert f"relationships.{name}.precision.{lever}.{key}" in str(refused.value)
    with pytest.raises(MalformedArtifact) as refused:
        NativeBundle(_art({lever: {key: value}}, shared))
    assert f"1 setting(s) are not written: relationships.other.precision.{lever}.{key}" in str(refused.value)


@pytest.mark.parametrize("level", ["shared", "own"])
def test_a_block_that_is_no_mapping_is_refused(level):
    with pytest.raises(MalformedArtifact, match="precision is 'enabled', not a mapping"):
        NativeBundle(_art("enabled") if level == "own" else _art(shared="enabled"))


def test_the_ledger_names_the_level_the_value_is_written_at():
    bundle = NativeBundle(_art({"licensing_cue": {"inversion_cues": ["without"]}}))
    own, shared = "relationships.acquired.precision.", "relationship_defaults.precision."
    assert refusal_bundle_key(bundle, ONE, "contrast_denied") == own + "licensing_cue.inversion_cues"
    assert refusal_bundle_key(bundle, "other", "contrast_denied") == shared + "licensing_cue.inversion_cues"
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
    off = {"citation_shape_sieve": {"reject_pattern": [{**ET_AL, "enabled": False}]}}
    assert citation.policy_from_bundle(NativeBundle(_art(off)), ONE).patterns == ()
    bare = {"citation_shape_sieve": {"reject_pattern": [ET_AL["pattern"]]}}
    with pytest.raises(citation.CitationPatternError, match="record"):
        citation.policy_from_bundle(NativeBundle(_art(bare)), ONE)
