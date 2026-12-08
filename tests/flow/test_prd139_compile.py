"""PRD-139 T4 — the embedded-master declaration at load (ADR-106/107 amendment D14(a)-(d)).

Schema 6.3.31 (blueprint sprint-prd139 Phase A names):

* ``relationships.<P>.embedded_master``: ``subj | obj | off``, absent = ``off``;
* ``relationships.<P>.embedded_master_by_genre``: ``{<genre>: subj | obj | off}``;
* top-level ``embedded_master_factors``: ``{naked_bound, common_alias_penalty, by_genre}``,
  each factor ``{value, lineage}`` with ``value`` in [0, 1];
* ``ontology.<T>.master_data`` carried into ``bundle.json`` (R8a).

Refused at load, each with its key path: (a) a flagged seat that resolves to zero, or
to two or more, types with ``master_data``; (b) a non-``off`` flag on an undirected
predicate (the ``symmetric`` alias included); (c) a factor outside [0, 1].

Artifacts are the unread-levers probe, built in test code; every name is invented.
"""

from __future__ import annotations

import copy
import math

import pytest

from kgspin_core.execution._embedded_master import FactorTable, Factors
from kgspin_core.flow.native_bundle import MalformedArtifact, NativeBundle, _yaml_shape

from tests.fixtures.unread_levers.synthetic import build_artifact

URI = "master/probe-companies@test"


def _f(value, lineage="bootstrap"):
    return {"value": value, "lineage": lineage}


def _factors(naked=0.5, common=0.5, by_genre=None):
    block = {"naked_bound": _f(naked), "common_alias_penalty": _f(common)}
    if by_genre is not None:
        block["by_genre"] = by_genre
    return block


def _art(*, seat="subj", master=("COMPANY",), factors="default", predicate="offers", **spec):
    """The probe with ``predicate`` flagged at ``seat`` and ``master`` types declared mastered."""
    art = build_artifact()
    for type_name in master:
        art["ontology"]["effective_lists"][type_name]["master_data"] = URI
    if seat is not None:
        art["relationships"][predicate]["embedded_master"] = seat
    art["relationships"][predicate].update(spec)
    if factors == "default":
        art["embedded_master_factors"] = _factors()
    elif factors is not None:
        art["embedded_master_factors"] = factors
    return art


def _refused(art) -> str:
    with pytest.raises(MalformedArtifact) as exc:
        NativeBundle(art)
    return str(exc.value)


# ------------------------------------------------------------------ absent = off


def test_an_artifact_declaring_nothing_reads_off_everywhere():
    bundle = NativeBundle(build_artifact())
    assert {p: bundle.relationships[p].embedded_master for p in bundle.relationships} == \
        {p: "off" for p in bundle.relationships}
    assert all(bundle.relationships[p].embedded_master_by_genre == {} for p in bundle.relationships)
    assert bundle.embedded_master_factors is None
    assert all(bundle.ontology[t].master_data is None for t in bundle.ontology)


def test_an_absent_block_leaves_the_loaded_shape_as_it_was():
    """D14(a): the shape of an artifact with no flag, no factors and no master_data is
    unchanged — no new key appears in the loader's view of it."""
    art = build_artifact()
    shaped = _yaml_shape(art)
    assert "embedded_master_factors" not in shaped
    assert all("master_data" not in spec for spec in shaped["ontology"]["types"].values())
    assert all("embedded_master" not in spec for spec in shaped["relationships"].values())


def test_master_data_is_carried_to_the_type_view():
    """R8a, asserted on its own: the compiled per-type declaration reaches the type."""
    bundle = NativeBundle(_art(seat=None, factors=None))
    assert bundle.ontology["COMPANY"].master_data == URI
    assert bundle.ontology["COMMERCIAL_OFFERING"].master_data is None


def test_an_off_flag_needs_no_mastered_seat_and_no_factors():
    bundle = NativeBundle(_art(seat="off", master=(), factors=None))
    assert bundle.relationships["offers"].embedded_master == "off"


# ------------------------------------------------------------------ the seat


def test_subj_resolves_to_the_one_mastered_subject_type():
    bundle = NativeBundle(_art())
    assert bundle.relationships["offers"].embedded_master == "subj"
    assert bundle.embedded_master_mastered_type("offers", "subj") == "COMPANY"


def test_obj_seat_is_built_the_same_way():
    bundle = NativeBundle(_art(seat="obj", master=("COMMERCIAL_OFFERING",)))
    assert bundle.relationships["offers"].embedded_master == "obj"
    assert bundle.embedded_master_mastered_type("offers", "obj") == "COMMERCIAL_OFFERING"


def test_a_mixed_seat_with_exactly_one_mastered_type_is_accepted():
    bundle = NativeBundle(_art(subject_types=["COMPANY", "COMMERCIAL_OFFERING"]))
    assert bundle.embedded_master_mastered_type("offers", "subj") == "COMPANY"


def test_refusal_a_a_seat_with_no_mastered_type():
    msg = _refused(_art(master=()))
    assert "relationships.offers.embedded_master is 'subj'" in msg
    assert "embedded_master_unmastered_seat" in msg and "resolves to 0 type(s)" in msg


def test_refusal_a_a_seat_with_two_mastered_types():
    msg = _refused(_art(master=("COMPANY", "COMMERCIAL_OFFERING"),
                        subject_types=["COMPANY", "COMMERCIAL_OFFERING"]))
    assert "relationships.offers.embedded_master" in msg and "resolves to 2 type(s)" in msg


def test_refusal_a_the_wrong_seat_is_unmastered():
    """``obj`` on a predicate whose master sits in the subject seat is refused."""
    msg = _refused(_art(seat="obj"))
    assert "relationships.offers.embedded_master is 'obj'" in msg


@pytest.mark.parametrize("value", ["subject", "on", True, 1, ""])
def test_a_flag_outside_the_enum_is_refused_never_coerced(value):
    msg = _refused(_art(seat=value))
    assert "relationships.offers.embedded_master is" in msg


def test_a_malformed_master_data_declaration_is_refused():
    art = _art(seat=None, factors=None)
    art["ontology"]["effective_lists"]["COMPANY"]["master_data"] = " "
    assert "ontology.COMPANY.master_data" in _refused(art)


# ------------------------------------------------------------------ undirected


def test_refusal_b_the_symmetric_alias_is_undirected():
    msg = _refused(_art(predicate="competes_with"))
    assert "relationships.competes_with.embedded_master is 'subj' on an UNDIRECTED" in msg
    assert "embedded_master_on_undirected" in msg


def test_refusal_b_the_direction_field_is_undirected():
    art = _art(predicate="competes_with", direction="undirected")
    art["relationships"]["competes_with"].pop("symmetric", None)
    assert "embedded_master_on_undirected" in _refused(art)


def test_refusal_b_a_genre_override_turning_it_on_is_refused_too():
    art = _art(predicate="competes_with", seat="off",
               embedded_master_by_genre={"probe_genre": "obj"})
    msg = _refused(art)
    assert "relationships.competes_with.embedded_master_by_genre.probe_genre is 'obj'" in msg


def test_an_off_flag_on_an_undirected_predicate_loads():
    NativeBundle(_art(predicate="competes_with", seat="off", factors=None))


# ------------------------------------------------------------------ genre overrides


def test_a_genre_seat_override_is_read_and_checked_like_the_base():
    bundle = NativeBundle(_art(seat="off", embedded_master_by_genre={"probe_genre": "subj"}))
    rel = bundle.relationships["offers"]
    assert rel.embedded_master_seat(None) == "off"
    assert rel.embedded_master_seat("other_genre") == "off"
    assert rel.embedded_master_seat("probe_genre") == "subj"
    msg = _refused(_art(seat="off", master=(), embedded_master_by_genre={"probe_genre": "subj"}))
    assert "relationships.offers.embedded_master_by_genre.probe_genre is 'subj'" in msg


def test_a_bad_genre_seat_value_is_refused():
    msg = _refused(_art(embedded_master_by_genre={"probe_genre": "both"}))
    assert "relationships.offers.embedded_master_by_genre .probe_genre is 'both'" in msg


def test_a_genre_factor_override_is_partial_and_wins_for_its_genre():
    art = _art(factors=_factors(by_genre={"probe_genre": {"common_alias_penalty": _f(0.0)}}))
    table = NativeBundle(art).embedded_master_factors
    assert isinstance(table, FactorTable)
    assert table.effective(None) == Factors(0.5, 0.5)
    assert table.effective("other_genre") == Factors(0.5, 0.5)
    assert table.effective("probe_genre") == Factors(0.5, 0.0)


# ------------------------------------------------------------------ factors


def test_factor_zero_is_accepted_and_votes_nothing():
    table = NativeBundle(_art(factors=_factors(naked=0.0, common=0.0))).embedded_master_factors
    assert table.effective(None) == Factors(0.0, 0.0)
    assert table.effective(None).raw(naked_bound=False, common=False) == 0.0


def test_factor_one_is_accepted():
    table = NativeBundle(_art(factors=_factors(naked=1, common=1.0))).embedded_master_factors
    assert table.effective(None).raw(naked_bound=False, common=True) == 1.0


@pytest.mark.parametrize("naked, common", [(1.01, 0.5), (0.5, -0.01), (math.nan, 0.5),
                                           (0.5, math.inf), (True, 0.5), ("0.5", 0.5)])
def test_refusal_c_a_factor_outside_the_unit_interval(naked, common):
    msg = _refused(_art(factors=_factors(naked=naked, common=common)))
    assert "embedded_master_factor" in msg
    assert "embedded_master_factors." in msg


def test_refusal_c_a_genre_factor_outside_the_unit_interval():
    msg = _refused(_art(factors=_factors(by_genre={"probe_genre": {"naked_bound": _f(1.5)}})))
    assert "embedded_master_factors.by_genre.probe_genre.naked_bound.value is 1.5" in msg


@pytest.mark.parametrize("block", [
    {"naked_bound": _f(0.5)},                                       # one factor missing
    dict(_factors(), extra=_f(0.5)),                                # unknown key
    {"naked_bound": 0.5, "common_alias_penalty": _f(0.5)},          # not {value, lineage}
    dict(_factors(), by_genre={"g": {"weight": _f(0.5)}}),          # unknown genre key
    {"naked_bound": _f(0.5, "guessed"), "common_alias_penalty": _f(0.5)},  # lineage
    [],
])
def test_a_malformed_factor_block_is_refused(block):
    assert "embedded_master_factor" in _refused(_art(factors=copy.deepcopy(block)))


def test_a_flagged_artifact_without_factors_is_refused():
    msg = _refused(_art(factors=None))
    assert "embedded_master_factors_missing" in msg and "['offers']" in msg


def test_factors_without_a_flag_load():
    bundle = NativeBundle(_art(seat=None, master=(), factors=_factors(naked=0.25)))
    assert bundle.embedded_master_factors.effective(None).naked_bound == 0.25
