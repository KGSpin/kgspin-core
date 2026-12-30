"""A compound name, "<Lead> <Remainder>", is one name or two, and its evidence says which.

The whole, the lead and the remainder are raised together. They are chosen between once, before the relationship votes:
the split stands only where the lead and the remainder EACH clear their type's floor on their own evidence and a declared
relationship joins the two types; otherwise the whole stands and nothing is cut. What a standing split does to the name
is the ``surface_policy`` of the remainder's type.

The choice runs on the unread-levers probe flows, fan-out and discovery. Every name is invented.
"""

from __future__ import annotations

import itertools

import pytest

from kgspin_core.algebra import Calibrator, MarkerArray, TypedObject
from kgspin_core.algebra.markers import Derivation, EvidenceMarker
from kgspin_core.execution import _name_readings as NR
from kgspin_core.execution._name_core import Decorations
from tests.flow.test_fan_out_reads_seats_as_discovery import FLOWS, MAKER, _compounds, _reads, _surfaces, run, within  # noqa: F401

OFFERING = "COMMERCIAL_OFFERING"
HEAD = "Pellwater Limited reported results.\n\n"
WHOLE = "Orvik Corporation Opal Engine"
#: the lead and the remainder each written alone once, so each has evidence of its own
ALL_THREE = f"{HEAD}Orvik Corporation grew. {WHOLE} serves banks. Opal Engine grew.\n\n"


def _choice(st, code):
    return [e for e in st.signals.events if e.mechanism == "mention_cluster" and e.inputs.get("reason_code") == code]


def _whys(st, surface=WHOLE):
    return {(r["lead"], r["remainder"]): r["why"] for e in _choice(st, NR.READINGS_WHOLE)
            for n in e.inputs.get("names") or () if isinstance(n, dict) and n["surface"] == surface for r in n["readings"]}


# --------------------------------------------------------------------------- where a name may be cut

def _cuts(surface, forms=("corporation", "limited")):
    return [(surface[a:b], surface[c:d]) for a, b, c, d in NR.boundaries(
        surface, Decorations(), lambda words: all(w.lower() in forms for w in words))]


def test_every_word_boundary_is_one_reading_the_longest_lead_first():
    assert _cuts("Orvik Opal Engine") == [("Orvik Opal", "Engine"), ("Orvik", "Opal Engine")]


@pytest.mark.parametrize("one_name", ("Orvik", "Orvik Corporation", "Orvik and Castrel", "Bank of Orvik", "Orvik, Castrel"))
def test_a_name_with_no_second_name_beside_it_is_not_cut(one_name):
    assert _cuts(one_name) == []


def test_both_parts_of_one_reading_must_be_written():
    readings = [[0, 5, 6, 17]]
    assert NR.parts_written(readings, 10, [(10, 15), (16, 27)])
    assert not NR.parts_written(readings, 10, [(10, 15)])
    assert not NR.parts_written(readings, 0, [(10, 15), (16, 27)])


def test_a_part_that_holds_two_names_side_by_side_is_several_things():
    assert NR.runs_over_several((0, 30), [(0, 10), (12, 30)])
    assert not NR.runs_over_several((0, 30), [(0, 10), (0, 20)]) and not NR.runs_over_several((0, 11), [(0, 10), (12, 30)])


# --------------------------------------------------------------------------- the choice

@pytest.mark.parametrize("name", FLOWS)
def test_three_reported_names_are_one_maker_and_one_product(monkeypatch, name):
    _reads(monkeypatch, "Orvik Corporation", (WHOLE, OFFERING), ("Opal Engine", OFFERING))
    st = run(name, ALL_THREE, artifact=_compounds("maker_retaining"))
    named = {o.attributes["surface"]: o.verdict.type_name for o in st.get("admitted_entity")}
    assert named == {"Pellwater Limited": "COMPANY", "Orvik Corporation": "COMPANY", WHOLE: OFFERING}
    assert [(r["subject"], r["object"]) for r in st.get("admitted_relationship") if r["predicate"] == "offers"] == [
        ("default:orvik corporation", f"default:{WHOLE.lower()}")]
    (ev,) = _choice(st, NR.READINGS_SPLIT)
    assert ev.inputs["value_used"] == "maker_retaining"
    assert ev.inputs["bundle_key"].endswith(f"{OFFERING}.surface_policy")


def test_the_choice_is_made_before_any_relationship_vote(monkeypatch):
    _reads(monkeypatch, "Orvik Corporation", (WHOLE, OFFERING), ("Opal Engine", OFFERING))
    st = run("d", f"{ALL_THREE}Orvik Corporation acquired Castrel Corporation.\n\n", artifact=_compounds("core"))
    (at,) = [i for i, e in enumerate(st.signals.events) if e.inputs.get("reason_code") == NR.READINGS_SPLIT]
    votes = [i for i, e in enumerate(st.signals.events) if e.mechanism in ("seat_prior", "role_vote")
             and e.outcome == "applied"]
    assert votes and at < min(votes)


def _own_votes_alone(policy="maker_retaining"):
    """The bundle with no declared type anchors: the legal form's own vote on "Orvik Corporation" would carry the lead,
    and here only what a detector reads counts."""
    art = _compounds(policy)
    for body in art["ontology"]["effective_lists"].values():
        body["anchors"] = []
    return art


@pytest.mark.parametrize("read, why", [
    # the whole's vote is for its own type: it is no evidence of a lead, and "Orvik" is none of its longer lead
    ([("Opal Engine", OFFERING), (WHOLE, OFFERING)], NR.LEAD_BELOW_FLOOR),
    # the remainder is read as nothing, and the vote on the whole is for the lead's type
    (["Orvik Corporation", WHOLE], NR.NO_RELATIONSHIP),
])
@pytest.mark.parametrize("name", FLOWS)
def test_the_whole_stands_where_one_part_clears_no_floor(monkeypatch, name, read, why):
    _reads(monkeypatch, *read)
    lead_alone = "Orvik Corporation" in read
    st = run(name, f"{HEAD}{'Orvik Corporation grew. ' if lead_alone else ''}{WHOLE} serves banks."
                   f"{'' if lead_alone else ' Opal Engine grew.'}\n\n", artifact=_own_votes_alone())
    assert WHOLE in _surfaces(st) and _whys(st)[("Orvik Corporation", "Opal Engine")] == why
    assert not _choice(st, NR.READINGS_SPLIT)
    assert not _surfaces(st)[WHOLE].attributes.get("compound_occurrences")


@pytest.mark.parametrize("policy", ("maker_retaining", "core"))
@pytest.mark.parametrize("name", FLOWS)
def test_a_vote_on_the_whole_counts_for_the_remainder(monkeypatch, name, policy):
    # no detector reads "Opal Engine": the only vote for a product is the one cast on the whole
    _reads(monkeypatch, "Orvik Corporation", (WHOLE, OFFERING))
    st = run(name, f"{HEAD}Orvik Corporation grew. {WHOLE} serves banks.\n\n", artifact=_own_votes_alone(policy))
    kept = {o.attributes["surface"]: o.verdict.type_name for o in st.get("admitted_entity")
            if o.attributes["surface"] != "Pellwater Limited"}
    assert kept == {"Orvik Corporation": "COMPANY", WHOLE if policy == "maker_retaining" else "Opal Engine": OFFERING}
    assert len(_choice(st, NR.READINGS_SPLIT)) == 1


def _part_of(rows, stands=True):
    from kgspin_core.flow.spine_bindings import _Part
    obj = TypedObject(object_id="x:rest", markers=MarkerArray(), attributes={"surface": "Opal Engine"})
    return _Part("Opal Engine", obj, False, obj, [], read=_marks(*rows), markers=_marks(*rows), stands=stands)


@pytest.mark.parametrize("own, whole, settles", [
    ([], [("spacy", "A"), ("gliner", "A")], ("A", 0.8)),
    # in full, and one vote per detector: the whole's vote never adds to the remainder's own from the same detector
    ([("spacy", "A")], [("spacy", "A")], None),
    ([("spacy", "A")], [("gliner", "A")], ("A", 0.8)),
    # a vote for another type is none for the remainder's, and a relationship's vote on the whole counts for nothing
    ([("spacy", "A"), ("gliner", "A")], [("spacy", "B")], ("A", 0.8)),
    ([], [("spacy", "A"), ("seat_prior", "A")], None),
    # what its own evidence settles is the remainder's type, however much the whole has for another
    ([("spacy", "A"), ("gliner", "A")], [("anchor", "B"), ("keyword", "B"), ("master_data", "B")], ("A", 0.8)),
])
def test_what_a_vote_on_the_whole_adds_to_the_remainder(own, whole, settles):
    from kgspin_core.capabilities.contracts import ObservationPolicy
    from kgspin_core.flow.spine_bindings import _independent_settled_type, _remainder_of
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 0)
    cal = Calibrator({t: {f: 0.4 for f in ("spacy", "gliner", "seat_prior", "anchor", "keyword", "master_data")} for t in "AB"})
    floors = {"A": 0.5, "B": 0.5}
    obj = TypedObject(object_id="x:whole", markers=_marks(*whole), attributes={"surface": WHOLE})
    rest = _part_of(own)
    alone = rest.settled = _independent_settled_type(rest, policy, cal, floors)
    got = _remainder_of(obj, rest, policy, cal, floors)
    assert (got.settled and (got.settled[0], round(got.settled[1], 6))) == settles
    assert rest.settled == alone and len(rest.markers) == len(own)         # the part itself is not changed
    assert _remainder_of(obj, _part_of(own, stands=False), policy, cal, floors).settled is None


@pytest.mark.parametrize("name", FLOWS)
def test_the_whole_stands_where_no_relationship_joins_the_two_types(monkeypatch, name):
    _reads(monkeypatch, "Orvik Corporation", (WHOLE, OFFERING), ("Opal Engine", OFFERING))
    art = _compounds("maker_retaining")
    art["relationships"] = {n: r for n, r in art["relationships"].items()
                            if {OFFERING} != set(r["object_types"]) - {"COMPANY"} and OFFERING not in r["subject_types"]}
    art["compound_formation"] = {"enabled": False}
    st = run(name, ALL_THREE, artifact=art)
    assert _whys(st)[("Orvik Corporation", "Opal Engine")] == NR.NO_RELATIONSHIP and WHOLE in _surfaces(st)


@pytest.mark.parametrize("name", FLOWS)
def test_whole_is_the_off_switch(monkeypatch, name):
    _reads(monkeypatch, "Orvik Corporation", (WHOLE, OFFERING), ("Opal Engine", OFFERING))
    st = run(name, ALL_THREE, artifact=_compounds("whole"))
    assert _whys(st)[("Orvik Corporation", "Opal Engine")] == NR.POLICY_WHOLE and WHOLE in _surfaces(st)


def test_a_bundle_that_leaves_the_policy_out_is_refused_by_name():
    from kgspin_core.flow.native_bundle import MalformedArtifact, NativeBundle
    from tests._starting_values import with_starting_values
    art = with_starting_values(_compounds("whole"))
    del art["ontology"]["effective_lists"][OFFERING]["surface_policy"]
    with pytest.raises(MalformedArtifact, match=rf"{OFFERING}.*surface_policy"):
        NativeBundle(art)


def test_a_flow_that_leaves_out_the_agreement_a_master_vote_needs_is_refused_by_name():
    from kgspin_core.capabilities.contracts import ContractViolation, validate_observation_policy
    from tests.fixtures.unread_levers.synthetic import flow
    policy = dict(next(step["policy"] for step in flow("d")["flow"] if step["step"] == "observe_type"))
    validate_observation_policy(policy, where="observe_type")
    del policy["cut_name_master_min_families"]
    with pytest.raises(ContractViolation, match="cut_name_master_min_families"):
        validate_observation_policy(policy, where="observe_type")


def test_two_names_one_space_apart_are_a_compound_no_detector_read_whole(monkeypatch):
    _reads(monkeypatch, "Orvik Corporation", ("Opal Engine", OFFERING))
    st = run("d", f"{HEAD}Banks use Orvik Corporation Opal Engine daily.\n\n", artifact=_compounds("maker_retaining"))
    whole = _surfaces(st)[WHOLE]
    assert whole.verdict.type_name == OFFERING
    assert [c["lead"] for c in whole.attributes["compound_occurrences"]] == ["Orvik Corporation"]
    # ... and under `whole` nothing is joined that was read as two
    _reads(monkeypatch, "Orvik Corporation", ("Opal Engine", OFFERING))
    st = run("d", f"{HEAD}Banks use Orvik Corporation Opal Engine daily.\n\n", artifact=_compounds("whole"))
    assert WHOLE not in _surfaces(st)


@pytest.mark.parametrize("policy", ("maker_retaining", "core"))
@pytest.mark.parametrize("name", FLOWS)
def test_a_part_written_only_inside_the_whole_is_not_refused_for_that(monkeypatch, name, policy):
    # "Orvik Corporation" is written alone, so detection does not pool the parts; "Opal Engine" never is
    _reads(monkeypatch, "Orvik Corporation", (WHOLE, OFFERING), ("Opal Engine", OFFERING))
    st = run(name, f"{HEAD}Orvik Corporation grew. {WHOLE} serves banks.\n\n", artifact=_compounds(policy))
    kept = {o.attributes["surface"] for o in st.get("admitted_entity")}
    assert kept == {"Pellwater Limited", "Orvik Corporation", WHOLE if policy == "maker_retaining" else "Opal Engine"}


# --------------------------------------------------------------------------- a list of makers and products

@pytest.mark.parametrize("name", FLOWS)
def test_the_makers_of_a_list_of_products_are_the_rivals(monkeypatch, name):
    makers = ["Orvik Corporation", "Castrel Corporation", "Mirren Corporation"]
    products = ["Opal Engine", "Quenby Suite", "Tarn Console"]
    a, b, c = (f"{m} {p}™" for m, p in zip(makers, products))
    _reads(monkeypatch, *makers, *[(p, OFFERING) for p in products])
    st = run(name, f"{HEAD}{a} competes with {b} and {c}.\n\n", artifact=_compounds("maker_retaining"))
    got = {(r["subject"].split(":")[1], r["predicate"], r["object"].split(":")[1]) for r in st.get("admitted_relationship")}
    assert {(m.lower(), "offers", f"{m} {p}".lower()) for m, p in zip(makers, products)} <= got
    rivals = {frozenset((s, o)) for s, p, o in got if p == "competes_with"}
    # the makers are the ones seated, never a product; which of a list's members a flow pairs is its seat choice's
    assert rivals and rivals <= {frozenset(p) for p in itertools.combinations([m.lower() for m in makers], 2)}
    assert name == "f" or {frozenset(("orvik corporation", m.lower())) for m in makers[1:]} <= rivals


def test_a_run_over_two_compounds_lends_neither_maker_the_others_name(monkeypatch):
    """With no mark between them, fan-out reads "<A> <P> and <B> <Q>" as one run: "<A> <P> and <B>" is no maker."""
    _reads(monkeypatch, "Castrel Corporation", ("Quenby Suite", OFFERING), "Mirren Corporation", ("Tarn Console", OFFERING))
    st = run("f", f"{HEAD}Banks use Castrel Corporation Quenby Suite and Mirren Corporation Tarn Console.\n\n",
             artifact=_compounds("maker_retaining"))
    assert not [n for n in _surfaces(st) if n.endswith("and Mirren Corporation")]


def test_a_lead_speaks_for_its_compound_only_where_its_type_alone_is_seated():
    from kgspin_core.flow.spine_bindings import LEADS_COMPOUNDS, _item_of_compound
    rec = {"span": [10, 30], "lead_type": "A", "name_type": "B"}
    lead = TypedObject(object_id="x:lead", markers=MarkerArray(), attributes={LEADS_COMPOUNDS: [rec]})
    rest = TypedObject(object_id="x:name", markers=MarkerArray(),
                       attributes={"compound_occurrences": [rec]})
    assert _item_of_compound(lead, lead, 10, {"A"}) == (True, 30) and _item_of_compound(rest, rest, 15, {"A"}) == (False, None)
    for types in ({"A", "B"}, {"B"}, set()):
        assert _item_of_compound(lead, lead, 10, types) == _item_of_compound(rest, rest, 15, types) == (True, None)
    assert _item_of_compound(lead, lead, 50, {"A"}) == (True, None)                       # the lead written elsewhere


# --------------------------------------------------------------------------- a master-data vote on a cut name

def _marks(*rows):
    return MarkerArray([EvidenceMarker(
        source_id=f"{fam}:{i}", family=fam, type_name=t, raw_score=1.0,
        derivation=Derivation("master_data_match" if fam == "master_data" else "model_ner", detail={}))
        for i, (fam, t) in enumerate(rows)])


@pytest.mark.parametrize("needed, others, counts", [
    (0, [], True), (1, [], False), (1, [("spacy", "A")], True), (1, [("spacy", "B")], False),
    (2, [("spacy", "A")], False), (2, [("spacy", "A"), ("gliner", "A")], True),
    # votes of one family are one family, and a relationship's vote is no evidence of the name's own
    (2, [("gliner", "A"), ("gliner", "A")], False), (1, [("seat_prior", "A")], False),
])
def test_a_master_vote_on_a_part_needs_the_agreement_the_flow_declares(needed, others, counts):
    from kgspin_core.flow.spine_bindings import _agreed_master
    from kgspin_core.capabilities.contracts import ObservationPolicy
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, needed)
    weights = {t: {f: 0.8 for f in ("master_data", "spacy", "gliner", "seat_prior")} for t in "AB"}
    kept, alone = _agreed_master(_marks(("master_data", "A"), *others), policy, Calibrator(weights))
    assert (("master_data", "A") in {(m.family, m.type_name) for m in kept}) is counts and alone == ([] if counts else ["A"])


@pytest.mark.parametrize("name", FLOWS)
def test_a_name_only_the_master_knows_is_not_cut_out_of_a_longer_one(monkeypatch, name):
    _reads(monkeypatch, ("Larkspan Opal Engine", OFFERING), ("Opal Engine", OFFERING))
    st = run(name, f"{HEAD}Larkspan Opal Engine serves banks. Opal Engine grew.\n\n",
             artifact=_compounds("maker_retaining"), master=MAKER)
    assert "Larkspan" not in _surfaces(st)
    rows = [r for e in _choice(st, NR.READINGS_WHOLE) for n in e.inputs["names"] for r in n["readings"]
            if r["remainder"] == "Opal Engine"]
    assert rows and rows[0]["why"] == NR.LEAD_BELOW_FLOOR and rows[0]["master_not_agreed"] == ["COMPANY"]


# --------------------------------------------------------------------------- the state carries the held votes

def test_the_held_votes_travel_with_the_exported_state(monkeypatch):
    from kgspin_core.flow.compiler import compile_flow
    from kgspin_core.flow.state_export import boundary_index, export_state, rehydrate
    from tests.fixtures.unread_levers.synthetic import flow
    # one reading over the whole and one over its lead: the lead's vote is held, for the choice to read
    _reads(monkeypatch, (WHOLE, OFFERING), "Orvik Corporation")
    st = run("d", f"{HEAD}{WHOLE} serves banks.\n\n", artifact=_compounds("maker_retaining"))
    assert [(v["family"], v["type"]) for v in st.part_votes] == [("spacy", "COMPANY")]
    probe = compile_flow(flow("d"))
    doc = export_state(st, probe, boundary_index(probe))
    assert rehydrate(doc).part_votes == st.part_votes


def test_two_names_read_apart_still_state_the_offer_where_the_bundle_forms_no_compound_edge(monkeypatch):
    """The product keeps its maker in its name, and the maker beside it still opens the attributive construction."""
    _reads(monkeypatch, "Orvik Corporation", ("Opal Engine", OFFERING))
    art = _compounds("maker_retaining")
    del art["compound_formation"]
    st = run("d", f"{HEAD}Banks use Orvik Corporation Opal Engine daily.\n\n", artifact=art)
    (edge,) = [r for r in st.get("admitted_relationship") if r["predicate"] == "offers"]
    assert (edge["subject"], edge["object"]) == ("default:orvik corporation", "default:orvik corporation opal engine")
    assert [f["formation_reason"]["element"] for f in edge["formations"]] == ["attributive"]
