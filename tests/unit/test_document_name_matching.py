"""One name written several ways inside one document (``ontology.<S>.<T>.document_name_matching``).

Model-free: the candidates and their votes are written here; the step, the record's reader and the word lists are the
engine's and the pack's own. Names are made up.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from kgspin_core.algebra import TypedObject
from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.markers import Derivation, EvidenceMarker
from kgspin_core.capabilities import CAPABILITIES
from kgspin_core.flow import document_names as names
from kgspin_core.flow.native_bundle import MalformedArtifact, NativeBundle
from kgspin_core.flow.spine_bindings import GENRE, SPINE_BINDINGS, identity_of
from kgspin_core.flow.state import FlowState
from kgspin_core.surface import dispatch
from tests._adr110 import legal_block
from tests._native_bundle_double import native_bundle
from tests._step import compiled_step

PEOPLE = ("strip_titles", "fold_accents", "fold_case", "split_initials", "ordered_tokens", "lone_token")
LEGAL_FORMS = ("Corporation", "Limited", "Limited Liability Company", "Inc.")
COMPANIES = ("strip_article", "strip_legal_suffix", "fold_case")


def record(*steps, naming="longest_form", matched=2, whole=1):
    return {"key_steps": list(steps), **({"naming": naming} if steps else {}),
            **({"min_matched_tokens": matched, "min_full_words": whole} if "ordered_tokens" in steps else {})}


def bundle_of(ontology, *, declaration_type="COMPANY", **vocabulary):
    tiers = {"ORG": ["COMPANY"], "PERSON": ["PERSON", "LEADER"], "GPE": ["PLACE"]}
    return native_bundle(ontology={t: dict(ontology.get(t) or {}) for ts in tiers.values() for t in ts}, tiers=tiers,
                         relationships={}, vocabulary={"corporate_legal_forms": legal_block(*LEGAL_FORMS), **vocabulary},
                         protagonist={"declaration_type": declaration_type, "self_reference": ["we"]})


#: the candidates of the last :func:`run`
LAST = []


def run(bundle, *written, text=None, genre=None):
    """``written``: ``(surface, type voted or None)`` or a dict of attributes with ``type``. Returns
    ``{surface: the surface of its entity}``, the ledger's events and the aliases."""
    st, cands, at = FlowState(), [], 0
    for item in written:
        attrs = dict(item) if isinstance(item, dict) else {"surface": item[0], "type": item[1]}
        voted, cast, votes = attrs.pop("type", None), attrs.pop("cast", None), attrs.pop("votes", ())
        span = (at, at + len(attrs["surface"]))
        o = TypedObject(object_id="default:" + attrs["surface"], attributes={"span": span, "all_spans": [span], **attrs})
        at = span[1] + 1
        if voted:
            o.markers.append(EvidenceMarker(source_id=f"spacy:{voted}", family="spacy", type_name=voted, raw_score=1.0,
                                            cast_span=cast, derivation=Derivation("detector")))
        for source, name, score in votes:
            o.markers.append(EvidenceMarker(source_id=source, family=source, type_name=name, raw_score=score,
                                            derivation=Derivation("detector")))
        st.register(o)
        cands.append(o)
    LAST[:] = cands
    st.put("entity_candidate", cands)
    if text is not None:
        st.put("layout_document", [{"text": text, "sentences": [
            {"index": 0, "start": 0, "end": len(text), "text": text}]}])
    weights = {t: {"spacy": 1.0, "gliner": 1.0} for t in bundle.ontology}
    services = {"bundle": bundle, "calibrator": Calibrator(weights), **({GENRE: SimpleNamespace(name=genre)} if genre else {})}
    ctx = SimpleNamespace(services=services, service=services.get)
    with dispatch.bind(services):
        SPINE_BINDINGS.handler("register_doc_aliases")(
            st, compiled_step(8, CAPABILITIES["register_doc_aliases"], (), {"self_reference_key": False}), ctx)
    by_id = {o.object_id: o.attributes["surface"] for o in cands}
    return ({o.attributes["surface"]: by_id[identity_of(o)] for o in cands}, st.signals.events,
            {by_id[k]: v for k, v in names.aliases_of(cands).items()})


def entities(bundle, *written, **kw):
    return sorted(set(run(bundle, *written, **kw)[0].values()))


def reasons(events):
    return {e.inputs.get("reason_code") for e in events if e.outcome == "refused"}


ORLA, SHORT = ("Orla Vennick", "PERSON"), ("O. Vennick", "PERSON")
PERSON = bundle_of({"PERSON": {"document_name_matching": record(*PEOPLE)}})


# -- off unless listed ------------------------------------------------------------------------------------------------

def test_without_a_record_every_spelling_is_its_own_entity():
    got, events, aliases = run(bundle_of({}), ORLA, SHORT, ("Ms. Vennick", "PERSON"), ("Vennick", None),
                               ("The Orvane Corporation", "COMPANY"), ("Orvane Corporation", "COMPANY"), ("Orvane", None),
                               ("ORVANE", "COMPANY"))
    assert all(a == b for a, b in got.items()) and not aliases
    assert any("no entity type declares document_name_matching" in e.reason for e in events)


def test_an_empty_record_merges_nothing():
    assert len(entities(bundle_of({"PERSON": {"document_name_matching": record()}}), ORLA, SHORT)) == 2


# -- each step on and off -----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("step, base, kind, longer, shorter", [
    ("strip_titles", ("fold_case",), "PERSON", "Orla Vennick", "Ms. Orla Vennick"),
    ("fold_case", ("strip_legal_suffix",), "COMPANY", "ORVANE Corporation", "Orvane"),
    ("lone_token", ("fold_case",), "PERSON", "Orla Vennick", "Vennick"),
    ("ordered_tokens", ("fold_case", "lone_token"), "PERSON", "Orla Vennick", "O. Vennick"),
    ("fold_accents", ("fold_case",), "PERSON", "Orla Vénnick", "Orla Vennick"),
    ("split_initials", ("fold_case",), "PERSON", "O. R. Vennick", "O.R. Vennick"),
    ("strip_article", ("fold_case",), "PLACE", "Quellor Reach", "The Quellor Reach"),
    ("strip_legal_suffix", ("fold_case",), "COMPANY", "Orvane Limited Liability Company", "Orvane"),
])
def test_a_step_joins_only_where_it_is_listed(step, base, kind, longer, shorter):
    order = [s for s in names.KEY_STEPS if s in base or s == step]
    order.sort(key=names.KEY_STEPS.index)
    got, _events, aliases = run(bundle_of({kind: {"document_name_matching": record(*order)}}),
                                (longer, kind), (shorter, kind))
    assert set(got.values()) == {longer} and aliases == {longer: [shorter]}
    assert len(entities(bundle_of({kind: {"document_name_matching": record(*base)}}),
                        (longer, kind), (shorter, kind))) == 2


DEFINED = "Orvane Lark Corporation (“OLC”) opened. OLC grew."


@pytest.mark.parametrize("steps, count", [(COMPANIES + ("defined_term",), 1), (COMPANIES, 2)])
def test_a_term_the_document_defines(steps, count):
    b = bundle_of({"COMPANY": {"document_name_matching": record(*steps)}})
    long = {"surface": "Orvane Lark Corporation", "type": "COMPANY", "all_spans": [(0, 23)]}
    at = DEFINED.index("OLC")
    assert len(entities(b, long, {"surface": "OLC", "type": "COMPANY", "all_spans": [(at, at + 3)]}, text=DEFINED)) == count


CUT = "Orvane Lark Works opened. Orvane Lark Works grew."


@pytest.mark.parametrize("steps, joined", [(("fold_case", "cut_form"), True), (("fold_case",), False)])
def test_a_form_written_only_inside_a_longer_name(steps, joined):
    b = bundle_of({"COMPANY": {"document_name_matching": record(*steps)}})
    got, events, aliases = run(b, {"surface": "Orvane Lark Works", "type": "COMPANY", "all_spans": [(0, 17)]},
                               {"surface": "Lark Works", "type": "COMPANY", "all_spans": [(7, 17)]}, text=CUT)
    assert (got["Lark Works"] == "Orvane Lark Works") is joined and bool(aliases) is joined
    assert ("truncated_surface" in reasons(events)) is not joined, "a cut form is no entity of its own either way"


# -- a conflict merges nothing -------------------------------------------------------------------------------------------

def test_two_longer_names_with_one_initial_merge_nothing():
    got, events, _ = run(PERSON, ORLA, ("Osric Vennick", "PERSON"), SHORT)
    assert len(set(got.values())) == 3 and names.FITS_SEVERAL in reasons(events)


def test_two_names_that_carry_a_word_leave_it_alone():
    got, events, _ = run(PERSON, ("Don Vennick", "PERSON"), ("Betty Vennick", "PERSON"), ("Vennick", "PERSON"),
                         ("Ms. Vennick", "PERSON"))
    assert len(set(got.values())) >= 3 and got["Vennick"] == "Vennick"
    assert got["Don Vennick"] == "Don Vennick" and got["Betty Vennick"] == "Betty Vennick"
    assert names.TOKEN_SHARED in reasons(events)


def test_a_given_name_is_no_title():
    assert entities(PERSON, ("Don Vennick", "PERSON"), ("Betty Vennick", "PERSON")) == ["Betty Vennick", "Don Vennick"]
    got, _e, _a = run(PERSON, ("Don Vennick", "PERSON"), ("Vennick", "PERSON"))
    assert got["Vennick"] == "Don Vennick"


def test_a_company_with_the_word_counts_as_a_second_name():
    got, events, _ = run(PERSON, ORLA, ("Vennick Corporation", "COMPANY"), ("Vennick", None))
    assert got["Vennick"] == "Vennick" and names.TOKEN_SHARED in reasons(events)
    got, _e, _a = run(PERSON, ORLA, ("Vennick Corporation", "COMPANY"), ("Ms. Vennick", "PERSON"))
    assert got["Ms. Vennick"] == "Orla Vennick", "behind a title it is a person's name"


def test_a_generation_word_is_part_of_the_name():
    assert len(entities(PERSON, ("John Marrow", "PERSON"), ("John Marrow Jr.", "PERSON"))) == 2


def test_two_different_legal_forms_are_two_and_the_bare_name_joins_neither():
    b = bundle_of({"COMPANY": {"document_name_matching": record(*COMPANIES)}})
    assert len(entities(b, ("Orvane Corporation", "COMPANY"), ("Orvane Limited", "COMPANY"), ("Orvane", None))) == 3


@pytest.mark.parametrize("a, b, one", [
    ("O. Vennick", "Orla Vennick", True), ("Tobin Quarle", "Tobin R. Quarle", True), ("T. R. Quarle", "Tobin R. Quarle", True),
    ("Tom Roos", "Thomas Roos", False), ("A. Brennock", "Paul Brennock", False), ("Anna Brennock", "Paul Brennock", False),
    ("Tobin S. Quarle", "Tobin R. Quarle", False)])
def test_given_names_are_one_persons_only_where_every_place_agrees(a, b, one):
    assert (len(entities(PERSON, (a, "PERSON"), (b, "PERSON"))) == 1) is one


# -- a shorter name against an entity's slots ------------------------------------------------------------------------------

def people(*surfaces, **kw):
    return entities(kw.pop("bundle", PERSON), *((s, "PERSON") for s in surfaces), **kw)


def with_people(steps=PEOPLE, **kw):
    return bundle_of({"PERSON": {"document_name_matching": record(*steps, **kw)}})


def test_a_shorter_name_joins_where_its_words_stand_in_order():
    assert people("Tobin Rell Quarle", "Tobin Quarle") == ["Tobin Rell Quarle"]
    assert people("Tobin Rell Quarle", "Rell Quarle") == ["Tobin Rell Quarle"]
    assert len(people("Tobin Rell Quarle", "Quarle Tobin")) == 2, "the words do not stand in that order"
    assert people("Orla Vennick-Marrow", "Orla Vennick", "Orla Marrow") == ["Orla Vennick-Marrow"]


def test_a_later_name_is_tested_against_the_slots_not_against_one_spelling():
    got, _e, _a = run(PERSON, *((s, "PERSON") for s in ("T. Rell Quarle", "Tobin R. Quarle", "Tobin Rell Quarle", "T. R. Quarle")))
    assert len(set(got.values())) == 1
    assert len(people("T. Rell Quarle", "Tobin R. Quarle", "Tamsin Rell Quarle")) == 3, "the slot says Tobin or Tamsin"


def test_a_name_that_fits_two_entities_joins_none_in_either_order():
    for trio in (("Tobin Rell Quarle", "Tobin Sorn Quarle", "Tobin Quarle"),
                 ("Tobin Quarle", "Tobin Sorn Quarle", "Tobin Rell Quarle")):
        got, events, _ = run(PERSON, *((s, "PERSON") for s in trio))
        assert len(set(got.values())) == 3 and names.FITS_SEVERAL in reasons(events)


def test_two_short_forms_that_fit_no_common_longer_name_do_not_join_each_other():
    assert len(people("Tobin R. Quarle", "Tobin S. Quarle")) == 2
    assert len(people("T. Quarle", "Tobin Marrow")) == 2


def test_two_names_that_would_fill_one_slot_with_different_words_join_neither():
    got, events, _ = run(PERSON, *((s, "PERSON") for s in ("T. Rell Quarle", "Tobin Quarle", "Tamsin Quarle")))
    assert len(set(got.values())) == 3 and names.SLOT_CONTESTED in reasons(events)


def test_the_written_minimum_of_matched_words():
    assert len(people("Orla Vennick", "Vennick", bundle=with_people(PEOPLE[:-1], matched=2))) == 2
    assert people("Orla Vennick", "Vennick", bundle=with_people(PEOPLE[:-1], matched=1)) == ["Orla Vennick"]
    assert people("Tobin Rell Quarle", "Tobin Quarle", bundle=with_people(matched=3)) == ["Tobin Quarle", "Tobin Rell Quarle"]
    assert names.TOO_FEW_MATCHED in reasons(run(with_people(matched=3), ("Tobin Rell Quarle", "PERSON"),
                                                ("Tobin Quarle", "PERSON"))[1])


def test_initials_alone_match_no_whole_word():
    assert len(people("Tobin Rell", "T. R.")) == 2
    assert people("Tobin Rell", "T. R.", bundle=with_people(whole=0)) == ["Tobin Rell"]


def test_a_lone_initial_joins_nobody():
    for b in (PERSON, with_people(matched=1, whole=0)):
        assert len(people("Orla Vennick", "O.", bundle=b)) == 2


@pytest.mark.parametrize("a, b, one", [
    ("John Marrow Jr.", "J. Marrow Jr.", True), ("John Marrow Jr.", "J. Marrow", False),
    ("John Marrow III", "John Marrow IV", False), ("John Adam Marrow", "John Marrow II", False),
    ("Vennick Marrow", "Vennick III", False), ("Vennick III", "Vennick", True)])
def test_the_generation_word_agrees_on_both_sides(a, b, one):
    assert (len(people(a, b)) == 1) is one


def test_a_lone_name_with_a_generation_word_says_why_it_joins_nobody():
    _got, events, _ = run(PERSON, ("Corwin Marrow", "PERSON"), ("Corwin III", "PERSON"))
    assert names.GENERATION_DIFFERS in reasons(events)


# -- a list of names is not one name ----------------------------------------------------------------------------------------

#: a run over a list word: a candidate nothing votes for as a whole
PAIR = ("Boris Tannek and Anna Lorre", None)
ANNA = ("Anna Lorre", "PERSON")


@pytest.mark.parametrize("naming", ["longest_form", "fullest_tokens"])
@pytest.mark.parametrize("run_of_names, alone", [
    ("Boris Tannek and Anna Lorre", "Anna Lorre"), ("Boris Tannek and Anna Lorre", "Boris Tannek"),
    ("Boris Tannek and Anna Lorre", "A. Lorre"), ("Boris Tannek or Anna Lorre", "Anna Lorre"),
    ("Eva Novik and Anna Lorre and Boris Tannek", "Anna Lorre"), ("BORIS TANNEK AND ANNA LORRE", "Anna Lorre")])
def test_a_name_does_not_join_a_list_that_holds_it(run_of_names, alone, naming):
    got, events, aliases = run(with_people(naming=naming), (run_of_names, None), (alone, "PERSON"))
    assert got == {run_of_names: run_of_names, alone: alone} and not aliases
    assert names.ACROSS_LIST_WORD in reasons(events)
    listed, person = LAST
    assert not list(listed.markers.live()), "the list has none of the person's votes"
    assert [m.type_name for m in person.markers.live()] == ["PERSON"]


def test_both_names_of_a_list_stay_two_where_both_are_on_the_wire():
    got, _e, aliases = run(PERSON, PAIR, ("Boris Tannek", "PERSON"), ANNA)
    assert len(set(got.values())) == 3 and not aliases


def test_the_words_that_part_a_list_are_the_packs():
    compiled = copy.deepcopy(PERSON._d)
    assert "and" in compiled["list_fields"]["list_delimiters"]
    compiled["list_fields"]["list_delimiters"] = ["und"]
    other = NativeBundle(compiled, source="made-up")
    assert people("Boris Tannek und Anna Lorre", "Anna Lorre", bundle=other) == ["Anna Lorre", "Boris Tannek und Anna Lorre"]
    assert people("Boris Tannek and Anna Lorre", "Anna Lorre", bundle=other) == ["Boris Tannek and Anna Lorre"]


def test_a_short_form_still_joins_its_long_form_beside_a_list():
    got, _e, aliases = run(PERSON, PAIR, ANNA, ("A. Lorre", "PERSON"), ORLA, SHORT)
    assert got["A. Lorre"] == "Anna Lorre" and got["O. Vennick"] == "Orla Vennick" and got[PAIR[0]] == PAIR[0]
    assert aliases == {"Anna Lorre": ["A. Lorre"], "Orla Vennick": ["O. Vennick"]}


def test_a_name_that_holds_a_list_word_is_one_name_and_its_part_is_another():
    title = "Osmund and Lisette Moyle"
    assert people(title) == [title]
    assert people(title, "Osmund and L. Moyle") == [title], "its short form writes the word too"
    assert people(title, "Lisette Moyle") == ["Lisette Moyle", title]


def test_an_initial_is_not_read_as_the_list_word_it_opens():
    assert len(people("Boris and Lorre", "Boris A. Lorre")) == 2
    assert len(people("Tannek and Lorre", "A. Lorre")) == 2


@pytest.mark.parametrize("lone", ["Lorre", "Ms. Lorre"])
def test_a_word_alone_does_not_join_a_list_that_carries_it(lone):
    got, _e, aliases = run(PERSON, PAIR, (lone, "PERSON"))
    assert got[lone] == lone and not aliases and not list(LAST[0].markers.live())


def test_a_word_alone_joins_the_name_that_carries_it_beside_a_list_of_that_name():
    got, _e, aliases = run(PERSON, PAIR, ANNA, ("Lorre", None))
    assert got["Lorre"] == "Anna Lorre" and aliases == {"Anna Lorre": ["Lorre"]}


@pytest.mark.parametrize("listed", ["Karl Lorre and Anna Lorre", "Karl Lorre and Boris Tannek", "Anna Tannek and Karl Lorre"])
def test_another_name_in_the_list_with_the_word_leaves_it_alone(listed):
    got, events, _ = run(PERSON, (listed, None), ANNA, ("Lorre", "PERSON"))
    assert got["Lorre"] == "Lorre" and names.TOKEN_SHARED in reasons(events)


# -- the fullest word of every slot --------------------------------------------------------------------------------------

FULLEST = with_people(naming="fullest_tokens")


@pytest.mark.parametrize("written, name", [
    (("T. Rell Quarle", "Tobin R. Quarle"), "Tobin Rell Quarle"), (("Tobin Quarle", "T. R. Quarle"), "Tobin R. Quarle"),
    (("T.R. Quarle", "Tobin Quarle"), "Tobin R. Quarle"), (("Orla Vennick", "Vennick"), "Orla Vennick"),
    (("John A. Marrow Jr.", "J. Adam Marrow Jr."), "John Adam Marrow Jr.")])
def test_the_filled_slots_name_the_entity_and_every_written_form_is_an_alias(written, name):
    _got, _e, aliases = run(FULLEST, *((s, "PERSON") for s in written))
    (lead,) = [o for o in LAST if identity_of(o) == o.object_id]
    assert names.name_of(lead) == name
    ((_, forms),) = aliases.items()
    assert forms == sorted(set(written) - {name})
    assert names.shown(lead) == ({"surface": name} if name in written else
                                 {"surface": name, "written_surface": lead.attributes["surface"]})


def test_the_main_entity_is_not_renamed_by_its_slots():
    b = bundle_of({"PERSON": {"document_name_matching": record(*PEOPLE, naming="fullest_tokens")}}, declaration_type="PERSON")
    run(b, {"surface": "O. Vennick", "is_protagonist": True}, ("Orla Vennick", "PERSON"))
    assert names.name_of(LAST[0]) == "O. Vennick"


# -- the votes of a merged entity ------------------------------------------------------------------------------------------

def votes_of(bundle, *written):
    run(bundle, *({"surface": s, "votes": v} for s, v in written))
    (lead,) = [o for o in LAST if identity_of(o) == o.object_id]
    return lead, sorted((m.source_id, m.type_name, m.raw_score) for m in lead.markers.live())


@pytest.mark.parametrize("naming", ["first_mention", "longest_form", "most_frequent", "fullest_tokens"])
def test_a_merged_entity_keeps_each_detectors_strongest_vote_whatever_names_it(naming):
    lead, votes = votes_of(with_people(naming=naming), ("O. Vennick", [("spacy", "PERSON", 0.2), ("gliner", "PERSON", 0.7)]),
                           ("Orla Vennick", [("spacy", "PERSON", 0.9), ("gliner", "PERSON", 0.3)]))
    assert votes == [("gliner", "PERSON", 0.7), ("spacy", "PERSON", 0.9)]
    assert len(lead.markers) == 3, "the weaker vote stays in the array, retracted"


def test_the_votes_of_a_merged_entity_are_no_sum():
    _lead, votes = votes_of(PERSON, *((s, [("spacy", "PERSON", 0.3)]) for s in ("Orla Vennick", "O. Vennick", "Vennick")))
    assert votes == [("spacy", "PERSON", 0.3)]


def test_every_type_that_merges_keeps_the_strongest_vote():
    b = bundle_of({"COMPANY": {"document_name_matching": record(*COMPANIES, naming="first_mention")}})
    _lead, votes = votes_of(b, ("Orvane", [("spacy", "COMPANY", 0.2)]), ("Orvane Corporation", [("spacy", "COMPANY", 0.8)]))
    assert votes == [("spacy", "COMPANY", 0.8)]


# -- the main entity ----------------------------------------------------------------------------------------------------

def test_the_main_entity_keeps_its_own_name():
    b = bundle_of({"PERSON": {"document_name_matching": record(*PEOPLE)}}, declaration_type="PERSON")
    got, _e, aliases = run(b, {"surface": "O. Vennick", "is_protagonist": True}, ("Orla Vennick", "PERSON"), ("Vennick", None))
    assert set(got.values()) == {"O. Vennick"} and aliases == {"O. Vennick": ["Orla Vennick", "Vennick"]}


def test_a_person_main_entity_does_not_block_a_word_of_its_own_name():
    b = bundle_of({"PERSON": {"document_name_matching": record(*PEOPLE)}}, declaration_type="PERSON")
    got, _e, _a = run(b, {"surface": "Orla Vennick", "is_protagonist": True}, ("Vennick", "PERSON"))
    assert got["Vennick"] == "Orla Vennick"


# -- the name of the merged entity ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("naming, name", [("longest_form", "Orla Vennick"), ("first_mention", "O. Vennick"),
                                          ("most_frequent", "Vennick")])
def test_the_naming_rule_names_the_entity_and_every_other_form_is_an_alias(naming, name):
    b = bundle_of({"PERSON": {"document_name_matching": record(*PEOPLE, naming=naming)}})
    got, _e, aliases = run(b, SHORT, ORLA, {"surface": "Vennick", "type": "PERSON", "all_spans": [(30, 37), (40, 47)]})
    assert set(got.values()) == {name}
    assert aliases == {name: sorted({"O. Vennick", "Orla Vennick", "Vennick"} - {name})}


def test_a_form_that_opens_on_an_article_names_only_where_all_do():
    b = bundle_of({"PLACE": {"document_name_matching": record("strip_article", "fold_case")}})
    assert entities(b, ("The Quellor Reach", "PLACE"), ("Quellor Reach", "PLACE")) == ["Quellor Reach"]


# -- which names, which types, which genre ---------------------------------------------------------------------------------

def test_no_step_is_tied_to_a_type():
    b = bundle_of({"PLACE": {"document_name_matching": record("fold_case", "lone_token")}})
    assert entities(b, ("Quellor Reach", "PLACE"), ("Reach", None)) == ["Quellor Reach"]
    assert len(entities(b, ORLA, ("Vennick", "PERSON"))) == 2


def test_a_name_whose_votes_are_for_another_type_does_not_join():
    assert len(entities(PERSON, ORLA, ("Vennick", "PLACE"))) == 2


def test_names_nothing_voted_on_join_no_other_such_name():
    assert len(entities(PERSON, ("Orla Vennick", None), ("O. Vennick", None))) == 2


def test_types_that_write_one_record_are_matched_together():
    same = {"document_name_matching": record(*PEOPLE)}
    assert len(entities(bundle_of({"PERSON": same, "LEADER": same}), ("Orla Vennick", "LEADER"), SHORT)) == 1
    assert len(entities(bundle_of({"LEADER": same}), ("Orla Vennick", "LEADER"), ("O. Vennick", "PLACE"))) == 2


def test_a_genres_record_replaces_the_base_one():
    spec = {"document_name_matching": record(*PEOPLE),
            "document_name_matching_by_genre": {"news_article": record(), "press_release": record("fold_case", "lone_token")}}
    b, trio = bundle_of({"PERSON": spec}), (ORLA, SHORT, ("Vennick", None))
    assert len(entities(b, *trio)) == 1 == len(entities(b, *trio, genre="sec_filing"))
    assert len(entities(b, *trio, genre="news_article")) == 3
    assert len(entities(b, ORLA, ("Vennick", None), genre="press_release")) == 1
    assert len(entities(b, ORLA, SHORT, genre="press_release")) == 2


def test_a_genres_record_may_stand_without_a_base_one():
    b = bundle_of({"PERSON": {"document_name_matching_by_genre": {"news_article": record(*PEOPLE)}}})
    assert len(entities(b, ORLA, SHORT)) == 2 and len(entities(b, ORLA, SHORT, genre="news_article")) == 1


# -- the language's own data ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["generation_suffixes", "name_titles", "initial_patterns", "joined_initials_patterns"])
def test_MUST_FAIL_a_step_whose_words_the_bundle_does_not_write_is_refused_by_name(field):
    compiled = copy.deepcopy(PERSON._d)
    del compiled["list_fields"][field]
    with pytest.raises(MalformedArtifact, match=f"not written: vocabulary.{field}"):
        NativeBundle(compiled, source="made-up")


# -- the record -----------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("raw, says", [
    ({"key_steps": ["guess"], "naming": "longest_form"}, "names \\['guess'\\]"),
    ({"key_steps": ["fold_case", "fold_case"], "naming": "longest_form"}, "twice"),
    ({**record("fold_case"), "key_steps": ["lone_token", "fold_case"]}, "stand after"),
    ({**record("fold_case", "ordered_tokens"), "key_steps": ["lone_token", "ordered_tokens"]}, "stand after"),
    ({"key_steps": ["fold_case", "family_name"], "naming": "longest_form"}, "names \\['family_name'\\]"),
    ({"key_steps": ["ordered_tokens"], "min_full_words": 1, "naming": "longest_form"}, "min_matched_tokens"),
    ({"key_steps": ["ordered_tokens"], "min_matched_tokens": 2, "naming": "longest_form"}, "min_full_words"),
    (record("ordered_tokens", matched=0), "1 or more"), (record("ordered_tokens", whole=True), "min_full_words is True"),
    ({**record("lone_token"), "min_full_words": 1}, "which reads it, is not listed"),
    (record("lone_token", naming="fullest_tokens"), "fills an entity's slots, is not listed"),
    ({"key_steps": ["cut_form", "fold_case"], "naming": "longest_form"}, "stand after"),
    ({"key_steps": ["fold_case"]}, "naming"), ({"key_steps": ["fold_case"], "naming": "shortest"}, "naming"),
    ({"key_steps": [], "naming": "longest_form"}, "nothing is named"),
    ({"key_steps": [], "threshold": 1}, "does not declare"), (["fold_case"], "not a mapping")])
def test_MUST_FAIL_a_bad_record_is_refused_at_load(raw, says):
    with pytest.raises(MalformedArtifact, match=says):
        bundle_of({"PERSON": {"document_name_matching": raw}})
    with pytest.raises(MalformedArtifact, match=says):
        bundle_of({"PERSON": {"document_name_matching_by_genre": {"news_article": raw}}})
