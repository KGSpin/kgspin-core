"""``bind_master`` on lorem fixtures — (T-C3).

No proper nouns anywhere: every authority, type, token and name is invented, and every
list the binder reads comes from the service mapping below. Pins the ladder (i)-(iii),
the coverage check and its identity-key override, the four states, ties and the
cannot-link veto, short-alias corroboration, the provisional key (casefold, marks,
discriminator rules), the in-document merge with edge re-point and direction-aware dedupe, the
decision events, purity / determinism, and that a master change touches only what it
binds (6.2(d), at fixture scale).
"""

from __future__ import annotations

import copy
import json

import pytest
from kgspin_interface.master_binding import (
    MasterBinding,
    parse_provisional_id,
    provisional_local_id,
)
from kgspin_interface.source_links import LinkDecision

from kgspin_core.execution._rule_provenance import event_id
from kgspin_core.master_binding import (
    MalformedMasterBindingService,
    MasterBindingService,
    MasterBindingUnavailable,
    bind_master,
)


#: set 4 (rule 7): the hierarchy is the COMPILED ARTIFACT's `relationships.<REL>.hierarchy`; this
#: test's artifact, written in the compiled shape
COMPILED = {"relationships": {"part_of": {"hierarchy": {"parent_seat": "object"}}, "makes": {"hierarchy": {"parent_seat": "subject"}}}}


def _service_from(data):
    return MasterBindingService.from_mapping(data, compiled=COMPILED)


VERSIONS = {"policy_version": "pol-1", "coverage_version": "cov-1", "snapshot_version": "snap-1"}


def service_mapping(**over):
    data = {
        "versions": dict(VERSIONS),
        "masters": [
            {"master_id": "aa:0007", "authority": "aa", "name": "LOREM CORP",
             "display_name": "Lorem", "legal_name": "LOREM CORP",
             "aliases": [{"surface": "lorem", "kind": "name"},
                         {"surface": "LRM", "kind": "tk"},
                         {"surface": "LX", "kind": "short"}],
             "locations": ["Vicus"]},
            {"master_id": "aa:0008", "authority": "aa", "name": "IPSUM INC",
             "display_name": "Ipsum", "aliases": [{"surface": "ipsum", "kind": "name"}]},
            {"master_id": "aa:0009", "authority": "aa", "name": "DOLOR INC",
             "aliases": [{"surface": "dolor", "kind": "name"}]},
            {"master_id": "aa:0010", "authority": "aa", "name": "DOLOR GROUP",
             "aliases": [{"surface": "dolor", "kind": "name"}]},
            {"master_id": "bb:x1", "authority": "bb", "name": "Schola Lorem",
             "aliases": []},
        ],
        "policy": {"suffix_tiers": {"safe": ["corp", "corporation", "inc"],
                                    "ambiguous": ["group"]}},
        "coverage": {
            "uncovered_condition": "type_not_covered",
            # (the hierarchy is COMPILED's: part_of -> object, makes -> subject)
            "types": {
                "ORG": {
                    "authorities": ["aa"],
                    "out_of_coverage": [
                        {"id": "foreign_form", "kind": "trailing_token", "tokens": ["xg", "qs"]},
                        {"id": "child_seat", "kind": "hierarchy_child_seat",
                         "predicates": ["part_of"]},
                        {"id": "school_route", "kind": "token_route", "tokens": ["schola"],
                         "to_authorities": ["bb"]},
                    ],
                    "identity_attributes": [
                        {"name": "legal_form", "kind": "trailing_token",
                         "tokens": ["inc", "corp", "xg", "qs"]},
                        {"name": "seat", "kind": "recorded"}],
                },
                "WORK": {"authorities": []},
            },
        },
        "key_shapes": {
            "identity_kinds": {"tk": {"requires_qualifier": True}, "aa": {"zero_pad": 4}},
            "structured_fields": {"filer_key": "aa"},
            "adjacency_max_gap": 3,
            "corroboration_kinds": ["short"],
        },
    }
    data.update(over)
    return data


@pytest.fixture(scope="module")
def svc():
    return _service_from(service_mapping())


def ent(eid, text, etype="ORG", mentions=None, **extra):
    e = {"id": eid, "text": text, "entity_type": etype}
    if mentions is not None:
        e["mentions"] = [{"surface": s, "char_start": a, "char_end": b} for s, a, b in mentions]
    e.update(extra)
    return e


def doc(*entities, rels=(), doc_id="doc-1", **extra):
    d = {"doc_id": doc_id, "entities": list(entities), "relationships": list(rels),
         "structured_fields": {}, "identifier_matches": [], "declared_attributes": []}
    d.update(extra)
    return d


def by_old(result, old):
    new = result.id_map[old]
    return next(e for e in result.document["entities"] if e["id"] == new)


def state_of(result, old):
    return by_old(result, old)["binding"]["state"]


# ------------------------------------------------------------------ the ladder


def test_rung_ii_exact_alias_binds_to_the_master_key_with_its_display_name(svc):
    r = bind_master(doc(ent("e1", "lorem", mentions=[("lorem", 0, 5)])), svc)
    e = by_old(r, "e1")
    assert e["id"] == "aa:0007" and e["text"] == "Lorem" and e["legal_name"] == "LOREM CORP"
    assert (e["authority"], e["local_id"]) == ("aa", "0007")
    assert e["identity_status"] == "mastered" and e["binding_state"] == "bound:exact_alias"
    assert e["mentions"] == [{"surface": "lorem", "char_start": 0, "char_end": 5}]


def test_rung_iii_peels_the_safe_tier_only(svc):
    r = bind_master(doc(ent("e1", "Lorem Corporation"), ent("e2", "Ipsum, Inc."),
                        ent("e3", "Ipsum Group")), svc)
    assert r.id_map["e1"] == "aa:0007"
    assert by_old(r, "e1")["binding_state"] == "bound:normalized_name"
    assert r.id_map["e2"] == "aa:0008"
    # the ambiguous tier is never peeled: "group" keeps "ipsum group" its own name
    assert state_of(r, "e3") == "unmastered:no_match"


def test_rung_i_text_key_adjacent_to_a_mention(svc):
    d = doc(ent("e1", "Sit Amet", mentions=[("Sit Amet", 0, 8)]),
            identifier_matches=[{"shape_id": "s1", "key_kind": "tk", "value": "LRM",
                                 "qualifier": "QX", "char_start": 10, "char_end": 13}])
    r = bind_master(d, svc)
    b = by_old(r, "e1")["binding"]
    assert r.id_map["e1"] == "aa:0007" and b["rule"] == "identity_key"
    assert b["binding_evidence"][0]["source"] == "text"


def test_a_bare_key_never_qualifies(svc):
    d = doc(ent("e1", "Sit Amet", mentions=[("Sit Amet", 0, 8)]),
            identifier_matches=[{"shape_id": "s1", "key_kind": "tk", "value": "LRM",
                                 "char_start": 10, "char_end": 13}])
    r = bind_master(d, svc)
    assert state_of(r, "e1") == "unmastered:no_match"
    assert r.summary["bare_key_refusals"] == 1


def test_a_key_beyond_the_declared_gap_is_not_paired(svc):
    d = doc(ent("e1", "Sit Amet", mentions=[("Sit Amet", 0, 8)]),
            identifier_matches=[{"shape_id": "s1", "key_kind": "tk", "value": "LRM",
                                 "qualifier": "QX", "char_start": 30, "char_end": 33}])
    assert state_of(bind_master(d, svc), "e1") == "unmastered:no_match"


def test_a_key_pairs_with_the_nearest_mention_only(svc):
    d = doc(ent("e1", "Sit Amet", mentions=[("Sit Amet", 0, 8)]),
            ent("e2", "Vel Nisi", mentions=[("Vel Nisi", 11, 19)]),
            identifier_matches=[{"shape_id": "s1", "key_kind": "tk", "value": "LRM",
                                 "qualifier": "QX", "char_start": 9, "char_end": 10}])
    r = bind_master(d, svc)
    assert r.id_map["e1"] == "aa:0007"
    assert state_of(r, "e2") == "unmastered:no_match"


def test_protagonist_identity_binds_and_overrides_coverage(svc):
    d = doc(ent("e1", "Lorem Xg", protagonist={"identity": "aa:0007", "placeholder": False}))
    r = bind_master(d, svc)
    b = by_old(r, "e1")["binding"]
    assert r.id_map["e1"] == "aa:0007" and b["rule"] == "identity_key"
    assert "overrides coverage condition foreign_form" in b["reason"]


def test_structured_field_binds_the_entity_that_names_its_master(svc):
    d = doc(ent("e1", "Lorem Xg", mentions=[("Lorem Xg", 0, 8), ("Lorem", 20, 25)]),
            ent("e2", "Ipsum"), structured_fields={"filer_key": "7"})
    r = bind_master(d, svc)
    assert r.id_map["e1"] == "aa:0007"            # zero-padded key, override
    assert by_old(r, "e1")["binding"]["binding_evidence"][0]["source"] == "structured_field"
    assert r.id_map["e2"] == "aa:0008"            # its own rung (ii)


# ------------------------------------------------------------------ coverage


def test_out_of_coverage_is_never_matched_even_when_a_peel_would(svc):
    r = bind_master(doc(ent("e1", "Lorem XG")), svc)
    e = by_old(r, "e1")
    assert e["binding"]["state"] == "unmastered:out_of_coverage"
    assert e["binding"]["coverage_condition"] == "foreign_form"
    assert e["identity_status"] == "provisional" and e["authority"] == "prov"


def test_a_child_seat_is_its_own_entity_never_the_parent(svc):
    d = doc(ent("e1", "Lorem"), ent("e2", "Lorem Pars Inc"),
            rels=[{"subject": {"id": "e2"}, "object": {"id": "e1"}, "predicate": "part_of"}])
    r = bind_master(d, svc)
    assert r.id_map["e1"] == "aa:0007"
    child = by_old(r, "e2")
    assert child["binding"]["coverage_condition"] == "child_seat"
    assert child["binding"]["provisional"]["discriminator_rule"] == "flagged_parent"
    assert child["binding"]["provisional"]["discriminator"] == "aa:0007"
    assert r.document["relationships"][0]["object"]["id"] == "aa:0007"
    assert r.document["relationships"][0]["subject"]["id"] == child["id"]


def test_uncovered_type_and_route(svc):
    r = bind_master(doc(ent("e1", "Opus", etype="WORK"), ent("e2", "Schola Lorem"),
                        ent("e3", "Schola Nova")), svc)
    assert by_old(r, "e1")["binding"]["coverage_condition"] == "type_not_covered"
    assert r.id_map["e2"] == "bb:x1"               # routed to its authority
    e3 = by_old(r, "e3")["binding"]
    assert e3["state"] == "unmastered:no_match" and "routed by school_route" in e3["reason"]


def test_an_empty_service_binds_nothing_and_says_why():
    empty = _service_from({"versions": dict(VERSIONS)})
    r = bind_master(doc(ent("e1", "lorem")), empty)
    assert by_old(r, "e1")["binding"]["coverage_condition"] == "type_not_covered"


# ------------------------------------------------------------------ ambiguity


def test_tie_is_ambiguous_with_every_candidate(svc):
    r = bind_master(doc(ent("e1", "Dolor")), svc)
    b = by_old(r, "e1")["binding"]
    assert b["state"] == "ambiguous"
    assert {c["master_id"] for c in b["candidates_on_refusal"]} == {"aa:0009", "aa:0010"}
    assert r.summary["ambiguous_by_kind"] == {"tie": 1}
    MasterBinding.model_validate(b)


def test_cannot_link_veto_inside_one_entity(svc):
    r = bind_master(doc(ent("e1", "Lorem", mentions=[("Lorem", 0, 5), ("Ipsum", 9, 14)])), svc)
    assert state_of(r, "e1") == "ambiguous"
    assert r.summary["ambiguous_by_kind"] == {"cannot_link": 1}


def test_short_alias_needs_in_document_corroboration(svc):
    alone = bind_master(doc(ent("e1", "LX")), svc)
    assert state_of(alone, "e1") == "unmastered:no_match"
    by_name = bind_master(doc(ent("e1", "LX"), ent("e2", "Lorem Corp")), svc)
    assert by_name.id_map["e1"] == "aa:0007"
    by_place = bind_master(doc(ent("e1", "LX"), ent("e2", "Vicus", etype="PLACE")), svc)
    assert by_place.id_map["e1"] == "aa:0007"


# ------------------------------------------------------------------ provisional keys


def test_case_variants_collapse_marks_do_not(svc):
    r = bind_master(doc(ent("e1", "Nova Aurum"), ent("e2", "NOVA AURUM"),
                        ent("e3", "Nova Aurum®")), svc)
    assert r.id_map["e1"] == r.id_map["e2"] != r.id_map["e3"]
    merged = by_old(r, "e1")
    assert merged["text"] in ("Nova Aurum", "NOVA AURUM")
    assert merged["bound_from"] == ["e1", "e2"]


def test_display_is_the_most_frequent_written_form(svc):
    r = bind_master(doc(ent("e1", "NOVA AURUM", mentions=[
        ("NOVA AURUM", 0, 10), ("Nova Aurum", 20, 30), ("Nova Aurum", 40, 50)])), svc)
    e = by_old(r, "e1")
    assert e["text"] == "Nova Aurum"
    assert parse_provisional_id(e["id"])[1] == "nova aurum"


def test_source_document_nodes_never_join_across_documents(svc):
    a = bind_master(doc(ent("e1", "Nova Aurum"), doc_id="doc-a"), svc)
    b = bind_master(doc(ent("e1", "Nova Aurum"), doc_id="doc-b"), svc)
    assert a.id_map["e1"] != b.id_map["e1"]


def test_declared_attribute_joins_across_documents(svc):
    a = bind_master(doc(ent("e1", "Nova Aurum Inc"), doc_id="doc-a"), svc)
    b = bind_master(doc(ent("e1", "nova aurum inc"), doc_id="doc-b"), svc)
    assert a.id_map["e1"] == b.id_map["e1"]
    pa = by_old(a, "e1")
    assert pa["binding"]["provisional"]["discriminator"] == "legal_form=inc"
    assert pa["local_id"] == provisional_local_id(pa["id"])


def test_recorded_attribute_separates_homonyms(svc):
    attrs = lambda v: [{"entity_id": "e1", "name": "seat", "value": v}]  # noqa: E731
    a = bind_master(doc(ent("e1", "Nova"), declared_attributes=attrs("Regio A"), doc_id="a"), svc)
    b = bind_master(doc(ent("e1", "Nova"), declared_attributes=attrs("Regio B"), doc_id="b"), svc)
    c = bind_master(doc(ent("e1", "Nova"), declared_attributes=attrs("regio a"), doc_id="c"), svc)
    assert a.id_map["e1"] != b.id_map["e1"]
    assert a.id_map["e1"] == c.id_map["e1"]


def test_flagged_parent_separates_homonyms(svc):
    def run(parent, doc_id):
        return bind_master(doc(ent("p", parent), ent("c", "Opus Primum", etype="ITEM"),
                               rels=[{"subject": {"id": "p"}, "object": {"id": "c"},
                                      "predicate": "makes"}], doc_id=doc_id), svc)
    a, b, c = run("Lorem", "d1"), run("Ipsum", "d2"), run("Lorem Corp", "d3")
    assert a.id_map["c"] != b.id_map["c"]
    assert a.id_map["c"] == c.id_map["c"]     # same bound parent, same child key


def test_hierarchy_cycle_terminates(svc):
    d = doc(ent("a", "Nova Prima"), ent("b", "Nova Secunda"),
            rels=[{"subject": {"id": "a"}, "object": {"id": "b"}, "predicate": "part_of"},
                  {"subject": {"id": "b"}, "object": {"id": "a"}, "predicate": "part_of"}])
    r = bind_master(d, svc)
    assert all(x.startswith("prov:") for x in r.id_map.values())


# ------------------------------------------------------------------ merge + edges


def test_merge_unions_mentions_and_dedupes_edges(svc):
    d = doc(ent("e1", "Lorem Corporation", mentions=[("Lorem Corporation", 0, 17)]),
            ent("e2", "Lorem Corp.", mentions=[("Lorem Corp.", 30, 41)]),
            ent("e3", "Nova"),
            rels=[{"subject": {"id": "e1"}, "object": {"id": "e3"}, "predicate": "uses"},
                  {"subject": {"id": "e2"}, "object": {"id": "e3"}, "predicate": "uses"},
                  {"subject": {"id": "e3"}, "object": {"id": "e2"}, "predicate": "peer",
                   "evidence": {"sentence_text": "lorem"}},
                  {"subject": {"id": "e1"}, "object": {"id": "e3"}, "predicate": "peer"}])
    r = bind_master(d, svc, undirected=["peer"])
    e = by_old(r, "e1")
    assert len(r.document["entities"]) == 2 and e["bound_from"] == ["e1", "e2"]
    assert [m["surface"] for m in e["mentions"]] == ["Lorem Corporation", "Lorem Corp."]
    rels = r.document["relationships"]
    assert len(rels) == 2 and r.summary["edges_deduped"] == 2
    peer = next(x for x in rels if x["predicate"] == "peer")
    assert peer["evidence"] == {"sentence_text": "lorem"}     # the first one is kept as is
    s, o = peer["subject"]["id"], peer["object"]["id"]
    assert s.encode() <= o.encode()                            # canonical order


def test_only_ids_move(svc):
    """Everything but entity identity fields and edge endpoint ids is untouched."""
    d = doc(ent("e1", "Lorem Corporation", confidence=0.7, evidence={"span": [0, 17]}),
            ent("e2", "Nova", confidence=0.4),
            rels=[{"subject": {"id": "e1", "text": "Lorem Corporation"},
                   "object": {"id": "e2", "text": "Nova"}, "predicate": "uses",
                   "confidence": 0.9, "evidence": {"sentence_text": "s"}, "metadata": {"k": 1}}])
    r = bind_master(d, svc)
    added = {"id", "text", "legal_name", "authority", "local_id", "identity_status",
             "binding_state", "binding", "binding_event_ids", "mentions", "bound_from"}
    for old in ("e1", "e2"):
        before = next(x for x in d["entities"] if x["id"] == old)
        after = by_old(r, old)
        assert {k: v for k, v in after.items() if k not in added} == \
               {k: v for k, v in before.items() if k not in added}
    rb, ra = d["relationships"][0], r.document["relationships"][0]
    assert {k: v for k, v in ra.items() if k not in ("subject", "object")} == \
           {k: v for k, v in rb.items() if k not in ("subject", "object")}
    assert ra["subject"] == {**rb["subject"], "id": "aa:0007"}


# ------------------------------------------------------------------ decisions + purity


def test_one_decision_per_admitted_entity_recomputable(svc):
    d = doc(ent("e1", "Lorem"), ent("e2", "lorem"), ent("e3", "Nova"))
    r = bind_master(d, svc)
    assert [x["event"]["object_id"] for x in r.decisions] == ["e1", "e2", "e3"]
    for x in r.decisions:
        ev = x["event"]
        assert x["event_id"] == event_id(ev["step"], ev["mechanism"], ev["outcome"],
                                         ev["inputs"], ev["object_id"])
        assert (ev["step"], ev["mechanism"]) == ("bind_master", "master_binding")
        LinkDecision.model_validate(x["decision"])
        MasterBinding.model_validate(ev["inputs"]["binding"])
    states = r.summary["states"]
    assert sum(states.values()) == r.summary["admitted_entities"] == 3


def test_pure_and_deterministic(svc):
    d = doc(ent("e1", "Lorem Corporation"), ent("e2", "Nova"), ent("e3", "Dolor"),
            rels=[{"subject": "e1", "object": "e2", "predicate": "uses"}])
    snapshot = copy.deepcopy(d)
    a = json.dumps(bind_master(d, svc).as_dict(), sort_keys=True)
    b = json.dumps(bind_master(d, svc).as_dict(), sort_keys=True)
    assert a == b and d == snapshot


def test_refuses_loudly_without_a_service():
    with pytest.raises(MasterBindingUnavailable):
        bind_master(doc(ent("e1", "Lorem")), None)


def test_legacy_inputs_record_what_is_absent(svc):
    legacy = {"doc_id": "d", "entities": [ent("e1", "Nova", evidence={"span": [3, 7]})],
              "relationships": []}
    r = bind_master(legacy, svc)
    b = by_old(r, "e1")["binding"]
    assert set(b["evidence_absent"]) == {"declared_attributes", "identifier_matches",
                                         "mentions", "structured_fields"}
    assert "evidence_absent:identifier_matches" in b["reason"]
    assert by_old(r, "e1")["mentions"] == [{"surface": "Nova", "char_start": 3, "char_end": 7}]
    rows = bind_master({**legacy, "input_tier": "store_rows"}, svc)
    assert "raw_name_per_doc" in by_old(rows, "e1")["binding"]["evidence_absent"]
    with pytest.raises(ValueError):
        bind_master({**legacy, "input_tier": "guess"}, svc)


# ------------------------------------------------------------------ 6.2(d) at fixture scale


def test_a_master_change_touches_only_what_it_binds(svc):
    d = doc(ent("e1", "Nova Aurum"), ent("e2", "Lorem"), ent("e3", "Sit Amet"),
            rels=[{"subject": {"id": "e1"}, "object": {"id": "e2"}, "predicate": "uses"},
                  {"subject": {"id": "e3"}, "object": {"id": "e2"}, "predicate": "uses"}])
    before = bind_master(d, svc)
    data = service_mapping()
    data["versions"]["snapshot_version"] = "snap-2"
    data["masters"].append({"master_id": "aa:0099", "authority": "aa", "name": "NOVA AURUM"})
    after = bind_master(d, _service_from(data))
    changed = {k for k in before.id_map if before.id_map[k] != after.id_map[k]}
    assert changed == {"e1"}
    keep = lambda r, old: {k: v for k, v in by_old(r, old).items()  # noqa: E731
                           if k not in ("binding", "binding_event_ids")}
    assert keep(before, "e3") == keep(after, "e3")
    assert before.document["relationships"][1] == after.document["relationships"][1]


# ------------------------------------------------------------------ service refusals


@pytest.mark.parametrize("bad", [
    {"versions": {}},
    {"versions": dict(VERSIONS), "masters": [{"master_id": "x1", "authority": "x", "name": "n"}]},
    {"versions": dict(VERSIONS), "masters": [{"master_id": "x:1", "authority": "x", "name": "n"},
                                              {"master_id": "x:1", "authority": "x", "name": "m"}]},
    {"versions": dict(VERSIONS), "coverage": {"types": {"T": {"out_of_coverage": [
        {"id": "c", "kind": "guess"}]}}}},
    {"versions": dict(VERSIONS), "key_shapes": {"structured_fields": {"f": "undeclared"}}},
])
def test_a_malformed_service_is_refused_at_construction(bad):
    with pytest.raises(MalformedMasterBindingService):
        _service_from(bad)


def test_entities_without_a_unique_id_bind_on_their_own(svc):
    """Older cached extracts carry id-less entities (and an id could repeat): each is keyed
    by its position, binds on its own evidence, and never borrows another's decision."""
    d = doc({"text": "Lorem", "entity_type": "ORG"}, {"text": "Nova Aurum", "entity_type": "ORG"},
            ent("e1", "Ipsum"), ent("e1", "Sit Amet"))
    r = bind_master(d, svc)
    assert r.id_map["@0"] == "aa:0007"
    assert r.id_map["@1"].startswith("prov:ORG|nova aurum|")
    assert r.id_map["@2"] == "aa:0008" and r.id_map["@3"].startswith("prov:ORG|sit amet|")
    assert r.summary["entities_without_unique_id"] == 4
    assert [x["event"]["object_id"] for x in r.decisions] == [None, None, "e1", "e1"]


def test_duplicates_the_extract_already_had_are_not_binding_s_to_drop(svc):
    rel = {"subject": {"id": "e1"}, "object": {"id": "e2"}, "predicate": "uses"}
    d = doc(ent("e1", "Nova"), ent("e2", "Sit Amet"), ent("e3", "NOVA"),
            rels=[dict(rel), dict(rel),
                  {"subject": {"id": "e3"}, "object": {"id": "e2"}, "predicate": "uses"}])
    r = bind_master(d, svc)
    # e1 and e3 merge (one raw name, one document): the e3 edge is a NEW duplicate and goes;
    # the two identical e1 edges were already duplicates and both stay
    assert len(r.document["relationships"]) == 2 and r.summary["edges_deduped"] == 1


def test_child_seat_condition_can_require_declared_hierarchy_evidence():
    """VP Eng MAJOR-01 (Phase 3): a service may declare that only an edge carrying declared
    hierarchy evidence demotes its child seat; any other edge is counted, never trusted."""
    data = service_mapping()
    data["coverage"]["types"]["ORG"]["out_of_coverage"][1]["requires_evidence"] = [
        "self_reference", "structured_field"]
    strict = _service_from(data)
    bare = {"subject": {"id": "e1"}, "object": {"id": "e2"}, "predicate": "part_of"}
    r = bind_master(doc(ent("e1", "Lorem"), ent("e2", "Ipsum"), rels=[bare]), strict)
    assert r.id_map["e1"] == "aa:0007"           # an uncorroborated edge demotes nothing
    assert r.summary["uncorroborated_hierarchy_edges"] == 1
    stated = {**bare, "hierarchy_evidence": ["structured_field"]}
    r2 = bind_master(doc(ent("e1", "Lorem"), ent("e2", "Ipsum"), rels=[stated]), strict)
    assert by_old(r2, "e1")["binding"]["coverage_condition"] == "child_seat"
    assert r2.summary["uncorroborated_hierarchy_edges"] == 0


def test_identity_key_beats_a_child_seat(svc):
    d = doc(ent("e1", "Lorem", protagonist={"identity": "aa:0007"}), ent("e2", "Ipsum"),
            rels=[{"subject": {"id": "e1"}, "object": {"id": "e2"}, "predicate": "part_of"}])
    assert bind_master(d, svc).id_map["e1"] == "aa:0007"


def test_pairing_scales_without_rescanning_every_mention(svc):
    """Many mentions and many matches: the nearest-mention pairing stays exact."""
    ents = [ent(f"e{i}", f"Nova {i}", mentions=[(f"Nova {i}", i * 100, i * 100 + 7)])
            for i in range(400)]
    matches = [{"shape_id": "s", "key_kind": "tk", "value": "LRM", "qualifier": "QX",
                "char_start": 250 * 100 + 9, "char_end": 250 * 100 + 12}]
    r = bind_master(doc(*ents, identifier_matches=matches), svc)
    assert r.id_map["e250"] == "aa:0007"
    assert sum(1 for v in r.id_map.values() if v == "aa:0007") == 1


# -- set 4 (rule 7): the hierarchy is the compiled artifact's ------------------------------------

def test_set4_the_hierarchy_is_read_from_the_compiled_artifact():
    from kgspin_core.master_binding import hierarchy_of
    assert hierarchy_of(COMPILED) == {"part_of": "object", "makes": "subject"}
    assert _service_from(service_mapping()).hierarchy == {"part_of": "object", "makes": "subject"}


def test_set4_the_round_bundle_declares_its_own_hierarchy():
    """A compiled bundle (the round's twowiki bundle): every declared `hierarchy` is read, nothing else. The bundle
    as vendored declares none, so the reader returns none; one declaration added to it is read back exactly."""
    from kgspin_core.master_binding import hierarchy_of

    from tests._round import round_bundle
    data = round_bundle("twowiki")
    assert not any(s.get("hierarchy") for s in data["relationships"].values()) and hierarchy_of(data) == {}
    name = sorted(data["relationships"])[0]
    data["relationships"][name]["hierarchy"] = {"parent_seat": "object"}
    assert hierarchy_of(data) == {name: "object"}


def test_set4_a_malformed_hierarchy_is_refused_by_name():
    bad = {"relationships": {"part_of": {"hierarchy": {"parent_seat": "sideways"}}}}
    with pytest.raises(MalformedMasterBindingService, match=r"relationships\.part_of\.hierarchy"):
        MasterBindingService.from_mapping(service_mapping(), compiled=bad)


def test_set4_a_declaration_that_disagrees_with_the_artifact_is_refused():
    data = service_mapping()
    data["coverage"]["hierarchy"] = [{"predicate": "part_of", "parent_seat": "subject"}]
    with pytest.raises(MalformedMasterBindingService, match="disagrees with the compiled artifact"):
        _service_from(data)


def test_set4_a_declaration_that_agrees_is_accepted():
    data = service_mapping()
    data["coverage"]["hierarchy"] = [{"predicate": "part_of", "parent_seat": "object"},
                                     {"predicate": "makes", "parent_seat": "subject"}]
    assert _service_from(data).hierarchy == {"part_of": "object", "makes": "subject"}


# ------------------------------------------------------------------ what formed an edge goes with it


def _formed(subject, obj, tag, **more):
    """An edge with one formation record, as an extract writes it: each end's place, the vote it cast, its birth."""
    return {"subject": {"id": subject[0]}, "object": {"id": obj[0]}, "predicate": "peer", "formations": [{
        "producer": "anchor", "formation_reason": {"element": "anchor_token", "reason": tag},
        "endpoint_spans": {"subject": list(subject[1]), "object": list(obj[1])},
        "votes": [{"seat": "subject", "type": tag}], "births": [{"seat": "object", "birth": tag}], **more}]}


def _said(edge):
    """What each record says of the edge's own ends: (reason, subject's place, object's place, vote, birth)."""
    return [(f["formation_reason"]["reason"], tuple(f["endpoint_spans"]["subject"]), tuple(f["endpoint_spans"]["object"]),
             f["votes"][0]["seat"], f["births"][0]["seat"]) for f in edge["formations"]]


def test_a_record_faces_the_way_its_edge_does_after_binding(svc):
    d = doc(ent("n:nova", "Nova"), ent("n:a", "Lorem"),
            rels=[_formed(("n:nova", (0, 4)), ("n:a", (9, 14)), "one")])
    r = bind_master(d, svc, undirected=["peer"])
    (edge,) = r.document["relationships"]
    assert edge["subject"]["id"] == "aa:0007" and r.summary["edges_swapped"] == 1
    assert _said(edge) == [("one", (9, 14), (0, 4), "object", "subject")]
    assert _said(d["relationships"][0]) == [("one", (0, 4), (9, 14), "subject", "object")]      # the input stands
    (edge,) = bind_master(d, svc).document["relationships"]             # a directed edge keeps its order
    assert _said(edge) == [("one", (0, 4), (9, 14), "subject", "object")]


def test_an_edge_collapsed_into_another_leaves_its_records_there(svc):
    d = doc(ent("e1", "Lorem"), ent("e2", "LOREM"), ent("e3", "Ipsum"),
            rels=[_formed(("e1", (0, 5)), ("e3", (9, 14)), "one"), _formed(("e3", (20, 25)), ("e2", (30, 35)), "two"),
                  {"subject": {"id": "e2"}, "object": {"id": "e3"}, "predicate": "peer"}])
    r = bind_master(d, svc, undirected=["peer"])
    (edge, *more) = r.document["relationships"]
    assert (edge["subject"]["id"], edge["object"]["id"]) == ("aa:0007", "aa:0008")
    assert _said(edge) == [("one", (0, 5), (9, 14), "subject", "object"), ("two", (30, 35), (20, 25), "object", "subject")]
    assert not more or all("formations" not in x for x in more)


def test_a_record_joins_an_edge_kept_in_the_other_order(svc):
    """The edge kept is not re-pointed, so it stays as the extract wrote it; the one collapsed into it is turned."""
    first, second = ("aa:0008", (0, 5)), ("aa:0007", (9, 14))
    d = doc(ent("aa:0008", "Ipsum"), ent("aa:0007", "Lorem"), ent("e2", "LOREM"),
            rels=[_formed(first, second, "one"), _formed(("e2", (30, 35)), ("aa:0008", (20, 25)), "two")])
    r = bind_master(d, svc, undirected=["peer"])
    (edge,) = r.document["relationships"]
    assert edge["subject"]["id"] == "aa:0008"
    assert _said(edge) == [("one", (0, 5), (9, 14), "subject", "object"), ("two", (20, 25), (30, 35), "object", "subject")]
