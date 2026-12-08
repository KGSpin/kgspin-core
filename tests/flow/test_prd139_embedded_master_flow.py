"""PRD-139 T5 — the embedded-master claim at the span stage, both flow families.

ADR-106/107 amendment D14: a master alias at the head of a proper-noun run births
the WHOLE run as a host of the other seat's type; the head is the master's own
mention; the host draws one ``embedded_master`` vote per flagged predicate's
other-seat type; the maker split defers on the host; the edge forms after
observation, once per fact. An unflagged artifact writes no event (A4).

Probe flows ``f`` (fan-out) and ``d`` (discovery) on the unread-levers probe
artifact, built in test code. Every name is invented.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import pytest

from tests.fixtures.unread_levers.synthetic import build_artifact, flow

TEXT = ("Pellwater Corporation reported results for the year.\n\n"
        "Pellwater Corporation acquired Orlith Corporation in March.\n\n"
        "Orlith Corporation Quill 7 Pro is sold to clients worldwide.\n\n")
HOST = "Orlith Corporation Quill 7 Pro"
MAIN_ENTITY = "Pellwater Corporation"
MASTER = {"orlith corporation": {"id": "M-ORL", "type": "COMPANY",
                                 "surface": "Orlith Corporation", "source": "probe",
                                 "confidence": 1.0, "common": False}}
FLOWS = ("f", "d")


def _f(value):
    return {"value": value, "lineage": "bootstrap"}


def artifact(seat: Optional[str] = "subj", naked=0.5, common=0.5, cell=0.5) -> Dict[str, Any]:
    """The probe; ``seat=None`` is the unflagged control (nothing of 6.3.31 declared)."""
    art = build_artifact()
    if seat is None:
        return art
    art["ontology"]["effective_lists"]["COMPANY"]["master_data"] = "master/probe@test"
    art["relationships"]["offers"]["embedded_master"] = seat
    art["embedded_master_factors"] = {"naked_bound": _f(naked),
                                      "common_alias_penalty": _f(common)}
    for cells in art["evidence_weights"].values():
        cells["embedded_master"] = _f(cell)
    return art


def run(name: str, art: Dict[str, Any], master=MASTER, text: str = TEXT):
    from kgspin_core.algebra import Calibrator
    from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
    from kgspin_core.flow.compiler import compile_flow
    from kgspin_core.flow.executor import Executor
    from kgspin_core.flow.native_bundle import NativeBundle
    from kgspin_core.flow.spine_bindings import SPINE_BINDINGS

    bundle = NativeBundle(art)
    weights = {n: s.evidence_weights for n, s in bundle.ontology.items()
               if s.evidence_weights is not None}
    services = {"bundle": bundle,
                "calibrator": Calibrator(weights, type_paths={
                    n: s.key_path for n, s in bundle.ontology.items()}),
                "main_entity": MAIN_ENTITY, "genre": None, "master_data": master,
                "doc_id": f"prd139-{name}"}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        compile_flow(flow(name)), text, ontology=bundle.ontology.eligibility,
        services=services)


def events(state, mechanism="embedded_master", reason_code=None):
    return [e for e in state.signals.events if e.mechanism == mechanism
            and (reason_code is None or e.inputs.get("reason_code") == reason_code)]


def candidates(state):
    return {o.attributes.get("surface"): o for o in state.get("entity_candidate")}


def rels(state, predicate=None):
    return [r for r in state.get("admitted_relationship")
            if predicate is None or r["predicate"] == predicate]


def outputs(state):
    ents = sorted((o.object_id, getattr(o.verdict, "type_name", None))
                  for o in state.get("admitted_entity")) if state.has("admitted_entity") else []
    return ents, sorted((r["subject"], r["predicate"], r["object"]) for r in rels(state))


@pytest.fixture(scope="module", params=FLOWS)
def flagged(request):
    return request.param, run(request.param, artifact(cell=1.0))


# ------------------------------------------------------------------ A4: unflagged


@pytest.mark.parametrize("name", FLOWS)
def test_an_unflagged_artifact_writes_no_event(name):
    st = run(name, artifact(seat=None))
    assert events(st) == []
    assert events(st, "mention_cluster", "deferred_to_embedded_master") == []
    assert not any(o.attributes.get("embedded_master") for o in st.get("entity_candidate"))


@pytest.mark.parametrize("name", FLOWS)
def test_declared_off_is_one_no_op_and_moves_nothing(name):
    off, control = run(name, artifact(seat="off")), run(name, artifact(seat=None))
    assert outputs(off) == outputs(control)
    ev = events(off)
    assert ev and {e.outcome for e in ev} == {"no_op"}
    assert {e.inputs.get("reason_code") for e in ev} == {"declared_off"}


@pytest.mark.parametrize("name", FLOWS)
def test_no_master_records_is_one_no_op_per_step(name):
    st = run(name, artifact(), master={})
    assert {e.inputs.get("reason_code") for e in events(st)} == {"no_master_records"}


# ------------------------------------------------------------------ the claim


def test_the_host_is_born_whole_with_its_claim(flagged):
    name, st = flagged
    host = candidates(st)[HOST]
    (claim,) = host.attributes["embedded_master"]
    assert claim["head"] == "Orlith Corporation" and claim["master_id"] == "M-ORL"
    assert claim["predicates"] == [{"predicate": "offers", "seat": "subj",
                                    "mastered_type": "COMPANY",
                                    "other_types": ["COMMERCIAL_OFFERING"]}]
    # the legal name is also written standalone: the master is naked-bound
    assert claim["naked_bound"] is True and claim["strength"] == 1.0
    (applied,) = events(st, reason_code="embedded_master_claim")
    assert applied.object_id == host.object_id
    assert applied.inputs["naked_bound_factor"] == 0.5
    assert applied.inputs["common_alias_penalty"] == 0.5


def test_the_host_draws_one_vote_toward_the_other_seat(flagged):
    _name, st = flagged
    votes = [m for m in candidates(st)[HOST].markers if m.family == "embedded_master"]
    assert [(m.type_name, m.raw_score) for m in votes] == [("COMMERCIAL_OFFERING", 1.0)]


def test_the_maker_split_defers_on_the_host(flagged):
    _name, st = flagged
    assert events(st, "mention_cluster", "deferred_to_embedded_master")
    assert "Quill 7 Pro" not in candidates(st)
    assert not candidates(st)[HOST].attributes.get("compound_occurrences")


def test_the_edge_forms_once_per_fact(flagged):
    _name, st = flagged
    host_id = candidates(st)[HOST].object_id
    edges = [r for r in rels(st, "offers") if r["object"] == host_id]
    assert len(edges) == 1 and edges[0]["subject"].endswith("orlith corporation")
    # formed by the claim, or — where another producer formed the same fact first
    # (the discovery cue's type signature here) — that edge takes the support
    if edges[0].get("formation") == "embedded_master":
        assert edges[0]["embedded_master"]["seat"] == "subj"
        assert events(st, reason_code="embedded_master_bound")
    else:
        assert events(st, reason_code="embedded_master_support")
        assert int(edges[0]["support"]) >= 2


@pytest.mark.parametrize("name", FLOWS)
def test_a_factor_of_zero_votes_and_births_nothing(name):
    st = run(name, artifact(naked=0.0, cell=1.0), text=TEXT.replace(
        "Pellwater Corporation acquired Orlith Corporation in March.\n\n", ""))
    (summary,) = [e for e in events(st, reason_code="embedded_master_summary")]
    assert summary.inputs["refused_by_reason"].get("zero_signal") == 1
    assert not any(m.family == "embedded_master"
                   for o in st.get("entity_candidate") for m in o.markers)


# ------------------------------------------------------------------ the obj seat


OBJ_MASTER = {"quillon": {"id": "M-QLN", "type": "COMMERCIAL_OFFERING", "surface": "Quillon",
                          "source": "probe", "confidence": 1.0, "common": False}}
OBJ_TEXT = ("Pellwater Corporation reported results for the year.\n\n"
            "Quillon Holdings Group serves clients worldwide.\n\n")


@pytest.mark.parametrize("name", FLOWS)
def test_the_obj_seat_votes_the_subject_type(name):
    art = artifact(seat="obj", cell=1.0)
    art["ontology"]["effective_lists"]["COMPANY"].pop("master_data")
    art["ontology"]["effective_lists"]["COMMERCIAL_OFFERING"]["master_data"] = "master/p@t"
    st = run(name, art, master=OBJ_MASTER, text=OBJ_TEXT)
    host = candidates(st)["Quillon Holdings Group"]
    (claim,) = host.attributes["embedded_master"]
    assert claim["predicates"][0]["seat"] == "obj"
    assert [(m.type_name) for m in host.markers if m.family == "embedded_master"] == ["COMPANY"]
    # never naked: the master is written only as the head of the run
    assert claim["naked_bound"] is False and claim["strength"] == 0.5


# ------------------------------------------------------------------ ruling (c)
# a head written only inside its run is unsettled at formation
# (the master-data vote counts from re_observe on); the claim's own master binding
# seats it, for that formation only. Diagnosed on blueprint's T12 ledgers (EM-2/3,
# L3/L5: the head unsettled at formation, typed COMPANY at admit).

INSIDE_TEXT = ("Pellwater Corporation reported results for the year.\n\n"
               "Velmora Quill 7 Pro is sold to clients worldwide.\n\n")
INSIDE_MASTER = {"velmora": {"id": "M-VEL", "type": "COMPANY", "surface": "Velmora",
                             "source": "probe", "confidence": 1.0, "common": False}}


@pytest.mark.parametrize("name", FLOWS)
def test_ruling_c_the_head_is_seated_with_its_master_type(name):
    # naked factor 1.0 so the never-naked host clears the typing floor on its own vote
    st = run(name, artifact(naked=1.0, cell=1.0), master=INSIDE_MASTER, text=INSIDE_TEXT)
    host = candidates(st)["Velmora Quill 7 Pro"]
    head = candidates(st)["Velmora"]
    edges = [r for r in rels(st, "offers") if r["object"] == host.object_id]
    assert len(edges) == 1
    # RE-PINNED 2026-11-11 (ADR-106 Amendment 4): ruling C's INTENT is that the head is
    # seated with its master type. Its master-data vote is now cast BEFORE the one collapse (`master_data_evidence`),
    # so the head is SETTLED when the edge forms: same entities, types and edges as before the amendment (diffed
    # against a `git archive` of f0c852943), and the head's type comes from its own `master_data` marker. On
    # fan-out the claim forms the edge on that verdict (`head_type_basis: verdict`); on discovery the type-signature
    # producer forms it first and the claim raises its support (one edge per fact). The claim-binding basis
    # (`claim_master_binding`) is the path an UNSETTLED head still takes: `test_ruling_c_a_head_whose_master_mass_
    # does_not_settle_it_takes_the_claim_binding` below.
    assert edges[0]["subject"] == head.object_id
    assert "embedded_master" in (edges[0].get("producers") or {})
    assert head.verdict.type_name == "COMPANY"
    assert any(m.family == "master_data" for m in head.markers.live())
    bound = events(st, reason_code="embedded_master_bound")
    support = events(st, reason_code="embedded_master_support")
    assert (bound and bound[0].inputs["head_type_basis"] == "verdict"
            and edges[0]["embedded_master"]["head_type_basis"] == "verdict") or support
    # scoped to the formation: the head's own verdict never comes from the claim
    assert not any(m.family == "embedded_master" for m in head.markers)


#: the input that still reaches ruling C's claim-binding path under ADR-106 Amendment 4 — a
#: master record whose own mass (`master_data` 0.8 x confidence 0.5 = 0.4) does not clear the head type's 0.5 floor,
#: so the head is UNSETTLED when the claim seats it.
INSIDE_MASTER_WEAK = {"velmora": {**INSIDE_MASTER["velmora"], "confidence": 0.5}}


@pytest.mark.parametrize("name", FLOWS)
def test_ruling_c_a_head_whose_master_mass_does_not_settle_it_takes_the_claim_binding(name):
    st = run(name, artifact(naked=1.0, cell=1.0), master=INSIDE_MASTER_WEAK, text=INSIDE_TEXT)
    host = candidates(st)["Velmora Quill 7 Pro"]
    head = candidates(st)["Velmora"]
    (bound,) = events(st, reason_code="embedded_master_bound")
    assert bound.inputs["head_type_basis"] == "claim_master_binding", "the unsettled head takes the claim's binding"
    wire = [r for r in st.get("relationship_candidate")
            if r["predicate"] == "offers" and r["object"] == host.object_id]
    assert wire and wire[0]["embedded_master"]["head_type_basis"] == "claim_master_binding"
    # for THIS formation only: nothing is written to the head's verdict, which stays unsettled, and admission
    # refuses the edge on it (the claim never types the head)
    assert not head.verdict.typed
    assert not [r for r in rels(st, "offers") if r["object"] == host.object_id]
    assert not any(m.family == "embedded_master" for m in head.markers)


@pytest.mark.parametrize("name", FLOWS)
def test_ruling_c_a_settled_head_keeps_its_own_basis(name):
    st = run(name, artifact(cell=1.0))
    (bound,) = events(st, reason_code="embedded_master_bound") or [None]
    if bound is not None:  # discovery: the cue formed the fact first (support)
        assert bound.inputs["head_type_basis"] == "verdict"


# ------------------------------------------------------------------ EM-10 (ruling 1, g8)
# A first-name master alias: "Yenna" is a COMPANY master, "Yenna Okafor" a person.
# The claim fires and its edge is refused, and the head it cut out of the run must
# not graduate as a company on master data alone (ADR-072 endpoint_only).

FIRST_NAME_MASTER = {"yenna": {"id": "M-YEN", "type": "COMPANY", "surface": "Yenna",
                               "source": "probe", "confidence": 1.0, "common": False}}
EM10_TEXT = ("Pellwater Corporation reported results for the year.\n\n"
             "Yenna Okafor joined the board of Pellwater Corporation as chief executive.\n\n")


def _admitted(state):
    return {o.attributes.get("surface"): o for o in state.get("admitted_entity")}


@pytest.mark.parametrize("name", FLOWS)
def test_em10_a_claim_born_head_never_admits_without_the_claims_edge(name):
    st = run(name, artifact(), master=FIRST_NAME_MASTER, text=EM10_TEXT)
    assert events(st, reason_code="embedded_master_claim")
    head = candidates(st)["Yenna"]
    assert head.attributes["endpoint_only"] is True
    assert head.attributes["birth"] == "embedded_master_head"
    assert "Yenna" not in _admitted(st)
    assert [e for e in events(st, "graduation_gate", "endpoint_only")
            if e.object_id == head.object_id]
    # control, flag off: discovery never births the head; fan-out's maker split
    # does, and admits it as a company: "Yenna" is `common: false`, so the BUG-788
    # common gate leaves it -- the known gap, the ADR-108 stoplist class
    off = run(name, artifact(seat=None), master=FIRST_NAME_MASTER, text=EM10_TEXT)
    if name == "d":
        assert "Yenna" not in candidates(off)
    else:
        assert _admitted(off)["Yenna"].verdict.type_name == "COMPANY"   # BUG-788 known gap


# BUG-788: fan-out, flag OFF. A lead the maker split
# alone cuts out is born endpoint_only only when its matched alias is `common: true`.
COMMON_LEAD_MASTER = {"yenna": dict(FIRST_NAME_MASTER["yenna"], common=True)}


def test_bug788_a_common_split_only_lead_is_endpoint_only():
    st = run("f", artifact(seat=None), master=COMMON_LEAD_MASTER, text=EM10_TEXT)
    lead = candidates(st)["Yenna"]
    assert lead.attributes["birth"] == "maker_split_lead" and lead.attributes["endpoint_only"]
    assert "Yenna" not in _admitted(st)
    assert [e for e in events(st, "graduation_gate", "endpoint_only")
            if e.object_id == lead.object_id]


def test_bug788_a_non_common_split_only_lead_keeps_its_birth_the_known_gap():
    st = run("f", artifact(seat=None), master=FIRST_NAME_MASTER, text=EM10_TEXT)
    lead = candidates(st)["Yenna"]
    assert not lead.attributes.get("endpoint_only")
    assert _admitted(st)["Yenna"].verdict.type_name == "COMPANY"


def test_bug788_a_common_lead_also_written_standalone_is_an_ordinary_candidate():
    text = EM10_TEXT + "Yenna said the deal had closed.\n\n"
    st = run("f", artifact(seat=None), master=COMMON_LEAD_MASTER, text=text)
    assert not candidates(st)["Yenna"].attributes.get("endpoint_only")


@pytest.mark.parametrize("name", FLOWS)
def test_em10_a_head_also_written_standalone_is_an_ordinary_candidate(name):
    text = EM10_TEXT + "Yenna said the deal had closed.\n\n"
    st = run(name, artifact(), master=FIRST_NAME_MASTER, text=text)
    head = candidates(st)["Yenna"]
    assert not head.attributes.get("endpoint_only")
