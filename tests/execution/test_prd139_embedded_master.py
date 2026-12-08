"""PRD-139 — the embedded-master vote: strength cases (A8), pure rule only.

The PRD R2 worked cases at the bootstrap factors (0.5 / 0.5). The engine-level
cases of T7 (the ``obj`` seat, the BUG-779 L1–L9 analogues, the maker split's
deferral, the family registration) join this file with T5/T6, after the
ADR-106/107 amendment is signed (G1).
"""

from __future__ import annotations

import pytest

from kgspin_core.execution._embedded_master import raw_signal, scan_document
from kgspin_core.execution._master_alias_index import MasterAliasIndex
from kgspin_core.flow.spine_bindings import _normalize

BOOT = dict(naked_factor=0.5, common_penalty=0.5)


@pytest.mark.parametrize("case,naked,common,raw", [
    ("naked", True, False, 1.0),
    ("common, never naked", False, True, 0.25),
    ("non-common, not naked", False, False, 0.5),
    ("the common-and-never-naked model-code shape", False, True, 0.25),
    ("naked and common", True, True, 0.5),
    ("common unreported: no penalty", False, None, 0.5),
])
def test_strength_worked_cases(case, naked, common, raw):
    assert raw_signal(naked, common, **BOOT) == raw


@pytest.mark.parametrize("factors", [dict(naked_factor=0.0, common_penalty=0.5),
                                     dict(naked_factor=0.5, common_penalty=0.0)])
def test_strength_factor_zero_casts_nothing(factors):
    assert raw_signal(False, True, **factors) == 0.0


@pytest.mark.parametrize("factors", [dict(naked_factor=1.5, common_penalty=0.5),
                                     dict(naked_factor=0.5, common_penalty=-0.1)])
def test_strength_factor_outside_unit_interval_is_refused(factors):
    with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
        raw_signal(True, False, **factors)


RECORDS = {
    "zentrix": {"id": "M1", "type": "T_HEAD", "surface": "Zentrix", "common": False},
    "pelk": {"id": "M2", "type": "T_HEAD", "surface": "Pelk", "common": True},
    "on": {"id": "M3", "type": "T_HEAD", "surface": "On", "common": True},
}


def test_strength_naked_binding_from_the_scan():
    text = ("Zentrix's results. We ran on the Zentrix Q100 and the Pelk Cortiq-A72 APU. "
            "Data on Pelk servers.")
    scan = scan_document(text, MasterAliasIndex(RECORDS, _normalize))
    fires = {f.host_surface: f for f in scan.fires}
    assert set(fires) == {"Zentrix Q100", "Pelk Cortiq-A72 APU"}
    # a possessive occurrence is a naked mention of the master
    assert fires["Zentrix Q100"].naked_bound and fires["Zentrix Q100"].naked_span == (0, 7)
    # "Pelk servers" — the head is followed by a lower-case word: naked; the lower-case
    # "on" occurrences are no mention of the "On" master at all
    assert fires["Pelk Cortiq-A72 APU"].naked_bound
    assert "M3" not in scan.naked
    assert scan.refused_by_reason() == {"head_not_name_shaped": 2, "no_remainder": 1,
                                        "possessive_clitic": 1}


# ------------------------------------------------------------ the span-stage plan (T5)

from kgspin_core.execution._embedded_master import (  # noqa: E402
    Factors, SeatPlan, plan_claims)

_SEAT = SeatPlan(predicate="offers", seat="subj", mastered_type="COMPANY",
                 other_types=("COMMERCIAL_OFFERING",))
_RECS = {"velmora": {"id": "M-V", "type": "COMPANY", "surface": "Velmora", "common": False},
         "quillon": {"id": "M-Q", "type": "COMMERCIAL_OFFERING", "surface": "Quillon",
                     "common": True}}
_TEXT = "The Velmora Quill 7 Pro ships today."   # run [4, 23), head [4, 11)


def _plan(text=_TEXT, detected=(), seats=(_SEAT,), factors=Factors(0.5, 0.5), scope=None):
    scan = scan_document(text, MasterAliasIndex(_RECS, _normalize))
    return plan_claims(scan, list(seats), factors, list(detected), scope)


def test_plan_a_claim_absorbs_the_inner_detections_but_never_the_head():
    plan = _plan(detected=[(4, 11), (12, 17), (4, 23)])
    (claim,) = plan.claims
    assert claim.run_span == (4, 23) and claim.head_span == (4, 11)
    assert claim.head_surface == "Velmora" and claim.absorbed == ((12, 17),)
    assert claim.marker_types == ("COMMERCIAL_OFFERING",)
    assert claim.strength == 0.5          # never naked, not common
    rec = claim.record()
    assert rec["naked_bound_factor"] == 0.5 and rec["common_alias_penalty"] == 0.5
    assert rec["predicates"][0]["other_types"] == ["COMMERCIAL_OFFERING"]


@pytest.mark.parametrize("span", [(0, 11), (18, 30), (0, 30)])
def test_plan_a_detection_crossing_the_run_refuses_it(span):
    plan = _plan(detected=[span])
    assert not plan.claims and plan.refused_by_reason() == {"straddle": 1}


def test_plan_a_factor_of_zero_births_nothing():
    plan = _plan(factors=Factors(0.0, 0.5))
    assert not plan.claims and plan.refused_by_reason() == {"zero_signal": 1}


def test_plan_a_head_of_a_type_no_flagged_seat_masters_is_seat_unmastered():
    plan = _plan(text="The Quillon Labs Group ships today.")
    assert not plan.claims and plan.refused_by_reason() == {"seat_unmastered": 1}


def test_plan_a_head_inside_a_claimed_run_is_nested():
    seats = (_SEAT, SeatPlan("licenses", "subj", "COMMERCIAL_OFFERING", ("COMPANY",)))
    plan = _plan(text="The Velmora Quillon Max ships today.", seats=seats)
    assert [c.fire.run.surface for c in plan.claims] == ["Velmora Quillon Max"]
    assert plan.refused_by_reason() == {"nested_head": 1}


def test_plan_out_of_scope_runs_are_refused_by_the_caller_scope():
    plan = _plan(scope=lambda a, b: False)
    assert not plan.claims and plan.refused_by_reason() == {"out_of_scope": 1}


def test_plan_the_common_penalty_and_the_naked_binding_multiply():
    plan = _plan(text="Velmora said so. The Velmora Quill 7 Pro ships.",
                 factors=Factors(0.5, 0.25))
    (claim,) = plan.claims
    assert claim.fire.naked_bound and claim.strength == 1.0
    recs = dict(_RECS, velmora=dict(_RECS["velmora"], common=True))
    scan = scan_document("The Velmora Quill 7 Pro ships.", MasterAliasIndex(recs, _normalize))
    (c2,) = plan_claims(scan, [_SEAT], Factors(0.5, 0.25)).claims
    assert c2.strength == 0.125


# ==================================================================== engine level (T7)
# The vote-level BUG-779 analogues, the deferral, the family, and the FP classes,
# on the fan-out probe flow (`f`) — the site BUG-779 was filed on is fan-out's
# `_attach_hit`. Invented names only.

from tests.flow.test_prd139_embedded_master_flow import (  # noqa: E402
    artifact as _flow_artifact, events as _events, run as _run_flow)


def _rec(name, type_="COMPANY", common=False):
    return {"id": f"M-{name.upper()}", "type": type_, "surface": name, "source": "probe",
            "confidence": 1.0, "common": common}


#: one master pack for every L-case: the heads the passages write
L_MASTER = {"velorix": _rec("Velorix"), "sorrel": _rec("Sorrel"),
            "quorvex": _rec("Quorvex"), "arvo": _rec("Arvo")}


def _flow_state(text, flagged=True, master=L_MASTER, art=None):
    art = art if art is not None else _flow_artifact(seat="subj" if flagged else None, cell=1.0)
    return _run_flow("f", art, master=master, text=text)


def _surfaces(state):
    return {o.attributes.get("surface") for o in state.get("entity_candidate")}


def _place(state, vote, nth=1):
    """BUG-779's site: where a model hit cast on the ``nth`` written ``vote`` lands
    (``_attach_hit`` over the flow's candidates), and whether its vote counts."""
    from kgspin_core.flow.spine_bindings import _attach_hit, _candidate_mention_index
    cands = state.get("entity_candidate")
    text = str(state.one("layout_document")["text"])
    at = -1
    for _ in range(nth):
        at = text.index(vote, at + 1)
    out = {}
    counts = {"position": 0, "overlap_over_surface": 0, "identity": 0, "unplaced": 0}
    obj = _attach_hit(_candidate_mention_index(cands),
                      {_normalize(o.attributes["surface"]): o for o in cands}, text,
                      {"start": 0}, {"text": vote, "start": at, "end": at + len(vote)},
                      counts, out=out)
    return (obj.attributes.get("surface") if obj is not None else None), out


def _counted_on(state, vote, nth=1):
    """The surface the vote COUNTS on, or None when it is excluded or unplaced."""
    surface, out = _place(state, vote, nth)
    return surface if surface is not None and out.get("counted") else None


# --- L1, L3, L5: the run is born whole (PRD-139 seams 1 and 3) ---------------------


def test_bug779_L1_prefix_maker_born_whole_and_the_maker_vote_stays_on_the_maker():
    text = "Velorix released the Velorix Quanta line. Velorix grew."
    on, off = _flow_state(text), _flow_state(text, flagged=False)
    assert "Velorix Quanta" in _surfaces(on)
    # today (flag off) the maker split takes the compound apart
    assert "Velorix Quanta" not in _surfaces(off)
    # the maker vote cast on the head counts on the maker, never on the product
    assert _counted_on(on, "Velorix", nth=2) == "Velorix"


def test_bug779_L3_suffix_born_whole_and_the_vote_is_not_diverted_to_the_standalone():
    text = "Runs on Sorrel Pinta Units. Other Units differ."
    on = _flow_state(text)
    assert "Sorrel Pinta Units" in _surfaces(on)
    assert "Sorrel Pinta Units" not in _surfaces(_flow_state(text, flagged=False))
    surface, out = _place(on, "Units", nth=1)
    # the vote's mention is the host (not diverted to the standalone name) ...
    assert surface == "Sorrel Pinta Units"
    # ... and, under ADR-107's rule D14(e) keeps, a suffix vote does not count on it
    assert out["counted"] is False and out["reason"] == "span_mismatch"


def test_bug779_L5_version_overhang_born_whole_and_the_vote_sits_inside_the_host():
    text = "We tested the Quorvex Lumen 3 core."
    on = _flow_state(text)
    assert "Quorvex Lumen 3" in _surfaces(on)
    assert "Quorvex Lumen 3" not in _surfaces(_flow_state(text, flagged=False))
    surface, out = _place(on, "Lumen 3")
    assert surface == "Quorvex Lumen 3"
    assert out["reason"] == "span_mismatch"


# --- L2, L4, L6: today's exclusion, pinned (seams 2 and 4 deferred) ----------------


@pytest.mark.parametrize("flagged", [True, False])
@pytest.mark.parametrize("text, vote", [
    ("The Dravel Kintor engine ships today.", "Dravel"),          # L2
    ("It was built on the Marlo Tessin.", "Tessin"),              # L4
])
def test_bug779_L2_L4_sub_span_votes_stay_span_mismatch(text, vote, flagged):
    st = _flow_state(text, flagged=flagged)
    surface, out = _place(st, vote)
    assert surface is not None and out["counted"] is False
    assert out["reason"] == "span_mismatch"


@pytest.mark.parametrize("flagged", [True, False])
def test_bug779_L6_common_noun_overhang_never_counts(flagged):
    st = _flow_state("Products use Quorvex Halden chips.", flagged=flagged)
    assert _counted_on(st, "Halden chips") is None


# --- L7, L8, L9: never count ---------------------------------------------------------


@pytest.mark.parametrize("flagged", [True, False])
@pytest.mark.parametrize("text, vote", [
    ("Pell Nax= Nax(Tor=0 &amp than before.", "Nax(Tor=0 &amp"),  # L7: across punctuation
    ("We ship the Arvo Senn Tal suite.", "Senn"),                 # L8: middle sub-span
    ("We ship the Ostra Vey toolkit.", "the Ostra Vey toolkit"),  # L9: super-span
])
def test_bug779_L7_L8_L9_never_count(text, vote, flagged):
    st = _flow_state(text, flagged=flagged)
    assert _counted_on(st, vote) is None


# --- the maker split defers; one edge per fact (A10) ---------------------------------


def _with_compound_formation(art):
    art["compound_formation"] = {"predicate": "offers", "from": "lead", "to": "remainder",
                                 "enabled": True}
    return art


DEFER_TEXT = ("Pellwater Corporation reported results for the year.\n\n"
              "Pellwater Corporation acquired Orlith Corporation in March.\n\n"
              "Orlith Corporation Quill 7 Pro is sold to clients worldwide.\n\n")
DEFER_MASTER = {"orlith corporation": _rec("Orlith Corporation")}


def test_defer_compound_formation_never_fires_on_an_embedded_host():
    st = _flow_state(DEFER_TEXT, master=DEFER_MASTER,
                     art=_with_compound_formation(_flow_artifact(cell=1.0)))
    host = next(o for o in st.get("entity_candidate")
                if o.attributes.get("surface") == "Orlith Corporation Quill 7 Pro")
    assert not host.attributes.get("compound_occurrences")
    assert _events(st, "mention_cluster", "deferred_to_embedded_master")
    assert not [e for e in _events(st, "compound_formation", "compound_formation_bound")
                if host.object_id in (e.inputs.get("object"), e.inputs.get("subject"))]
    edges = [r for r in st.get("admitted_relationship")
             if r["predicate"] == "offers" and r["object"] == host.object_id]
    assert len(edges) == 1 and edges[0]["formation"] == "embedded_master"


def test_defer_one_edge_per_adr099_key():
    from kgspin_core.relation_direction import edge_key
    st = _flow_state(DEFER_TEXT + "Orlith Corporation Quill 7 Pro is sold again.\n\n",
                     master=DEFER_MASTER, art=_with_compound_formation(_flow_artifact(cell=1.0)))
    keys = [edge_key(r["subject"], r["predicate"], r["object"], "directed")
            for r in st.get("admitted_relationship")]
    assert len(keys) == len(set(keys))
    assert _events(st, reason_code="embedded_master_support")


# --- the family (T6) -------------------------------------------------------------------


def test_family_is_registered_scoreless_with_a_resolving_read_site():
    from kgspin_core.capabilities.evidence_families import EVIDENCE_FAMILIES
    from kgspin_core.execution.typing_policy import family_of
    spec = EVIDENCE_FAMILIES["embedded_master"]
    assert spec.scored is False and spec.default_weight is None
    assert set(spec.emitted_by_steps) == {"coalesce_slugs", "detect_entities"}
    module, symbol = spec.read_site.split("::")
    import importlib
    mod = importlib.import_module(module.replace("/", ".").removesuffix(".py"))
    assert callable(getattr(mod, symbol))
    assert family_of("embedded_master") == "embedded_master"


def test_family_cell_is_refused_when_absent_and_scales_the_raw_signal():
    from kgspin_core.algebra import Calibrator, Derivation, EvidenceMarker
    from kgspin_core.algebra.calibration import CalibrationError
    marker = EvidenceMarker(source_id="embedded_master:M-X", family="embedded_master",
                            type_name="COMMERCIAL_OFFERING", raw_score=0.5,
                            derivation=Derivation("embedded_master"))
    with pytest.raises(CalibrationError, match="embedded_master"):
        Calibrator({"COMMERCIAL_OFFERING": {"gliner": {"value": 0.7, "lineage": "bootstrap"}}}
                   ).calibrate(marker)
    cal = Calibrator({"COMMERCIAL_OFFERING": {
        "embedded_master": {"value": 0.5, "lineage": "bootstrap"}}}).calibrate(marker)
    assert cal.calibrated == pytest.approx(0.25)


# --- FP classes (i) residue, (iv) headline, (v) cell crossing --------------------------


FP_MASTER = {"velorix": _rec("Velorix"), "velorix inc": _rec("Velorix Inc.")}


def _claims(state):
    return [e for e in _events(state, reason_code="embedded_master_claim")]


def test_fp_i_legal_name_residue_never_fires_in_the_engine():
    st = _flow_state("Velorix Inc. reported results. Velorix Inc. grew again.", master=FP_MASTER)
    assert not _claims(st)
    (summary,) = _events(st, reason_code="embedded_master_summary")
    assert set(summary.inputs["refused_by_reason"]) == {"no_remainder"}


def test_fp_iv_a_headline_line_never_runs_into_the_body():
    st = _flow_state("Velorix Results\n\nRevenue Grew in the quarter.", master=FP_MASTER)
    assert [e.inputs["host"] for e in _claims(st)] == ["Velorix Results"]


def test_fp_v_a_table_cell_boundary_ends_the_run():
    st = _flow_state("Segment\tVelorix\tProducts QRT VLX\n\nVelorix  Products Group",
                     master=FP_MASTER)
    assert not _claims(st)


# --- W1 finding (arXiv 2308.02749): a dash glued to the head -------------------------


@pytest.mark.parametrize("text", ["The APU) -Velmora Quill 7 runs it.",
                                  "Built on —Velmora Quill 7 today."])
def test_a_glued_dash_never_empties_the_head(text):
    recs = {"velmora": {"id": "M-V", "type": "COMPANY", "surface": "Velmora", "common": False}}
    index = MasterAliasIndex(recs, _normalize)
    (hit,) = index.heads(text)
    assert text[hit.start:hit.end] == "Velmora"
    (claim,) = plan_claims(scan_document(text, index), [_SEAT], Factors(0.5, 0.5)).claims
    assert claim.head_surface == "Velmora" and claim.fire.run.surface == "Velmora Quill 7"
    assert claim.record()["head"] == "Velmora"


def test_an_inner_dash_is_not_an_edge():
    recs = {"velmora": {"id": "M-V", "type": "COMPANY", "surface": "Velmora", "common": False}}
    # "Velmora-based" is one token whose words are "velmora based": no alias ends on it
    assert MasterAliasIndex(recs, _normalize).heads("A Velmora-based Quill design.") == []
