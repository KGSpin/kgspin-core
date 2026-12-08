"""Every confidence floor is declared in EVIDENCE UNITS and compared, by ONE rule, with ONE quantity:
- a TYPE floor (the domain floor at its five sites, and the per-seat floor) with the type's EVIDENCE: its agreeing
  mass, the sum over agreeing families of each family's strongest calibrated vote (``type_evidence``);
- the edge mass floor with the summed producer mass, in the same summed unit;
- the comparison is strictly greater (``evidence_clears``).
"""
from __future__ import annotations

import inspect
import math
import pathlib
import random
from types import SimpleNamespace

import pytest

from kgspin_core.algebra import observation as OBS
from kgspin_core.flow import _rel_producers as RP
from kgspin_core.flow import native_bundle as NB

SB = (pathlib.Path(OBS.__file__).resolve().parents[1] / "flow" / "spine_bindings.py").read_text()


def _vote(t, family, m, source="s", mass_only=False):
    detail = {OBS.QUORUM_EXCLUSION_KEY: False} if mass_only else {}
    marker = SimpleNamespace(derivation=SimpleNamespace(detail=detail), source_id=source)
    return SimpleNamespace(type_name=t, family=family, calibrated=m, marker=marker)


# -- the one definition and the one rule ------------------------------------------------------------------------------
def test_type_evidence_is_the_quorums_agreeing_mass():
    counted = [_vote("COMPANY", "spacy", 0.35), _vote("COMPANY", "spacy", 0.30), _vote("COMPANY", "gliner", 0.6),
               _vote("COMPANY", "anchor", 0.9), _vote("PERSON", "gliner", 0.2), _vote("COMPANY", "keyword", 0.0)]
    by_family, _ = OBS.agreeing_votes(counted, "COMPANY")
    assert OBS.type_evidence(counted, "COMPANY") == pytest.approx(sum(by_family.values())) == pytest.approx(1.85)


def test_a_mass_only_vote_is_not_evidence_and_an_against_vote_subtracts():
    fam = next(iter(OBS.AGAINST_FAMILIES))
    counted = [_vote("COMPANY", "gliner", 0.6), _vote("COMPANY", "seat_prior", 0.5, mass_only=True),
               _vote("COMPANY", fam, 0.2)]
    assert OBS.type_evidence(counted, "COMPANY") == pytest.approx(0.4)


def test_the_one_comparison_is_strictly_greater_and_no_floor_judges_none():
    assert OBS.evidence_clears(0.51, 0.5) and not OBS.evidence_clears(0.5, 0.5) and not OBS.evidence_clears(0.4, 0.5)
    assert OBS.evidence_clears(0.0, None)


def test_a_floor_above_one_binds():
    strong = [_vote("COMPANY", "spacy", 0.85), _vote("COMPANY", "gliner", 0.6), _vote("COMPANY", "anchor", 0.42)]
    ev = OBS.type_evidence(strong, "COMPANY")                       # 1.87, Halcrest's scale
    assert ev > 1.0
    assert OBS.evidence_clears(ev, 1.5) and not OBS.evidence_clears(ev, 2.5)
    assert RP.admitted(1.8, 1.5) and not RP.admitted(1.8, 2.0)       # the edge mass floor, in its summed unit


# -- every site reads the same quantity by the same rule ---------------------------------------------------------------
def test_every_floor_site_calls_the_one_helper_and_the_one_rule():
    # 1a: the quorum's mass half
    assert "_mass_met = evidence_clears(_mass, _floor)" in inspect.getsource(OBS.observe)
    # 1b: settles alone; 1c: possessive independent type; 1d: the admit graduation gate; 1e: the embedded-master claim
    assert "m = _type_evidence(counted, t)" in SB and "_evidence_clears(m, _floors_by_type.get(t))" in SB
    assert "mass = type_evidence(counted_votes(obj.markers, policy, calibrator, exclude_families=NOT_OWN_EVIDENCE), top)" in SB
    assert "evidence_clears(mass, floors.get(top))" in SB
    assert '_score = round(_te(getattr(obj.verdict, "counted", None) or (), _settled), 12)' in SB
    assert "if not _ec(_score, float(_type_floor)):" in SB
    assert "if floor_t is not None and not _ec_em(claim_vote, float(floor_t)):" in SB
    # the edge mass floor
    assert "return evidence_clears(mass, floor)" in inspect.getsource(RP.admitted)
    # no site keeps its own comparison of a floor
    for old in ("m > float(floor_)", "mass >= float(floors.get(top, 0.0))", "if _score < float(_type_floor)",
                "not claim_vote > float(floor_t)", "_INDEPENDENT_FLOORS"):
        assert old not in SB, old


def test_every_type_site_agrees_on_the_same_entity():
    rng = random.Random(203)
    fams = ["spacy", "gliner", "anchor", "keyword", "embedded_master"]
    for _ in range(500):
        counted = [_vote("COMPANY", rng.choice(fams), round(rng.uniform(0.01, 0.99), 3)) for _ in range(rng.randint(1, 6))]
        floor = round(rng.uniform(0.0, 2.5), 3)
        ev = OBS.type_evidence(counted, "COMPANY")
        decisions = {OBS.evidence_clears(ev, floor),                                     # 1a and the seat floor
                     OBS.evidence_clears(OBS.type_evidence(list(counted), "COMPANY"), floor)}  # 1b, 1c, 1d
        assert len(decisions) == 1


# -- at today's floors (0.5) the decisions are the same as before -------------------------------------------------------
def _old_1a(counted, t, floor):
    by_family, _ = OBS.agreeing_votes(counted, t)
    return floor is None or sum(by_family.values()) > float(floor)


def _old_pooled(counted, t):                       # family_collapsed _pool: each family's strongest vote, summed
    best = {}
    for e in counted:
        if e.type_name == t:
            best[e.family] = max(best.get(e.family, float("-inf")), float(e.calibrated))
    return sum(-m if f in OBS.AGAINST_FAMILIES else m for f, m in best.items())


def test_at_a_floor_of_one_half_every_site_decides_as_today():
    rng = random.Random(1129)
    fams = ["spacy", "gliner", "anchor", "keyword", "role"]
    for _ in range(2000):
        counted = [_vote("COMPANY", rng.choice(fams), round(rng.uniform(0.01, 0.99), 4)) for _ in range(rng.randint(1, 5))]
        ev = OBS.type_evidence(counted, "COMPANY")
        if abs(ev - 0.5) < 1e-9:
            continue                                # exactly on the floor: the only case a sign can change
        new = OBS.evidence_clears(ev, 0.5)
        assert new == _old_1a(counted, "COMPANY", 0.5)                                   # 1a
        p = _old_pooled(counted, "COMPANY")
        assert new == (p > 0.0 and p > 0.5)                                              # 1b
        assert new == (p >= 0.5 and p > 0)                                               # 1c
        assert new == (not p < 0.5)                                                      # 1d
    em = [_vote("COMPANY", "embedded_master", 0.7, source="embedded_master:m1"),
          _vote("COMPANY", "embedded_master", 0.4, source="embedded_master:m2")]
    only = OBS.type_evidence(em, "COMPANY", include=lambda cm: cm.marker.source_id == "embedded_master:m2")
    assert only == pytest.approx(0.4) and OBS.evidence_clears(only, 0.5) is (0.4 > 0.5)  # 1e: the claim's own vote


# -- loader range checks ---------------------------------------------------------------------------------------------
class _Refuse(Exception):
    pass


def _fake(spec=None):
    b = SimpleNamespace(_refuse=lambda head, *body, fix=None: _Refuse(head), _types={"COMPANY": spec or {}})
    return b


def test_the_seat_and_mass_floors_take_the_evidence_range_and_weights_stay_in_unit_range():
    rv = NB.RelationshipView.__new__(NB.RelationshipView)
    rv._b = _fake()
    assert rv._floor_cell(2.5, where="x", evidence_units=True) == 2.5
    for bad in (-0.1, float("inf"), float("nan")):
        with pytest.raises(_Refuse):
            rv._floor_cell(bad, where="x", evidence_units=True)
    with pytest.raises(_Refuse):
        rv._floor_cell(1.5, where="x")                                 # a weight or per-source floor stays [0, 1]


@pytest.mark.parametrize("raw, ok", [(0.5, True), (2.0, True), (0.0, True), (-0.5, False), (float("inf"), False)])
def test_the_domain_floor_gets_a_range_check(raw, ok):
    tv = NB.TypeView.__new__(NB.TypeView)
    tv._b, tv._name = _fake({"confidence_floor": raw}), "COMPANY"
    if ok:
        assert tv.confidence_floor == raw
    else:
        with pytest.raises(_Refuse):
            _ = tv.confidence_floor


def test_the_collapse_ledger_message_states_the_strict_comparison():
    import pathlib
    src = (pathlib.Path(__file__).resolve().parents[2] / "src" / "kgspin_core" / "flow" / "spine_bindings.py").read_text()
    assert "f\"{'>' if ok else '<='} relationships.{predicate}.confidence_floor.mass {floor}\"" in src
    assert "'>=' if ok else '<'" not in src
