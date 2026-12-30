"""Observation aggregation variants.

Measured motivation, from the JNJ ledger: `default:johnson johnson` carried 152
markers (62 spaCy + 89 GLiNER observation contexts) and TWO survived A12;
across the document 3,884 markers reduced to 776 — 80.0% of distinct span
observations discarded at observation. A12 was ratified to kill PATH
multiplicity; keying on the bare family name killed SPAN multiplicity too.

`family_collapsed` is the default and must stay exactly today's behaviour.
"""

from __future__ import annotations

import math

import pytest

from kgspin_core.algebra.calibration import Calibrator
from kgspin_core.algebra.dedupe import dedupe, dedupe_key_for
from kgspin_core.algebra.markers import Derivation, EvidenceMarker, MarkerArray
from kgspin_core.algebra.observation import LOG_ODDS_CAP, _pool
from kgspin_core.capabilities.contracts import (
    AGGREGATIONS,
    DEFAULT_AGGREGATION,
    ContractViolation,
    ObservationPolicy,
    validate_observation_policy,
)

WEIGHTS = {"COMPANY": {f: 0.7 for f in
                       ("spacy", "gliner", "keyword", "anchor", "master_data",
                        "fingerprint")}}


def _markers(n, family="spacy", contexts=True):
    arr = MarkerArray()
    out = []
    for i in range(n):
        detail = {"score_source": family}
        if contexts:
            detail["observation_context"] = f"sent:{i}"
        out.append(arr.append(EvidenceMarker(
            source_id=family, family=family, type_name="COMPANY",
            raw_score=1.0, derivation=Derivation("model_ner", detail=detail),
        )))
    return [Calibrator(WEIGHTS).calibrate(m) for m in out]


# --- the enum -------------------------------------------------------------


def test_the_default_is_family_collapsed():
    assert DEFAULT_AGGREGATION == "family_collapsed"
    assert AGGREGATIONS[0] == "family_collapsed"


def test_a_policy_without_aggregation_still_validates():
    """Every ratified flow predates the knob; a missing key is the default,
    not a contract violation."""
    p = validate_observation_policy({
        "quorum_min_families": 2,
        "dominance": {"test": "ratio", "threshold": 1.25},
        "abstention": ["UNKNOWN", "AMBIGUOUS"],
        "protection": [],
        "k_truncation": 5,
        "cut_name_master_min_families": 1,
    }, where="test")
    assert p.aggregation == "family_collapsed"


def test_an_unknown_aggregation_is_refused():
    with pytest.raises(ContractViolation) as e:
        validate_observation_policy({
            "quorum_min_families": 2,
            "dominance": {"test": "ratio", "threshold": 1.25},
            "abstention": ["UNKNOWN"], "protection": [], "k_truncation": 5,
            "cut_name_master_min_families": 1, "aggregation": "vibes",
        }, where="test")
    assert "aggregation" in str(e.value)


# --- (1) the span-aware A12 key -------------------------------------------


def test_family_collapsed_keeps_one_marker_per_family():
    """TODAY'S BEHAVIOUR, unchanged: 62 observations of one surface count once."""
    result = dedupe(_markers(62), "family_collapsed")
    assert len(result.kept) == 1
    assert len(result.suppressed) == 61


def test_span_pooled_keeps_distinct_observations():
    """The fidelity fix: distinct spans survive."""
    result = dedupe(_markers(62), "span_pooled_bounded")
    assert len(result.kept) == 62, "distinct span observations were collapsed"
    assert not result.suppressed


def test_path_duplicates_still_die_under_the_span_aware_key():
    """A12's ratified purpose is preserved: the SAME observation reaching the
    array twice through different paths still collapses."""
    arr = MarkerArray()
    same = [arr.append(EvidenceMarker(
        source_id="spacy", family="spacy", type_name="COMPANY", raw_score=1.0,
        derivation=Derivation("model_ner",
                              detail={"observation_context": "sent:7"}),
    )) for _ in range(5)]
    cal = [Calibrator(WEIGHTS).calibrate(m) for m in same]
    result = dedupe(cal, "span_pooled_bounded")
    assert len(result.kept) == 1, "five paths to ONE observation must collapse"
    assert len(result.suppressed) == 4


def test_a_marker_without_context_falls_back_to_the_collapsed_key():
    """No span recorded is not the same as a distinct span. A marker that
    cannot say where it was observed must not become unique by default."""
    result = dedupe(_markers(10, contexts=False), "span_pooled_bounded")
    assert len(result.kept) == 1


def test_the_key_shape_differs_only_under_span_aware_modes():
    m = _markers(1)[0]
    # decision 2026-09-17: the TYPE joins the key under every aggregation (one
    # claim per source AND type); the observation context joins it only under
    # the span-aware modes.
    source_id, claim_class = m.marker.dedupe_key
    assert dedupe_key_for(m, "family_collapsed") == (source_id, m.type_name, claim_class)
    assert dedupe_key_for(m, "span_pooled_bounded") != dedupe_key_for(m, "family_collapsed")


# --- (2) bounded pooling ---------------------------------------------------


def test_multiplicity_cannot_run_away():
    """THE property the decision names: 152 markers must NOT sum to ~100."""
    pooled = _pool(_markers(152), "span_pooled_bounded")
    assert pooled["COMPANY"] <= 1.0
    assert pooled["COMPANY"] <= 1 / (1 + math.exp(-LOG_ODDS_CAP)) + 1e-9
    # The same array under `family_collapsed` WAS the runaway the decision forbids
    # (it summed to 106.4). A later fix retracted the plain sum: a family adds its
    # strongest single vote once, so multiplicity cannot run away there either.
    summed = _pool(_markers(152), "family_collapsed")
    assert summed["COMPANY"] == pytest.approx(0.7)


def test_pooling_has_diminishing_returns_and_stays_ordered():
    two = _pool(_markers(2), "span_pooled_bounded")["COMPANY"]
    ten = _pool(_markers(10), "span_pooled_bounded")["COMPANY"]
    many = _pool(_markers(152), "span_pooled_bounded")["COMPANY"]
    assert two < ten < many, "more evidence must still mean more mass"
    assert (ten - two) > (many - ten), "returns must diminish"


def test_family_collapsed_pools_each_familys_strongest_vote():
    """A fix of 2026-09-16 retracts "summation, exactly as before": the pool is
    the quantity the quorum settles on — per type, each family's strongest
    single vote, summed over families. Three votes of one family weigh one."""
    assert _pool(_markers(3), "family_collapsed")["COMPANY"] == pytest.approx(0.7)


# --- a family weighted 0 contributes NO mass -----------------


def _weights(**company_cells):
    """The tuner's grid moves ONE cell — ontology.COMPANY.evidence_weights.<family>.
    CORPORATE_LEADER keeps its own weights, which is what makes the lever a
    lever: it changes COMPANY's mass relative to a competing type's."""
    base = {f: 0.7 for f in ("spacy", "gliner", "keyword", "anchor", "master_data", "fingerprint")}
    company = dict(base); company.update(company_cells)
    return {"COMPANY": company, "CORPORATE_LEADER": dict(base)}


def _one(family, type_name="COMPANY", raw=1.0):
    arr = MarkerArray()
    arr.append(EvidenceMarker(source_id=family, family=family, type_name=type_name, raw_score=raw,
                              derivation=Derivation("model_ner", detail={"score_source": family})))
    return arr


def test_calibration_applies_the_weight_multiplicatively_and_never_clamps_zero():
    """(a) the weight scales the marker's mass; 0.0 is honoured, not defaulted to 1.0."""
    for w in (0.0, 0.25, 0.5, 0.75, 1.0):
        marker = next(iter(_one("spacy")))
        c = Calibrator(_weights(spacy=w),
                       type_paths={"COMPANY": "ontology.ORG.COMPANY"}).calibrate(marker)
        assert c.calibrated == pytest.approx(w * 1.0)
        # the basis names the FULLY-QUALIFIED YAML path.
        assert c.basis_ref == "ontology.ORG.COMPANY.evidence_weights.spacy"


def test_a_family_weighted_zero_cannot_settle_a_candidate_alone():
    """(b) 0.0 -> no mass: the type is not a claim, so the candidate abstains."""
    from kgspin_core.algebra.observation import STATE_TYPED, STATE_UNKNOWN, observe  # noqa: PLC0415
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
    dead = observe(_one("spacy"), policy, Calibrator(_weights(spacy=0.0)))
    assert dead.state == STATE_UNKNOWN and dead.distribution == () and dead.active_families == ()
    dropped = [e for e in dead.events if e.mechanism == "aggregation_policy" and e.outcome == "refused"]
    assert dropped and dropped[0].inputs["zero_mass_types"] == ["COMPANY"], "the drop is ledgered, never silent"
    live = observe(_one("spacy"), policy, Calibrator(_weights(spacy=0.25)))
    assert live.state == STATE_TYPED and live.type_name == "COMPANY", "any positive weight still settles"


def test_a_zero_weighted_family_beside_a_live_one_leaves_the_live_one_carrying_it():
    from kgspin_core.algebra.observation import STATE_TYPED, observe  # noqa: PLC0415
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
    arr = MarkerArray()
    for family in ("spacy", "gliner"):
        arr.append(EvidenceMarker(source_id=family, family=family, type_name="COMPANY", raw_score=1.0,
                                  derivation=Derivation("model_ner", detail={"score_source": family})))
    v = observe(arr, policy, Calibrator(_weights(spacy=0.0, gliner=0.8)))
    assert v.state == STATE_TYPED and v.type_name == "COMPANY"
    assert v.distribution == (("COMPANY", pytest.approx(0.8)),)
    assert v.active_families == ("gliner",), "the dead family is not independent support for a quorum"


def test_the_weight_is_only_a_lever_where_the_type_competes():
    """(c) the rubric fact: the weight keys (type, family), so it moves a verdict
    only when the candidate's universe holds a COMPETING type. With one type the
    dominance test is uncontested at every magnitude."""
    from kgspin_core.algebra.observation import observe  # noqa: PLC0415
    policy = ObservationPolicy(1, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 5, 1)
    alone = {w: observe(_one("spacy"), policy, Calibrator(_weights(spacy=w))) for w in (0.25, 0.5, 0.75, 1.0)}
    assert {(v.state, v.type_name) for v in alone.values()} == {("typed", "COMPANY")}
    assert {v.dominance for v in alone.values()} == {float("inf")}, "uncontested at every magnitude"
    seen = set()
    for w in (0.25, 0.5, 0.75, 1.0):
        arr = MarkerArray()
        for type_name in ("COMPANY", "CORPORATE_LEADER"):
            arr.append(EvidenceMarker(source_id="spacy:" + type_name, family="spacy", type_name=type_name,
                                      raw_score=1.0, derivation=Derivation("model_ner", detail={"score_source": "spacy"})))
        v = observe(arr, policy, Calibrator(_weights(spacy=w)))
        seen.add((v.state, v.type_name))
    assert len(seen) > 1, f"with a competing type the lever moves the verdict: {seen}"
