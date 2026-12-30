"""T1 INVARIANTS, under adversarial input.

Tier 1 of the definition of working:

    INVARIANTS hold under adversarial tests (no verdict bypasses the pool;
    marker arrays never destroyed; induced oscillation terminates at the leash;
    claim-class dedupe holds).

One module per invariant would scatter them; they are the acceptance bar as a
set, so they are asserted as a set.
"""

from __future__ import annotations

import pytest

from kgspin_core.algebra import (
    STATE_TYPED,
    STATE_UNKNOWN,
    Calibrator,
    Derivation,
    EvidenceMarker,
    MarkerArray,
    ObservationError,
    TypedObject,
    observe,
    re_observe,
)
from kgspin_core.algebra.dedupe import COLLISION_RULE
from kgspin_core.capabilities.contracts import ObservationPolicy, ReEntryLeashes

POLICY = ObservationPolicy(
    quorum_min_families=2,
    dominance_test="ratio",
    dominance_threshold=1.25,
    abstention=("UNKNOWN", "AMBIGUOUS"),
    protection=("identity_confirmed_entropy_lock",),
    k_truncation=5,
    cut_name_master_min_families=1,
)

LEASHES = ReEntryLeashes(
    passes=3, monotone="strictly_improving", retraction="derived_markers",
    min_independent_sources=2,
)

WEIGHTS = {
    "COMPANY": {"spacy": 0.8, "gliner": 0.7, "keyword": 0.5, "anchor": 0.9, "master_data": 1.0, "fingerprint": 0.4},
    "PERSON": {"spacy": 0.8, "gliner": 0.7, "keyword": 0.5, "anchor": 0.9, "master_data": 1.0, "fingerprint": 0.4},
    "CORPORATE_LEADER": {"spacy": 0.8, "gliner": 0.7, "keyword": 0.5, "anchor": 0.9, "master_data": 1.0, "fingerprint": 0.4},
}


def calibrator():
    return Calibrator(WEIGHTS)


def array(*markers):
    return MarkerArray(markers)


# --- INVARIANT 1: no verdict bypasses the pool ------------------------------


def test_a_single_family_cannot_produce_a_verdict_however_strong():
    """The singleton-vocabulary defeat, closed by construction.

    WS-A pinned the old failure: one above-floor signal produced a singleton
    vocabulary which normalized to exactly 1.0, so a lone keyword hit reported
    confidence 1.000.  Quorum counts FAMILIES, so no amount of mass from one
    family reaches a verdict.
    """
    markers = array(
        EvidenceMarker("spacy", "spacy", "COMPANY", 1.0),
        EvidenceMarker("spacy_second_pass", "spacy", "COMPANY", 1.0),
    )
    verdict = observe(markers, POLICY, calibrator())
    assert verdict.state == STATE_UNKNOWN
    assert verdict.reason == "quorum_not_met"
    assert verdict.active_families == ("spacy",)


def test_master_data_is_a_voter_not_a_finalizer():
    """MODEL s4: 'NO FINALIZER CLASS -- every mechanism (master data included)
    emits evidence adjudicated by thresholds.'

    A master_data marker alone is one family, so it abstains like anything else.
    Under the old finalizer design it would have overwritten the verdict.
    """
    markers = array(EvidenceMarker("master_data:lei", "master_data", "COMPANY", 1.0))
    verdict = observe(markers, POLICY, calibrator())
    assert verdict.state == STATE_UNKNOWN


def test_the_pool_abstains_rather_than_typing_when_no_verdict_is_available():
    """If a policy withholds the abstention the pool needs, it raises.

    Typing anyway would convert an honest abstention into a verdict -- the
    precise failure the T3 abstention envelope exists to catch.
    """
    narrow = ObservationPolicy(2, "ratio", 1.25, ("AMBIGUOUS",), (), 5, 1)
    markers = array(EvidenceMarker("spacy", "spacy", "COMPANY", 0.9))
    with pytest.raises(ObservationError, match="abstention"):
        observe(markers, narrow, calibrator())


# --- INVARIANT 2: marker arrays are never destroyed -------------------------


def test_observation_does_not_touch_the_array():
    markers = array(
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.6),
        EvidenceMarker("kw:mr", "keyword", "PERSON", 0.8),
    )
    before = markers.fingerprint()
    verdict = observe(markers, POLICY, calibrator())
    assert verdict.state == STATE_TYPED
    assert markers.fingerprint() == before
    assert len(markers) == 3


def test_retraction_annotates_and_never_deletes():
    markers = array(EvidenceMarker("spacy", "spacy", "COMPANY", 0.9))
    marker_id = markers.all()[0].marker_id
    markers.retract(marker_id, pass_index=1, reason="derivation_stale")
    assert len(markers) == 1, "the marker survives its own retraction"
    assert markers.all()[0].retracted
    assert markers.live() == ()


def test_the_array_offers_no_way_to_remove_a_marker():
    """Structural, not behavioural: 'never destroyed' must not depend on nobody
    calling the destroying method."""
    for forbidden in ("remove", "pop", "clear", "merge", "__delitem__", "__setitem__"):
        assert not hasattr(MarkerArray, forbidden), forbidden


def test_double_retraction_is_an_error_not_a_no_op():
    markers = array(EvidenceMarker("spacy", "spacy", "COMPANY", 0.9))
    marker_id = markers.all()[0].marker_id
    markers.retract(marker_id, pass_index=1, reason="stale")
    with pytest.raises(ValueError, match="already retracted"):
        markers.retract(marker_id, pass_index=2, reason="stale")


def test_the_full_distribution_survives_k_truncation():
    """keep_distribution is an invariant; k_truncation bounds only the universe
    CARRIED FORWARD."""
    tight = ObservationPolicy(2, "ratio", 1.25, ("UNKNOWN", "AMBIGUOUS"), (), 1, 1)
    markers = array(
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.9),
        EvidenceMarker("gl", "gliner", "PERSON", 0.5),
        EvidenceMarker("anc", "anchor", "CORPORATE_LEADER", 0.2),
    )
    verdict = observe(markers, tight, calibrator())
    assert len(verdict.universe) == 1
    assert len(verdict.distribution) == 3
    assert verdict.to_ledger()["keep_distribution"] is True


# --- INVARIANT 3: claim-class dedupe holds ----------------------------------


def test_one_source_counts_once_within_a_claim_class():
    """A12: 'never twice within a claim class through any path'."""
    markers = array(
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),  # the same source again
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.5),
    )
    verdict = observe(markers, POLICY, calibrator())
    counted = [m.source_id for m in verdict.counted]
    assert counted.count("spacy") == 1
    assert verdict.dedupe_result.to_ledger()["suppressed"], "the leash firing is in the ledger"


def test_a_laundered_second_path_cannot_reinforce_its_own_source():
    """The same source arriving by a derived path is still that source."""
    markers = array(
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker(
            "spacy", "spacy", "COMPANY", 0.9,
            derivation=Derivation("rel_endpoint", (("other", 0),)),
        ),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.5),
    )
    verdict = observe(markers, POLICY, calibrator())
    assert len([m for m in verdict.counted if m.source_id == "spacy"]) == 1


def test_one_source_may_back_one_typing_claim_and_one_rel_presence_claim():
    """The other half of A12: the classes are independent."""
    from kgspin_core.algebra import CLAIM_REL_PRESENCE, CLAIM_TYPING

    markers = array(
        EvidenceMarker("anc:serves_as", "anchor", "CORPORATE_LEADER", 0.8),
        EvidenceMarker(
            "anc:serves_as", "anchor", "CORPORATE_LEADER", 0.8,
            claim_class=CLAIM_REL_PRESENCE,
        ),
    )
    typing = observe(markers, POLICY, calibrator(), claim_class=CLAIM_TYPING)
    rel = observe(markers, POLICY, calibrator(), claim_class=CLAIM_REL_PRESENCE)
    assert len(typing.counted) == 1
    assert len(rel.counted) == 1, "the rel-presence claim was not eaten by the typing one"


def test_dedupe_is_order_independent():
    """The reason COLLISION_RULE is max-calibrated and not 'first wins'.

    Same markers, opposite emission order, same verdict -- which the ratified
    determinism probe ('same input -> same output') requires of any producer
    that does not declare an order.
    """
    assert COLLISION_RULE == "max_calibrated"
    strong = EvidenceMarker("spacy", "spacy", "COMPANY", 0.9)
    weak = EvidenceMarker("spacy", "spacy", "PERSON", 0.2)
    other = EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.5)
    forward = observe(array(strong, weak, other), POLICY, calibrator())
    backward = observe(array(weak, strong, other), POLICY, calibrator())
    assert forward.state_label == backward.state_label
    assert forward.distribution == backward.distribution


# --- INVARIANT 4: induced oscillation terminates at the leash ---------------


def test_induced_oscillation_terminates():
    """Two objects, each derived from the other, primed to flip forever.

    Under ``strictly_improving`` a verdict may only move to a STRICTLY greater
    mass, so an A->B->A cycle cannot close: the second move would need to exceed
    a mass that already exceeded it.  The pass bound is a backstop, not the
    mechanism.
    """
    a = TypedObject("a", array(
        EvidenceMarker("spacy", "spacy", "COMPANY", 0.9),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.9),
        EvidenceMarker("anc:a", "anchor", "PERSON", 0.9,
                       derivation=Derivation("cross", (("b", 0),))),
    ))
    b = TypedObject("b", array(
        EvidenceMarker("spacy", "spacy", "PERSON", 0.9),
        EvidenceMarker("kw:mr", "keyword", "PERSON", 0.9),
        EvidenceMarker("anc:b", "anchor", "COMPANY", 0.9,
                       derivation=Derivation("cross", (("a", 0),))),
    ))
    cal = calibrator()
    a.verdict = observe(a.markers, POLICY, cal)
    b.verdict = observe(b.markers, POLICY, cal)

    result = re_observe([a, b], POLICY, LEASHES, cal)

    assert result.passes_run <= LEASHES.passes
    # Every recorded move is justified in the ledger; nothing flipped twice
    # within one pass.
    for pass_index in range(1, result.passes_run + 1):
        moved = [r for r in result.records if r.pass_index == pass_index and r.moved]
        assert len({r.object_id for r in moved}) == len(moved), (
            "a verdict may change at most ONCE per pass"
        )


def test_strictly_improving_refuses_an_equal_mass_challenger():
    """Equality does not move a verdict.

    Reaching this guard takes a ``share`` dominance test: under ``ratio`` with a
    threshold >= 1, a typed candidate's mass already strictly exceeds every
    other type's, so the guard is unreachable by construction.  Under ``share``
    two types can tie and still clear the threshold, and then the incumbent must
    hold -- which is the property that kills oscillation with no type ordering.
    """
    share_policy = ObservationPolicy(
        quorum_min_families=2,
        dominance_test="share",
        dominance_threshold=0.4,
        abstention=("UNKNOWN", "AMBIGUOUS"),
        protection=(),
        k_truncation=5,
        cut_name_master_min_families=1,
    )
    flat = Calibrator({t: {f: 1.0 for f in ("spacy", "gliner", "keyword", "anchor")}
                       for t in ("COMPANY", "PERSON")})

    obj = TypedObject("x", array(
        EvidenceMarker("spacy", "spacy", "PERSON", 0.5),
        EvidenceMarker("kw:mr", "keyword", "PERSON", 0.5),
    ))
    obj.verdict = observe(obj.markers, share_policy, flat)
    assert obj.verdict.state == STATE_TYPED and obj.verdict.type_name == "PERSON"

    # COMPANY now pools to EXACTLY the same mass, and sorts ahead on name.
    obj.markers.append(EvidenceMarker("gl", "gliner", "COMPANY", 0.5))
    obj.markers.append(EvidenceMarker("anc", "anchor", "COMPANY", 0.5))
    result = re_observe([obj], share_policy, LEASHES, flat)

    assert obj.verdict.type_name == "PERSON", "the incumbent held"
    assert any("strictly_improving" in (r.blocked_reason or "") for r in result.records), (
        "the leash must be visible in the ledger, not merely effective"
    )


def test_a_strictly_greater_challenger_does_move_the_verdict():
    """The leash restrains; it does not freeze.  A promotion backed by strictly
    greater calibrated evidence is exactly what re-entry exists to allow."""
    obj = TypedObject("x", array(
        EvidenceMarker("spacy", "spacy", "PERSON", 0.4),
        EvidenceMarker("kw:mr", "keyword", "PERSON", 0.3),
    ))
    cal = calibrator()
    obj.verdict = observe(obj.markers, POLICY, cal)
    assert obj.verdict.type_name == "PERSON"

    obj.markers.append(EvidenceMarker("anc:serves_as", "anchor", "CORPORATE_LEADER", 1.0))
    obj.markers.append(EvidenceMarker("kw:ceo", "keyword", "CORPORATE_LEADER", 1.0))
    re_observe([obj], POLICY, LEASHES, cal)
    assert obj.verdict.type_name == "CORPORATE_LEADER"
    assert obj.verdict.generation == 1, "a moved verdict bumps its generation"


def test_an_entropy_locked_verdict_does_not_move():
    """protection: identity_confirmed_entropy_lock -- a POLICY property."""
    obj = TypedObject("x", array(
        EvidenceMarker("master_data:lei", "master_data", "COMPANY", 1.0),
        EvidenceMarker("kw:inc", "keyword", "COMPANY", 0.9),
    ))
    cal = calibrator()
    obj.verdict = observe(obj.markers, POLICY, cal)
    assert obj.verdict.locked

    obj.markers.append(EvidenceMarker("spacy", "spacy", "PERSON", 1.0))
    obj.markers.append(EvidenceMarker("gl", "gliner", "PERSON", 1.0))
    obj.markers.append(EvidenceMarker("anc", "anchor", "PERSON", 1.0))
    result = re_observe([obj], POLICY, LEASHES, cal)
    assert obj.verdict.type_name == "COMPANY"
    assert any("entropy_lock" in (r.blocked_reason or "") for r in result.records)
