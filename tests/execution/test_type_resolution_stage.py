"""Shared credibility type-resolution stage — .

Covers FLEET-ADR-049 Phase 1: the pipeline-agnostic type-resolution stage
(``type_resolution.py``), the bundle-coupled signal gatherers
(``type_signal_gather.py``), document-level reconciliation
(``discovery_typing.py``), and the GST PERSON-leak fix.
"""

from __future__ import annotations

import pytest

from kgspin_core.execution.credibility import (
    DEFAULT_CREDIBILITY_WEIGHTS,
    TechniqueVote,
)
from kgspin_core.execution import type_resolution as tr
from kgspin_core.execution.type_resolution import (
    CORRELATION_DISCOUNT,
    TypeSignal,
    UNKNOWN_TYPE,
    consolidate_signals,
    resolve_entity_type,
)

# --------------------------------------------------------------------------
# TEST(S) REMOVED WITH THEIR
# SUBJECT (pass 2). Each exercised code this sprint deleted; every one was
# confirmed by `pytest --tb=line` to fail on a ModuleNotFoundError naming a
# deleted module, not on an assertion.
#
# Removed:
#   test_reconcile_deep_collapses_three_types_per_drug
#   test_reconcile_deep_floored_model_only_token_is_unknown
# --------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Within-technique consolidation (technique-correlation-scheme.md Decision A)
# ---------------------------------------------------------------------------


def test_consolidate_single_technique_single_type():
    """One technique agreeing with itself passes its mean signal through."""
    sigs = [TypeSignal("gliner", "ORGANIZATION", 0.8)] * 4
    votes = consolidate_signals(sigs)
    assert len(votes) == 1
    assert votes[0].technique == "gliner"
    assert votes[0].type_name == "ORGANIZATION"
    assert votes[0].raw_signal == pytest.approx(0.8)


def test_consolidate_flip_flop_is_agreement_discounted():
    """A technique that disagrees with itself keeps its modal type at a
    signal scaled down by how often it flip-flopped — it cannot cast one
    vote per type it ever guessed."""
    sigs = (
        [TypeSignal("gliner", "CORPORATE_LEADER", 0.6)] * 6
        + [TypeSignal("gliner", "COMMERCIAL_OFFERING", 0.7)] * 3
    )
    votes = consolidate_signals(sigs)
    assert len(votes) == 1, "a flip-flopping technique still casts exactly ONE vote"
    assert votes[0].type_name == "CORPORATE_LEADER"  # modal
    # consolidated = (6 * 0.6) / 9 total observations
    assert votes[0].raw_signal == pytest.approx((6 * 0.6) / 9)


def test_consolidate_multiple_techniques_one_vote_each():
    sigs = [
        TypeSignal("gliner", "ORGANIZATION", 0.5),
        TypeSignal("gliner", "ORGANIZATION", 0.5),
        TypeSignal("keyword", "DRUG", 1.0),
        TypeSignal("semantic_anchor", "DRUG", 1.0),
    ]
    votes = consolidate_signals(sigs)
    assert {v.technique for v in votes} == {"gliner", "keyword", "semantic_anchor"}


# ---------------------------------------------------------------------------
# resolve_entity_type — the headline cases
# ---------------------------------------------------------------------------


def test_flip_flopping_model_plus_lone_keyword_now_abstains():
    """FLIPPED by WS-B-alpha B1. Was
    ``test_drug_brand_resolves_to_drug_not_gliner_misfire``.

    The headline case from technique-correlation-scheme.md §3: GLiNER
    flip-flops a drug brand across three types while a coherent keyword vote
    says DRUG.

    **Before:** the keyword vote won the pool and the stage resolved DRUG.
    **After:** it abstains — and the arithmetic is worth stating, because it is
    not "quorum is strict", it is "there was only ever one credible family".

    GLiNER's nine observations consolidate to ONE agreement-discounted vote
    (modal CORPORATE_LEADER at 2.45/9 = 0.272), whose mass 0.70 x 0.272 = 0.19
    falls BELOW gliner's 0.30 credibility floor. So GLiNER is not an active
    family at all; the keyword family stands alone, and one family cannot make
    quorum.

    This is the recall cost of ``q_min = 2`` stated honestly: a single strong
    keyword against an incoherent model is no longer enough to type. VP-DS
    capped statistical confidence at 0.5 for exactly this ("no replicated
    effect for q_min >= 2 preserving recall of true positives").
    """
    signals = (
        [TypeSignal("gliner", "CORPORATE_LEADER", c) for c in (0.61, 0.58, 0.66, 0.60)]
        + [TypeSignal("gliner", "COMMERCIAL_OFFERING", c) for c in (0.71, 0.69, 0.74)]
        + [TypeSignal("gliner", "ORGANIZATION", c) for c in (0.55, 0.52)]
        + [TypeSignal("keyword", "DRUG", 1.0), TypeSignal("keyword", "DRUG", 1.0)]
    )
    res = resolve_entity_type(
        ["CORPORATE_LEADER", "COMMERCIAL_OFFERING", "ORGANIZATION", "DRUG"],
        signals,
        DEFAULT_CREDIBILITY_WEIGHTS,
        unknown_threshold=0.40,
    )
    assert res.resolved_type == UNKNOWN_TYPE
    assert res.state == "UNKNOWN"
    assert res.abstention_reason == "quorum_not_met"
    assert res.ledger["active_families"] == ["keyword"], (
        "the point of this test is that GLiNER was floored out, leaving ONE "
        f"family — got {res.ledger['active_families']}"
    )


def test_keyword_still_beats_model_noise_when_quorum_is_met():
    """The ORIGINAL intent of the drug-brand case, preserved under B1.

    The purpose of technique-correlation-scheme.md §3 was that a coherent
    keyword vote should not be drowned out by a flip-flopping model. That is
    still true — it just needs a second credible family to be allowed to
    speak at all. Here a semantic anchor corroborates DRUG, quorum is met, and
    the incoherent GLiNER noise loses exactly as it did before.

    Written as a companion rather than an edit so the SPECIFIC coverage §3
    asked for does not quietly vanish when its original test flips.
    """
    signals = (
        [TypeSignal("gliner", "CORPORATE_LEADER", c) for c in (0.61, 0.58, 0.66, 0.60)]
        + [TypeSignal("gliner", "COMMERCIAL_OFFERING", c) for c in (0.71, 0.69, 0.74)]
        + [TypeSignal("keyword", "DRUG", 1.0)]
        + [TypeSignal("semantic_anchor", "DRUG", 1.0)]
    )
    res = resolve_entity_type(
        ["CORPORATE_LEADER", "COMMERCIAL_OFFERING", "DRUG"],
        signals,
        DEFAULT_CREDIBILITY_WEIGHTS,
    )
    assert res.resolved_type == "DRUG"
    assert res.state == "typed"
    assert set(res.ledger["active_families"]) == {"keyword", "semantic_anchor"}


def test_consistent_single_family_vote_now_abstains():
    """FLIPPED by WS-B-alpha B1. Was
    ``test_consistent_model_vote_resolves_to_that_type``.

    Nine self-agreeing GLiNER observations at 0.85 are a strong signal, and the
    stage used to resolve them cleanly ("does not gratuitously second-guess a
    clean signal"). Under quorum they are still ONE family, and one family does
    not type. This is the change at its starkest: B1 is not about signal
    STRENGTH, it is about signal INDEPENDENCE. No confidence from a single
    source is sufficient.
    """
    res = resolve_entity_type(
        ["ORGANIZATION"],
        [TypeSignal("gliner", "ORGANIZATION", 0.85)] * 9,
        DEFAULT_CREDIBILITY_WEIGHTS,
    )
    assert res.resolved_type == UNKNOWN_TYPE
    assert res.abstention_reason == "quorum_not_met"
    assert res.ledger["active_family_count"] == 1


def test_two_agreeing_families_resolve_at_full_confidence():
    """The other side of the same coin: agreement across families IS consensus.

    Both families vote ORGANIZATION, so the candidate vocabulary is a singleton
    and there is no second mass to divide by — spec §1.3's ``rho = infinity``
    case. It resolves, and it should: this is what quorum is FOR.
    """
    res = resolve_entity_type(
        ["ORGANIZATION"],
        [
            TypeSignal("gliner", "ORGANIZATION", 0.85),
            TypeSignal("keyword", "ORGANIZATION", 1.0),
        ],
        DEFAULT_CREDIBILITY_WEIGHTS,
    )
    assert res.resolved_type == "ORGANIZATION"
    assert res.state == "typed"
    assert res.ledger["decision"] == "consensus"
    assert res.ledger["rho"] is None or res.ledger["rho"] == float("inf")


def test_no_credible_vote_gates_to_unknown():
    """Every vote floored → no evidence → UNKNOWN, even with a singleton
    vocab that would otherwise normalise to 1.0."""
    res = resolve_entity_type(
        ["ORGANIZATION"],
        [TypeSignal("gliner", "ORGANIZATION", 0.20)],  # 0.70*0.20=0.14 < floor 0.30
        DEFAULT_CREDIBILITY_WEIGHTS,
    )
    assert res.resolved_type == UNKNOWN_TYPE
    assert res.is_unknown
    # WS-B-alpha B1: the "no_credible_vote" provenance string is gone. The
    # dedicated any_evidence scan that emitted it was SUBSUMED by the quorum
    # predicate, which asks the same floor question and then also requires two
    # independent families — so a floored-out vote now reports as
    # quorum_not_met with an empty active set. Same verdict, one predicate
    # instead of two.
    assert res.abstention_reason == "quorum_not_met"
    assert res.ledger["active_families"] == []


def test_empty_vocabulary_gates_to_unknown():
    """A harvester-only span (pure detection, no type vote) → UNKNOWN."""
    res = resolve_entity_type([], [], DEFAULT_CREDIBILITY_WEIGHTS)
    assert res.resolved_type == UNKNOWN_TYPE
    assert res.is_unknown


def test_flat_distribution_now_resolves_ambiguous():
    """FLIPPED by WS-B-alpha B1. Was ``test_flat_distribution_gates_to_unknown``.

    Two credible families disagreeing at near-equal mass is the case the
    AMBIGUOUS state was introduced for (spec §1.4). Before B1 the engine had
    only one way to say "not confident", so a genuine two-source disagreement
    and a total absence of evidence were reported identically as UNKNOWN — and
    an operator could not tell "nobody knows" from "two sources disagree".

    keyword DRUG (0.90) against semantic_anchor ORGANIZATION (0.85) is exactly
    that: quorum met, dominance ratio inside the band, no winner declared.
    """
    signals = [
        TypeSignal("keyword", "DRUG", 1.0),
        TypeSignal("semantic_anchor", "ORGANIZATION", 1.0),
    ]
    vocab = ["DRUG", "ORGANIZATION", "PERSON", "LOCATION", "COMPANY", "MARKET"]
    res = resolve_entity_type(vocab, signals, DEFAULT_CREDIBILITY_WEIGHTS)

    assert res.resolved_type == "AMBIGUOUS"
    assert res.state == "AMBIGUOUS"
    assert res.abstention_reason in ("ambiguous_margin", "ambiguous_tie")
    assert res.is_unknown, (
        "AMBIGUOUS must keep is_unknown True — every existing consumer that "
        "branches on it is asking 'may I treat this as a type?', and for an "
        "ambiguous verdict the answer is still no"
    )
    assert res.ledger["rho"] <= 1.25
    assert [c["type"] for c in res.ledger["candidates"]][:2] == ["DRUG", "ORGANIZATION"]


def test_unknown_threshold_is_superseded_and_recorded_not_deleted():
    """FLIPPED by WS-B-alpha B1. Was ``test_unknown_threshold_is_configurable``.

    ``unknown_type_credibility_threshold`` used to BE the abstention decision
    (VP-Eng condition 4 made it bundle-configurable). WS-A pinned why that could
    not work: the vocabulary is built from the signals, so one above-floor
    signal normalizes to exactly 1.0 and clears any threshold below 1. The knob
    was configurable and unreachable at the same time.

    B1 supersedes it. The same distribution now resolves identically at
    threshold 0.10 and 0.99, because neither value is consulted.

    The knob is NOT deleted here, and that is deliberate: removing a
    bundle-declared field is a contract change, not arithmetic, and this sprint
    is arithmetic only. It is carried into the ledger as
    ``superseded_unknown_threshold`` so an auditor can see the value that no
    longer decides anything, and routed to the WS-C dead-knob census
    (register item C1, "route or delete every baselined key").
    """
    signals = [
        TypeSignal("gliner", "ORGANIZATION", 0.50),
        TypeSignal("keyword", "ORGANIZATION", 1.0),
    ]
    vocab = ["ORGANIZATION", "PERSON", "COMPANY"]
    lenient = resolve_entity_type(
        vocab, signals, DEFAULT_CREDIBILITY_WEIGHTS, unknown_threshold=0.10
    )
    strict = resolve_entity_type(
        vocab, signals, DEFAULT_CREDIBILITY_WEIGHTS, unknown_threshold=0.99
    )

    assert lenient.resolved_type == strict.resolved_type == "ORGANIZATION", (
        "the threshold still changes the verdict — B1's policy is not the sole "
        "decider and the supersession is incomplete"
    )
    assert lenient.state == strict.state == "typed"
    assert lenient.top_score == pytest.approx(strict.top_score)

    # The superseded value is visible, not vanished.
    assert lenient.ledger["superseded_unknown_threshold"] == 0.10
    assert strict.ledger["superseded_unknown_threshold"] == 0.99


# ---------------------------------------------------------------------------
# Cross-technique correlation de-weighting (Decision B)
# ---------------------------------------------------------------------------


def test_correlation_group_deweights_gliner_and_spacy():
    """gliner and spacy share the model_ner correlation group (shared training
    priors — FLEET-ADR-049). When both vote, one keeps full weight and the other
    is discounted by CORRELATION_DISCOUNT — they are not two independent votes."""
    votes = [
        TechniqueVote("gliner", "ORGANIZATION", 0.9),
        TechniqueVote("spacy", "ORGANIZATION", 0.9),
    ]
    out = tr._apply_correlation_groups(votes, DEFAULT_CREDIBILITY_WEIGHTS)
    signals = sorted(v.raw_signal for v in out)
    assert len(out) == 2
    assert signals[0] == pytest.approx(0.9 * CORRELATION_DISCOUNT)
    assert signals[1] == pytest.approx(0.9)


def test_single_member_group_passes_through_unchanged():
    """Deterministic techniques are ungrouped — each votes at full weight; a
    lone model-NER vote is also untouched."""
    votes = [
        TechniqueVote("gliner", "ORGANIZATION", 0.9),
        TechniqueVote("keyword", "DRUG", 1.0),
        TechniqueVote("semantic_anchor", "PERSON", 1.0),
        TechniqueVote("gst", "PERSON", 1.0),
    ]
    out = tr._apply_correlation_groups(votes, DEFAULT_CREDIBILITY_WEIGHTS)
    assert sorted((v.technique, v.raw_signal) for v in out) == sorted(
        (v.technique, v.raw_signal) for v in votes
    )


# GST PERSON-leak test REMOVED: ``GlobalSymbolTable`` is deleted (vocabulary review rule 5, G4).


# ---------------------------------------------------------------------------
# Document-level reconciliation — discovery-deep
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Signal gatherers
# ---------------------------------------------------------------------------


def _bundle():
    """A minimal bundle — empty constraints exercise the default credibility
    priors and an empty keyword index / anchor registry."""
    from kgspin_core.execution.extractor import ExtractionBundle

    return ExtractionBundle(
        version="v1.0.0",
        relationship_constraints={},
        extraction_instructions="",
        extraction_start_signal=None,
    )
