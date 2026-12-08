"""Superposition restoration — credibility-weighted type-signal pool.

Sprint ``superposition-restoration-20260520``.

These tests lock in the fix for the verified root cause documented in
``docs/backlog/.md``: the
entity-type scorer combined its technique signals by last-writer-wins overwrite,
so a GLiNER type label structurally erased any keyword vote. The fix replaces
that cascade with a credibility-weighted linear opinion pool.

The headline regression guard is ``test_keyword_compensates_for_misfiring_gliner``
— it would FAIL against the pre-sprint overwrite cascade and PASS against the
pool.
"""

from __future__ import annotations

import pytest

from kgspin_core.execution.credibility import (
    DEFAULT_CREDIBILITY_WEIGHTS,
    CredibilityCell,
    CredibilityConfigError,
    CredibilityWeights,
    TechniqueCredibility,
    TechniqueVote,
    pool_entropy,
    pool_type_scores,
)


# ---------------------------------------------------------------------------
# `resolve_credibility` (the bundle reader) and its five tests are REMOVED:
# callerless since the legacy orchestrators went, and no v6.3 artifact carries
# the matrix (see the credibility-matrix note under docs/refactor/naming-parity/).
# The pool below is unchanged and still tested.
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# the pool — linear opinion pool semantics
# ---------------------------------------------------------------------------

_TYPES = ["DRUG", "CORPORATE_LEADER", "COMPANY", "PERSON"]


def test_keyword_outvotes_misfiring_gliner():
    """THE regression guard — multi-technique compensation.

    GLiNER mis-types a coined drug token as CORPORATE_LEADER (weight 0.70); a
    keyword votes DRUG (weight 0.90). Under the old overwrite cascade the NER
    stage erased the keyword vote and CORPORATE_LEADER won. Under the pool the
    higher-credibility keyword wins.
    """
    votes = [
        TechniqueVote("gliner", "CORPORATE_LEADER", 1.0),
        TechniqueVote("keyword", "DRUG", 1.0),
    ]
    scores, _ = pool_type_scores(_TYPES, votes, DEFAULT_CREDIBILITY_WEIGHTS)
    assert max(scores, key=scores.get) == "DRUG"
    assert scores["DRUG"] > scores["CORPORATE_LEADER"]


def test_uncontested_technique_still_wins():
    """A single technique with no competitor keeps its type — common case intact."""
    scores, _ = pool_type_scores(
        _TYPES, [TechniqueVote("gliner", "COMPANY", 1.0)], DEFAULT_CREDIBILITY_WEIGHTS
    )
    assert max(scores, key=scores.get) == "COMPANY"


def test_agreeing_techniques_reinforce():
    """Two techniques voting the same type pool to a strong consensus."""
    votes = [
        TechniqueVote("gliner", "DRUG", 1.0),
        TechniqueVote("keyword", "DRUG", 1.0),
    ]
    scores, _ = pool_type_scores(_TYPES, votes, DEFAULT_CREDIBILITY_WEIGHTS)
    assert scores["DRUG"] > 0.9


def test_technique_floor_drops_weak_signal():
    """A vote whose credibility-scaled value is below its floor is dropped.

    gliner default cell is weight 0.70 / floor 0.30. A raw signal of 0.40 gives
    0.70 × 0.40 = 0.28 < 0.30 → the gliner vote never enters the pool, so the
    keyword vote stands unopposed.
    """
    votes = [
        TechniqueVote("gliner", "CORPORATE_LEADER", 0.40),  # 0.28 < floor 0.30
        TechniqueVote("keyword", "DRUG", 1.0),
    ]
    scores, signals = pool_type_scores(_TYPES, votes, DEFAULT_CREDIBILITY_WEIGHTS)
    assert max(scores, key=scores.get) == "DRUG"
    assert any("floored(gliner" in s for s in signals)
    # The floored type got only prior mass.
    assert scores["CORPORATE_LEADER"] < 0.1


def test_absorbent_zero_never_resurrected():
    """A hard-eliminated type stays exactly 0.0 even if a technique votes for it."""
    votes = [TechniqueVote("gliner", "COMPANY", 1.0)]
    scores, _ = pool_type_scores(
        _TYPES, votes, DEFAULT_CREDIBILITY_WEIGHTS, eliminated={"COMPANY"}
    )
    assert scores["COMPANY"] == 0.0
    # A vote for an eliminated type is discarded; the rest still normalize.
    assert abs(sum(scores.values()) - 1.0) < 1e-9


def test_no_votes_yields_uniform():
    """No technique fired → a defined uniform distribution, not a crash."""
    scores, _ = pool_type_scores(_TYPES, [], DEFAULT_CREDIBILITY_WEIGHTS)
    assert all(abs(v - 0.25) < 1e-9 for v in scores.values())


def test_off_vocabulary_vote_ignored():
    """A vote for a type outside the candidate vocabulary is skipped, not crashed."""
    votes = [TechniqueVote("keyword", "NONEXISTENT_TYPE", 1.0)]
    scores, signals = pool_type_scores(_TYPES, votes, DEFAULT_CREDIBILITY_WEIGHTS)
    assert any("off_vocab" in s for s in signals)
    assert all(abs(v - 0.25) < 1e-9 for v in scores.values())


def test_pool_output_is_normalized():
    """The pooled distribution always sums to 1.0 over non-eliminated types."""
    votes = [
        TechniqueVote("gliner", "CORPORATE_LEADER", 1.0),
        TechniqueVote("keyword", "DRUG", 1.0),
        TechniqueVote("semantic_anchor", "COMPANY", 1.0),
    ]
    scores, _ = pool_type_scores(_TYPES, votes, DEFAULT_CREDIBILITY_WEIGHTS)
    assert abs(sum(scores.values()) - 1.0) < 1e-9


def test_pool_entropy_conflict_vs_consensus():
    """Genuine technique conflict yields higher entropy than a clean consensus."""
    conflict, _ = pool_type_scores(
        _TYPES,
        [TechniqueVote("gliner", "CORPORATE_LEADER", 1.0),
         TechniqueVote("keyword", "DRUG", 1.0)],
        DEFAULT_CREDIBILITY_WEIGHTS,
    )
    consensus, _ = pool_type_scores(
        _TYPES,
        [TechniqueVote("gliner", "DRUG", 1.0),
         TechniqueVote("keyword", "DRUG", 1.0)],
        DEFAULT_CREDIBILITY_WEIGHTS,
    )
    assert pool_entropy(conflict) > pool_entropy(consensus)


# ---------------------------------------------------------------------------
# _score_entity_type integration
# ---------------------------------------------------------------------------










