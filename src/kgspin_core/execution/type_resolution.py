"""Shared credibility-weighted entity-type resolution stage.

## Why this module exists

``credibility.py`` (the linear opinion pool) and ``type_scorer._score_entity_type``
(the per-slug vote gatherer) were wired into exactly one pipeline — ``fan_out`` /
``slug_fan_out``. discovery-deep typed entities by GLiNER's zero-shot label alone;
discovery-rapid by spaCy / harvester / GST single-technique guesses. The RCA
``cto-rca-20260521-deep-discovery-gliner-only-typing.md`` proved the multi-technique
pool was *architecturally absent* from two of the three pipelines.

This module generalises the pool into a **pipeline-agnostic stage** that any caller
can hand a bag of per-technique observations and receive one reconciled type.

## The contract

A caller gathers :class:`TypeSignal` observations — one per (technique, mention) —
and calls :func:`resolve_entity_type`. The stage:

1. **Consolidates within each technique** — N per-mention observations from one
   technique collapse to ONE agreement-discounted vote. A model seeing a token in
   nine sentences is one correlated witness, not nine independent ones.
2. **De-weights correlated techniques across groups** — model-NER techniques share
   a correlation group; only the highest-credibility member of a group votes at
   full weight.
3. **Pools** the consolidated votes through ``credibility.pool_type_scores``.
4. **Gates UNKNOWN** — if no vote clears its credibility floor, or the top pooled
   score falls below the configurable threshold, the type is ``UNKNOWN`` (no
   silent default).
"""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set

from .typing_policy import (
    STATE_TYPED,
    STATE_UNKNOWN,
    TIE_BREAK_NONE,
    get_policy,
)
from .credibility import (
    CredibilityWeights,
    DEFAULT_CREDIBILITY_WEIGHTS,
    TechniqueVote,
    pool_type_scores,
)

logger = logging.getLogger(__name__)


# The sentinel type for "found, but no technique could credibly type it".
UNKNOWN_TYPE = "UNKNOWN"

# Default credibility threshold for the UNKNOWN gate — a *stated prior*, not tuned
# on any test holdout (VP-DS condition 3). Callers should pass the bundle-resolved
# value; this is the fallback when no bundle is available.
DEFAULT_UNKNOWN_THRESHOLD = 0.40

# Cross-technique correlation discount (technique-correlation-scheme.md, Decision B).
# When >1 member of a correlation group votes, the highest-credibility member votes
# at full weight; every other member is scaled by this factor. A stated prior.
CORRELATION_DISCOUNT = 0.5

# Correlation groups — techniques inside one group share priors / error modes
# and must NOT be counted as independent evidence.
# ``gliner`` and ``spacy`` are both statistical model-NER trained on overlapping
# corpora — the ADR explicitly flags them as correlated ("do not treat them as
# independent votes") — so they share the ``model_ner`` group. The deterministic
# techniques (``harvester`` pure-detection, ``gst`` dep-parse, ``semantic_anchor``
# pattern, ``keyword`` lexical) have near-independent error modes and are left
# ungrouped — each votes at full weight (a deliberate, documented simplification;
# see technique-correlation-scheme.md §5). Per pipeline only one model-NER
# technique fires (deep→gliner, rapid→spacy), so within one run the group has a
# single active member; the grouping enforces the invariant for any combined or
# future pipeline rather than assuming it.
CORRELATION_GROUPS: Dict[str, str] = {
    "gliner": "model_ner",
    "spacy": "model_ner",
}


@dataclass
class TypeSignal:
    """One raw type observation — a single technique, for a single mention.

    ``raw_signal`` is the technique's raw extractor confidence (GLiNER's softmax
    score, spaCy's fixed prior), or ``1.0`` for a binary deterministic signal (an
    exact keyword match, a pattern anchor, a GST dep-parse definition). It is
    *scaled by* the technique's credibility weight in the pool — never used as the
    weight itself.
    """

    technique: str
    type_name: str
    raw_signal: float = 1.0


@dataclass
class TypeResolution:
    """The outcome of resolving one token's type through the shared stage.

    WS-B-alpha B1 added ``state``, ``abstention_reason`` and ``ledger``. They
    are additive with defaults that describe the pre-B1 two-state world, so a
    construction site that does not set them keeps its old meaning: ``state``
    derives from ``is_unknown`` when not supplied.

    ``is_unknown`` is retained and still means "not a usable concrete type". It
    is True for AMBIGUOUS as well as UNKNOWN, because every existing consumer
    that branches on it is asking "may I treat this as a type?" and for an
    ambiguous verdict the answer is still no. Changing that would silently
    re-route AMBIGUOUS entities into paths written for confident types.
    """

    resolved_type: str
    type_scores: Dict[str, float]
    is_unknown: bool
    top_score: float
    consolidated_votes: List[TechniqueVote] = field(default_factory=list)
    signals: List[str] = field(default_factory=list)
    state: Optional[str] = None
    abstention_reason: Optional[str] = None
    ledger: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        if self.state is None:
            self.state = "UNKNOWN" if self.is_unknown else "typed"


def _clamp_unit(value: float) -> float:
    """Clamp a raw signal to the unit interval."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return 0.0
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def consolidate_signals(signals: Sequence[TypeSignal]) -> List[TechniqueVote]:
    """Collapse N per-mention observations per technique into ONE vote.

    technique-correlation-scheme.md Decision A. For each technique:

    * tally a weighted score per type — ``score(t) = Σ raw_signal`` over that
      technique's observations labelled ``t``;
    * pick the modal type ``t*`` (the technique's single consolidated opinion);
    * the consolidated signal is **agreement-discounted**::

          consolidated = ( Σ raw_signal for t* )  /  (total observations)

      so a technique that flip-flopped across types keeps ``t*`` but at a signal
      scaled down by how often it disagreed with itself.

    A technique therefore contributes exactly one :class:`TechniqueVote` — it can
    never inject one vote per type it ever guessed.
    """
    by_technique: Dict[str, List[TypeSignal]] = defaultdict(list)
    for sig in signals:
        if not sig.type_name:
            continue
        by_technique[sig.technique].append(sig)

    votes: List[TechniqueVote] = []
    for technique, observations in by_technique.items():
        per_type: Dict[str, float] = defaultdict(float)
        for obs in observations:
            per_type[obs.type_name] += _clamp_unit(obs.raw_signal)
        if not per_type:
            continue
        # Modal type — ties broken deterministically by type name for stable output.
        modal_type = max(sorted(per_type), key=lambda t: per_type[t])
        consolidated = per_type[modal_type] / len(observations)
        votes.append(
            TechniqueVote(
                technique=technique,
                type_name=modal_type,
                raw_signal=_clamp_unit(consolidated),
            )
        )
    return votes


def _apply_correlation_groups(
    votes: Sequence[TechniqueVote],
    credibility: CredibilityWeights,
) -> List[TechniqueVote]:
    """De-weight correlated techniques that share a group.

    technique-correlation-scheme.md Decision B. Within each correlation group the
    highest-credibility technique votes at full weight; every other group member
    is scaled by :data:`CORRELATION_DISCOUNT`. Techniques with no declared group,
    or alone in their group, pass through untouched.
    """
    by_group: Dict[str, List[TechniqueVote]] = defaultdict(list)
    ungrouped: List[TechniqueVote] = []
    for vote in votes:
        group = CORRELATION_GROUPS.get(vote.technique)
        if group is None:
            ungrouped.append(vote)
        else:
            by_group[group].append(vote)

    def _rank_weight(vote: TechniqueVote) -> float:
        """Credibility weight for ranking — defensive for a grouped technique
        not yet present in the credibility contract (forward-compat)."""
        try:
            return credibility.cell_for(vote.technique, vote.type_name).weight
        except Exception as _swallowed:  # pragma: no cover — defensive
            from kgspin_core.surface.refusal import record_swallow
            record_swallow('execution.type_resolution._apply_correlation_groups._rank_weight', _swallowed)
            return 0.5

    out: List[TechniqueVote] = list(ungrouped)
    for group, group_votes in by_group.items():
        if len(group_votes) <= 1:
            out.extend(group_votes)
            continue
        # Rank by the credibility weight of the (technique, modal-type) cell;
        # the strongest member keeps full weight, the rest are discounted.
        ranked = sorted(group_votes, key=_rank_weight, reverse=True)
        out.append(ranked[0])
        for vote in ranked[1:]:
            logger.debug(
                "[TYPE_RESOLUTION] correlation de-weight: %s in group %s "
                "discounted ×%.2f",
                vote.technique, group, CORRELATION_DISCOUNT,
            )
            out.append(
                TechniqueVote(
                    technique=vote.technique,
                    type_name=vote.type_name,
                    raw_signal=_clamp_unit(vote.raw_signal * CORRELATION_DISCOUNT),
                )
            )
    return out


def resolve_entity_type(
    candidate_types: Sequence[str],
    signals: Sequence[TypeSignal],
    credibility: Optional[CredibilityWeights] = None,
    *,
    unknown_threshold: float = DEFAULT_UNKNOWN_THRESHOLD,
    eliminated: Optional[Set[str]] = None,
    prior_scores: Optional[Dict[str, float]] = None,
    policy_name: Optional[str] = None,
    tie_break: Optional[str] = TIE_BREAK_NONE,
) -> TypeResolution:
    """Resolve ONE token's entity type from a bag of per-technique observations.

    Args:
        candidate_types: the candidate type vocabulary for this token — typically
            the union of every type any technique observed plus any keyword /
            anchor-implied type. An empty vocabulary resolves to ``UNKNOWN``.
        signals: every :class:`TypeSignal` gathered for this token, document-wide.
        credibility: the resolved credibility matrix; defaults to the built-in
            calibration priors.
        unknown_threshold: the UNKNOWN gate — if the top pooled score is below
            this, or no vote cleared its credibility floor, the type is
            ``UNKNOWN``. A configurable bundle parameter (default 0.40).
        eliminated: types hard-zeroed upstream (absorbent zeros).
        prior_scores: optional non-uniform prior over ``candidate_types``.
        policy_name: which resolution policy decides the verdict (WS-B-alpha B1,
            typing contract v2). Defaults to the only policy that exists today,
            ``quorum_consensus``. The parameter is the seam a per-genre typing
            profile will set in B-beta/WS-C; it is not a tuning knob.
        tie_break: the r10 tie-break seam. Default ``'none'`` — INERT, and the
            only declared setting. It can only ever move AMBIGUOUS -> typed
            (see ``typing_policy.TIE_BREAK_CONTRACT``); it cannot rescue an
            UNKNOWN or overturn a consensus, because its single call site sits
            inside the ambiguity branch after both of those have returned.

    Returns:
        A :class:`TypeResolution` — the resolved type, the pooled distribution,
        the UNKNOWN flag, and provenance.
    """
    cred = credibility if credibility is not None else DEFAULT_CREDIBILITY_WEIGHTS
    vocab = list(dict.fromkeys(t for t in candidate_types if t))

    # No candidate types at all — e.g. a harvester-only span no technique typed.
    if not vocab:
        return TypeResolution(
            resolved_type=UNKNOWN_TYPE,
            type_scores={},
            is_unknown=True,
            top_score=0.0,
            consolidated_votes=[],
            signals=["resolve:no_candidate_types"],
        )

    # Step 1 — within-technique consolidation (Decision A).
    consolidated = consolidate_signals(signals)

    # Step 2 — cross-technique correlation de-weighting (Decision B).
    final_votes = _apply_correlation_groups(consolidated, cred)

    # WS-B-alpha B1: the pre-B "Step 2b any_evidence" scan is GONE, subsumed.
    #
    # It walked the votes asking whether any single one cleared its credibility
    # floor, and gated to UNKNOWN when none did. The quorum predicate below is
    # strictly stronger — it asks the same floor question and then requires TWO
    # independent families to answer it — so keeping both would have been one
    # predicate shadowing another.
    elim = eliminated or set()

    # Step 3 — pool the consolidated votes (linear opinion pool). UNCHANGED.
    type_scores, pool_signals = pool_type_scores(
        vocab, final_votes, cred, eliminated=elim, prior_scores=prior_scores,
    )

    provenance: List[str] = [
        f"resolve:votes={len(final_votes)}",
        *pool_signals,
    ]

    if not type_scores:
        return TypeResolution(
            resolved_type=UNKNOWN_TYPE,
            type_scores={},
            is_unknown=True,
            top_score=0.0,
            consolidated_votes=final_votes,
            signals=provenance + ["resolve:empty_pool"],
            state=STATE_UNKNOWN,
            abstention_reason="empty_pool",
        )

    top_type = max(sorted(type_scores), key=lambda t: type_scores[t])
    top_score = type_scores[top_type]

    # Step 4 — the RESOLUTION POLICY (WS-B-alpha B1, VP-DS spec §1.2-§1.4).
    #
    # This replaces the normalized-top-score UNKNOWN gate that WS-A pinned as
    # arithmetically unreachable: the vocabulary is built from the signals, so a
    # single above-floor signal produced a singleton vocab that normalized to
    # exactly 1.0, clearing any threshold below 1. The policy tests
    # UNNORMALIZED mass for admission and a dominance ratio for confidence, so
    # that defeat is impossible by construction rather than improbable.
    #
    # ``unknown_threshold`` is deliberately NOT consulted any more. It is
    # carried into the ledger so the superseded value stays visible to an
    # auditor, and routed to the WS-C dead-knob census rather than deleted
    # here (deleting a bundle-declared knob is a contract change, not
    # arithmetic, and this sprint is arithmetic only).
    policy = get_policy(policy_name)
    decision = policy.decide(
        votes=final_votes,
        credibility=cred,
        type_scores=type_scores,
        eliminated=elim,
        tie_break=tie_break,
    )

    ledger = decision.to_ledger()
    ledger["superseded_unknown_threshold"] = unknown_threshold
    ledger["top_score_normalized"] = round(top_score, 4)

    if decision.state != STATE_TYPED:
        provenance.append(
            f"resolve:{decision.state}({decision.reason}"
            f"|q={len(decision.active_families)}"
            f"|rho={'inf' if decision.rho == float('inf') else decision.rho})"
        )
        return TypeResolution(
            resolved_type=decision.resolved_type,
            type_scores=type_scores,
            is_unknown=True,
            top_score=top_score,
            consolidated_votes=final_votes,
            signals=provenance,
            state=decision.state,
            abstention_reason=decision.reason,
            ledger=ledger,
        )

    provenance.append(
        f"resolve:consensus:{decision.resolved_type}@{top_score:.3f}"
        f"|q={len(decision.active_families)}"
        f"|rho={'inf' if decision.rho == float('inf') else round(decision.rho, 3)}"
    )
    return TypeResolution(
        resolved_type=decision.resolved_type,
        type_scores=type_scores,
        is_unknown=False,
        top_score=top_score,
        consolidated_votes=final_votes,
        signals=provenance,
        state=STATE_TYPED,
        abstention_reason=None,
        ledger=ledger,
    )


__all__ = [
    "UNKNOWN_TYPE",
    "DEFAULT_UNKNOWN_THRESHOLD",
    "CORRELATION_DISCOUNT",
    "CORRELATION_GROUPS",
    "TypeSignal",
    "TypeResolution",
    "consolidate_signals",
    "resolve_entity_type",
]
