"""Typing resolution policies — the quorum/consensus seam (WS-B-alpha B1).

Typing contract v2. Implements the typing rule's **Statistical Specification §1.1–1.5**,
with its four freeze parameters fixed in advance (pre-registered).

## What this replaces, and why the old gate could never fire

The pre-B1 UNKNOWN gate tested the **normalized** top score against a threshold
(0.40). The candidate vocabulary is built from the signals themselves, so one
above-floor signal produced a singleton vocabulary, which normalized to exactly
1.0 — every time, for every weight. WS-A pinned that arithmetic
(``test_a_single_keyword_vote_resolves_at_confidence_one``, and the corollary
that raw signal 0.1, 0.5 and 0.9 all yield 1.0). The gate was not badly tuned;
it was unreachable. A lone keyword hit reported confidence 1.000.

The replacement tests **unnormalized evidence mass** for admission and a
**dominance ratio** for confidence, so the singleton-vocabulary defeat is
impossible by construction: a single active family cannot satisfy quorum,
whatever it normalizes to.

## FROZEN PARAMETERS — do not tune these in this sprint

The spec §1.5 and its r2 sign-off make the four values below
**immutable for B1**. This is a pre-registration rule, not a style preference:
the gate-sample measurement is the test of the rule, so adjusting the rule after
seeing gate-sample counts is HARKing (spec §3, BLOCKER 1). If measurement
suggests different values, that finding is recorded in the B-beta notes and the
constants stay put.

Anything that reads like "we could improve this by nudging ``RHO_DEFINITIVE``"
is out of scope by construction until a fresh VP-DS review re-freezes it.

## The rule (spec §1.4), verbatim in structure

======================================  ==========  ===============================
condition                               output      ledger
======================================  ==========  ===============================
active families ``< q_min``             UNKNOWN     ``quorum_not_met``
``>= q_min`` and ``rho > rho_def``      type m(1)   ``consensus``
``>= q_min`` and ``1 < rho <= rho_def`` AMBIGUOUS   ``ambiguous_margin``
``>= q_min`` and ``rho == 1``           AMBIGUOUS   ``ambiguous_tie``
======================================  ==========  ===============================

## The strategy seam

``TypingResolutionPolicy`` is the interface point typing-contract v2 (r3.2)
names: per genre, a pipeline declares a typer stack plus a resolution policy
from a small named family — consensus, quorum, first-pass, most-confident.
**Only the quorum policy ships in B-alpha.** The seam lands now so B1 is not
rework when the rest of the family arrives in B-beta/WS-C; the registry below
is deliberately a one-entry dict rather than a framework.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# States
# ---------------------------------------------------------------------------

#: Resolved to a concrete type.
STATE_TYPED = "typed"
#: Enough evidence to be interesting, not enough to pick a winner.
STATE_AMBIGUOUS = "AMBIGUOUS"
#: Not enough independent evidence to type at all.
STATE_UNKNOWN = "UNKNOWN"

#: The sentinel written into ``entity_type`` for the ambiguous state.
#:
#: Reuses the SAME string the fan-out dominance gate has long emitted
#: (``type_scorer.py`` — "NONE/UNKNOWN/AMBIGUOUS entities cannot be collapsed —
#: they have no positive type evidence"). Introducing a second spelling for a
#: state this codebase already has would have created exactly the divergence
#: WS-C exists to consolidate.
AMBIGUOUS_TYPE = "AMBIGUOUS"
UNKNOWN_TYPE = "UNKNOWN"

# ---------------------------------------------------------------------------
# FROZEN PARAMETERS (r2 sign-off — IMMUTABLE for B1)
# ---------------------------------------------------------------------------

#: r2 freeze 2 — minimum count of independent evidence FAMILIES.
#:
#: The spec's floor is 2 and it is frozen at exactly 2. This single value is
#: what makes the singleton-vocabulary defeat unreachable.
#:
#: LEGACY-ONLY (B5). This is
#: the quorum of the legacy ``QuorumConsensusPolicy`` path and NOTHING on the v6.3
#: flow path imports this module: the v6.3 quorum is the flow's
#: ``observe_type.policy.quorum_min_families``, required inline by
#: ``capabilities.contracts.validate_observation_policy`` with no default. Pinned
#: by ``tests/flow/test_quorum_single_source_20260915.py``.
Q_MIN = 2

#: r2 freeze 4 — dominance ratio above which the top type is definitive.
#:
#: Anchored to the FDA fixture: the pooling trace's pooled masses .516/.484 give
#: rho ~= 1.066, which must fall INSIDE the ambiguity band (spec §1.3 requires
#: ``rho_FDA < rho_definitive``). 1.25 clears it with margin.
RHO_DEFINITIVE = 1.25

#: r2 freeze 1 — evidence scale.
#:
#: Option 2 of spec §1.1: masses are natively comparable, so no re-homogenization
#: is performed. Every source emits ``credibility_weight x raw_signal``, a
#: calibrated product on [0, 1]. The pooling trace compares .62/.78/.54
#: contributions directly today; this documents that as deliberate rather than
#: leaving it as an unexamined assumption.
EVIDENCE_SCALE = "credibility_weight_x_raw_signal_unit_interval"

#: r2 freeze 3 — per-source evidence floors ``theta_i``.
#:
#: NOT new constants: these are the existing per-technique credibility FLOORS
#: already declared in the bundle's weights partition (gliner/spacy .30,
#: gst/semantic_anchor/keyword .15, harvester .00). The policy reads them off
#: the resolved credibility matrix at call time, so a bundle that declares its
#: own floors gets its own thresholds with no code change.
THETA_SOURCE = "bundle credibility_weights per-technique floor"

#: r2 freeze 2 — the FAMILY map.
#:
#: Two techniques in the same family are NOT independent evidence, so they
#: cannot jointly satisfy quorum. The frozen map names four families: keyword
#: signals (all variants), the spaCy producer, semantic anchors, and
#: typing_sources.
#:
#: IMPLEMENTATION NOTE (recorded, not a parameter change). The
#: ``typing_sources`` in *vote* mode are emitted as ``TypeSignal("gliner", ...)``
#: by existing design, precisely so they consolidate and correlation-group like
#: the model-NER substrate. Family is therefore derived from the technique, and
#: a typing_source vote lands in ``model_ner``. On the production tiers this is
#: operationally identical to the frozen map: discovery_rapid/balanced run spaCy,
#: never GLiNER, so a typing_source vote is the SOLE member of its family there.
#: On discovery_deep it would merge with GLiNER's vote — a pre-existing property
#: of the consolidation seam, not something B1 introduced. Noted for B-beta.
#:
#: ``gst`` is listed for completeness and is unreachable: B3 removed the GST
#: type vote entirely, so no ``gst`` TechniqueVote is ever constructed. The
#: gazetteer is a post-pool overwrite, not a voter, and never appears here.
FAMILY_OF: Dict[str, str] = {
    "keyword": "keyword",
    "semantic_anchor": "semantic_anchor",
    "spacy": "spacy",
    "gliner": "model_ner",
    "gst": "gst",
    "harvester": "harvester",
    # The embedded-master claim's own family
    "embedded_master": "embedded_master",
}

#: Techniques with no family mapping fall here — recorded, never silently
#: dropped, so a new voter added without a family declaration is VISIBLE in the
#: ledger instead of quietly counting toward (or against) quorum.
FAMILY_UNDECLARED = "undeclared"


def family_of(technique: str) -> str:
    return FAMILY_OF.get(technique, FAMILY_UNDECLARED)


# ---------------------------------------------------------------------------
# Tie-break seam (r10) — INERT. Seam only; no values.
# ---------------------------------------------------------------------------

#: The default, and today the ONLY, tie-break setting.
TIE_BREAK_NONE = "none"

#: Declared tie-breakers, by name. **Deliberately empty of strategies.**
#:
#: r10 lands the SEAM, not any behaviour. An entry here would be a value, and
#: values are out of scope for B-alpha: the B1 rule is frozen and a tie-breaker
#: that actually broke ties would change frozen semantics by the back door.
#:
#: Registering a strategy later is a behaviour change requiring its own review.
#: It is registered here rather than stubbed, for the reason WS-A A2 spent a
#: whole battery pinning: a declared-but-undispatchable capability is worse than
#: an absent one, because it reads as shipped.
TIE_BREAKERS: Dict[str, Any] = {}

#: The invariant the seam is BUILT to guarantee, stated where the code is.
#:
#:   A tie-breaker may only ever move AMBIGUOUS -> typed.
#:
#: It cannot be consulted when quorum failed, and it cannot demote a consensus
#: verdict. That is enforced structurally below — the call site lives INSIDE the
#: ambiguity branch, after quorum has already been satisfied and after the
#: dominance ratio has already been computed and found to be inside the band.
#: There is no second call site, and ``test_tie_break_seam_is_structurally_
#: confined_to_the_ambiguity_band`` reads the AST to keep it that way.
TIE_BREAK_CONTRACT = (
    "AMBIGUOUS -> typed only. Never UNKNOWN -> typed (quorum has already been "
    "met at the call site). Never typed -> anything (the consensus branch "
    "returns before the seam). Default 'none' leaves B1 semantics byte-identical."
)


def get_tie_breaker(name: Optional[str]):
    """Resolve a tie-breaker by name. ``None``/'none' means no tie-breaking.

    Any other name fails loudly rather than degrading to no-op: silently
    ignoring an unknown tie-breaker would let a bundle believe a policy is
    active that is not — the exact class of defect WS-A pinned in A1/A2.
    """
    if name is None or name == TIE_BREAK_NONE:
        return None
    try:
        return TIE_BREAKERS[name]()
    except KeyError:
        raise ValueError(
            f"unknown tie_break {name!r}; declared tie-breakers are "
            f"{sorted(TIE_BREAKERS)} (empty by design in WS-B-alpha — r10 "
            f"landed the seam, not any strategy). Registering one is a "
            f"behaviour change and needs its own review."
        ) from None


# ---------------------------------------------------------------------------
# Decision record
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PolicyDecision:
    """One typing decision plus the evidence that produced it.

    The ledger fields are not diagnostics — they are the WS-G per-entity signal
    ledger being born (sprint plan B1: "the WS-G signal-ledger artifact is born
    here"), and the AC1/AC3 demo signals read them directly.
    """

    state: str
    resolved_type: str
    reason: str
    rho: Optional[float]
    active_families: List[str] = field(default_factory=list)
    active_masses: List[Tuple[str, str, float]] = field(default_factory=list)
    candidates: List[Tuple[str, float]] = field(default_factory=list)
    policy: str = "quorum_consensus"
    tie_break: str = TIE_BREAK_NONE

    def to_ledger(self) -> Dict[str, Any]:
        return {
            "policy": self.policy,
            "state": self.state,
            "resolved_type": self.resolved_type,
            "abstention_reason": (
                self.reason if self.state != STATE_TYPED else None
            ),
            "decision": self.reason,
            "rho": None if self.rho is None else round(self.rho, 4),
            "rho_definitive": RHO_DEFINITIVE,
            "q_min": Q_MIN,
            "active_family_count": len(self.active_families),
            "active_families": list(self.active_families),
            "active_masses": [
                {"technique": t, "family": f, "mass": round(m, 4)}
                for t, f, m in self.active_masses
            ],
            "candidates": [
                {"type": t, "pooled_mass": round(m, 4)} for t, m in self.candidates
            ],
            "evidence_scale": EVIDENCE_SCALE,
            "tie_break": self.tie_break,
        }


# ---------------------------------------------------------------------------
# The policy
# ---------------------------------------------------------------------------


class QuorumConsensusPolicy:
    """VP-DS §1.2–1.4: quorum admission, then a dominance-margin verdict.

    Stateless and pure — it reads votes and the credibility matrix and returns a
    decision. It deliberately does NOT see the entity surface, the document, or
    the bundle's domain content: a resolution policy that could look at the text
    would be a typing technique wearing a policy's name.
    """

    name = "quorum_consensus"

    def decide(
        self,
        *,
        votes: Sequence[Any],
        credibility: Any,
        type_scores: Dict[str, float],
        eliminated: Optional[set] = None,
        tie_break: Optional[str] = TIE_BREAK_NONE,
    ) -> PolicyDecision:
        elim = eliminated or set()

        # --- Spec §1.2 — activity and quorum -------------------------------
        #
        # Activity is tested on the UNNORMALIZED contribution
        # (weight x raw_signal), which is the entire point: normalization is
        # what defeated the old gate, so the admission predicate must never see
        # a normalized number.
        #
        # The predicate is strict ``>`` exactly as the frozen spec writes it
        # ("technique i is active iff m_i > theta_i"). Note the pool's own
        # admission test is ``>= floor``; the two differ only on exact equality
        # between a product and its floor, which the default matrix cannot
        # produce. Recorded here rather than silently reconciled, because
        # reconciling it would mean editing a frozen predicate.
        active_masses: List[Tuple[str, str, float]] = []
        active_families: Dict[str, None] = {}
        for vote in votes:
            type_name = getattr(vote, "type_name", "")
            if not type_name or type_name in elim or type_name not in type_scores:
                continue
            technique = getattr(vote, "technique", "")
            cell = credibility.cell_for(technique, type_name)
            raw = max(0.0, min(1.0, float(getattr(vote, "raw_signal", 0.0))))
            mass = cell.weight * raw
            if mass > cell.floor:
                fam = family_of(technique)
                active_masses.append((technique, fam, mass))
                active_families.setdefault(fam, None)

        families = sorted(active_families)

        live_candidates = sorted(
            ((t, s) for t, s in type_scores.items() if t not in elim and s > 0.0),
            key=lambda pair: (-pair[1], pair[0]),
        )

        if len(families) < Q_MIN:
            return PolicyDecision(
                state=STATE_UNKNOWN,
                resolved_type=UNKNOWN_TYPE,
                reason="quorum_not_met",
                rho=None,
                active_families=families,
                active_masses=active_masses,
                candidates=live_candidates,
                tie_break=tie_break,
            )

        # --- Spec §1.3/§1.4 — dominance margin -----------------------------
        #
        # rho is computed over POOLED TYPE masses, per r2 freeze 4,
        # which anchors it numerically to the FDA fixture's .516/.484. The spec
        # prose says "largest and second-largest active masses"; read literally
        # as per-TECHNIQUE masses it is incoherent for type resolution (two
        # techniques agreeing on one type would be compared against each other),
        # and the sign-off's own numbers are pooled per-type scores. The
        # sign-off governs.
        #
        # rho is scale-free: pooled scores are normalized, but a ratio of
        # normalized masses equals the ratio of unnormalized ones, so this is
        # the same number either way.
        if not live_candidates:
            return PolicyDecision(
                state=STATE_UNKNOWN,
                resolved_type=UNKNOWN_TYPE,
                reason="quorum_not_met",
                rho=None,
                active_families=families,
                active_masses=active_masses,
                candidates=live_candidates,
                tie_break=tie_break,
            )

        top_type, top_mass = live_candidates[0]
        if len(live_candidates) == 1:
            # Spec §1.3: rho = infinity when the second-largest mass is zero.
            # Reached when every active family voted the SAME type, which is
            # consensus in the plainest sense.
            return PolicyDecision(
                state=STATE_TYPED,
                resolved_type=top_type,
                reason="consensus",
                rho=float("inf"),
                active_families=families,
                active_masses=active_masses,
                candidates=live_candidates,
                tie_break=tie_break,
            )

        second_mass = live_candidates[1][1]
        rho = top_mass / second_mass if second_mass > 0 else float("inf")

        if rho > RHO_DEFINITIVE:
            return PolicyDecision(
                state=STATE_TYPED,
                resolved_type=top_type,
                reason="consensus",
                rho=rho,
                active_families=families,
                active_masses=active_masses,
                candidates=live_candidates,
                tie_break=tie_break,
            )

        # --- r10 tie-break seam — the ONLY call site ------------------------
        #
        # Reached only here, which is the point. Control has already passed
        # quorum (>= Q_MIN families) and has already failed dominance
        # (rho <= RHO_DEFINITIVE), so by construction the seam can see nothing
        # except a genuine in-band ambiguity. It cannot rescue an UNKNOWN and it
        # cannot overturn a consensus: both of those returned above.
        #
        # With the default ``tie_break='none'`` this resolves to None and the
        # AMBIGUOUS verdict below is returned unchanged — B1's frozen semantics
        # are byte-identical, which is what "inert" means here.
        breaker = get_tie_breaker(tie_break)
        if breaker is not None:  # pragma: no cover - no strategy exists yet
            broken = breaker.break_tie(
                candidates=live_candidates,
                active_masses=active_masses,
                active_families=families,
                rho=rho,
            )
            if broken is not None:
                return PolicyDecision(
                    state=STATE_TYPED,
                    resolved_type=broken,
                    reason=f"tie_break:{tie_break}",
                    rho=rho,
                    active_families=families,
                    active_masses=active_masses,
                    candidates=live_candidates,
                )

        return PolicyDecision(
            state=STATE_AMBIGUOUS,
            resolved_type=AMBIGUOUS_TYPE,
            reason="ambiguous_tie" if rho == 1.0 else "ambiguous_margin",
            rho=rho,
            active_families=families,
            active_masses=active_masses,
            candidates=live_candidates,
            tie_break=tie_break,
        )


#: The named policy family from typing-contract v2 (r3.2). One entry today.
#: ``consensus``/``first_pass``/``most_confident`` are B-beta/WS-C scope and are
#: deliberately absent rather than stubbed — a stub here would be exactly the
#: "declared but undispatchable capability" WS-A spent A2 pinning.
RESOLUTION_POLICIES: Dict[str, Any] = {
    QuorumConsensusPolicy.name: QuorumConsensusPolicy,
}

DEFAULT_POLICY = QuorumConsensusPolicy.name


def get_policy(name: Optional[str] = None):
    """Resolve a policy by name. Unknown names fail loudly."""
    key = name or DEFAULT_POLICY
    try:
        return RESOLUTION_POLICIES[key]()
    except KeyError:
        raise ValueError(
            f"unknown typing resolution policy {key!r}; declared policies are "
            f"{sorted(RESOLUTION_POLICIES)}. The full policy family "
            f"(consensus/quorum/first-pass/most-confident) is B-beta/WS-C "
            f"scope — a policy is absent here until it is implemented, never "
            f"stubbed."
        ) from None


__all__ = [
    "AMBIGUOUS_TYPE",
    "TIE_BREAKERS",
    "TIE_BREAK_CONTRACT",
    "TIE_BREAK_NONE",
    "get_tie_breaker",
    "DEFAULT_POLICY",
    "EVIDENCE_SCALE",
    "FAMILY_OF",
    "FAMILY_UNDECLARED",
    "PolicyDecision",
    "Q_MIN",
    "QuorumConsensusPolicy",
    "RESOLUTION_POLICIES",
    "RHO_DEFINITIVE",
    "STATE_AMBIGUOUS",
    "STATE_TYPED",
    "STATE_UNKNOWN",
    "THETA_SOURCE",
    "UNKNOWN_TYPE",
    "family_of",
    "get_policy",
]
