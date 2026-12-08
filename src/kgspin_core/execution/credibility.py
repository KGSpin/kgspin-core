"""Credibility-weighted type-signal pooling — superposition restoration.

Sprint ``superposition-restoration-20260520``.

## Why this module exists

``_score_entity_type`` (``type_scorer.py``) was documented as a "multi-signal
entity type scorer" but combined its three technique signals by **sequential
overwrite**: the keyword stage, then the NER stage, then the deterministic-anchor
stage each *re-assigned* the whole type-score distribution. The NER stage runs
after the keyword stage, so a GLiNER type label structurally **erased** any
keyword vote — "trust whichever technique is loudest," where loudest meant
"latest stage in the cascade." See
``docs/backlog/.md`` for the
verified code-trace.

This module replaces that cascade with a genuine **linear opinion pool**: every
technique casts a vote, all votes pool additively, and the per-technique
*credibility weight* — a calibrated reliability factor, not a cascade position —
decides the outcome. A keyword vote for ``DRUG`` and a GLiNER vote for
``CORPORATE_LEADER`` now both register; the higher-credibility signal wins.

## The cross-repo contract

The credibility matrix is the ``Bundle.credibility_weights`` contract landed by
kgspin-interface:

    CredibilityWeights         closed set of 3 techniques
    ├─ gliner          TechniqueCredibility
    ├─ semantic_anchor TechniqueCredibility
    └─ keyword         TechniqueCredibility

    TechniqueCredibility       one technique
    ├─ base      CredibilityCell                REQUIRED per-technique fallback
    └─ overrides dict[type -> CredibilityCell]  sparse per-type deviations

    CredibilityCell            one {weight, floor} pair, both in [0, 1]

**The bundle reader is gone** (see
``docs/refactor/naming-parity/credibility_weights.md``): ``resolve_credibility`` had no
caller once the legacy orchestrators were deleted, and no v6.3 artifact carries the
matrix — the v6.3 calibration is ``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.evidence_weights``,
per R4 family. What remains is the pool and its cell shapes, which the typing policy
and the calibration log still use.

Core mirrors that shape as plain dataclasses and parses the compiled bundle's
nested dict tolerantly — the same posture ``_bundle_types.py`` takes toward the
interface schema. Malformed config fails the load **loudly** (no
silent default-fill, no ``max()`` fallback).

* ``weight`` — the technique's reliability factor. ``1.0`` trusts raw extractor
  confidence as-is; ``<1.0`` discounts it (e.g. GLiNER's out-of-distribution
  overconfidence on coined tokens). Raw confidence is **never** used 1:1 as the
  pool weight — that 1:1 ingestion was the defect.
* ``floor`` — the technique-specific credibility floor. Replaces the single
  global ``superposition_min_confidence`` silencer: a signal whose
  credibility-scaled value falls below its technique floor is dropped from the
  pool, so a low-raw-score-but-high-precision anchor/keyword is not silenced by
  a gate tuned to GLiNER's score distribution.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

logger = logging.getLogger(__name__)


# The closed set of techniques — mirrors kgspin-interface's CredibilityWeights.
# The cross-repo contract extended the set 3 → 6. The three discovery-pipeline
# techniques (spacy / harvester / gst) join the original three; the extension is
# additive — a bundle declaring only the original three still loads.
#
#   gliner          model-NER (detection + type-prior); OOD-overconfident
#   spacy           model-NER; the SAME signal class as gliner — correlated
#   harvester       the Greedy Harvester — PURE detection, no type evidence
#   gst             Global Symbol Table dep-parse definitions — type-certain
#   semantic_anchor deterministic pattern / structural anchor
#   keyword         exact bundle-keyword lexical match — most precise
TECHNIQUES: Tuple[str, ...] = (
    "gliner", "spacy", "harvester", "gst", "semantic_anchor", "keyword",
)

# Weight given to the uniform prior in the pool, so a type with no vote retains a
# little plausibility mass rather than collapsing to an exact zero (an exact zero
# is reserved for *hard-eliminated* types — the absorbent zero).
PRIOR_POOL_WEIGHT: float = 0.15


class CredibilityConfigError(ValueError):
    """Malformed ``credibility_weights`` config — fails the bundle load loudly.

    A placeholder/interim credibility payload must be strongly
    validated at startup. No silent failure, no fallback to a degraded path.
    """


@dataclass(frozen=True)
class CredibilityCell:
    """One ``{weight, floor}`` pair. Both bounded to the unit interval."""

    weight: float
    floor: float

    def __post_init__(self) -> None:
        for name, value in (("weight", self.weight), ("floor", self.floor)):
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise CredibilityConfigError(
                    f"credibility_weights: {name}={value!r} is not numeric"
                )
            if not (0.0 <= float(value) <= 1.0):
                raise CredibilityConfigError(
                    f"credibility_weights: {name}={value!r} outside [0.0, 1.0]"
                )


@dataclass(frozen=True)
class TechniqueCredibility:
    """One technique — a required ``base`` cell plus sparse per-type overrides."""

    base: CredibilityCell
    overrides: Dict[str, CredibilityCell] = field(default_factory=dict)

    def cell_for(self, entity_type: Optional[str]) -> CredibilityCell:
        """Resolve the cell for ``entity_type`` — override if present, else base."""
        if entity_type is not None and entity_type in self.overrides:
            return self.overrides[entity_type]
        return self.base


@dataclass(frozen=True)
class CredibilityWeights:
    """The credibility matrix — the closed set of six techniques.

    Every field defaults to its per-technique calibration prior, so a bundle may
    declare any subset of techniques (the rest fall back) and an instance can be
    built with only the techniques a caller cares about.
    """

    gliner: TechniqueCredibility = field(
        default_factory=lambda: _GLINER_DEFAULT
    )
    spacy: TechniqueCredibility = field(
        default_factory=lambda: _SPACY_DEFAULT
    )
    harvester: TechniqueCredibility = field(
        default_factory=lambda: _HARVESTER_DEFAULT
    )
    gst: TechniqueCredibility = field(
        default_factory=lambda: _GST_DEFAULT
    )
    semantic_anchor: TechniqueCredibility = field(
        default_factory=lambda: _SEMANTIC_ANCHOR_DEFAULT
    )
    keyword: TechniqueCredibility = field(
        default_factory=lambda: _KEYWORD_DEFAULT
    )

    def technique(self, name: str) -> TechniqueCredibility:
        """Return the :class:`TechniqueCredibility` for a technique name."""
        resolved = getattr(self, name, None) if name in TECHNIQUES else None
        if resolved is None:
            raise CredibilityConfigError(
                f"credibility_weights: unknown technique {name!r} "
                f"(expected one of {TECHNIQUES})"
            )
        return resolved

    def cell_for(self, technique: str, entity_type: Optional[str]) -> CredibilityCell:
        """Resolve the ``{weight, floor}`` cell for a (technique, type) pair."""
        return self.technique(technique).cell_for(entity_type)


# --------------------------------------------------------------------------
# Built-in calibration-prior defaults
# --------------------------------------------------------------------------
#
# These mirror kgspin-interface's per-technique defaults verbatim (interface
# sprint dev-report §2). They are the *calibration prior* — used when a bundle
# omits a technique (or omits credibility_weights entirely). The empirical
# Credibility Calibration Curve (scripts/calibration/credibility_calibration.py)
# is the mechanism for refining them; until a bin is adequately powered, the
# prior stands (sprint VP condition 1: no weight derived from an underpowered
# bin).
#
#   gliner          0.70 / 0.30  model-NER; discounts OOD overconfidence
#   spacy           0.70 / 0.30  model-NER; same prior as gliner (correlated)
#   harvester       0.10 / 0.00  pure detection — floor 0.0 never gates a span
#   gst             0.95 / 0.15  dep-parse definitions — type-certain, top weight
#   semantic_anchor 0.85 / 0.15  high precision; low floor so it is not silenced
#   keyword         0.90 / 0.15  exact lexical match — most precise signal

_GLINER_DEFAULT = TechniqueCredibility(base=CredibilityCell(weight=0.70, floor=0.30))
_SPACY_DEFAULT = TechniqueCredibility(base=CredibilityCell(weight=0.70, floor=0.30))
_HARVESTER_DEFAULT = TechniqueCredibility(base=CredibilityCell(weight=0.10, floor=0.00))
_GST_DEFAULT = TechniqueCredibility(base=CredibilityCell(weight=0.95, floor=0.15))
_SEMANTIC_ANCHOR_DEFAULT = TechniqueCredibility(
    base=CredibilityCell(weight=0.85, floor=0.15)
)
_KEYWORD_DEFAULT = TechniqueCredibility(base=CredibilityCell(weight=0.90, floor=0.15))


DEFAULT_CREDIBILITY_WEIGHTS = CredibilityWeights(
    gliner=_GLINER_DEFAULT,
    spacy=_SPACY_DEFAULT,
    harvester=_HARVESTER_DEFAULT,
    gst=_GST_DEFAULT,
    semantic_anchor=_SEMANTIC_ANCHOR_DEFAULT,
    keyword=_KEYWORD_DEFAULT,
)


# --------------------------------------------------------------------------
# The pool
# --------------------------------------------------------------------------


@dataclass
class TechniqueVote:
    """One technique's vote for a type.

    ``raw_signal`` is the technique's raw extractor confidence (GLiNER's score),
    or ``1.0`` for a binary signal (an exact keyword match, a pattern anchor).
    It is *scaled by* the credibility weight — never used as the weight itself.
    """

    technique: str
    type_name: str
    raw_signal: float = 1.0


def pool_type_scores(
    entity_types: Sequence[str],
    votes: Sequence[TechniqueVote],
    credibility: CredibilityWeights,
    *,
    eliminated: Optional[Set[str]] = None,
    prior_scores: Optional[Dict[str, float]] = None,
) -> Tuple[Dict[str, float], List[str]]:
    """Combine technique votes into a pooled type-score distribution.

    The **linear opinion pool** that replaces the last-writer-wins cascade::

        pooled(t) = PRIOR_POOL_WEIGHT * prior(t)
                  + Σ_k  contribution_k         for every vote k with type t

    where ``contribution_k = cell.weight * raw_signal_k``. A vote is **dropped**
    from the pool when its contribution falls below the technique's per-type
    ``floor`` — the technique-specific credibility floor that replaces the global
    ``superposition_min_confidence`` silencer.

    Because contributions are *summed*, a keyword vote and a GLiNER vote for
    different types both register — multi-technique compensation is structural,
    not cascade-position luck.

    Args:
        entity_types: the candidate type vocabulary for this slug.
        votes: the per-technique votes gathered for this slug.
        credibility: the resolved credibility matrix.
        eliminated: types hard-zeroed upstream (absorbent zeros) — they receive
            no pool mass and stay exactly ``0.0``.
        prior_scores: optional non-uniform prior over ``entity_types``; defaults
            to uniform. Hard-eliminated types are excluded from the prior.

    Returns:
        ``(type_scores, signals)`` — the normalized distribution and a
        provenance list recording each pooled / dropped vote.
    """
    signals: List[str] = []
    types = list(dict.fromkeys(entity_types))  # de-dup, preserve order
    if not types:
        return {}, signals

    elim = eliminated or set()
    live = [t for t in types if t not in elim]
    if not live:
        return {t: 0.0 for t in types}, ["pool:all_eliminated"]

    # --- Prior mass -------------------------------------------------------
    pooled: Dict[str, float] = {t: 0.0 for t in types}
    if prior_scores:
        prior_total = sum(max(prior_scores.get(t, 0.0), 0.0) for t in live)
        if prior_total > 0:
            for t in live:
                pooled[t] += PRIOR_POOL_WEIGHT * (
                    max(prior_scores.get(t, 0.0), 0.0) / prior_total
                )
        else:
            for t in live:
                pooled[t] += PRIOR_POOL_WEIGHT / len(live)
    else:
        for t in live:
            pooled[t] += PRIOR_POOL_WEIGHT / len(live)

    # --- Pool the votes ---------------------------------------------------
    # De-dup (technique, type) keeping the strongest raw_signal, so a technique
    # that fires twice for one type (two matching keywords) is not double-counted.
    best: Dict[Tuple[str, str], float] = {}
    for vote in votes:
        if vote.type_name not in pooled or vote.type_name in elim:
            # Vote for a type not in the vocabulary, or a hard-eliminated type.
            signals.append(f"pool:skip({vote.technique}→{vote.type_name}:off_vocab)")
            continue
        key = (vote.technique, vote.type_name)
        sig = max(0.0, min(1.0, float(vote.raw_signal)))
        if key not in best or sig > best[key]:
            best[key] = sig

    for (technique, type_name), raw_signal in best.items():
        cell = credibility.cell_for(technique, type_name)
        contribution = cell.weight * raw_signal
        if contribution < cell.floor:
            # Technique-specific credibility floor — the signal is too weak to
            # enter the pool. This is the per-technique replacement for the
            # global min-confidence gate.
            signals.append(
                f"pool:floored({technique}→{type_name}:"
                f"{contribution:.3f}<{cell.floor:.2f})"
            )
            continue
        pooled[type_name] += contribution
        signals.append(
            f"pool:{technique}→{type_name}@w{cell.weight:.2f}×s{raw_signal:.2f}"
            f"={contribution:.3f}"
        )

    # --- Normalize (absorbent zeros preserved) ---------------------------
    total = sum(pooled.values())
    if total <= 0:
        # No prior, no surviving vote — fall back to uniform over live types so
        # downstream argmax/entropy still has a defined distribution.
        return {t: (1.0 / len(live) if t in live else 0.0) for t in types}, (
            signals + ["pool:uniform_fallback"]
        )
    return {t: (v / total if t not in elim else 0.0) for t, v in pooled.items()}, signals


def pool_entropy(type_scores: Dict[str, float]) -> float:
    """Shannon entropy (bits) of a pooled distribution — diagnostic helper."""
    vals = [v for v in type_scores.values() if v > 0]
    if len(vals) <= 1:
        return 0.0
    total = sum(vals)
    return -sum((p / total) * math.log2(p / total) for p in vals)


__all__ = [
    "TECHNIQUES",
    "PRIOR_POOL_WEIGHT",
    "CredibilityConfigError",
    "CredibilityCell",
    "TechniqueCredibility",
    "CredibilityWeights",
    "DEFAULT_CREDIBILITY_WEIGHTS",
    "TechniqueVote",
    "pool_type_scores",
    "pool_entropy",
]
