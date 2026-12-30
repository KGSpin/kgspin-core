"""Validators for the three special entry shapes (R3's enforcement surface).

The pipeline schema declares three entry shapes that are "all still ordinary
ordered entries" but carry structured blocks: ``observation_step`` (policy),
``re_entry_step`` (the three leashes plus passes) and ``admission_step``
(graduation).  R3 binds those shapes to CAPABILITIES; this module is where the
binding is checked.

The M3 enforcement point, stated once: **a ``policy:`` block on a step whose
capability does not implement the OBSERVATION contract is a compile error.**
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Mapping, Sequence, Tuple

from kgspin_core.capabilities.leashes import (
    KEEP_DISTRIBUTION_RATIONALE,
    MIN_INDEPENDENT_SOURCES_FLOOR,
    MONOTONE_MODES,
    RETIRED_MONOTONE_MODES,
    RETRACTION_MODES,
)
from kgspin_core.capabilities.vocabularies import (
    ABSTENTION_VERDICTS,
    DOMINANCE_TESTS,
    PROTECTION_RULES,
    RETIRED_ABSTENTION_VERDICTS,
)

__all__ = [
    "ObservationPolicy",
    "ReEntryLeashes",
    "Graduation",
    "validate_observation_policy",
    "validate_re_entry",
    "validate_graduation",
    "ContractViolation",
]


class ContractViolation(ValueError):
    """A special-entry block that does not satisfy its registry contract."""


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------

_POLICY_KEYS = (
    "quorum_min_families",
    "dominance",
    "abstention",
    "protection",
    "k_truncation",
    "cut_name_master_min_families",
    "aggregation",
)

#: OPTIONAL policy keys. `aggregation` arrives with span-collapse aggregation and
#: every ratified flow predates it, so a missing key means the default rather
#: than a contract violation.
_OPTIONAL_POLICY_KEYS = ("aggregation",)

#: How the observation pools a marker array.
#:
#:   family_collapsed    -- A12 on (source_id, claim_class). TODAY'S BEHAVIOUR,
#:                          and the default. One marker survives per family, so
#:                          62 spaCy observations of one surface count once.
#:                          WHICH one (determinism): highest
#:                          calibrated mass; at a tie, the claim with the most
#:                          occurrences of its (source, type) in the array, then
#:                          the earliest marker (document order), then
#:                          source_id. A 62:4 majority can never flip on which
#:                          marker the dedupe happens to keep.
#:   span_pooled_bounded -- A12 on (source_id, OBSERVATION CONTEXT, claim_class):
#:                          path duplicates still die, distinct spans survive,
#:                          and pooling is bounded so multiplicity cannot run
#:                          away.
#:   interval_lb         -- the endgame: interval gating over the full array.
#:                          REFUSES to compile against an all-bootstrap bundle,
#:                          because an interval on unmeasured weights is a
#:                          confidence claim with nothing behind it.
AGGREGATIONS = ("family_collapsed", "span_pooled_bounded", "interval_lb")
DEFAULT_AGGREGATION = "family_collapsed"

#: The dominance test's declared tolerance (determinism).
#: A dominance value within this distance of the policy threshold is a NEAR
#: TIE and the verdict is AMBIGUOUS by contract — never decided by the last
#: bit of a float. The case: numeric payloads compiled in two environments
#: differed by 6e-8 and flipped an AMBIGUOUS seat on the fan-out spine. On the
#: 19 JNJ cells of record, 0 of 3,201 contested tests sit within this margin.
DOMINANCE_EPSILON = 1e-6

#: A10: the field was REMOVED from the schema.  A flow that still declares it is
#: declaring a knob that does not exist -- and, worse, implying the invariant is
#: negotiable.  Named so the error can say that instead of "unknown key".
_RETIRED_POLICY_KEYS: Mapping[str, str] = {
    "keep_distribution": (
        "A10 RULED + EDIT: keep_distribution is NOT config, it is an INVARIANT "
        "(always true) and the field was removed from the schema.  "
        + KEEP_DISTRIBUTION_RATIONALE
    ),
}


@dataclass(frozen=True)
class ObservationPolicy:
    """A validated observation policy.

    ``keep_distribution`` is not a field here either -- the invariant lives in
    :mod:`kgspin_core.capabilities.leashes` and the algebra reads it there.  A
    dataclass field would be a second place it could be set to False.
    """

    quorum_min_families: int
    dominance_test: str
    dominance_threshold: float
    abstention: Tuple[str, ...]
    protection: Tuple[str, ...]
    k_truncation: int
    #: how many OTHER evidence families must vote for the type a master record gives a name cut out of a longer one
    #: (its lead or its remainder) before that master vote counts; 0 = it counts alone
    cut_name_master_min_families: int
    aggregation: str = DEFAULT_AGGREGATION


def validate_observation_policy(policy: Any, *, where: str) -> ObservationPolicy:
    if not isinstance(policy, Mapping):
        raise ContractViolation(f"{where}: policy: must be a mapping, got {type(policy).__name__}")

    for key in policy:
        if key in _RETIRED_POLICY_KEYS:
            raise ContractViolation(f"{where}: policy.{key} -- {_RETIRED_POLICY_KEYS[key]}")
        if key not in _POLICY_KEYS:
            raise ContractViolation(
                f"{where}: unknown policy key {key!r}; the observation_step "
                f"shape declares {list(_POLICY_KEYS)}"
            )

    missing = [k for k in _POLICY_KEYS
               if k not in policy and k not in _OPTIONAL_POLICY_KEYS]
    if missing:
        raise ContractViolation(
            f"{where}: observation policy is missing {missing}.  The policy is "
            f"INLINE and complete by design -- 'no presets ... verbosity is the "
            f"documentation'."
        )

    quorum = _positive_int(policy["quorum_min_families"], where, "quorum_min_families")

    dominance = policy["dominance"]
    if not isinstance(dominance, Mapping):
        raise ContractViolation(f"{where}: policy.dominance must be a mapping")
    extra = set(dominance) - {"test", "threshold"}
    if extra:
        raise ContractViolation(
            f"{where}: policy.dominance has unknown keys {sorted(extra)}; the "
            f"shape is {{test, threshold}}"
        )
    test = dominance.get("test")
    if test not in DOMINANCE_TESTS:
        raise ContractViolation(
            f"{where}: policy.dominance.test {test!r} is not in {list(DOMINANCE_TESTS)}"
        )
    threshold = dominance.get("threshold")
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise ContractViolation(f"{where}: policy.dominance.threshold must be a number")

    abstention = _string_list(policy["abstention"], where, "abstention")
    for verdict in abstention:
        if verdict in RETIRED_ABSTENTION_VERDICTS:
            raise ContractViolation(
                f"{where}: policy.abstention lists {verdict!r} -- "
                f"{RETIRED_ABSTENTION_VERDICTS[verdict]}"
            )
        if verdict not in ABSTENTION_VERDICTS:
            raise ContractViolation(
                f"{where}: policy.abstention {verdict!r} is not in "
                f"{list(ABSTENTION_VERDICTS)}"
            )
    if not abstention:
        raise ContractViolation(
            f"{where}: policy.abstention is empty.  An observation with no "
            f"available abstention has no way to decline, which is the whole "
            f"point of the pool."
        )

    protection = _string_list(policy["protection"], where, "protection")
    for rule in protection:
        if rule not in PROTECTION_RULES:
            raise ContractViolation(
                f"{where}: policy.protection {rule!r} is not in "
                f"{sorted(PROTECTION_RULES)} (R6)"
            )

    k = _positive_int(policy["k_truncation"], where, "k_truncation")

    cut_master = _non_negative_int(policy["cut_name_master_min_families"], where, "cut_name_master_min_families")

    aggregation = policy.get("aggregation", DEFAULT_AGGREGATION)
    if not isinstance(aggregation, str) or aggregation not in AGGREGATIONS:
        raise ContractViolation(
            f"{where}: policy.aggregation must be one of {list(AGGREGATIONS)}, "
            f"got {aggregation!r}"
        )
    return ObservationPolicy(
        quorum_min_families=quorum,
        dominance_test=test,
        dominance_threshold=float(threshold),
        abstention=tuple(abstention),
        protection=tuple(protection),
        k_truncation=k,
        cut_name_master_min_families=cut_master,
        aggregation=aggregation,
    )


# ---------------------------------------------------------------------------
# Re-entry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReEntryLeashes:
    passes: int
    monotone: str
    retraction: str
    min_independent_sources: int


def validate_re_entry(entry: Mapping[str, Any], *, where: str) -> ReEntryLeashes:
    """Validate the re-entry knobs.  All four are mandatory by the schema."""
    passes = _positive_int(entry.get("passes"), where, "passes")

    monotone = entry.get("monotone")
    if monotone in RETIRED_MONOTONE_MODES:
        raise ContractViolation(
            f"{where}: monotone: {monotone!r} -- {RETIRED_MONOTONE_MODES[monotone]}"
        )
    if monotone not in MONOTONE_MODES:
        raise ContractViolation(
            f"{where}: monotone: {monotone!r} is not in {list(MONOTONE_MODES)}"
        )

    retraction = entry.get("retraction")
    if retraction not in RETRACTION_MODES:
        raise ContractViolation(
            f"{where}: retraction: {retraction!r} is not in {list(RETRACTION_MODES)}"
        )

    floor = entry.get("min_independent_sources")
    floor_int = _positive_int(floor, where, "min_independent_sources")
    if floor_int < MIN_INDEPENDENT_SOURCES_FLOOR:
        raise ContractViolation(
            f"{where}: min_independent_sources: {floor_int} is below the "
            f"normative floor {MIN_INDEPENDENT_SOURCES_FLOOR} (A11).  A flow may "
            f"raise the floor; nothing may lower it."
        )

    return ReEntryLeashes(
        passes=passes,
        monotone=monotone,
        retraction=retraction,
        min_independent_sources=floor_int,
    )


# ---------------------------------------------------------------------------
# Admission
# ---------------------------------------------------------------------------

_GRADUATION_KEYS = ("min_rel_support",)


@dataclass(frozen=True)
class Graduation:
    min_rel_support: int


def validate_graduation(graduation: Any, *, where: str) -> Graduation:
    if not isinstance(graduation, Mapping):
        raise ContractViolation(f"{where}: graduation: must be a mapping")
    extra = set(graduation) - set(_GRADUATION_KEYS)
    if extra:
        raise ContractViolation(
            f"{where}: graduation has unknown keys {sorted(extra)}; the "
            f"admission_step shape declares {list(_GRADUATION_KEYS)}"
        )
    if "min_rel_support" not in graduation:
        raise ContractViolation(f"{where}: graduation.min_rel_support is required")
    return Graduation(
        min_rel_support=_non_negative_int(
            graduation["min_rel_support"], where, "graduation.min_rel_support"
        )
    )


# ---------------------------------------------------------------------------


def _positive_int(value: Any, where: str, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractViolation(f"{where}: {field} must be an integer, got {value!r}")
    if value < 1:
        raise ContractViolation(f"{where}: {field} must be >= 1, got {value}")
    return value


def _non_negative_int(value: Any, where: str, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ContractViolation(f"{where}: {field} must be an integer, got {value!r}")
    if value < 0:
        raise ContractViolation(f"{where}: {field} must be >= 0, got {value}")
    return value


def _string_list(value: Any, where: str, field: str) -> List[str]:
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ContractViolation(f"{where}: {field} must be a list, got {value!r}")
    for item in value:
        if not isinstance(item, str):
            raise ContractViolation(f"{where}: {field} entries must be strings")
    return list(value)
