"""D — the null-hypothesis prior at the identity seat (schema 6.3.33).

The rule is pre-registered and implemented here exactly. Pure functions: the record's parse, the weight's source
and the decision. ``identity_snap`` reads the signals and emits the events.

Core holds no number. The weight is the bundle's (``weight_source: declared``) or the matched master
record's (``null_prior_weight``, for ``lexicon_flag`` / ``edit_log_derived``), and the only constant
is the prior's own midpoint (0.5), where a tie goes to the null.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

__all__ = ["ARM_ON", "WEIGHT_SOURCES", "RECORD_WEIGHT_FIELD", "NullPrior", "NullPriorError",
           "parse_record", "effective", "weight_for", "decide"]

ARM_ON = "on"
ARMS = ("off", "on")
WEIGHT_SOURCES = ("declared", "lexicon_flag", "edit_log_derived")
#: the master record field the non-declared sources read
RECORD_WEIGHT_FIELD = "null_prior_weight"
MIDPOINT = 0.5


class NullPriorError(ValueError):
    """A null-prior record core refuses at load (the compiler refuses the same shapes)."""


@dataclass(frozen=True)
class NullPrior:
    weight_source: str
    weight: Optional[float]          # only for ``declared``
    lineage: Optional[str]


def parse_record(raw: Any, where: str) -> Optional[NullPrior]:
    """One ``{arm, weight_source, weight}`` record -> the armed prior, or ``None`` when off."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise NullPriorError(f"{where}: is {type(raw).__name__}, not a mapping")
    arm = raw.get("arm", "off")
    if arm not in ARMS:
        raise NullPriorError(f"{where}.arm: {arm!r} is not one of {list(ARMS)} (write it quoted)")
    if arm != ARM_ON:
        return None
    source = raw.get("weight_source")
    if source not in WEIGHT_SOURCES:
        raise NullPriorError(f"{where}.weight_source: {source!r} is not one of {list(WEIGHT_SOURCES)}")
    weight = raw.get("weight")
    if source == "declared":
        if not isinstance(weight, Mapping) or "value" not in weight:
            raise NullPriorError(f"{where}.weight: required under weight_source: declared")
        value = weight["value"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
                math.isfinite(value) and 0.0 <= float(value) <= 1.0):
            raise NullPriorError(f"{where}.weight.value: {value!r} is not a number in [0, 1]")
        return NullPrior("declared", float(value), str(weight.get("lineage") or ""))
    if weight is not None:
        raise NullPriorError(f"{where}.weight: refused under weight_source: {source}")
    return NullPrior(str(source), None, None)


def effective(base: Optional[NullPrior], by_genre: Mapping[str, Any], genre: Optional[str],
              where: str) -> Optional[NullPrior]:
    """The document's prior: the genre's whole record when one is declared, else the base."""
    if genre and genre in (by_genre or {}):
        return parse_record(by_genre[genre], f"{where}_by_genre.{genre}")
    return base


def weight_for(prior: NullPrior, record: Mapping[str, Any]) -> Optional[float]:
    """The prior's weight for one matched record; ``None`` when the source has no number for it."""
    if prior.weight_source == "declared":
        return prior.weight
    value = record.get(RECORD_WEIGHT_FIELD) if isinstance(record, Mapping) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) \
            or not 0.0 <= float(value) <= 1.0:
        return None
    return float(value)


def decide(signals: Mapping[str, int], weight: float, confidence: float) -> Tuple[bool, int, float]:
    """``(master_wins, support, posterior)`` by the pre-registered rule (T7 §3): master wins iff
    support > 0, or support == 0 and weight < 0.5; the posterior is confidence × (1 − weight)."""
    support = int(sum(int(v) for v in signals.values()))
    master = support > 0 or (support == 0 and weight < MIDPOINT)
    return master, support, float(confidence) * (1.0 - float(weight))


def signal_dict(s1: int, s2: int, s3: int, s4: int) -> Dict[str, int]:
    return {"S1_type_verdict": s1, "S2_name_case": s2, "S3_document_corroboration": s3,
            "S4_embedded_master": s4}
