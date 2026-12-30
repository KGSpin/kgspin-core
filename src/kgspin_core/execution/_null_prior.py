"""D — the null-hypothesis prior at the identity seat (schema 6.3.33).

The rule was fixed in advance and is implemented here exactly. Pure functions: the record's parse, the weight's source
and the decision. ``identity_snap`` reads the signals and emits the events.

The weight is the bundle's (``weight_source: declared``) or the matched master record's (``null_prior_weight``, for
``lexicon_flag`` / ``edit_log_derived``). What each signal counts (``signal_weights``) and the ``midpoint`` a tie is decided at are the bundle's; this module holds no number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple


__all__ = ["ARM_ON", "WEIGHT_SOURCES", "RECORD_WEIGHT_FIELD", "NullPrior", "NullPriorError",
           "SIGNALS", "parse_record", "effective", "weight_for", "decide"]

ARM_ON = "on"
ARMS = ("off", "on")
WEIGHT_SOURCES = ("declared", "lexicon_flag", "edit_log_derived")
#: the master record field the non-declared sources read
RECORD_WEIGHT_FIELD = "null_prior_weight"
#: the four signals, as the bundle names them and in the order they are read
SIGNALS = ("type_evidence", "name_case", "document_corroboration", "embedded_master")


class NullPriorError(ValueError):
    """A null-prior record core refuses at load (the compiler refuses the same shapes)."""


@dataclass(frozen=True)
class NullPrior:
    weight_source: str
    weight: Optional[float]          # only for ``declared``
    lineage: Optional[str]
    signal_weights: Mapping[str, float]
    midpoint: float


def _share(value: Any, where: str) -> float:
    """A written number in [0, 1]; anything else, nothing written included, is refused."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
            math.isfinite(value) and 0.0 <= float(value) <= 1.0):
        raise NullPriorError(f"{where}: {value!r} is not a number in [0, 1]")
    return float(value)


def parse_record(raw: Any, where: str) -> Optional[NullPrior]:
    """One ``{arm, weight_source, weight, signal_weights, midpoint}`` record -> the armed prior, or ``None`` when off."""
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise NullPriorError(f"{where}: is {type(raw).__name__}, not a mapping")
    arm = raw.get("arm")
    if arm not in ARMS:
        raise NullPriorError(f"{where}.arm: {arm!r} is not one of {list(ARMS)} (write it quoted)")
    if arm != ARM_ON:
        return None
    source = raw.get("weight_source")
    if source not in WEIGHT_SOURCES:
        raise NullPriorError(f"{where}.weight_source: {source!r} is not one of {list(WEIGHT_SOURCES)}")
    written = raw.get("signal_weights")
    if not isinstance(written, Mapping) or set(written) != set(SIGNALS):
        raise NullPriorError(f"{where}.signal_weights: {written!r} does not give each of {list(SIGNALS)} a number")
    signals = {name: _share(written[name], f"{where}.signal_weights.{name}") for name in SIGNALS}
    midpoint = _share(raw.get("midpoint"), f"{where}.midpoint")
    weight = raw.get("weight")
    if source == "declared":
        if not isinstance(weight, Mapping) or "value" not in weight:
            raise NullPriorError(f"{where}.weight: {weight!r} is not a map with a `value`")
        value = _share(weight["value"], f"{where}.weight.value")
        return NullPrior("declared", value, str(weight.get("lineage") or ""), signals, midpoint)
    if weight is not None:
        raise NullPriorError(f"{where}.weight: refused under weight_source: {source}")
    return NullPrior(str(source), None, None, signals, midpoint)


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


def decide(signals: Mapping[str, int], prior: NullPrior, weight: float, confidence: float) -> Tuple[bool, float, float]:
    """``(master_wins, support, posterior)``. Support is the sum of each signal times its weight. The master wins where
    support is above 0, or is 0 and the prior's weight is below the midpoint; the posterior is confidence × (1 − weight)."""
    support = round(sum(prior.signal_weights[name] * signals[name] for name in SIGNALS), 9)
    master = support > 0 or (support == 0 and weight < prior.midpoint)
    return master, support, float(confidence) * (1.0 - float(weight))
