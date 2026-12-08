"""A12 provenance-dedupe -- applied at CONSUMPTION, never at emission.

MODEL s4:

    Anti-self-reinforcement: provenance-dedupe keyed on (source_id, CLAIM
    CLASS) -- one source may back one typing claim AND one rel-presence claim,
    never twice within a claim class through any path (A12) -- + cross-object
    reinforcement requires >= 2 independent sources.

WHY THIS IS NOT DONE AT APPEND TIME.  "Arrays, never pre-merged" forbids it.  If
the array collapsed a source's second marker on arrival, the ledger could not
show that the source spoke twice, and "through any path" would be unprovable
after the fact.  So the array keeps everything and the POOL applies the leash.

-- THE COLLISION WINNER (K-3, RATIFIED) ------------------------------------
A12 pins the KEY.  It does not say which marker REPRESENTS a source when that
source has emitted more than one inside one claim class.  The rule is
``max_calibrated``, ratified (K-3) on these grounds:

    "Order-independent (determinism-probe compatible) and consistent with the
     calibration doctrine -- the collision winner should be the claim the system
     trusts most after calibration, not an arrival-order accident."

The rule now lives in the REGISTRY (``capabilities.leashes.COLLISION_RULE``),
which is where R7 pins leash semantics; this module applies it and does not
restate it.  The two rules it beat are worth keeping written down: "first wins"
would make the verdict depend on the order mechanisms happened to run in,
breaking the ratified determinism probe for any producer that declares no order,
and summing would be the double-counting A12 forbids.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

from kgspin_core.algebra.calibration import CalibratedMarker
from kgspin_core.capabilities.leashes import COLLISION_RULE

__all__ = ["COLLISION_RULE", "DedupeResult", "dedupe", "dedupe_key_for"]


def dedupe_key_for(marker, aggregation: str):
    """The A12 key, under the declared aggregation.

    A12 was ratified to kill PATH multiplicity -- the same claim reaching the
    array twice through different routes. Keying on ``(source_id, claim_class)``
    alone also kills SPAN multiplicity, because `source_id` is the bare family
    name: measured on the JNJ ledger, `default:johnson johnson` carried 152
    markers (62 spaCy + 89 GLiNER contexts) and TWO survived, and across the
    document 80.0% of span observations were discarded at observation.

    Under `family_collapsed` the key is unchanged, so today's behaviour is
    preserved exactly. Under the span-aware modes the OBSERVATION CONTEXT joins
    the key, so two routes to the same observation still collapse while two
    genuinely distinct observations both survive.
    """
    # Typing is a DISTRIBUTION. A detector queried with several labels is
    # several pieces of evidence — one per TYPE it named — and collapsing them
    # to one claim per SOURCE discarded the distribution before the quorum saw
    # it (measured: 52 alias COMMERCIAL_OFFERING votes on one brand, suppressed by
    # GLiNER's single stronger COMPANY claim). The key therefore carries the
    # TYPE: one claim per (source, type, claim class) — never one per source.
    # A12's purpose is untouched: the same source still cannot back the same
    # typing claim twice through any path.
    source_id, claim_class = marker.marker.dedupe_key
    base = (source_id, marker.type_name, claim_class)
    if aggregation == "family_collapsed":
        return base
    detail = getattr(marker.marker.derivation, "detail", None) or {}
    context = detail.get("observation_context")
    if context is None:
        # No context recorded: fall back to the collapsed key rather than
        # inventing uniqueness. A marker with no span is not a distinct
        # observation just because we cannot see its span.
        return base
    return (source_id, str(context), marker.type_name, claim_class)


@dataclass(frozen=True)
class DedupeResult:
    kept: Tuple[CalibratedMarker, ...]
    #: (source_id, claim_class) -> the markers this leash suppressed.  Never
    #: discarded: the ledger has to be able to show the leash firing.
    suppressed: Tuple[CalibratedMarker, ...]

    def to_ledger(self) -> Dict[str, Any]:
        return {
            "rule": COLLISION_RULE,
            "rule_ratified": "K-3",
            "key": "(source_id, type, claim_class)",
            "key_ruled": "one claim per source and TYPE",
            "kept": len(self.kept),
            "suppressed": [
                {
                    "marker_id": m.marker.marker_id,
                    "source_id": m.source_id,
                    "claim_class": m.marker.claim_class,
                    "type": m.type_name,
                    "calibrated": round(float(m.calibrated), 6),
                }
                for m in self.suppressed
            ],
        }


def dedupe(markers: Iterable[CalibratedMarker],
           aggregation: str = "family_collapsed") -> DedupeResult:
    """Reduce to at most one marker per A12 key.

    The key depends on the declared aggregation -- see :func:`dedupe_key_for`.
    Default is `family_collapsed`: the (source_id, type, claim_class) key
    (one claim per source AND TYPE).

    Deterministic: ties on calibrated mass break on
    the DECLARED stable order — the claim with the most occurrences of its
    (source, type) in the array, then the earliest marker (lowest id = born
    first, document order), then source_id. The previous tie-break was the
    type NAME, which let four spaCy PERSON markers outvote sixty-two COMPANY
    markers on the JNJ registrant because "PERSON" > "COMPANY" as strings.
    """
    markers = list(markers)
    occurrences: Dict[Tuple[str, str], int] = {}
    for m in markers:
        k = (m.source_id, m.type_name)
        occurrences[k] = occurrences.get(k, 0) + 1
    best: Dict[Any, CalibratedMarker] = {}
    order: List[Any] = []
    suppressed: List[CalibratedMarker] = []

    for marker in markers:
        key = dedupe_key_for(marker, aggregation)
        incumbent = best.get(key)
        if incumbent is None:
            best[key] = marker
            order.append(key)
            continue
        if _rank(marker, occurrences) > _rank(incumbent, occurrences):
            best[key] = marker
            suppressed.append(incumbent)
        else:
            suppressed.append(marker)

    return DedupeResult(
        kept=tuple(best[key] for key in order),
        suppressed=tuple(suppressed),
    )


def _rank(marker: CalibratedMarker,
          occurrences: Dict[Tuple[str, str], int]) -> Tuple[float, int, int, str]:
    # Higher calibrated mass wins; then the declared stable order: most
    # occurrences of the (source, type) claim, earliest marker, source_id.
    return (float(marker.calibrated),
            occurrences.get((marker.source_id, marker.type_name), 0),
            -marker.marker.marker_id,
            marker.source_id)


def independent_sources(markers: Sequence[CalibratedMarker]) -> Tuple[str, ...]:
    """Distinct source ids among the given markers, in first-seen order.

    Used by the cross-object reinforcement floor (A11): a marker derived from
    another object's verdict counts only when at least
    ``min_independent_sources`` distinct sources back the claim.
    """
    seen: Dict[str, None] = {}
    for marker in markers:
        seen.setdefault(marker.source_id, None)
    return tuple(seen)
