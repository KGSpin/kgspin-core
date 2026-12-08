"""The one algebra -- markers, calibration, observation, re-entry.

MODEL s4 opens with the sentence this package exists to make true:

    One algebra, per-profile SCHEDULES (the two legacy engines converge;
    code-round work).

The SCHEDULE is the flow file: which observation, with which policy, at which
position.  The ALGEBRA is here, and it is the same code whichever flow ran it.

  markers.py      the marker and the append-only array (never pre-merged, never
                  destroyed; retraction annotates)
  calibration.py  raw -> calibrated, AT observation; scalar weights say they are
                  a one-bin fallback
  dedupe.py       A12 provenance-dedupe on (source_id, claim_class)
  observation.py  the pool: quorum, dominance, abstention, protection,
                  k-truncation, keep_distribution
  reentry.py      the bounded monotone second observation and its three leashes
  objects.py      the thin object the algebra types

Two constants in here are PROVISIONAL pending design decisions and say so at their
definition: ``dedupe.COLLISION_RULE`` (K-3) and
``reentry.ABSTENTION_IS_ABSORBING`` (K-4).
"""

from __future__ import annotations

from kgspin_core.algebra.calibration import (
    CalibratedMarker,
    CalibrationBasis,
    CalibrationError,
    CalibrationTable,
    Calibrator,
)
from kgspin_core.algebra.dedupe import dedupe, independent_sources
from kgspin_core.algebra.markers import (
    CLAIM_REL_PRESENCE,
    CLAIM_TYPING,
    DIRECT,
    Derivation,
    EvidenceMarker,
    MarkerArray,
    Retraction,
)
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import (
    STATE_AMBIGUOUS,
    STATE_TYPED,
    STATE_UNKNOWN,
    ObservationError,
    Verdict,
    observe,
)
from kgspin_core.algebra.reentry import ReEntryResult, re_observe

__all__ = [
    "CLAIM_REL_PRESENCE",
    "CLAIM_TYPING",
    "DIRECT",
    "STATE_AMBIGUOUS",
    "STATE_TYPED",
    "STATE_UNKNOWN",
    "CalibratedMarker",
    "CalibrationBasis",
    "CalibrationError",
    "CalibrationTable",
    "Calibrator",
    "Derivation",
    "EvidenceMarker",
    "MarkerArray",
    "ObservationError",
    "ReEntryResult",
    "Retraction",
    "TypedObject",
    "Verdict",
    "dedupe",
    "independent_sources",
    "observe",
    "re_observe",
]
