"""Evidence markers and marker arrays -- the substrate of the one algebra.

MODEL s4, the paragraph this module implements:

    Evidence markers: (source_id, family, type, RAW score, derivation).  Arrays,
    never pre-merged, never destroyed.  Birth labels are ordinary first markers.
    NO FINALIZER CLASS -- every mechanism (master data included) emits evidence
    adjudicated by thresholds.

Three properties are structural here rather than tested-for:

  1. **Never pre-merged.**  :class:`MarkerArray` has no merge, no combine, no
     collapse.  Pooling happens at OBSERVATION, over a copy.
  2. **Never destroyed.**  There is no ``remove``.  Re-entry RETRACTS a marker
     by recording a retraction against it; the marker stays in the array with
     its retraction visible, because a retracted marker is evidence about what
     the pipeline believed and why it stopped believing it.
  3. **Raw survives.**  ``raw_score`` is written once and never rewritten.
     Calibration produces a NEW value at observation and does not touch it.

The convergence this module starts: the two legacy engines each carried their
own vote object (fan-out's ``TypeSignal``/``TechniqueVote`` pooling and
discovery's typing path).  A marker is the single shape both become.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

from kgspin_core.capabilities.evidence_families import assert_family
from kgspin_core.capabilities.leashes import CLAIM_CLASSES, dedupe_key

__all__ = [
    "Derivation",
    "DIRECT",
    "EvidenceMarker",
    "MarkerArray",
    "Retraction",
    "CLAIM_TYPING",
    "CLAIM_REL_PRESENCE",
]

CLAIM_TYPING = "typing"
CLAIM_REL_PRESENCE = "rel_presence"


@dataclass(frozen=True)
class Derivation:
    """Where a marker came from, and what it depends on.

    ``depends_on`` names the objects whose VERDICTS this marker was derived
    from, paired with the verdict generation it saw.  That pairing is what makes
    "derivation-stale" decidable without a graph walk: if the object's verdict
    generation has moved past what this marker saw, the marker is stale.

    A marker with no dependencies (``DIRECT``) can never go stale -- a spaCy
    label does not stop being a spaCy label because some other candidate
    retyped.
    """

    mechanism: str
    depends_on: Tuple[Tuple[str, int], ...] = ()
    #: Free-form detail the emitting mechanism wants in the ledger (the matched
    #: anchor, the rel id, the master-data record).  Never read by the algebra.
    detail: Mapping[str, Any] = field(default_factory=dict)

    def is_stale(self, generations: Mapping[str, int]) -> bool:
        return any(
            generations.get(object_id, seen) != seen
            for object_id, seen in self.depends_on
        )


#: The derivation of a marker emitted straight from the text.
DIRECT = Derivation(mechanism="direct")


@dataclass(frozen=True)
class Retraction:
    """A recorded retraction.  Retraction annotates; it never deletes."""

    pass_index: int
    reason: str


#: The id an unstamped marker carries.  :meth:`MarkerArray.append` replaces it
#: with the marker's position in its own array.
#:
#: WHY NOT A GLOBAL COUNTER (E1, fixed 2026-08-30).  It was one, and that made a
#: document's marker ids depend on how many documents had been processed before
#: it in the same interpreter.  Probe P11 compares "full output including marker
#: arrays and their ORDER" across FRESH interpreters with differing hash seeds,
#: and the calibration log wants an ``emission_seq`` "monotonic within (run_id,
#: doc_id)".  Both want a per-document basis; a process-global counter is
#: neither reproducible nor per-document.  Array position is both, and it is
#: also what retraction already looks up.
UNSTAMPED = 0


@dataclass(frozen=True)
class EvidenceMarker:
    """One (source_id, family, type, RAW score, derivation) marker.

    ``source_id`` is the identity provenance-dedupe keys on (A12) -- the
    concrete emitter, e.g. ``spacy``, ``anchor:corporate_legal_forms``,
    ``master_data:lei``.  ``family`` is its R4 evidence family, which is what
    quorum counts.  Two markers can share a family and differ in source (two
    anchors); dedupe keys on source, quorum counts family, and keeping those
    separate is the whole content of "independent evidence".
    """

    source_id: str
    family: str
    type_name: str
    raw_score: float
    derivation: Derivation = DIRECT
    claim_class: str = CLAIM_TYPING
    #: RETRACTED by AMENDMENT-2 §2, and KEPT AS A
    #: FIELD so the retraction can be enforced rather than merely intended.
    #:
    #: It meant: the type is SETTLED by this marker, not voted on by it — the
    #: dominance test bypassed for an anchor entry whose ``role: delimiter``
    #: marks the type outright. Measured on the AAPL 10-K at ``81b4231``, that
    #: anchor fired 26 times and was REFUSED 51 more at ``ratio = 1.214``
    #: against a 1.25 threshold, because model markers on a short product name
    #: ("Mac", "iPad") pull the ratio under the line. The problem is real.
    #:
    #: The ROUTE is what the engine's rule forbids: no privileged routes, a hint
    #: raises confidence rather than replacing the test that weighs it. So the
    #: measured problem goes back to CALIBRATION, where a number that competes
    #: with other numbers belongs, and ``Calibrator.calibrate`` REFUSES any
    #: marker that arrives with this set. The field survives its own retraction
    #: precisely so that refusal has something to test: a deleted field would
    #: make a reintroduction a silent new feature, and this one already shipped
    #: twice.
    definitive: bool = False
    marker_id: int = UNSTAMPED
    retraction: Optional[Retraction] = None
    #: VOTE ATTRIBUTION: the document character span ``[start, end)`` this vote
    #: was CAST ON, for a producer that votes on a span (a detector). ``None``
    #: for a marker about the object as a whole (anchors, keywords, master
    #: data, seat priors) or a detection with no document position. Not part
    #: of equality: two votes are the same vote whatever span recorded them.
    cast_span: Optional[Tuple[int, int]] = field(default=None, compare=False)

    def __post_init__(self) -> None:
        assert_family(self.family)
        if self.claim_class not in CLAIM_CLASSES:
            raise ValueError(
                f"marker claim_class {self.claim_class!r} is not in "
                f"{list(CLAIM_CLASSES)} (A12)"
            )
        if not (0.0 <= float(self.raw_score) <= 1.0):
            raise ValueError(
                f"raw_score {self.raw_score!r} is outside [0, 1].  Raw scores are "
                f"the calibration input; an out-of-range one makes every "
                f"calibrated value downstream meaningless."
            )
        if not self.source_id:
            raise ValueError("a marker with no source_id cannot be deduped (A12)")

    @property
    def retracted(self) -> bool:
        return self.retraction is not None

    @property
    def dedupe_key(self) -> Tuple[str, str]:
        return dedupe_key(self.source_id, self.claim_class)

    def to_ledger(self) -> Dict[str, Any]:
        return {
            "marker_id": self.marker_id,
            "source_id": self.source_id,
            "family": self.family,
            "type": self.type_name,
            "raw_score": round(float(self.raw_score), 6),
            "claim_class": self.claim_class,
            # Emitted only when TRUE: every marker in every ledger to date is
            # non-definitive, and a field that reads `false` on all of them
            # would move every ledger byte for a property almost none of them
            # has.
            **({"definitive": True} if self.definitive else {}),
            "derivation": {
                "mechanism": self.derivation.mechanism,
                "depends_on": [list(d) for d in self.derivation.depends_on],
                "detail": dict(self.derivation.detail),
            },
            # Emitted only when set (additive): a marker with no cast span
            # writes exactly the bytes it wrote before attribution existed.
            **({"cast_span": [int(self.cast_span[0]), int(self.cast_span[1])]}
               if self.cast_span is not None else {}),
            "retracted": self.retracted,
            "retraction": (
                None
                if self.retraction is None
                else {
                    "pass": self.retraction.pass_index,
                    "reason": self.retraction.reason,
                }
            ),
        }


class MarkerArray:
    """An append-only array of evidence markers for one object.

    No ``remove``, no ``merge``, no ``clear``.  The two mutating operations are
    :meth:`append` and :meth:`retract`, and retraction preserves the marker.
    """

    __slots__ = ("_markers", "_refused")

    def __init__(self, markers: Iterable[EvidenceMarker] = ()) -> None:
        self._markers: List[EvidenceMarker] = []
        self._refused: Dict[str, str] = {}
        for marker in markers:
            self.append(marker)

    def __len__(self) -> int:
        return len(self._markers)

    def __iter__(self) -> Iterator[EvidenceMarker]:
        return iter(self._markers)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"MarkerArray({len(self._markers)} markers)"

    def append(self, marker: EvidenceMarker) -> EvidenceMarker:
        """Add a marker, stamping its array-scoped id.  Never merges (MODEL s4).

        Returns the STAMPED marker, which is the one that is in the array -- a
        caller holding the pre-append object holds an unstamped copy.  Ids are
        scoped to the array, so they are deterministic for a given document
        regardless of what else the process has done.
        """
        if not isinstance(marker, EvidenceMarker):
            raise TypeError(f"expected EvidenceMarker, got {type(marker).__name__}")
        stamped = replace(marker, marker_id=len(self._markers) + 1)
        self._markers.append(stamped)
        return stamped

    def extend(self, markers: Iterable[EvidenceMarker]) -> None:
        for marker in markers:
            self.append(marker)

    def subset(self, keep: Callable[[EvidenceMarker], bool]) -> "MarkerArray":
        """A NEW array holding the markers ``keep`` accepts, with their ids UNCHANGED.

        Typing read at the seat: a seat's distribution is an observation of
        the candidate's own markers restricted to the ones that seat may read, and
        its ledger must cite the same marker ids the candidate's verdict cites —
        re-appending would re-stamp them. The source array is not touched.
        """
        out = MarkerArray()
        out._markers = [m for m in self._markers if keep(m)]
        out._refused = dict(self._refused)
        return out

    def refuse(self, type_name: str, reason: str) -> bool:
        """The object cannot be ``type_name``: no marker for that type is live, whether it is here already or appended
        later. The markers stay in the array. True the first time a type is refused."""
        if type_name in self._refused:
            return False
        self._refused[type_name] = reason
        return True

    @property
    def refused(self) -> Dict[str, str]:
        """The refused types, each with what refused it."""
        return dict(self._refused)

    def live(self, claim_class: Optional[str] = None) -> Tuple[EvidenceMarker, ...]:
        """Markers that are not retracted and whose type is not refused, optionally filtered by claim class."""
        return tuple(
            m
            for m in self._markers
            if not m.retracted and m.type_name not in self._refused
            and (claim_class is None or m.claim_class == claim_class)
        )

    def all(self) -> Tuple[EvidenceMarker, ...]:
        return tuple(self._markers)

    def retract(self, marker_id: int, *, pass_index: int, reason: str) -> EvidenceMarker:
        """Record a retraction against a marker.  The marker STAYS.

        Returns the retracted marker.  Retracting an already-retracted marker is
        an error rather than a no-op: it means two passes both believed they
        were the first to invalidate it, which is a bug in the caller's
        bookkeeping and not something to absorb quietly.
        """
        for index, marker in enumerate(self._markers):
            if marker.marker_id != marker_id:
                continue
            if marker.retracted:
                raise ValueError(
                    f"marker {marker_id} is already retracted "
                    f"({marker.retraction!r}); a second retraction means two "
                    f"passes each believed they were the first."
                )
            retracted = replace(
                marker, retraction=Retraction(pass_index=pass_index, reason=reason)
            )
            self._markers[index] = retracted
            return retracted
        raise KeyError(f"no marker with id {marker_id} in this array")

    def to_ledger(self) -> List[Dict[str, Any]]:
        return [m.to_ledger() for m in self._markers]

    def fingerprint(self) -> Tuple[Tuple[Any, ...], ...]:
        """A stable snapshot for the keep_distribution adversarial test.

        Two fingerprints taken around an observation must be equal: an
        observation SELECTS, it does not consume.
        """
        return tuple(
            (
                m.marker_id,
                m.source_id,
                m.family,
                m.type_name,
                float(m.raw_score),
                m.claim_class,
                m.retracted,
            )
            for m in self._markers
        )
