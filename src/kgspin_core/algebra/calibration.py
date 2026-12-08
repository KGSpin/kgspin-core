"""Calibration -- applied AT OBSERVATION, never at emission.

MODEL s4:

    Calibration: commensurability comes from measured P(correct | source, type,
    score); applied at observation; raw survives in the marker; tables are
    versioned artifacts fed by the typing-calibration log (PRD stub); scalar
    weights are the thin-data fallback and say so.

Two consequences the code makes structural:

  * **Applied at observation.**  A calibrator takes markers and returns
    calibrated values; it never writes back.  ``EvidenceMarker.raw_score`` is
    frozen and there is no setter.
  * **Scalar weights say so.**  Every calibrated value carries the
    :class:`CalibrationBasis` that produced it, and a scalar basis is labelled
    ``SCALAR_ONE_BIN`` with its thin-data caveat in the ledger.  A one-bin curve
    that reported itself the same way as a measured table would make the
    statistical tier (T3) unreadable.

The engine holds no weights.  Per-type ``evidence_weights`` come from the domain
bundle; measured tables come from ``calib/`` artifacts resolved by URI.  This
module holds the ARITHMETIC and the provenance, which is all an engine repo is
allowed to hold.

THE THREE DECLARED CELL FORMS:

    float                                   a one-bin scalar; lineage assumed bootstrap
    {value: float, lineage: <enum>}         a scalar WITH its provenance
    {table: uri}                            a measured curve

The middle form is the amendment, and its rationale is the same honesty the
calibration doctrine already demanded: *"a result depending on a bootstrap cell
is a different claim from one depending on a measured cell"*.  So the lineage
travels into the ledger with the calibrated value rather than being flattened
into "scalar".

A BARE string is still not a form, and is rejected rather than guessed at --
guessing would resolve the exact ambiguity the ``{table:}`` form exists to
remove.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

from kgspin_core.algebra.markers import EvidenceMarker
from kgspin_core.capabilities.evidence_families import assert_family
from kgspin_core.capabilities.uri import is_uri

__all__ = [
    "CalibrationBasis",
    "CalibratedMarker",
    "CalibrationTable",
    "Calibrator",
    "CalibrationError",
]


class CalibrationError(ValueError):
    """A calibration that cannot be performed as declared."""


class CalibrationBasis(enum.Enum):
    """What produced a calibrated value -- carried into the ledger."""

    #: A scalar per-type evidence weight.  MODEL s4 calls this "one-bin
    #: calibration"; it is the THIN-DATA FALLBACK and the ledger says so.
    SCALAR_ONE_BIN = "scalar_one_bin"
    #: A measured P(correct | source, type, score) table, resolved by URI.
    MEASURED_TABLE = "measured_table"


#: Declared per-cell lineages (schema amendment 2026-08-31).  ``bootstrap`` is
#: the assumed lineage of a bare float, which is why the bare form stays legal:
#: it says the same thing more briefly.
LINEAGES: tuple = ("bootstrap", "universal_row", "measured")
BOOTSTRAP = "bootstrap"


@dataclass(frozen=True)
class CalibratedMarker:
    """A marker plus the calibrated mass an observation should count.

    The marker is carried whole, so nothing downstream has to reconstruct the
    raw score or the derivation from a flattened tuple.
    """

    marker: EvidenceMarker
    calibrated: float
    basis: CalibrationBasis
    basis_ref: str
    #: The cell's declared provenance.  A result depending on a bootstrap cell
    #: is a different claim from one depending on a measured cell, and the
    #: ledger has to be able to say which.
    lineage: str = BOOTSTRAP

    @property
    def type_name(self) -> str:
        return self.marker.type_name

    @property
    def family(self) -> str:
        return self.marker.family

    @property
    def source_id(self) -> str:
        return self.marker.source_id

    def to_ledger(self) -> Dict[str, Any]:
        entry = self.marker.to_ledger()
        entry["calibrated"] = round(float(self.calibrated), 6)
        entry["calibration_basis"] = self.basis.value
        entry["calibration_ref"] = self.basis_ref
        entry["calibration_lineage"] = self.lineage
        if self.basis is CalibrationBasis.SCALAR_ONE_BIN:
            entry["calibration_caveat"] = (
                "scalar weight -- a ONE-BIN curve, the thin-data fallback "
                "(MODEL s4).  Not a measured P(correct | source, type, score)."
            )
        return entry


@dataclass(frozen=True)
class CalibrationTable:
    """A measured calibration table, resolved from a ``calib/`` artifact.

    ``bins`` maps (family, type) to an ordered list of (upper_bound, p_correct).
    The engine never authors one; it resolves and reads.
    """

    ref: str
    version: str
    bins: Mapping[Tuple[str, str], Sequence[Tuple[float, float]]]

    def lookup(self, family: str, type_name: str, raw: float) -> float:
        curve = self.bins.get((family, type_name))
        if curve is None:
            raise CalibrationError(
                f"calibration table {self.ref!r}@{self.version} has no curve for "
                f"(family={family!r}, type={type_name!r}).  A missing curve is "
                f"not a zero: the table cannot say how reliable this source is "
                f"here, and guessing would silently invent commensurability."
            )
        for upper, p_correct in curve:
            if raw <= upper:
                return float(p_correct)
        raise CalibrationError(
            f"calibration table {self.ref!r} curve for ({family}, {type_name}) "
            f"does not cover raw={raw}"
        )


#: Resolves a ``calib/...`` URI to a table.  Supplied by the caller (the
#: compiler holds the artifact set, A13); the engine never reads a path itself.
TableResolver = Callable[[str], CalibrationTable]


class Calibrator:
    """Maps raw marker scores to calibrated mass under a type's evidence weights.

    ``evidence_weights`` is the domain bundle's per-type block:
    ``{type_name: {family: scalar | "calib/..." }}``.  The engine holds none of
    it -- the mapping is passed in.
    """

    def __init__(
        self,
        evidence_weights: Mapping[str, Mapping[str, Any]],
        *,
        table_resolver: Optional[TableResolver] = None,
        type_paths: Optional[Mapping[str, str]] = None,
    ) -> None:
        self._weights = evidence_weights
        self._resolver = table_resolver
        #: Each type's FULLY-QUALIFIED
        #: YAML path, ``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>`` — what every
        #: ``basis_ref`` and ledger key naming a weight cell starts with. The
        #: engine holds no ontology, so the caller hands it in
        #: (``{t: bundle.ontology[t].key_path}``); a type it does not cover keeps
        #: the tier as the schema's wildcard.
        self._type_paths = dict(type_paths or {})
        self._tables: Dict[str, CalibrationTable] = {}
        #: THE RAW SCORE A SCORELESS FAMILY DOES NOT HAVE.
        #:
        #: spaCy exposes no per-entity confidence, so every one of its markers
        #: lands at the same constant (`score_source: "absent - spaCy exposes
        #: none (FLAG-1)"`, raw_score 1.0). Measured on a real filing: the
        #: surface "Notes" carried NINE spaCy votes at a calibrated 0.7 against
        #: GLiNER's 0.46-0.59 — a constant outvoting a scored family BY
        #: CONSTRUCTION, because a family that always answers 1.0 wins every
        #: comparison with a family that answers honestly.
        #:
        #: IT IS PER (TYPE, FAMILY), read from the artifact's own cell —
        #: `evidence_weights.<T>.<family>.normalization` — and NOT from the
        #: language pack. The pack
        #: was the wrong home: whether spaCy publishes a score is a property of
        #: spaCy, but what a scoreless observation is WORTH is a calibration
        #: question, and calibration is per type. So it lives beside the weight
        #: it multiplies, where calibration can already reach it — and there is
        #: no second mapping here to fall out of step with the artifact.
        #: Which families were actually substituted, for the caller's ledger.
        #: The event belongs at the STEP (once per family per document), and
        #: the calibrator has no ledger of its own.
        self.normalized_families: Dict[str, float] = {}
        #: The same record at the grain the artifact declares it:
        #: ``(type, family) -> normalization``. ``normalized_families`` keeps the
        #: first value per family; the ledger needs the instantiated key
        #: ``evidence_weights.<T>.<family>.normalization``, which only this has.
        self.normalized_cells: Dict[tuple, float] = {}
        #: EVERY CELL
        #: THAT BECAME MASS. ``(type, family) -> {leaf, value, lineage}``, first
        #: use per document. This is the only place a family weight turns into
        #: calibrated mass, and it has no ledger of its own, so the leaf the
        #: artifact declares (``evidence_weights.<T>.<family>.value``) was read on
        #: every run and named on none. The observation step reads this and
        #: emits one ``evidence_weight_applied`` event per cell.
        self.consumed_cells: Dict[tuple, Dict[str, Any]] = {}

    def begin_document(self) -> None:
        """Forget which families were substituted for.

        A Calibrator is a SERVICE and one instance can serve many documents.
        Without this, document 2 inherits document 1's record and its step
        reports a substitution that did not happen in it — a ledger line about
        the wrong document, which is the failure class this whole sprint is an
        RCA of. Called by the observation step, which is the first reader.
        """
        self.normalized_families = {}
        self.normalized_cells = {}
        self.consumed_cells = {}

    def declared_lineages(self) -> frozenset:
        """Every lineage the loaded weights declare.

        Used by the `interval_lb` compile-refusal: an interval built on
        bootstrap weights is a confidence claim with nothing measured behind it,
        so the refusal needs to know whether ANY cell has been measured.
        """
        found = set()
        for families in (self._weights or {}).values():
            if not isinstance(families, Mapping):
                continue
            for cell in families.values():
                if isinstance(cell, Mapping) and "value" in cell:
                    found.add(str(cell.get("lineage") or BOOTSTRAP))
                elif isinstance(cell, Mapping) and "table" in cell:
                    found.add("measured")
                else:
                    found.add(BOOTSTRAP)
        return frozenset(found)

    def _raw_score(self, marker: EvidenceMarker, cell: Any) -> float:
        """The raw score to calibrate — the marker's own, or D6's substitution.

        A family whose CELL declares ``normalization`` EXPOSES NO SCORE:
        whatever constant its producer emitted says nothing about that
        observation, and treating it as a confidence is what let nine spaCy
        votes at 1.0 outrank GLiNER at 0.46. The substitution is recorded on
        the calibrator so the step can ledger it ONCE PER FAMILY PER DOCUMENT
        rather than once per marker — one fact about the run, not one fact per
        observation it governed.

        A cell written as a bare number declares no normalization and cannot:
        the ``{value, lineage}`` object form is where the field lives, which is
        the same object form the lineage already required.
        """
        if not isinstance(cell, Mapping):
            return float(marker.raw_score)
        substitute = cell.get("normalization")
        if substitute is None:
            return float(marker.raw_score)
        try:
            value = float(substitute)
        except (TypeError, ValueError):
            raise CalibrationError(
                f"{self.key_path(marker.type_name)}.evidence_weights.{marker.family}."
                f"normalization is {substitute!r}, which is not a number. It "
                f"is substituted AS A RAW SCORE, so a value that could not be "
                f"read would leave the family looking normalised and quietly "
                f"calibrating on its own constant."
            ) from None
        if not (0.0 <= value <= 1.0):
            raise CalibrationError(
                f"{self.key_path(marker.type_name)}.evidence_weights.{marker.family}."
                f"normalization is {value}, outside [0, 1]. Raw scores are the "
                f"calibration input; an out-of-range one makes every "
                f"calibrated value downstream meaningless."
            )
        self.normalized_families.setdefault(marker.family, value)
        self.normalized_cells.setdefault((marker.type_name, marker.family), value)
        return value

    #: AMENDMENT-2 §2's refusal reason, named so the message and any probe
    #: watching for it cannot spell it differently.
    DEFINITIVE_RETRACTED = "definitive_marker_retracted"

    def calibrate(self, marker: EvidenceMarker) -> CalibratedMarker:
        assert_family(marker.family)
        if getattr(marker, "definitive", False):
            # === NO PRIVILEGED ROUTES ====
            #
            # A `definitive` marker settled its type WITHOUT the dominance
            # test. That route is retracted: a hint raises
            # confidence, it does not replace the test that weighs it. The
            # producer is gone; this is the guard that keeps it gone.
            #
            # IT RAISES RATHER THAN IGNORING THE FLAG. A marker silently
            # calibrated as ordinary would let a reintroduced producer ship
            # looking like it worked — the flag would be set, nothing would
            # honour it, and the ledger would say nothing at all. That is the
            # declared-and-inert class this repo refuses everywhere else, and
            # it is how the retracted route would come back.
            raise CalibrationError(
                f"marker {marker.source_id!r} carries definitive=True for "
                f"{marker.type_name!r} — {self.DEFINITIVE_RETRACTED}. The "
                f"definitive route (a `role: delimiter` anchor "
                f"settling a type without the dominance ratio) is RETRACTED, "
                f"because there are no privileged routes. A mark is an "
                f"ordinary vote at evidence_weights.<T>.anchor; if it is being "
                f"outvoted, that is a CALIBRATION question and the weight is "
                f"where to answer it."
            )
        per_type = self._weights.get(marker.type_name)
        if per_type is None:
            raise CalibrationError(
                f"no evidence_weights for type {marker.type_name!r}.  Calibration "
                f"is what makes sources commensurable; an uncalibrated marker "
                f"cannot be pooled against a calibrated one, so this fails "
                f"rather than defaulting to 1.0."
            )
        weight = per_type.get(marker.family)
        from kgspin_core.capabilities.evidence_families import EVIDENCE_FAMILIES as _FAMS
        _key_name = getattr(_FAMS.get(marker.family), "cell_key", None)
        if _key_name is not None:
            # A KEYED cell: ``evidence_weights.<T>.<family>`` maps each key to its own row; the
            # marker names its key, and that row is the weight. A row the artifact does not declare reads the
            # family's core default, exactly as an absent cell does.
            _key = str(((marker.derivation.detail or {}) if marker.derivation is not None else {}).get(_key_name, ""))
            if not _key:
                raise CalibrationError(
                    f"marker {marker.source_id!r} of the keyed family {marker.family!r} names no "
                    f"{_key_name!r}; its row cannot be found")
            if weight is not None and not isinstance(weight, Mapping):
                raise CalibrationError(
                    f"{self.key_path(marker.type_name)}.evidence_weights.{marker.family} is keyed by "
                    f"{_key_name} (one row per {_key_name}); got {weight!r}, not a mapping")
            weight = (weight or {}).get(_key)
            family_path = f"{marker.family}.{_key}"
        else:
            family_path = marker.family
        if weight is None:
            # The ONE family with a core neutral default (``sibling``): the same
            # scalar for every type, declared on the family, reported as consumed
            # so the ledger shows the artifact did not declare the cell.
            from kgspin_core.capabilities.evidence_families import EVIDENCE_FAMILIES

            default = getattr(EVIDENCE_FAMILIES.get(marker.family), "default_weight", None)
            if default is not None:
                self.consumed_cells.setdefault(
                    (marker.type_name, family_path),
                    {"leaf": "core_default", "value": float(default), "lineage": BOOTSTRAP})
                return CalibratedMarker(
                    marker=marker,
                    calibrated=float(default) * float(marker.raw_score),
                    basis=CalibrationBasis.SCALAR_ONE_BIN,
                    basis_ref=f"{self.key_path(marker.type_name)}.evidence_weights.{family_path}"
                              f" (undeclared; core neutral default)",
                    lineage=BOOTSTRAP,
                )
        if weight is None:
            raise CalibrationError(
                f"type {marker.type_name!r} declares no evidence weight for "
                f"family {marker.family!r} (declared: {sorted(per_type)})"
            )

        if isinstance(weight, str):
            raise CalibrationError(
                f"evidence weight for ({marker.type_name}, {marker.family}) is "
                f"the bare string {weight!r}.  The declared forms are a float in "
                f"[0, 1] or the OBJECT form {{table: <uri>}} -- 'the object form "
                f"disambiguates value-is-a-ref from the rubric's address-by-URI'."
            )

        raw = self._raw_score(marker, weight)

        if isinstance(weight, Mapping) and "value" in weight:
            # {value: float, lineage: <enum>} -- a scalar carrying its provenance.
            lineage = weight.get("lineage", BOOTSTRAP)
            if lineage not in LINEAGES:
                raise CalibrationError(
                    f"evidence weight for ({marker.type_name}, {marker.family}) "
                    f"declares lineage {lineage!r}; declared lineages are "
                    f"{list(LINEAGES)} (schema amendment 2026-08-31)"
                )
            scalar = weight["value"]
            if isinstance(scalar, bool) or not isinstance(scalar, (int, float)):
                raise CalibrationError(
                    f"evidence weight value for ({marker.type_name}, "
                    f"{marker.family}) must be a number, got {scalar!r}"
                )
            if not (0.0 <= float(scalar) <= 1.0):
                raise CalibrationError(
                    f"scalar evidence weight {scalar} for ({marker.type_name}, "
                    f"{marker.family}) is outside [0, 1]"
                )
            self.consumed_cells.setdefault(
                (marker.type_name, family_path),
                {"leaf": "value", "value": float(scalar), "lineage": lineage})
            return CalibratedMarker(
                marker=marker,
                calibrated=float(scalar) * raw,
                basis=CalibrationBasis.SCALAR_ONE_BIN,
                basis_ref=f"{self.key_path(marker.type_name)}.evidence_weights.{family_path}",
                lineage=lineage,
            )

        if isinstance(weight, Mapping):
            extra = set(weight) - {"table"}
            if extra or "table" not in weight:
                raise CalibrationError(
                    f"evidence weight for ({marker.type_name}, {marker.family}) "
                    f"must be a float, {{value, lineage}} or {{table: <uri>}}, "
                    f"got keys {sorted(weight)}"
                )
            ref = weight["table"]
            if not isinstance(ref, str) or not is_uri(ref):
                raise CalibrationError(
                    f"calibration table reference {ref!r} for "
                    f"({marker.type_name}, {marker.family}) is not a valid A3 URI"
                )
            table = self._table(ref)
            calibrated = table.lookup(marker.family, marker.type_name, raw)
            self.consumed_cells.setdefault(
                (marker.type_name, family_path),
                {"leaf": "table", "value": ref, "lineage": "measured"})
            return CalibratedMarker(
                marker=marker,
                calibrated=float(calibrated),
                basis=CalibrationBasis.MEASURED_TABLE,
                basis_ref=f"{table.ref}@{table.version}",
                lineage="measured",
            )

        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise CalibrationError(
                f"evidence weight for ({marker.type_name}, {marker.family}) must "
                f"be a number or a calib URI, got {weight!r}"
            )
        if not (0.0 <= float(weight) <= 1.0):
            raise CalibrationError(
                f"scalar evidence weight {weight} for ({marker.type_name}, "
                f"{marker.family}) is outside [0, 1]"
            )
        self.consumed_cells.setdefault(
            (marker.type_name, family_path),
            {"leaf": None, "value": float(weight), "lineage": BOOTSTRAP})
        return CalibratedMarker(
            marker=marker,
            calibrated=float(weight) * raw,
            basis=CalibrationBasis.SCALAR_ONE_BIN,
            basis_ref=f"{self.key_path(marker.type_name)}.evidence_weights.{family_path}",
        )

    def bind_type_paths(self, type_paths: Mapping[str, str]) -> None:
        """Fill in type paths the constructor was not handed (never overwrite).

        The observation binding calls this with the run's own artifact, so a
        calibrator built without ``type_paths`` still stamps fully-qualified
        keys; a path the caller DID hand in wins."""
        for name, path in type_paths.items():
            self._type_paths.setdefault(name, path)

    def key_path(self, type_name: str) -> str:
        """``ontology.<SPACY_TYPE>.<DOMAIN_TYPE>`` for one type (see ``type_paths``)."""
        return self._type_paths.get(type_name) or f"ontology.<SPACY_TYPE>.{type_name}"

    def _table(self, ref: str) -> CalibrationTable:
        if ref in self._tables:
            return self._tables[ref]
        if self._resolver is None:
            raise CalibrationError(
                f"evidence weight {ref!r} is a measured-table URI but no table "
                f"resolver was supplied.  Falling back to a scalar here would "
                f"silently downgrade a measured curve to a one-bin one and "
                f"report it as measured."
            )
        table = self._resolver(ref)
        self._tables[ref] = table
        return table
