"""The typing-calibration log — marker-level emissions, sampled, for measurement.

Source of truth for the record shape: the typing-calibration log schema draft (``SCHEMA_DRAFT``).

WHAT THIS IS NOT.  It is not the signal ledger, and the difference is the whole
design.  The schema draft states the boundary:

    The ledger is an EXPLANATION and is complete for one document.  The log is a
    SAMPLE and is only ever partial -- sampling makes it so on purpose.  A design
    that merged them would either force full-fidelity logging on mass extraction
    (cost) or make the probe suite assert against a sampled record (unsound).
    They share the marker's field set and nothing else.

So this module READS the algebra and writes a separate artifact.  It changes no
verdict, extends no ledger, and is **OFF by default** -- an unconfigured tap is
not constructed and a run pays nothing for it.

ONE ROW PER MARKER.  Not per entity, not per verdict.  "An entity typed from four
markers writes four rows, which is what makes P(correct | source, type, score) a
measurable rate rather than an attribution guess."

RAW SURVIVES.  Every row carries ``raw_score``, always -- "a log that stored only
the calibrated value could never re-fit, because it would be fitting on its own
prior output."  The calibrated value is carried too, beside it, as what the
resolver actually used at the time.

FOUR COORDINATION ITEMS with the draft are recorded at their fields below (C1-C4);
C1 is a blocking disagreement and is flagged upstream rather than resolved here.
"""

from __future__ import annotations

import hashlib
import json
import os
import glob
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.algebra.calibration import CalibrationBasis, CalibratedMarker
from kgspin_core.algebra.observation import Verdict
from kgspin_core.capabilities.contracts import ObservationPolicy

__all__ = [
    "LegacyCalibrationSink",
    "sink_from_config",
    "CalibrationLogConfig",
    "CalibrationLogRow",
    "CalibrationLogTap",
    "LEGACY_FAMILY_OF",
    "legacy_family",
    "LEGACY_FAMILY_WITHDRAWN",
    "ADJUDICATION_UNADJUDICATED",
    "SCHEMA_DRAFT",
]

#: The schema draft this emitter is written against.  Pinned so a shape change
#: upstream is a visible mismatch rather than a silent divergence.
SCHEMA_DRAFT = "typing-calibration-log.SCHEMA-DRAFT.yaml@2026-08-29"

#: The verdict_join slot's value at emission.  "The slot is part of the row from
#: the start so an unadjudicated row is a row awaiting a verdict, not a row of a
#: different shape."
ADJUDICATION_UNADJUDICATED = "UNADJUDICATED"


# ---------------------------------------------------------------------------
# Config -- OFF by default
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationLogConfig:
    """Where the log goes and how much of it is written.

    There is no ``enabled`` boolean.  A tap exists or it does not, and building
    one requires naming an output path -- so "off" is the absence of
    configuration rather than a flag someone can leave in the wrong position.
    """

    output_path: Path
    #: 1.0 on eval/tuning runs ("these runs exist to be measured"); a small rate
    #: on mass extraction.  Recorded in the file, because "a sampled log without
    #: its rate is unusable for rate estimation -- the denominator is unknown".
    sampling_rate: float = 1.0
    #: Makes a sample reproducible.
    sampling_seed: str = "0"
    #: What the sample was drawn FROM.  Free text by design: it describes a
    #: population the engine does not otherwise know about (a corpus slice, a
    #: judge pool), and inventing an enum here would constrain the harness.
    sampling_frame: str = ""

    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None) -> Optional["CalibrationLogConfig"]:
        """Build from the environment, or return ``None`` -- the default.

        Absent ``KGSPIN_CALIBRATION_LOG``, this returns ``None`` and no tap is
        constructed.  That is the OFF-by-default gate: not a branch inside the
        emitter, but the emitter not existing.
        """
        source = os.environ if env is None else env
        path = source.get("KGSPIN_CALIBRATION_LOG")
        if not path:
            return None
        return cls(
            output_path=Path(path),
            sampling_rate=float(source.get("KGSPIN_CALIBRATION_LOG_RATE", "1.0")),
            sampling_seed=source.get("KGSPIN_CALIBRATION_LOG_SEED", "0"),
            sampling_frame=source.get("KGSPIN_CALIBRATION_LOG_FRAME", ""),
        )

    def __post_init__(self) -> None:
        if not 0.0 <= self.sampling_rate <= 1.0:
            raise ValueError(
                f"sampling_rate {self.sampling_rate} is outside [0, 1]; a rate "
                f"outside it makes every downstream confidence interval wrong in "
                f"a direction nobody can compute"
            )


# ---------------------------------------------------------------------------
# The row
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CalibrationLogRow:
    """One marker emission with the observation it fed.

    Field names follow the schema draft.  The four additions are marked; each is
    a coordination item in the sprint plan, and each exists because omitting it
    would lose information the draft's own rationale says must be kept.
    """

    # -- identity ---------------------------------------------------------
    run_id: str
    schedule_id: str
    doc_id: str
    span: Optional[Tuple[int, int]]
    surface: str
    #: Monotonic within (run_id, doc_id).  Sourced from the marker's array
    #: position, which E1 made deterministic per document -- "two families can
    #: emit on the same span, and one family can emit twice on it through
    #: different derivations", so span+family is not an identity.
    emission_seq: int

    # -- C2 ADDITION: the domain key ---------------------------------------
    #: The draft's `dimensionality` block requires FULL KEYS -- "family x domain
    #: x type x score" -- and warns that "collapsing at write is irreversible".
    #: No row field carries the domain.  Emitted here; see coordination item C2.
    domain: str

    # -- marker ------------------------------------------------------------
    source_id: str
    family: str
    type: str
    raw_score: float
    #: The derivation MECHANISM as a string, per the draft's shape.  The engine's
    #: derivation also carries dependencies; the ledger keeps those (C4).
    derivation: str

    # -- observation_it_fed ------------------------------------------------
    verdict: str
    policy_inputs: Mapping[str, Any]
    calibrated_value_used: Optional[float]
    calibration_table_version: Optional[str]
    #: C1 ADDITION: which kind of calibration produced ``calibrated_value_used``.
    #: The draft requires a table version whenever the calibrated value is
    #: non-null, which no SCALAR (one-bin) cell can satisfy -- and scalar is
    #: every cell until the first curve is fitted, which is what this log
    #: exists to enable.  See coordination item C1.
    calibration_basis: str
    calibration_ref: str
    marker_won: bool
    #: TRUE for rows produced by the LEGACY extractor's technique pool rather
    #: than by the v6.3 observation.  Both populations are real and neither is
    #: a proxy for the other, so they are stamped AND separated by
    #: ``schedule_id`` -- pooling them would average two different resolvers,
    #: the same defect the draft's schedule_id note guards against one level up.
    legacy_path: bool = False

    # -- verdict_join ------------------------------------------------------
    adjudication: str = ADJUDICATION_UNADJUDICATED
    adjudicated_by: Optional[str] = None
    adjudication_ref: Optional[str] = None
    adjudicated_at: Optional[str] = None
    adjudicator_agreement: Optional[float] = None

    def to_json(self) -> Dict[str, Any]:
        row = asdict(self)
        row["span"] = list(self.span) if self.span else None
        row["policy_inputs"] = dict(self.policy_inputs)
        return row


def policy_inputs(policy: ObservationPolicy) -> Dict[str, Any]:
    """The policy vector a row is measured under.

    C3 ADDITION: ``dominance_threshold``.  The draft's ``policy_inputs`` carries
    the dominance TEST but not its threshold, so runs at 1.25 and at 1.6 would
    pool into one population -- the exact error the draft's own ``schedule_id``
    note warns against ("pooling across schedules silently averages two
    populations").  Emitted; see coordination item C3.
    """
    return {
        "quorum_min_families": policy.quorum_min_families,
        "dominance_test": policy.dominance_test,
        "dominance_threshold": policy.dominance_threshold,
        "protection_rules": list(policy.protection),
        "k_truncation": policy.k_truncation,
        "cut_name_master_min_families": policy.cut_name_master_min_families,
    }


# ---------------------------------------------------------------------------
# The legacy path
# ---------------------------------------------------------------------------

#: Legacy TECHNIQUE name -> R4 evidence family.
#:
#: The legacy extractor names its sources by TECHNIQUE (a closed
#: set of six); the log's ``family`` field is the R4 enum.  They are not the
#: same vocabulary and the mapping is not identity, so it is written down here
#: rather than assumed at each call site.
#:
#: ``semantic_anchor`` -> ``anchor`` and ``gliner`` -> ``gliner`` are the two
#: that matter: the legacy pool scores BOTH GLiNER and spaCy against the
#: ``gliner`` credibility cell ("the cross-repo contract carries a single
#: model-NER technique"), so a legacy row cannot distinguish them.  That is a
#: real information loss relative to the v6.3 path, where they are separate
#: families -- and it is precisely why these rows are stamped ``legacy_path``
#: instead of being pooled with v6.3 rows.
LEGACY_FAMILY_OF: Mapping[str, str] = {
    "keyword": "keyword",
    "gliner": "gliner",
    "spacy": "spacy",
    "semantic_anchor": "anchor",
    "master_data": "master_data",
    "harvester": "keyword",
}

#: Techniques whose declared family was REMOVED, with the reason.  Present in
#: the vocabulary (so ``legacy_family`` can tell "family withdrawn" from
#: "technique I have never heard of") but not mappable.
#:
#: ``gst`` mapped to ``fingerprint``, and
#: the fingerprint removal took that family out of the R4
#: registry along with the mechanism that emitted it.  GST is the Global
#: Symbol Table — symbol-table identity resolution — and it is STILL A LIVE
#: TECHNIQUE; only the family it was filed under is gone.
#:
#: Which family it belongs under now is a CALIBRATION decision, not an engine
#: one: family is what quorum counts and what the per-family distributions are
#: cut by, so picking one here would move numbers nobody asked to move.  This
#: is a KICK-OUT to calibration/content, recorded as a refusal
#: instead of a guess — the same posture the unknown-technique arm already
#: takes, and for the same reason.
LEGACY_FAMILY_WITHDRAWN: Mapping[str, str] = {
    "gst": (
        "gst was filed under the 'fingerprint' family, which "
        "was removed from the R4 registry "
        "with the centroid mechanism that emitted it. GST itself is "
        "unaffected and still votes. Its replacement family is a calibration "
        "decision (family is what quorum counts and what the distributions "
        "are cut by), so it is UNMAPPED rather than guessed"
    ),
}


def legacy_family(technique: str) -> str:
    """Map a legacy technique to its R4 family, refusing an unknown one.

    Loud rather than defaulting: an unmapped technique silently filed under
    some family would corrupt exactly the per-family distributions this log
    exists to feed.  A technique whose family was WITHDRAWN gets its own
    refusal, naming what happened — "I have never heard of this voter" and
    "this voter's family was removed under it" are different facts.
    """
    withdrawn = LEGACY_FAMILY_WITHDRAWN.get(technique)
    if withdrawn is not None:
        raise ValueError(
            f"legacy technique {technique!r} has no R4 family to file under: "
            f"{withdrawn}.  Route the remapping through calibration; "
            f"this log will not invent one."
        )
    try:
        return LEGACY_FAMILY_OF[technique]
    except KeyError:
        raise ValueError(
            f"legacy technique {technique!r} has no declared R4 family; "
            f"declared: {sorted(LEGACY_FAMILY_OF)}.  Filing it under a guess "
            f"would corrupt the per-family distribution this log feeds."
        ) from None


# ---------------------------------------------------------------------------
# The tap
# ---------------------------------------------------------------------------


@dataclass
class CalibrationLogTap:
    """Writes sampled marker rows to the declared output path, as JSONL.

    Holds rows in memory and writes on :meth:`flush`, so a run that fails
    part-way does not leave a partial file that looks like a complete sample.
    """

    config: CalibrationLogConfig
    run_id: str
    schedule_id: str
    domain: str = ""
    rows: List[CalibrationLogRow] = field(default_factory=list)
    #: (doc_id, markers seen) -- the sampling FRAME's denominator, counted
    #: whether or not a row was kept.  Without it the file records a numerator
    #: and asks the reader to guess the rest.
    considered: int = 0

    def record_observation(
        self,
        *,
        doc_id: str,
        verdict: Verdict,
        policy: ObservationPolicy,
        counted: Optional[Sequence[CalibratedMarker]] = None,
        span: Optional[Tuple[int, int]] = None,
        surface: str = "",
    ) -> Tuple[CalibrationLogRow, ...]:
        """Record every marker the observation counted.  Returns the kept rows.

        ONE ROW PER MARKER: the markers that were pooled, not the winner.  A log
        that recorded only winning markers could measure nothing about how often
        a family is wrong, which is half of P(correct).
        """
        markers = list(counted if counted is not None else verdict.counted)
        kept: List[CalibrationLogRow] = []
        for marker in markers:
            self.considered += 1
            seq = marker.marker.marker_id
            if not self._sampled(doc_id, seq):
                continue
            kept.append(self._row(doc_id, marker, verdict, policy, seq, span, surface))
        self.rows.extend(kept)
        return tuple(kept)

    def _row(
        self,
        doc_id: str,
        marker: CalibratedMarker,
        verdict: Verdict,
        policy: ObservationPolicy,
        seq: int,
        span: Optional[Tuple[int, int]],
        surface: str,
    ) -> CalibrationLogRow:
        measured = marker.basis is CalibrationBasis.MEASURED_TABLE
        return CalibrationLogRow(
            run_id=self.run_id,
            schedule_id=self.schedule_id,
            doc_id=doc_id,
            span=span,
            surface=surface,
            emission_seq=seq,
            domain=self.domain,
            source_id=marker.source_id,
            family=marker.family,
            type=marker.type_name,
            raw_score=float(marker.marker.raw_score),
            derivation=marker.marker.derivation.mechanism,
            verdict=verdict.type_name,
            policy_inputs=policy_inputs(policy),
            calibrated_value_used=float(marker.calibrated),
            # C1: a version exists only for a measured table.  A scalar cell has
            # a real calibrated value and no curve behind it, which is why
            # calibration_basis is carried beside this rather than this field
            # being forced non-null.
            calibration_table_version=marker.basis_ref if measured else None,
            calibration_basis=marker.basis.value,
            calibration_ref=marker.basis_ref,
            marker_won=(marker.type_name == verdict.type_name and verdict.typed),
        )

    def record_legacy_pool(
        self,
        *,
        doc_id: str,
        votes: Sequence[Any],
        credibility: Any,
        type_scores: Mapping[str, float],
        policy: ObservationPolicy,
        surface: str = "",
        span: Optional[Tuple[int, int]] = None,
    ) -> Tuple[CalibrationLogRow, ...]:
        """Record the LEGACY extractor's technique pool, in the same schema.

        The legacy path has no marker array and no observation step; it has
        ``TechniqueVote(technique, type_name, raw_signal)`` and a credibility
        matrix, pooled additively.  Those are the same three quantities the v6.3
        marker carries -- source, type, RAW score -- which is why one schema can
        hold both populations, and ``legacy_path`` plus ``schedule_id`` are why
        nobody has to pool them.

        VERDICT SEMANTICS DIFFER, and the difference is recorded rather than
        smoothed over: the v6.3 ``verdict`` is an observation's verdict under a
        declared policy, while this one is the POOL'S TOP TYPE at the scoring
        point -- downstream sieves in the legacy path may still change the
        admitted type.  So ``marker_won`` here means "this vote's type matched
        the pool", not "matched what was admitted".  See coordination item L1.
        """
        ranked = sorted(type_scores.items(), key=lambda kv: (-kv[1], kv[0]))
        top = ranked[0][0] if ranked else ""
        kept: List[CalibrationLogRow] = []
        for index, vote in enumerate(votes, start=1):
            self.considered += 1
            if not self._sampled(doc_id, index):
                continue
            technique = getattr(vote, "technique", "")
            type_name = getattr(vote, "type_name", "")
            raw = float(getattr(vote, "raw_signal", 0.0))
            cell = credibility.cell_for(technique, type_name)
            kept.append(
                CalibrationLogRow(
                    run_id=self.run_id,
                    schedule_id=self.schedule_id,
                    doc_id=doc_id,
                    span=span,
                    surface=surface,
                    emission_seq=index,
                    domain=self.domain,
                    source_id=technique,
                    family=legacy_family(technique),
                    type=type_name,
                    raw_score=raw,
                    # The legacy vote carries no derivation construct; every
                    # vote is emitted straight from the text.  Recorded as
                    # ``direct`` rather than left blank, so a query filtering on
                    # derivation does not silently exclude the whole population.
                    derivation="direct",
                    verdict=top,
                    policy_inputs=policy_inputs(policy),
                    calibrated_value_used=cell.weight * raw,
                    # The credibility matrix IS a scalar per (technique, type):
                    # a one-bin curve, and it says so.
                    calibration_table_version=None,
                    calibration_basis=CalibrationBasis.SCALAR_ONE_BIN.value,
                    calibration_ref=f"credibility_weights.{technique}.{type_name}",
                    marker_won=(type_name == top),
                    legacy_path=True,
                )
            )
        self.rows.extend(kept)
        return tuple(kept)

    def _sampled(self, doc_id: str, seq: int) -> bool:
        """Deterministic sampling: same seed and row, same decision.

        Hash-based rather than RNG-based on purpose.  A stateful RNG makes a
        row's inclusion depend on how many rows preceded it, so re-running one
        document alone would sample differently from running it inside a corpus
        -- and the sample would stop being reproducible, which is the one
        property ``sampling_seed`` exists to provide.
        """
        rate = self.config.sampling_rate
        if rate >= 1.0:
            return True
        if rate <= 0.0:
            return False
        key = f"{self.config.sampling_seed}|{self.run_id}|{doc_id}|{seq}".encode()
        digest = hashlib.sha256(key).digest()
        # First 8 bytes as a fraction of the space.
        draw = int.from_bytes(digest[:8], "big") / float(1 << 64)
        return draw < rate

    def header(self) -> Dict[str, Any]:
        """The sampling record the draft REQUIRES alongside the rows."""
        return {
            "_record": "calibration_log_header",
            "_schema_draft": SCHEMA_DRAFT,
            "run_id": self.run_id,
            "schedule_id": self.schedule_id,
            "domain": self.domain,
            "sampling_rate": self.config.sampling_rate,
            "sampling_seed": self.config.sampling_seed,
            "sampling_frame": self.config.sampling_frame,
            "markers_considered": self.considered,
            "rows_written": len(self.rows),
            "pid": os.getpid(),
            "shard": self.shard_path().name,
        }

    def shard_path(self) -> Path:
        """This PROCESS's shard of the log.

        CR-16, as ruled 2026-08-30: each worker constructs its own sink from
        config at the worker boundary and writes its own shard; the reader
        concatenates. That is what makes the log survive
        ``extraction_max_workers > 1``, where the alternative — a sink injected
        in the parent — silently emits nothing because the ProcessPoolExecutor
        marshals chunks to processes the parent's state never reaches.

        The name carries ``run_id`` and ``pid``: the run so shards from
        different runs never merge, the pid so two workers never race on one
        file handle. Sampling is already deterministic on
        ``(seed, run_id, doc_id, emission_seq)``, so a row's inclusion does not
        depend on which worker drew it and the concatenation is the same sample
        the single-process run would have produced.
        """
        base = self.config.output_path
        safe_run = "".join(c if c.isalnum() or c in "-_." else "_" for c in self.run_id)
        return base.with_name(f"{base.stem}.{safe_run}.{os.getpid()}{base.suffix}")

    @staticmethod
    def read_shards(base: Path) -> List[Dict[str, Any]]:
        """Concatenate every shard beside ``base``, headers included.

        The reader's half of the shard contract. Headers are returned rather
        than filtered because each shard carries its own
        ``markers_considered`` — the denominators are per-process and must be
        summed, not assumed equal.
        """
        pattern = str(base.with_name(f"{base.stem}.*{base.suffix}"))
        records: List[Dict[str, Any]] = []
        for path in sorted(glob.glob(pattern)):
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
        return records

    def flush(self) -> Path:
        """Write header + rows as JSONL to this process's shard.

        The header goes FIRST and is written even when no row survived sampling:
        a file that recorded zero rows without recording that it sampled at 0.01
        would read as "this family emitted nothing", which is a different and
        much worse claim.
        """
        path = self.shard_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(self.header(), sort_keys=True) + "\n")
            for row in self.rows:
                handle.write(json.dumps(row.to_json(), sort_keys=True) + "\n")
        return path


# ---------------------------------------------------------------------------
# CR-16 -- production sink construction, from config
# ---------------------------------------------------------------------------


class LegacyCalibrationSink:
    """A callable the legacy scorer invokes; core-owned, built from config.

    CR-16 (DS-escalated, release-blocking): *"production paths must
    construct/inject the calibration sink from config -- core owns sink
    injection; a harness-side wrapper is not a production instrument."*

    So this lives here rather than in the harness. A wrapper the harness supplies
    measures whatever the harness happened to run; an instrument the engine builds
    from its own config measures what production does, which is the only thing
    the calibration chain can honestly fit against.

    L4: the call signature carries ``surface`` and ``span``, so a row can be
    located in its document for adjudication. A marker carries neither -- it is
    ``(source_id, family, type, raw_score, derivation)`` -- so the emitting site
    supplies them.
    """

    def __init__(self, tap: "CalibrationLogTap", *, doc_id: str = "") -> None:
        self.tap = tap
        self.doc_id = doc_id

    def __call__(
        self,
        *,
        votes: Sequence[Any],
        credibility: Any,
        type_scores: Mapping[str, float],
        surface: str = "",
        span: Optional[Tuple[int, int]] = None,
        policy: Optional[ObservationPolicy] = None,
    ) -> None:
        self.tap.record_legacy_pool(
            doc_id=self.doc_id,
            votes=votes,
            credibility=credibility,
            type_scores=type_scores,
            policy=policy or LEGACY_POLICY_VECTOR,
            surface=surface,
            span=span,
        )

    def for_document(self, doc_id: str) -> "LegacyCalibrationSink":
        """A sibling bound to another document, sharing the tap.

        The tap accumulates across documents (that is what makes a RATE
        measurable); only the doc_id moves.
        """
        return LegacyCalibrationSink(self.tap, doc_id=doc_id)


#: The policy vector recorded on legacy rows.
#:
#: The legacy pool has no declared observation policy -- it has a credibility
#: matrix and an argmax. Recording zeros would be a lie shaped like data, so the
#: fields that DO have legacy meaning are filled and the rest are explicitly
#: null: quorum and abstention do not exist on that path, and a reader
#: partitioning by policy must be able to see that rather than infer it from a 0.
LEGACY_POLICY_VECTOR = ObservationPolicy(
    quorum_min_families=0,      # no quorum on the legacy path
    dominance_test="argmax",    # not one of the v6.3 tests -- see below
    dominance_threshold=0.0,
    abstention=(),              # legacy has no abstention verdict
    protection=(),
    k_truncation=0,
    cut_name_master_min_families=0,     # no readings on the legacy path
)


def sink_from_config(
    config: Optional[CalibrationLogConfig],
    *,
    run_id: str,
    schedule_id: str,
    domain: str = "",
    doc_id: str = "",
) -> Optional[LegacyCalibrationSink]:
    """Build the production sink, or return ``None`` -- which is the default.

    The OFF path returns ``None`` and constructs nothing, so a production run
    with no calibration config pays a single ``is None`` check and carries no
    tap, no file handle and no rows. That is the same structural gate the v6.3
    path uses: off is the absence of an instrument, not a flag inside one.
    """
    if config is None:
        return None
    tap = CalibrationLogTap(
        config=config, run_id=run_id, schedule_id=schedule_id, domain=domain
    )
    return LegacyCalibrationSink(tap, doc_id=doc_id)
