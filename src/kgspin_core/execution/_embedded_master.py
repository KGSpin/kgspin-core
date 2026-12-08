"""The embedded-master claim — the trigger rule and the raw signal.

A master alias at the head of a
proper-noun run births the whole run as a host of the other seat's type; the
master surface is a sub-span bound to the master; the vote is

    cell weight (evidence_weights.<T>.embedded_master, A12)  ×  raw signal
    raw signal = naked-bound factor × common-alias penalty × tail-common penalty

The third factor (schema 6.3.34): when the
artifact declares ``embedded_master_factors.tail_common_penalty``, the OBJECT REMAINDER (the run's
tokens after the mastered head) is tested with the ordinary-word lexicon check ``alias.common`` is
computed with (``_ordinary_lexicon``); a remainder that is an entry ("GPUs" -> gpu) still forms the
claim, and its vote is multiplied by the penalty. Absent key: factor 1.0, no lexicon read, and every
event byte-identical to the two-factor rule.

This module holds the RULE, pure and stdlib-only, so the engine's span stage
and the no-model reachability census (``scripts/replay/prd139_reachability_census.py``,
read one rule and cannot disagree about which runs fire. It holds
no weight, no factor value, no type name and no alias: the factors arrive from
the bundle, the aliases and ``common`` from the master pack, the identity rule
from the caller.

NAKED-BOUND, AT THE TEXT LEVEL
------------------------------
A master is NAKED-BOUND in a document when one of its aliases is written there
OUTSIDE a fired run and WRITTEN AS A NAME — standalone, possessive, or as the
whole of a legal name (a head refused ``no_remainder`` or ``possessive_clitic``).
A lower-case occurrence of an alias that is also an ordinary word
(``head_not_name_shaped``) is not a mention of the master at all. That is the text-level reading of
``identity_snap``'s rule (a whole candidate surface snapping to the record);
the A9 check compares the two on extracted ledgers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.execution._cue_claim import (
    HEAD_NO_REMAINDER, HEAD_POSSESSIVE_CLITIC, HeadRun, master_head_run,
)
from kgspin_core.execution._master_alias_index import AliasHit, MasterAliasIndex

__all__ = [
    "ALIAS_COMMON_UNREPORTED",
    "EMBEDDED_MASTER",
    "FACTORS_KEY",
    "FACTOR_KEYS",
    "SEATS",
    "TAIL_COMMON_PENALTY",
    "TAIL_LEXICON_UNAVAILABLE",
    "tail_remainder",
    "SEAT_OFF",
    "DeclarationDefect",
    "DocumentScan",
    "Factors",
    "FactorTable",
    "Fire",
    "parse_factors",
    "parse_seat",
    "parse_seat_by_genre",
    "plan_claims",
    "Claim",
    "SeatPlan",
    "SpanPlan",
    "DEFERRED_TO_EMBEDDED_MASTER",
    "HEAD_BASIS_CLAIM",
    "raw_signal",
    "scan_document",
]

#: The mechanism and evidence-family name (R10 roster; A12 family).
EMBEDDED_MASTER = "embedded_master"

#: Ledgered when the matched alias record carries no ``common``: no penalty is
#: applied (D14(f)); the tuning handshake refuses such a pack (R1).
ALIAS_COMMON_UNREPORTED = "alias_common_unreported"


# ------------------------------------------------------------ the declaration
# Schema 6.3.31, D14(b)-(d). The shapes are
# read here, purely; ``NativeBundle`` refuses at load with the key path.

#: ``relationships.<P>.embedded_master`` — the mastered head seat, or off.
SEAT_SUBJ, SEAT_OBJ, SEAT_OFF = "subj", "obj", "off"
SEATS = (SEAT_SUBJ, SEAT_OBJ, SEAT_OFF)
#: ``relationships.<P>.embedded_master_by_genre`` — ``{<genre>: <seat>}``.
SEAT_BY_GENRE_KEY = "embedded_master_by_genre"
#: top-level ``embedded_master_factors``.
FACTORS_KEY = "embedded_master_factors"
#: the two factors, each ``{value, lineage}`` with ``value`` in [0, 1] (D14(c)).
NAKED_BOUND, COMMON_ALIAS_PENALTY = "naked_bound", "common_alias_penalty"
FACTOR_KEYS = (NAKED_BOUND, COMMON_ALIAS_PENALTY)
#: Schema 6.3.34 (BOOTSTRAP_ONLY, bootstrap 0.5): the optional third factor. TOP
#: LEVEL beside the other two, never per relationship; absent = factor 1.0.
TAIL_COMMON_PENALTY = "tail_common_penalty"
OPTIONAL_FACTOR_KEYS = (TAIL_COMMON_PENALTY,)
#: Ledgered when the artifact declares the tail penalty and the run holds no lexicon of record
#: (``ctx.services['ordinary_lexicon']``): no tail penalty is applied (as ``alias_common_unreported``
#: for the common-alias penalty); the extract runner refuses such a run before the first document.
TAIL_LEXICON_UNAVAILABLE = "tail_lexicon_unavailable"
FACTOR_LINEAGES = ("bootstrap", "measured")


class DeclarationDefect(ValueError):
    """A declaration core cannot read; the loader refuses it with the key path."""


def parse_seat(raw: Any) -> str:
    """``subj`` | ``obj`` | ``off``; absent (``None``) is ``off``. Never coerced."""
    if raw is None:
        return SEAT_OFF
    if not (isinstance(raw, str) and raw in SEATS):
        raise DeclarationDefect(f"is {raw!r}; the schema declares exactly {list(SEATS)} (absent = off)")
    return raw


def parse_seat_by_genre(raw: Any) -> Dict[str, str]:
    """``{<genre>: <seat>}``; absent is ``{}``. Genre ids are blueprint's to check."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise DeclarationDefect(f"is {type(raw).__name__}; the shape is {{<genre id>: subj | obj | off}}")
    out: Dict[str, str] = {}
    for genre, seat in raw.items():
        if not str(genre).strip():
            raise DeclarationDefect("names an empty genre id")
        try:
            out[str(genre)] = parse_seat(seat)
        except DeclarationDefect as exc:
            raise DeclarationDefect(f".{genre} {exc}") from None
    return out


@dataclass(frozen=True)
class Factors:
    """The two factors in force for one genre (or the domain)."""

    naked_bound: float
    common_alias_penalty: float
    #: ``None`` = the artifact does not declare it (factor 1.0, nothing read or logged)
    tail_common_penalty: Optional[float] = None

    def raw(self, naked_bound: bool, common: Optional[bool],
            tail_common: Optional[bool] = None) -> float:
        return raw_signal(naked_bound, common, naked_factor=self.naked_bound,
                          common_penalty=self.common_alias_penalty,
                          tail_common=tail_common, tail_penalty=self.tail_common_penalty)


@dataclass(frozen=True)
class FactorTable:
    """``embedded_master_factors``: the domain's factors and each genre's overrides."""

    domain: Factors
    #: genre -> the factor keys that genre overrides (a partial override keeps the rest)
    by_genre: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def effective(self, genre: Optional[str]) -> Factors:
        """The document's factors: its genre's overrides over the domain's."""
        over = self.by_genre.get(genre or "", {})
        return Factors(naked_bound=over.get(NAKED_BOUND, self.domain.naked_bound),
                       common_alias_penalty=over.get(COMMON_ALIAS_PENALTY,
                                                     self.domain.common_alias_penalty),
                       tail_common_penalty=over.get(TAIL_COMMON_PENALTY,
                                                    self.domain.tail_common_penalty))


def _factor(raw: Any, where: str) -> float:
    if not isinstance(raw, Mapping) or set(raw) != {"value", "lineage"}:
        raise DeclarationDefect(f"{where} is {raw!r}; a factor is {{value, lineage}}")
    value, lineage = raw.get("value"), raw.get("lineage")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise DeclarationDefect(f"{where}.value is {value!r}; a factor is a finite number")
    if not 0.0 <= float(value) <= 1.0:
        raise DeclarationDefect(f"{where}.value is {value!r}, outside [0, 1] (D14(c); 0 means the "
                                f"family votes nothing)")
    if lineage not in FACTOR_LINEAGES:
        raise DeclarationDefect(f"{where}.lineage is {lineage!r}; one of {list(FACTOR_LINEAGES)}")
    return float(value)


def parse_factors(raw: Any) -> FactorTable:
    """The top-level block, every value in [0, 1]; both domain factors are required.

    No in-code default: the 0.5 bootstrap is the schema's, written into the
    artifact by blueprint's migration, so a flagged artifact without the block is
    refused by the loader rather than run on a number core invented.
    """
    if not isinstance(raw, Mapping):
        raise DeclarationDefect(f"{FACTORS_KEY} is {type(raw).__name__}; the shape is "
                                f"{{{NAKED_BOUND}, {COMMON_ALIAS_PENALTY}, by_genre}}")
    unknown = sorted(set(raw) - set(FACTOR_KEYS) - set(OPTIONAL_FACTOR_KEYS) - {"by_genre"})
    if unknown:
        raise DeclarationDefect(f"{FACTORS_KEY} has unknown key(s) {unknown}")
    missing = [k for k in FACTOR_KEYS if k not in raw]
    if missing:
        raise DeclarationDefect(f"{FACTORS_KEY} lacks {missing}; both factors are declared")
    domain = Factors(*(_factor(raw[k], f"{FACTORS_KEY}.{k}") for k in FACTOR_KEYS),
                     tail_common_penalty=(_factor(raw[TAIL_COMMON_PENALTY],
                                                  f"{FACTORS_KEY}.{TAIL_COMMON_PENALTY}")
                                          if TAIL_COMMON_PENALTY in raw else None))
    by_genre_raw = raw.get("by_genre") or {}
    if not isinstance(by_genre_raw, Mapping):
        raise DeclarationDefect(f"{FACTORS_KEY}.by_genre is {type(by_genre_raw).__name__}")
    by_genre: Dict[str, Dict[str, float]] = {}
    for genre, over in sorted(by_genre_raw.items()):
        where = f"{FACTORS_KEY}.by_genre.{genre}"
        if not isinstance(over, Mapping):
            raise DeclarationDefect(f"{where} is {type(over).__name__}")
        bad = sorted(set(over) - set(FACTOR_KEYS) - set(OPTIONAL_FACTOR_KEYS))
        if bad:
            raise DeclarationDefect(f"{where} has unknown key(s) {bad}")
        by_genre[str(genre)] = {k: _factor(v, f"{where}.{k}") for k, v in over.items()}
    return FactorTable(domain=domain, by_genre=by_genre)


def raw_signal(naked_bound: bool, common: Optional[bool], *,
               naked_factor: float, common_penalty: float,
               tail_common: Optional[bool] = None, tail_penalty: Optional[float] = None) -> float:
    """The raw signal of one fire: naked-bound factor × common-alias penalty × tail penalty.

    ``naked_factor`` applies when the master is NOT naked-bound; ``common_penalty``
    when the alias IS common; ``tail_penalty`` when the object remainder IS a lexicon
    entry. All are the bundle's, each in [0, 1] (D14(c));
    ``common=None`` (unreported) and ``tail_common=None`` (not read) take no penalty,
    and ``tail_penalty=None`` (undeclared) is factor 1.0.
    """
    checks = [("naked_factor", naked_factor), ("common_penalty", common_penalty)]
    if tail_penalty is not None:
        checks.append(("tail_penalty", tail_penalty))
    for name, value in checks:
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name}={value!r} is outside [0, 1] (D14(c))")
    naked = 1.0 if naked_bound else float(naked_factor)
    penalty = float(common_penalty) if common else 1.0
    if tail_penalty is not None and tail_common:
        penalty *= float(tail_penalty)
    return round(naked * penalty, 6)


def tail_remainder(run: HeadRun) -> str:
    """The OBJECT REMAINDER of a fired run: its tokens after the mastered head, as written.

    Each token is trimmed of edge punctuation (a run keeps a closing separator token); the
    result is what the lexicon check reads (whole run, lowercased, lemma-matched per token)."""
    tail = run.surface[max(0, run.head_end - run.start):]
    toks = [t.strip(_TAIL_EDGE) for t in tail.split()]
    return " ".join(t for t in toks if t)


#: the edge characters a remainder token is trimmed of before the lexicon reads it
_TAIL_EDGE = ".,;:!?\"'()[]{}"


#: the head refusals that are still a naked mention of the master
_NAKED_REASONS = frozenset({HEAD_NO_REMAINDER, HEAD_POSSESSIVE_CLITIC})


@dataclass(frozen=True)
class Fire:
    """One master head that heads a run: the hit, the run, and the naked binding."""

    hit: AliasHit
    run: HeadRun
    naked_bound: bool
    #: the first naked occurrence of the same master, when there is one
    naked_span: Optional[Tuple[int, int]]

    @property
    def host_surface(self) -> str:
        return self.run.surface


@dataclass(frozen=True)
class DocumentScan:
    """Every master head in a text: the fires and the refusals, by reason."""

    fires: Tuple[Fire, ...]
    refused: Tuple[Tuple[AliasHit, str], ...]
    #: master id -> the first naked occurrence span
    naked: Dict[Any, Tuple[int, int]] = field(default_factory=dict)

    def refused_by_reason(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for _hit, why in self.refused:
            out[why] = out.get(why, 0) + 1
        return dict(sorted(out.items()))


def scan_document(text: str, index: MasterAliasIndex) -> DocumentScan:
    """Every master head in ``text`` and what the trigger rule makes of it.

    One pass of the index (O(1) per token), one ``master_head_run`` per head.
    A head that does not fire is a naked occurrence of its master; a fire is
    naked-bound when its master has any naked occurrence in the text.
    """
    fired: List[Tuple[AliasHit, HeadRun]] = []
    refused: List[Tuple[AliasHit, str]] = []
    naked: Dict[Any, Tuple[int, int]] = {}
    for hit in index.heads(text):
        run, why = master_head_run(text, hit.start, hit.end)
        if run is None:
            refused.append((hit, str(why)))
            if why in _NAKED_REASONS:
                naked.setdefault(hit.id, (hit.start, hit.end))
        else:
            fired.append((hit, run))
    fires = tuple(Fire(hit=h, run=r, naked_bound=h.id in naked, naked_span=naked.get(h.id))
                  for h, r in fired)
    return DocumentScan(fires=fires, refused=tuple(refused), naked=naked)


# ------------------------------------------------------------ the span stage
# D14(b)/(e): what the span stage does with a document's scan, decided here once
# so the fan-out and discovery call sites cannot disagree.

#: refusal codes the span stage ledgers beside the head refusals of ``_cue_claim``
REFUSED_STRADDLE = "straddle"
REFUSED_SEAT_UNMASTERED = "seat_unmastered"
REFUSED_NESTED_HEAD = "nested_head"
REFUSED_ZERO_SIGNAL = "zero_signal"
REFUSED_OUT_OF_SCOPE = "out_of_scope"
#: a head that is not a name inside its own run (never expected; refused, not cut)
REFUSED_HEAD_OUTSIDE_RUN = "head_outside_run"
#: the maker split's deferral on an embedded host (D14(e))
DEFERRED_TO_EMBEDDED_MASTER = "deferred_to_embedded_master"
#: at formation, an unsettled head is seated on the claim's own master binding
#: — the edge and the event record the basis
HEAD_BASIS_CLAIM = "claim_master_binding"


@dataclass(frozen=True)
class SeatPlan:
    """One flagged predicate as the span stage reads it for a document."""

    predicate: str
    seat: str
    #: the ONE type with a master declaration in the flagged seat (D14(b))
    mastered_type: str
    #: the other seat's declared types — each draws one marker (deduped)
    other_types: Tuple[str, ...]


@dataclass(frozen=True)
class Claim:
    """One fire the span stage acts on: the host run, the master head, the vote."""

    fire: Fire
    strength: float
    factors: Factors
    seats: Tuple[SeatPlan, ...]
    #: detector spans strictly inside the run, absorbed into the host here
    absorbed: Tuple[Tuple[int, int], ...]
    #: The remainder's lexicon reading, when the artifact declares the
    #: tail penalty — ``{remainder, in_lexicon, lemma, pos, reason, lexicon_pin}``
    #: (``in_lexicon`` None when the run held no lexicon); ``None`` when undeclared
    tail: Optional[Dict[str, Any]] = None

    @property
    def run_span(self) -> Tuple[int, int]:
        return (self.fire.run.start, self.fire.run.end)

    @property
    def head_span(self) -> Tuple[int, int]:
        """The master sub-span, never outside the run (the run's edges are trimmed)."""
        return (max(self.fire.hit.start, self.fire.run.start),
                min(self.fire.hit.end, self.fire.run.end))

    @property
    def head_surface(self) -> str:
        """The master sub-span as written."""
        r0 = self.fire.run.start
        a, b = self.head_span
        return self.fire.run.surface[a - r0:b - r0]

    @property
    def marker_types(self) -> Tuple[str, ...]:
        """The other-seat types, deduped by the A12 key (family, type, span)."""
        out: List[str] = []
        for s in self.seats:
            for t in s.other_types:
                if t not in out:
                    out.append(t)
        return tuple(out)

    def record(self) -> Dict[str, Any]:
        """What the host carries, and the ledger event's inputs."""
        hit = self.fire.hit
        return {"host": self.fire.run.surface, "span": list(self.run_span),
                "head": self.head_surface, "head_span": list(self.head_span), "master_id": hit.id,
                "alias": hit.alias, "common": hit.common,
                "common_reported": hit.common is not None,
                "naked_bound": self.fire.naked_bound,
                "naked_span": list(self.fire.naked_span) if self.fire.naked_span else None,
                "naked_bound_factor": self.factors.naked_bound,
                "common_alias_penalty": self.factors.common_alias_penalty,
                **({} if self.tail is None else {
                    "tail_common_penalty": self.factors.tail_common_penalty,
                    "tail_remainder": self.tail["remainder"],
                    "tail_in_lexicon": self.tail["in_lexicon"],
                    "tail_lemma": self.tail["lemma"],
                    "tail_pos": self.tail["pos"],
                    "tail_reason": self.tail["reason"],
                    "tail_lexicon_pin": self.tail["lexicon_pin"]}),
                "strength": self.strength,
                "predicates": [{"predicate": s.predicate, "seat": s.seat,
                                "mastered_type": s.mastered_type,
                                "other_types": list(s.other_types)} for s in self.seats],
                "absorbed": [list(a) for a in self.absorbed]}


@dataclass(frozen=True)
class SpanPlan:
    """A document's claims and refusals (each refusal: hit, reason, run span or None)."""

    claims: Tuple[Claim, ...]
    refused: Tuple[Tuple[AliasHit, str, Optional[Tuple[int, int]]], ...]

    def refused_by_reason(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for _hit, why, _run in self.refused:
            out[why] = out.get(why, 0) + 1
        return dict(sorted(out.items()))


def plan_claims(scan: DocumentScan, seats: Sequence[SeatPlan], factors: Factors,
                detected: Sequence[Tuple[int, int]] = (),
                in_scope: Optional[Callable[[int, int], bool]] = None,
                lexicon: Optional[Any] = None) -> SpanPlan:
    """What the span stage does with ``scan``, in document order.

    * a head of a type no flagged seat masters: ``seat_unmastered`` (counted);
    * a head inside an earlier claimed run: ``nested_head`` (the run absorbs it);
    * a run outside the caller's scope (a window, an excluded section): ``out_of_scope``;
    * a DETECTED span crossing the run boundary (overlapping, not inside it, not
      the run itself): ``straddle`` — the trigger never cuts a detector's name;
    * raw signal 0 (a factor declared 0): ``zero_signal`` — the family votes
      nothing, so the trigger births nothing (D14(c)).

    ``lexicon`` (an ``OrdinaryLexicon``: ``.classify(surface)`` and ``.pin()``) is read
    only when ``factors.tail_common_penalty`` is declared; declared with
    no lexicon, every claim records ``tail_in_lexicon: None`` and takes no tail penalty.
    Head refusals (``no_remainder`` …) are carried as the scan made them.
    """
    by_type: Dict[str, List[SeatPlan]] = {}
    for s in seats:
        by_type.setdefault(s.mastered_type, []).append(s)
    refused: List[Tuple[AliasHit, str, Optional[Tuple[int, int]]]] = [
        (h, why, None) for h, why in scan.refused if h.type in by_type]
    refused.extend((h, REFUSED_SEAT_UNMASTERED, None) for h, _why in scan.refused
                   if h.type not in by_type)
    claims: List[Claim] = []
    claimed_end = -1
    for fire in sorted(scan.fires, key=lambda f: (f.run.start, f.run.end)):
        hit, run = fire.hit, (fire.run.start, fire.run.end)
        if hit.type not in by_type:
            refused.append((hit, REFUSED_SEAT_UNMASTERED, run))
            continue
        if hit.start < claimed_end:
            refused.append((hit, REFUSED_NESTED_HEAD, run))
            continue
        if in_scope is not None and not in_scope(*run):
            refused.append((hit, REFUSED_OUT_OF_SCOPE, run))
            continue
        inside: List[Tuple[int, int]] = []
        straddle = False
        for d0, d1 in detected:
            if d1 <= run[0] or run[1] <= d0 or (d0, d1) in (run, (hit.start, hit.end)):
                continue  # disjoint, the run itself, or the master sub-span
            if run[0] <= d0 and d1 <= run[1]:
                inside.append((int(d0), int(d1)))
            else:
                straddle = True
                break
        if straddle:
            refused.append((hit, REFUSED_STRADDLE, run))
            continue
        h0, h1 = max(hit.start, run[0]), min(hit.end, run[1])
        if h1 - h0 < 1 or not any(c.isalnum() for c in fire.run.surface[h0 - run[0]:h1 - run[0]]):
            refused.append((hit, REFUSED_HEAD_OUTSIDE_RUN, run))
            continue
        tail = None
        if factors.tail_common_penalty is not None:
            remainder = tail_remainder(fire.run)
            if lexicon is None:
                tail = {"remainder": remainder, "in_lexicon": None, "lemma": None, "pos": None,
                        "reason": TAIL_LEXICON_UNAVAILABLE, "lexicon_pin": None}
            else:
                v = lexicon.classify(remainder)
                tail = {"remainder": remainder, "in_lexicon": bool(v.common),
                        "lemma": v.matched_form, "pos": v.pos, "reason": v.reason,
                        "lexicon_pin": lexicon.pin()}
        strength = factors.raw(fire.naked_bound, hit.common,
                               None if tail is None else tail["in_lexicon"])
        if strength <= 0.0:
            refused.append((hit, REFUSED_ZERO_SIGNAL, run))
            continue
        claims.append(Claim(fire=fire, strength=strength, factors=factors,
                            seats=tuple(by_type[hit.type]),
                            absorbed=tuple(sorted(set(inside))), tail=tail))
        claimed_end = run[1]
    return SpanPlan(claims=tuple(claims), refused=tuple(refused))
