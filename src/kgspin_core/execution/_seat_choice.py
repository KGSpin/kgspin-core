"""A relationship's entities are chosen by ONE weighted choice over seat
signals, in place of the fixed rule orders.

Every candidate in a hit's stretch competes for both seats. Each signal gives a raw value in [-1, 1] per candidate per
seat (its SIGN is fixed here; its WEIGHT is the bundle's ``relationship_defaults.seat_choice.weights.<signal>.value``,
overridden key by key by ``relationships.<REL>.seat_choice``). A seat's mass is ``sum(weight x raw)``, every term
recorded as a contributor. Nothing is chosen here: every ordered pair of distinct
candidates goes to the relationship collapse with confidence ``min(saturate(subject mass), saturate(object mass))``,
and the collapse decides which pairs survive. There is no seat floor and no margin.

A seat's mass is no longer a plain sum (:data:`COMBINING_RULE`): a pair reads
``R + G + gamma(G) * T + P`` per seat — the grammar signals (:data:`GRAMMAR`) sum to G, every other seat signal but
type to R; the TYPE is read once per pair, ``T = w_type * min(tau_s, tau_o)``, and enters a seat only scaled by that
seat's bounded grammar ``gamma = min(1, max(0, G))``. Type amplifies a seat with a grammatical reason; a
position-only seat carries position only.

Rule 1: per hit and seat, a candidate of the LONE entity of the seat - the only entity (mentions of
one entity count once) in the seat's pool with type share > 0 for the seat's declared types, counted before dominance
- keeps full type credit, ``gamma = 1``, in its own seat mass and in the pair masses. Grammar scales type only where a
seat has competing candidates. Never on an undirected pair's shared co-filler seat. Only in a hit
that HAS AN ANCHOR TOKEN (a trigger cue, or a declared cue at the cue-claim / list-unit / type-signature site; the
caller says so with ``anchored``); a cue-less hit (the type-signature site's per-verb sub-hits, the possessive place)
keeps item 3 - grammar from the governing verb or the copula noun frame.

Core holds no weight: a bundle that declares no ``seat_choice`` block does not arm the choice (``seat_spec`` returns
None) and every site keeps its current rule, byte-identical. No language content: grammatical attachment is read from
the parse's dependency labels (their per-seat sign is the fixed table below), never from a word list.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: the ledger mechanism (one event per hit) and its reason code
SEAT_CHOICE_MECHANISM = "seat_choice"
SEAT_CHOICE = "seat_choice"

SUBJECT, OBJECT = "subject", "object"
SEATS = (SUBJECT, OBJECT)

#: ``seat_choice.passive_voice`` - a passive clause SWAPS the seats (its subject is the object; the
#: default, also where the key is absent) or KEEPS them (its subject is the subject)
SWAPS_SEATS, KEEPS_SEATS = "swaps_seats", "keeps_seats"
PASSIVE_VOICE_VALUES = (SWAPS_SEATS, KEEPS_SEATS)

#: the signals the slice computes; a weight for a name outside this set is refused
#: no `self_reference` signal - a resolved self-reference mention is an ordinary candidate of the registrant, flagged
SIGNALS = ("type", "role", "coordination", "aside", "possessive", "position",
           "list_member", "master_data", "filer_unwritten",
           # the possessive place's two shapes, each under its own weight row
           "possessive_clitic", "attributive",
           # repair arms that emptied the subject seat, now negative signals with their own weight
           "clause_licence", "subject_gate",
           # what the type-signature producer read, now weighted signals. `type_signature` is a
           # seat signal (the artifact's per-type weight of the candidate's settled type); `cue` (the sentence's
           # cue-token sum) and `co_member` (the two are co-members of one coordination, -1) speak for a PAIR
           "type_signature", "cue", "co_member",
           # a declared contradictor token in the hit's sentence lowers every pair of the hit
           "contradictor",
           # the NOUN anchor's frame, read from the parse relative to the anchor noun — the
           # candidate is its complement (appositive, or the copular complement either way) or its attachment (the
           # object of a preposition the noun heads); each votes for the seat the predicate declares
           # (`anchor_complement_seat` / `anchor_attachment_seat`), nothing where it declares none
           "anchor_complement", "anchor_attachment",
           # the third noun-frame signal — the candidate is the possessor (spaCy `poss` child) of
           # the anchor NOUN ("X's acquisition of Y"); not the `possessive` flag: the frame of the anchor noun
           "anchor_possessor",
           # the weight of the anchor's typing vote on an untyped born name in the hit's
           # stretch, cast at discovery before the type collapse (one vote per name); a weight row, not a seat signal
           "birth_anchor",
           # the sentences a relationship's seats and its anchor or cue lie apart (max - min of their sentence
           # indexes): a pair signal read at admission on every producer's edge, raw -d; required (0 allowed)
           # wherever a sentence window above 0 is declared, so that no window is unpriced
           "sentence_distance")

#: the signals that speak for a pair (added to both of its seat masses), never for one candidate
PAIR_SIGNALS = ("cue", "co_member", "contradictor",  # contradictor: recorded at admission (any producer)
                "sentence_distance")                   # sentence_distance: recorded at admission (any producer)

#: the signals whose WEIGHT carries the direction (raw +1 when present): `co_member` is negative
#: for `offers` (co-members are never each other's subject and object) and positive for `competes_with` ("competitors
#: are X and Y"); every other weight is >= 0
SIGNED = frozenset({"co_member"})

#: the parser's labels and the seat each role label speaks for are the language pack's
#: (`dependency_roles`; ``surface/parser_facts``), read at the call - no label is written in this module


def _pf() -> Any:
    from kgspin_core.surface.parser_facts import active
    return active(reader="execution._seat_choice")


def _role_seat(label: str, default: str) -> str:
    """The seat a role label speaks for (`dependency_roles.subject_seat` / `object_seat`); a label neither group names
    keeps the frame's own seat."""
    return _pf().role_seat.get(label, default)


def _is_noun(tok: Any) -> bool:
    return getattr(tok, "pos_", "") in _pf().dep["noun_tags"]


def other(seat: str) -> str:
    return OBJECT if seat == SUBJECT else SUBJECT


#: the noun-frame signals and the key that declares, per relationship, the seat each votes for
ANCHOR_FRAME_SIGNALS = ("anchor_complement", "anchor_attachment", "anchor_possessor")
ANCHOR_SEAT_VALUES = ("subject", "object", "either", "none")
EITHER = "either"
NONE = "none"

#: the seat a list member's `list_member` vote speaks for, declared per predicate
#: (`seat_choice.list_member_seat`); undeclared = :data:`LIST_MEMBER_SEAT_DEFAULT`, the documented default (the
#: unit's members speak for the object seat). A declared noun-frame vote wins
#: over the list vote at the trigger site.
LIST_MEMBER_SEAT_DEFAULT = OBJECT
#: `seat_choice.lone_candidate_keeps_type` - rule 1 as a declared combining option;
#: undeclared = True
LONE_CANDIDATE_KEEPS_TYPE_DEFAULT = True

#: ``seat_choice.sentence_window`` - per producer, the sentences on each side of a hit's sentence whose candidates
#: compete for the hit's seats. The keys are the relationship collapse's producer names (``flow/_rel_producers``):
#: ``anchor`` (discovery's trigger pairs and the fan-out binder), ``cue_claim`` (cue-claimed sentences) and
#: ``model_proposal`` (the relation model's windows). ``embedded_master`` has no sentence and takes no window. Absent =
#: 0 = the hit's own sentence, the code path of a bundle that declares nothing. Core holds no width: every number is
#: the bundle's. The stretch never crosses a paragraph or section break (``flow/spine_bindings._stretch``).
SENTENCE_WINDOW = "sentence_window"
WINDOW_PRODUCERS = ("anchor", "cue_claim", "model_proposal")
#: the relation model is asked every label in one window, so a per-predicate width cannot shape it: its width is
#: read from ``relationship_defaults`` only, and a predicate override of it is refused
WINDOW_DEFAULTS_ONLY = frozenset({"model_proposal"})
#: the pair signal that prices a window (``weights.sentence_distance``)
SENTENCE_DISTANCE = "sentence_distance"


class WindowWidths(dict):
    """A predicate's merged widths (``{producer: width}``), plus ``keys_of``: per producer, the bundle key that set
    its width (the predicate's override where it declares the producer, else the defaults'). Compares equal to the
    plain mapping."""

    def __init__(self, merged: Mapping[str, int], keys_of: Mapping[str, str]) -> None:
        super().__init__(merged)
        self.keys_of: Dict[str, str] = dict(keys_of)


@dataclass(frozen=True)
class SeatSpec:
    """The bundle's seat-choice block for one predicate (default merged with the predicate's override).
    ``anchor_seats``: ``{signal: seat}`` for the noun-frame signals (``subject`` / ``object`` / ``either``); a signal
    the block does not declare (or declares ``none``) casts nothing. ``list_member_seat``: the seat a list member's
    vote speaks for (``subject`` / ``object`` / ``either`` / ``none``). (The ``possessive`` flag's seat is not
    here: it is ``formation.possessor_seat``, beside the possessive marker.) ``lone_candidate_keeps_type``: whether rule 1 runs in an anchored hit. ``passive_voice``:
    what a passive clause does to the seats - ``keeps_seats`` (its
    subject keeps the subject seat: "X is built upon Y" -> X builds_on Y) or ``swaps_seats`` (the passive subject is
    the object: "X was acquired by Y" -> Y acquired X); None where the block declares none = ``swaps_seats``."""

    weights: Mapping[str, float]
    source: str = "relationship_defaults.seat_choice"
    anchor_seats: Mapping[str, str] = field(default_factory=dict)
    list_member_seat: str = LIST_MEMBER_SEAT_DEFAULT
    lone_candidate_keeps_type: bool = LONE_CANDIDATE_KEEPS_TYPE_DEFAULT
    #: ``keeps_seats`` / ``swaps_seats`` as declared, or None where the block
    #: declares none (= ``swaps_seats``, today's reading: the passive subject is the object)
    passive_voice: Optional[str] = None
    #: ``{producer: width}`` merged from the defaults and the predicate's override (every
    #: :data:`WINDOW_PRODUCERS` key, 0 where undeclared), or empty where no block declares ``sentence_window``
    sentence_window: Mapping[str, int] = field(default_factory=dict)


def _widths(raw: Any, where: str) -> Dict[str, int]:
    """A producer -> width mapping at ``where``, checked: known producer keys, integer widths >= 0."""
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: a mapping of producer to width, got {raw!r}")
    out: Dict[str, int] = {}
    for k, v in raw.items():
        if k == SENTENCE_DISTANCE or k == "weights":
            raise ValueError(f"{where}.{k}: a window's price is a seat-choice weight "
                             f"(seat_choice.weights.{SENTENCE_DISTANCE}), not a width")
        if k not in WINDOW_PRODUCERS:
            raise ValueError(f"{where}.{k}: not a windowed producer (one of {', '.join(WINDOW_PRODUCERS)})")
        if isinstance(v, Mapping):
            v = v.get("value")
        if isinstance(v, bool) or not isinstance(v, int) or v < 0:
            raise ValueError(f"{where}.{k}: a width is an integer >= 0, got {v!r}")
        out[str(k)] = int(v)
    return out


def _window_block(blk: Mapping[str, Any], where: str) -> Dict[str, int]:
    """One block's ``sentence_window`` mapping, checked: known producer keys, integer widths >= 0."""
    return _widths(blk.get(SENTENCE_WINDOW), f"{where}.{SENTENCE_WINDOW}")


def width_of(widths: Mapping[str, int], producer: str) -> Tuple[int, Optional[str]]:
    """The width ``producer`` reads from a predicate's merged :func:`sentence_window` and the bundle key that set it: the predicate's override where it declares the producer, else the defaults'. ``(0, None)`` where neither
    declares it (today's path)."""
    key = getattr(widths, "keys_of", {}).get(producer)
    return int((widths or {}).get(producer, 0) or 0), key


def sentence_window(raw_bundle: Mapping[str, Any], predicate: str, *, priced: bool = True) -> Dict[str, int]:
    """The predicate's merged ``sentence_window`` (every :data:`WINDOW_PRODUCERS` key; 0 where undeclared), or ``{}``
    where neither block declares one. Refuses (ValueError): an unknown producer key, a width that is not an integer
    >= 0, a predicate override of a defaults-only producer, and - with ``priced`` - a width above 0 where the merged
    block declares no ``weights.sentence_distance`` (0 is a declaration): a window is never unpriced. The bundle
    loader runs every check; a reader of the window alone passes ``priced=False`` (it reads no weight)."""
    base = ((raw_bundle.get("relationship_defaults") or {}).get("seat_choice") or {})
    over = (((raw_bundle.get("relationships") or {}).get(predicate) or {}).get("seat_choice") or {})
    b = _window_block(base, "relationship_defaults.seat_choice")
    o = _window_block(over, f"relationships.{predicate}.seat_choice")
    for k in sorted(set(o) & WINDOW_DEFAULTS_ONLY):
        raise ValueError(f"relationships.{predicate}.seat_choice.{SENTENCE_WINDOW}.{k}: declared in "
                         f"relationship_defaults only (the relation model is asked every label in one window)")
    if SENTENCE_WINDOW not in base and SENTENCE_WINDOW not in over:
        return {}
    merged = {k: 0 for k in WINDOW_PRODUCERS}
    merged.update(b)
    merged.update(o)
    keys_of = {k: f"relationship_defaults.seat_choice.{SENTENCE_WINDOW}.{k}" for k in b}
    keys_of.update({k: f"relationships.{predicate}.seat_choice.{SENTENCE_WINDOW}.{k}" for k in o})
    if priced and any(v > 0 for v in merged.values()):
        priced = any(SENTENCE_DISTANCE in (blk.get("weights") or {}) for blk in (base, over))
        if not priced:
            wide = sorted(k for k, v in merged.items() if v > 0)
            raise ValueError(f"relationships.{predicate}.seat_choice.{SENTENCE_WINDOW}: width above 0 for "
                             f"{', '.join(wide)} with no seat_choice.weights.{SENTENCE_DISTANCE} declared (0 is "
                             f"allowed): a window is never unpriced")
    return WindowWidths(merged, keys_of)


def _num(v: Any) -> Optional[float]:
    if isinstance(v, Mapping):
        v = v.get("value")
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


#: The keys a ``seat_choice`` block may hold, and the retired ones :func:`seat_spec` refuses by name
_KEYS = ("weights", *(f"{s}_seat" for s in ANCHOR_FRAME_SIGNALS), "list_member_seat", "lone_candidate_keeps_type",
         "passive_voice", SENTENCE_WINDOW)
_RETIRED_KEYS = ("floor", "margin", "self_reference_seat", "passive_subject_seat", "possessive_seat")


def seat_spec(raw_bundle: Mapping[str, Any], predicate: str) -> Optional[SeatSpec]:
    """The predicate's seat-choice spec, or None when the bundle declares no block (the choice is not armed)."""
    base = ((raw_bundle.get("relationship_defaults") or {}).get("seat_choice") or {})
    over = (((raw_bundle.get("relationships") or {}).get(predicate) or {}).get("seat_choice") or {})
    if not base and not over:
        return None
    for blk in (base, over):
        if not isinstance(blk, Mapping):
            raise ValueError(f"seat_choice: a mapping of keys, got {blk!r}")
        for k in blk:
            if k not in _KEYS and k not in _RETIRED_KEYS:
                raise ValueError(f"seat_choice.{k}: not a seat-choice key (the keys: {', '.join(_KEYS)})")
    weights: Dict[str, float] = {}
    for blk in (base.get("weights") or {}, over.get("weights") or {}):
        if not isinstance(blk, Mapping):
            raise ValueError(f"seat_choice.weights: a mapping of signal to number, got {blk!r}")
        for k, v in blk.items():
            if k not in SIGNALS:
                raise ValueError(f"seat_choice.weights.{k}: not a seat signal (the signals: {', '.join(SIGNALS)})")
            n = _num(v)
            if n is None or not math.isfinite(n) or (n < 0 and k not in SIGNED):
                raise ValueError(f"seat_choice.weights.{k}: a weight is a finite number >= 0, got {v!r}")
            weights[k] = n
    for retired in ("floor", "margin"):
        if retired in base or retired in over:
            raise ValueError(f"seat_choice.{retired}: retired (the relationship collapse decides)")
    anchor_seats: Dict[str, str] = {}
    for sig in ANCHOR_FRAME_SIGNALS:
        for blk in (base, over):
            v = blk.get(f"{sig}_seat")
            if v is None:
                continue
            if v not in ANCHOR_SEAT_VALUES:
                raise ValueError(f"seat_choice.{sig}_seat: one of {', '.join(ANCHOR_SEAT_VALUES)}, got {v!r}")
            anchor_seats[sig] = v
    for blk in (base, over):
        if "self_reference_seat" in blk:
            raise ValueError("seat_choice.self_reference_seat: retired (a self-reference mention is "
                             "an ordinary candidate of the registrant; there is no self_reference seat signal)")
    # Declared per predicate, the override winning key by key
    list_member_seat, lone = LIST_MEMBER_SEAT_DEFAULT, LONE_CANDIDATE_KEEPS_TYPE_DEFAULT
    passive_voice: Optional[str] = None
    for blk in (base, over):
        # The old key is refused at load, as every retired seat_choice key is (no alias, no fallback)
        if "passive_subject_seat" in blk:
            raise ValueError("seat_choice.passive_subject_seat: retired (renamed "
                             "seat_choice.passive_voice: swaps_seats | keeps_seats)")
        # Set once in the bundle, read here; not a tuning field
        v = blk.get("passive_voice")
        if v is not None:
            if v not in PASSIVE_VOICE_VALUES:
                raise ValueError(f"seat_choice.passive_voice: one of {', '.join(PASSIVE_VOICE_VALUES)}, got {v!r}")
            passive_voice = v
        v = blk.get("list_member_seat")
        if v is not None:
            if v not in ANCHOR_SEAT_VALUES:
                raise ValueError(f"seat_choice.list_member_seat: one of {', '.join(ANCHOR_SEAT_VALUES)}, got {v!r}")
            list_member_seat = v
        if "possessive_seat" in blk:
            raise ValueError("seat_choice.possessive_seat: retired (the possessor's seat is "
                             "relationships.<REL>.formation.possessor_seat: subject | object)")
        v = blk.get("lone_candidate_keeps_type")
        if v is not None:
            if not isinstance(v, bool):
                raise ValueError(f"seat_choice.lone_candidate_keeps_type: true or false, got {v!r}")
            lone = v
    return SeatSpec(weights=weights, anchor_seats={k: v for k, v in anchor_seats.items() if v != "none"},
                    list_member_seat=list_member_seat,
                    lone_candidate_keeps_type=lone, passive_voice=passive_voice,
                    sentence_window=sentence_window(raw_bundle, predicate))


@dataclass
class SeatCandidate:
    """One competitor: ``key`` its identity, ``obj`` the candidate object (None for the filer standing in for an
    unwritten subject), ``start``/``end`` its occurrence (document offsets; -1 when unwritten), ``raw`` the signal
    values per seat."""

    key: str
    obj: Any
    start: int = -1
    end: int = -1
    raw: Dict[str, Dict[str, float]] = field(default_factory=lambda: {SUBJECT: {}, OBJECT: {}})
    #: the coordination group (one spaCy conj chain, or one list unit's list); None = its own
    group: Any = None
    #: a resolved self-reference mention ({"token", "start", "end"}: the written token, a pointer to
    #: the registrant) - a FLAG recorded on the candidate, its pairs and the admitted edge; it casts nothing
    self_reference: Optional[Dict[str, Any]] = None
    #: the cue-preposition vote this candidate took ({"seat", "label", "group", "token"}) - a
    #: RECORD of the vote cast into its `role` row; None where the vote did not reach it
    cue_preposition: Optional[Dict[str, Any]] = None

    def put(self, seat: str, signal: str, value: float) -> None:
        if signal not in SIGNALS:
            raise ValueError(f"{signal}: not a seat signal")
        self.raw[seat][signal] = max(-1.0, min(1.0, float(value)))

    def both(self, signal: str, toward: str, value: float = 1.0) -> None:
        """A signal that speaks for one seat speaks against the other."""
        self.put(toward, signal, value)
        self.put(other(toward), signal, -value)

    def add_both(self, signal: str, toward: str, value: float = 1.0) -> None:
        """One more vote in a signal's row, ADDED to what the row already holds and clamped to
        [-1, 1] (``put`` clamps): agreeing votes keep the row at +/-1, disagreeing ones cancel to 0."""
        for seat, v in ((toward, value), (other(toward), -value)):
            self.put(seat, signal, self.raw[seat].get(signal, 0.0) + v)


#: a seat's GRAMMATICAL reasons. Their sum G is the seat's own additive
#: term AND, bounded to [0, 1], the scale of the pair's type term; every other seat signal (R) stays additive
GRAMMAR = ("role", "anchor_complement", "anchor_attachment", "possessive", "coordination",
           # a list member's seat comes from the list structure the detector found (
           # lists are structure, not position); the anchor noun's possessor is the third noun-frame signal
           "list_member", "anchor_possessor")

#: the combining rule, recorded on every hit
COMBINING_RULE = ("min(saturate(m_s), saturate(m_o)); m_c = R_c + G_c + gamma_c * T + P; G_c = the grammar signals "
                  "(role, anchor_complement, anchor_attachment, anchor_possessor, possessive, "
                  "coordination, list_member), R_c = every "
                  "other seat signal but type, gamma_c = 1 for the seat's lone typed entity of an anchored hit (c50/c52) "
                  "else "
                  "min(1, max(0, G_c)), T = w_type * min(tau_s, tau_o) (type read "
                  "ONCE per pair, the weaker side's share), P = the pair signals; saturate(m) = max(0,m)/(max(0,m)+1)")


def grammar_scale(g: float) -> float:
    """gamma: a seat's grammatical reason, bounded into [0, 1] (none, or grammar against the seat, = 0)."""
    return min(1.0, max(0.0, float(g)))


def lone_candidates(cands: Sequence[SeatCandidate], pools: Mapping[str, Optional[Iterable[str]]],
                    same: Optional[Any] = None) -> Dict[str, set]:
    """Rule 1: per seat, the keys of the lone entity's candidates - the hit's candidates in the
    seat's pool (None = every candidate) with type share > 0 on that seat, grouped into entities by ``same(a, b)``
    (else each key its own entity); a seat holding exactly one such entity names its candidates, any other seat none.
    Counted before dominance (dominance reads the masses, which read gamma)."""
    out: Dict[str, set] = {}
    for seat in SEATS:
        pool = pools.get(seat)
        pool = None if pool is None else set(pool)
        typed = [c for c in cands if (pool is None or c.key in pool) and float(c.raw[seat].get("type", 0.0)) > 0.0]
        entities: List[List[SeatCandidate]] = []
        for c in typed:
            for ent in entities:
                if same is not None and same(ent[0], c):
                    ent.append(c)
                    break
            else:
                entities.append([c])
        out[seat] = {c.key for c in entities[0]} if len(entities) == 1 else set()
    return out


def _masses(cands: Sequence[SeatCandidate], spec: SeatSpec, lone: Optional[Mapping[str, set]] = None):
    """Per candidate and seat: the contributors, the parts ``(R, G, tau)`` the pair rule reads, and the candidate's
    own seat mass for dominance and the typing vote, ``R + G + gamma(G) * w_type * tau_own``."""
    mass: Dict[str, Dict[str, float]] = {}
    parts: Dict[str, Dict[str, Tuple[float, float, float]]] = {}
    contrib: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    w_type = spec.weights.get("type", 0.0)
    for c in cands:
        mass[c.key], parts[c.key], contrib[c.key] = {}, {}, {}
        for s in SEATS:
            terms = []
            r = g = 0.0
            tau = max(0.0, float(c.raw[s].get("type", 0.0)))
            for sig, raw in sorted(c.raw[s].items()):
                w = spec.weights.get(sig, 0.0)
                if w == 0.0 or raw == 0.0:
                    continue
                t = {"signal": sig, "weight": w, "raw": round(raw, 6), "part": round(w * raw, 6)}
                if sig == "type":
                    t["read"] = "once per pair: w_type * min(tau_s, tau_o), scaled by this seat's gamma"
                elif sig in GRAMMAR:
                    g += w * raw
                else:
                    r += w * raw
                terms.append(t)
            gamma = 1.0 if c.key in (lone or {}).get(s, ()) else grammar_scale(g)
            contrib[c.key][s] = terms
            parts[c.key][s] = (r, g, tau)
            mass[c.key][s] = round(r + g + gamma * w_type * tau, 6)
    return mass, parts, contrib


def _one_side_each(cands: Sequence[SeatCandidate], spec: SeatSpec, pools: Mapping[str, Optional[set]],
                   same: Optional[Any], anchored: bool) -> Dict[str, Optional[set]]:
    """An undirected pair's two seats are its two SIDES, and one entity cannot stand on both. A name that is the
    strongest on both seats ("<X>'s competitors include <Y>": the possessor speaks for ``either``) holds the side it is
    stronger on (the subject's on a tie) and is no rival of the others for the other side. A list is left to the
    pairs its members form among themselves."""
    lone = lone_candidates(cands, pools, same) if anchored and spec.lone_candidate_keeps_type else None
    mass = _masses(cands, spec, lone)[0]

    def leader(seat: str) -> Optional[SeatCandidate]:
        pool = pools[seat]
        return max((c for c in cands if (pool is None or c.key in pool) and mass[c.key][seat] > 0),
                   key=lambda c: mass[c.key][seat], default=None)
    def listed(c: SeatCandidate) -> bool:
        return c.group is not None and any(m.group == c.group and m.key != c.key for m in cands)
    s, o = leader(SUBJECT), leader(OBJECT)
    if s is None or o is None or listed(s) or listed(o) \
            or not (s.key == o.key or (same is not None and same(s, o))):
        return dict(pools)
    seat = OBJECT if mass[s.key][SUBJECT] >= mass[o.key][OBJECT] else SUBJECT
    rest = {c.key for c in cands if (pools[seat] is None or c.key in pools[seat])
            and c.key != s.key and not (same is not None and same(c, s))}
    return {**pools, seat: rest}


# ── all pairs to the relationship collapse ──────────────────────────

def saturate(mass: float) -> float:
    """A seat mass bounded into [0, 1]: ``max(0, m) / (max(0, m) + 1)`` (no reference to the other candidates)."""
    m = max(0.0, float(mass))
    return m / (m + 1.0)


@dataclass
class SeatPair:
    """One ordered candidate relationship: ``subject`` → ``object`` with its confidence for the relationship
    collapse, the weaker of the two saturated seat masses, and the record of both seats' contributors."""

    subject: SeatCandidate
    object: SeatCandidate
    confidence: float
    record: Dict[str, Any]


def all_pairs(cands: Sequence[SeatCandidate], spec: SeatSpec, *, subject_pool: Optional[Iterable[str]] = None,
              object_pool: Optional[Iterable[str]] = None,
              same: Optional[Any] = None,
              pair_signals: Optional[Any] = None,
              dominance: Optional[Mapping[str, Optional[float]]] = None,
              undirected: bool = False, anchored: bool = False) -> Tuple[List[SeatPair], Dict[str, Any]]:
    """EVERY ordered pair of distinct candidates, in both directions; nothing is chosen here. ``*_pool``: the keys the
    ontology admits to each seat (seat types stay the ontology's). ``same(a, b)``: True when two candidates are one
    entity (never paired with itself). Returns the pairs and the hit's record (every candidate's seat masses and
    contributors, every pair's confidence) for the ledger. ``pair_signals(s, o)``: ``{signal: raw}`` for the pair's
    own signals (:data:`PAIR_SIGNALS`); each weighted term is added to BOTH of the pair's seat masses and recorded
    on the pair. ``dominance[seat]``: the declared ``relationships.<REL>.seats.<seat>.dominance_ratio`` — per seat, over
    COORDINATION GROUPS (a group takes the seat whole or not at all), the leading group keeps the seat and a runner-up
    keeps it only within the ratio (leader / runner-up <= ratio); a kept group's member whose own mass on the seat is
    not above 0 is dropped (it does not ride its group); None or absent = no test on that seat.

    ``undirected`` (the predicate's ``direction: undirected``): dominance runs
    per seat exactly as for a directed predicate — the two seats are the two SIDES ("we compete with X and Y": the
    filer on one, the list on the other), and a group competes only against alternatives on its own side
    (:func:`_one_side_each`) — AND the
    members of a kept coordination group (the list detector's list, else the conj chain) additionally pair among
    themselves, each member still inside the ontology's pool for the seat it takes."""
    sp = None if subject_pool is None else set(subject_pool)
    op = None if object_pool is None else set(object_pool)
    if undirected:
        sides = _one_side_each(cands, spec, {SUBJECT: sp, OBJECT: op}, same, anchored)
        sp, op = sides[SUBJECT], sides[OBJECT]
    # c50 rule 1, before dominance; c52: only where the hit has an anchor token
    # c56 item 3: a declared combining option (`lone_candidate_keeps_type`, default true)
    lone = (lone_candidates(cands, {SUBJECT: sp, OBJECT: op}, same)
            if anchored and getattr(spec, "lone_candidate_keeps_type", LONE_CANDIDATE_KEEPS_TYPE_DEFAULT)
            else {SUBJECT: set(), OBJECT: set()})
    mass, parts, contrib = _masses(cands, spec, lone)
    w_type = spec.weights.get("type", 0.0)
    dom_rec: Dict[str, Any] = {}
    sp0, op0 = sp, op
    for seat in SEATS:
        ratio = (dominance or {}).get(seat)
        if ratio is None:
            continue
        pool = sp if seat == SUBJECT else op
        members = [c for c in cands if pool is None or c.key in pool]
        strength: Dict[Any, float] = {}
        for c in members:
            g = c.group if c.group is not None else ("key", c.key)
            strength[g] = max(strength.get(g, 0.0), saturate(mass[c.key][seat]))
        lead = max(strength.values(), default=0.0)
        keep = {g for g, v in strength.items() if v > 0 and lead / v <= float(ratio)}
        # a member rides its kept group only with its own mass on the seat above 0
        kept = {c.key for c in members if (c.group if c.group is not None else ("key", c.key)) in keep
                and mass[c.key][seat] > 0}
        dom_rec[seat] = {"ratio": float(ratio), "groups": len(strength), "groups_kept": len(keep),
                         "dropped": sorted(c.key for c in members if c.key not in kept)}
        if seat == SUBJECT:
            sp = kept
        else:
            op = kept
    intra: Dict[Tuple[str, str], str] = {}
    if undirected:
        # a coordination group kept on either seat: its members pair among themselves (both directions)
        # — and they are CO-FILLERS of the seat their group was kept on, so the pair reads each member's mass on that
        # shared seat (the stronger one where the group was kept on both)
        kept_on: Dict[Any, set] = {}
        for c in cands:
            if c.group is None:
                continue
            for seat, pool in ((SUBJECT, sp), (OBJECT, op)):
                if pool is None or c.key in pool:
                    kept_on.setdefault(c.group, set()).add(seat)
        kept_groups = set(kept_on)
        for s in cands:
            for o in cands:
                if o is not s and s.group is not None and s.group == o.group and s.group in kept_groups \
                        and (sp0 is None or s.key in sp0) and (op0 is None or o.key in op0):
                    seats_ = kept_on[s.group]
                    intra[(s.key, o.key)] = max(seats_, key=lambda z: (min(saturate(mass[s.key][z]),
                                                                           saturate(mass[o.key][z])), z == OBJECT))
        if dom_rec or intra:
            dom_rec["intra_group"] = {"groups": len(kept_groups), "pairs": len(intra)}
    pairs: List[SeatPair] = []
    for s in cands:
        for o in cands:
            if o is s:
                continue
            if (sp is not None and s.key not in sp) or (op is not None and o.key not in op):
                if (s.key, o.key) not in intra:
                    continue
            if same is not None and same(s, o):
                continue
            terms = []
            for sig, raw in sorted((pair_signals(s, o) if pair_signals is not None else {}).items()):
                if sig not in PAIR_SIGNALS:
                    raise ValueError(f"{sig}: not a pair signal ({', '.join(PAIR_SIGNALS)})")
                raw = max(-1.0, min(1.0, float(raw)))
                w = spec.weights.get(sig, 0.0)
                if w == 0.0 or raw == 0.0:
                    continue
                terms.append({"signal": sig, "weight": w, "raw": round(raw, 6), "part": round(w * raw, 6)})
            extra = round(sum(t["part"] for t in terms), 6)
            shared = intra.get((s.key, o.key))
            rs, gs, ts = parts[s.key][shared or SUBJECT]
            ro, go, to = parts[o.key][shared or OBJECT]
            type_term = w_type * min(ts, to)
            # c50 rule 1: the seat's lone entity keeps full type credit; never on a shared co-filler seat
            gam_s = 1.0 if not shared and s.key in lone[SUBJECT] else grammar_scale(gs)
            gam_o = 1.0 if not shared and o.key in lone[OBJECT] else grammar_scale(go)
            ms = round(rs + gs + gam_s * type_term + extra, 6)
            mo = round(ro + go + gam_o * type_term + extra, 6)
            conf = round(min(saturate(ms), saturate(mo)), 6)
            rec = {"subject": s.key, "object": o.key, "subject_mass": ms, "object_mass": mo, "confidence": conf,
                   "type_term": round(type_term, 6), "grammar_scale": {SUBJECT: round(gam_s, 6),
                                                                      OBJECT: round(gam_o, 6)}}
            if shared:
                rec["co_filler_seat"] = shared
            if terms:
                rec["pair_contributors"] = terms
            _flag = {seat: c.self_reference for seat, c in ((SUBJECT, s), (OBJECT, o)) if c.self_reference}
            if _flag:
                rec["self_reference"] = _flag      # c43: the flag casts nothing
            pairs.append(SeatPair(s, o, conf, rec))
    record = {
        "candidates": [{"key": c.key, "span": [c.start, c.end], "mass": mass[c.key], "contributors": contrib[c.key],
                        **({"self_reference": c.self_reference} if c.self_reference else {}),
                        **({"cue_preposition": c.cue_preposition} if c.cue_preposition else {})}
                       for c in cands],
        "pairs": [p.record for p in pairs], "pairs_formed": len(pairs),
        "subject_pool": sorted(sp) if sp is not None else [c.key for c in cands],
        "object_pool": sorted(op) if op is not None else [c.key for c in cands],
        "combining_rule": COMBINING_RULE,
        "lone_candidate": {seat: sorted(lone[seat]) for seat in SEATS}, "anchored": bool(anchored),
    }
    if dom_rec:
        record["dominance"] = dom_rec
    return pairs, record


# ── signals ──────────────────────────────────────────────────────────────────────────────────────────────────

def type_share(verdict: Any, seat_types: Iterable[str]) -> float:
    """The candidate's share of its typing mass on the seat's admitted types (the distribution, not the settled type)."""
    types = set(seat_types or ())
    # a candidate SETTLED in a seat type takes the whole signal: its distribution spreads mass over the type's own
    # lineage (a CORPORATE_LEADER carries PERSON mass), which an exact-type share would read as doubt; the
    # distribution decides for the unsettled and for a candidate settled outside the seat's types
    if types and getattr(verdict, "typed", False) and getattr(verdict, "type_name", None) in types:
        return 1.0
    dist = list(getattr(verdict, "distribution", ()) or ())
    total = sum(float(m) for _t, m in dist if m and m > 0)
    if not types:
        return 1.0 if dist else 0.0
    if total <= 0:
        name = getattr(verdict, "type_name", None)
        return 1.0 if name in types and getattr(verdict, "typed", False) else 0.0
    return sum(float(m) for t, m in dist if t in types and m and m > 0) / total


def position(cand: SeatCandidate, cue_start: int, cue_end: int, span_len: int) -> None:
    """Position as ONE signal: the side of the cue the language writes its subject on (`word_order.subject_side`)
    speaks for the subject, the other side for the object, fading with distance."""
    if cand.start < 0:
        return
    before, after = (SUBJECT, OBJECT) if _pf().subject_side == "before" else (OBJECT, SUBJECT)
    if cand.end <= cue_start:
        d = (cue_start - cand.end) / max(1, span_len)
        cand.both("position", before, 1.0 - min(1.0, d))
    elif cand.start >= cue_end:
        d = (cand.start - cue_end) / max(1, span_len)
        cand.both("position", after, 1.0 - min(1.0, d))


def _head(doc: Sequence[Any], start: int, end: int, root_heads: bool = True) -> Optional[Any]:
    """The span's head: its first token governed from outside the span, or the ROOT inside it; else its first token.

    spaCy's Token.head is a fresh object on every access, so `t.head is t` never held and a span holding the
    ROOT fell back to its first token. ``root_heads=False`` keeps that reading - the noun frame's ANCHOR is read so
    (the noun frame was built and certified on it: "competitors are" / "competitors include" anchor on the noun, not on
    the copula or verb the cue holds); changing the anchor is a design decision, not this fix."""
    toks = [t for t in doc if start <= t.idx < end]
    if not toks:
        return None
    inside = {t.i for t in toks}
    heads = [t for t in toks if t.head.i not in inside or (root_heads and t.head.i == t.i)]
    return heads[0] if heads else toks[0]


def syntax(cands: Sequence[SeatCandidate], doc: Optional[Sequence[Any]], sent_start: int, cue_start: int,
           cue_end: int, possessor_seat: Optional[str] = None, to_parse: Optional[Any] = None,
           anchor_seats: Optional[Mapping[str, str]] = None, passive_seat: Optional[str] = None) -> None:
    """The parse's signals, read from the trigger's verb frame (``_dependency_seating.verb_frame``): role (prepositional
    attachment included — the frame's roles are the parse's), coordination, aside and possessive. ``doc`` is the
    sentence parse (sentence-relative offsets); None (no parse at the site) adds nothing.

    (3) ``possessive`` (a ``poss`` dependent) votes for ``possessor_seat`` — the seat the predicate
    declares through ``formation.possessor_seat``, the same declaration the possessive/attributive fixed point
    reads — and casts nothing where the predicate declares none; no word list is read. The vote is SCOPED to the
    trigger: it counts only where the possessed word is a word of the cue ("<X>'s subsidiary"), the noun a cue word
    modifies ("<X>'s majority-owned unit") or a role holder of the cue's own verb frame; a possessor of any other word
    ("<X>'s chief leads a subsidiary of <Z>") casts nothing for this trigger. (4) A name inside another CANDIDATE's appositive or modifier clause (``appos`` / ``acl`` / ``relcl``)
    is an aside of that candidate; a name in apposition to a NON-candidate word is the name for that word and takes
    the word's role. (6) Each candidate's coordination group is its ``conj`` chain.

    ``to_parse(sentence offset) -> parse offset`` maps into a parse of the sentence with the pack's
    trailing decorations stripped (fix 2; identity when None). Fix 3, the NOUN frame: where the anchor's head is a
    noun, a candidate that is its complement (``appos`` of it, or it of the candidate; or the two the ``nsubj`` /
    ``attr`` of one copula, either way) casts ``anchor_complement``, and one that is the ``pobj`` of a ``prep`` the
    noun heads casts ``anchor_attachment``, each toward the seat ``anchor_seats`` declares (``either`` = both seats,
    nothing against); a conj member reads its chain's head. Verb anchors are unchanged. The anchor
    noun's ``poss`` child casts ``anchor_possessor`` the same way (``anchor_possessor_seat``).

    ``passive_seat`` - the seat a PASSIVE clause's subject speaks for (the caller passes
    ``subject`` on an undirected predicate and where ``seat_choice.passive_voice`` is ``keeps_seats``); None
    keeps the role table's reading (the passive subject is the object). Active frames are untouched."""
    if not doc:
        return
    from kgspin_core.execution._dependency_seating import verb_frame
    tp = to_parse if to_parse is not None else (lambda x: x)
    frame = verb_frame(doc, tp(cue_start - sent_start), tp(cue_end - sent_start))
    own_frame = frame.verb is not None      # the cue's own verb frame, not the verb that governs a noun cue
    if frame.verb is None:
        # A NOUN cue reads role from the verb that governs it - the existing role row, not a
        # new signal ("we <- face -> competition -> from -> competitors")
        frame = governing_frame(_head(doc, tp(cue_start - sent_start), tp(cue_end - sent_start),
                                           root_heads=False)) or frame
    role_of: Dict[int, Tuple[str, str]] = {}
    for seat, role in ((SUBJECT, frame.subject), (OBJECT, frame.object)):
        if role is None:
            continue
        for h in role.heads:
            role_of.setdefault(h.i, (seat, role.label))
    # Where a passive clause's subject is re-seated, the other side is the object of the
    # participle's own preposition ("X is compared to A", "X is built upon A"): it speaks for the other seat. Read
    # only in that case (a passive frame otherwise reads its subject alone, as before); the agent phrase is the
    # pack's `passive_agent`, never a `preposition`, so "X was acquired by Y" is untouched
    passive_other: Dict[int, str] = {}
    pdep = _pf().dep
    if (passive_seat in SEATS and frame.verb is not None and frame.object is not None
            and frame.object.label in pdep["passive_subject"]):
        for pr in frame.verb.children:
            if pr.dep_ in pdep["preposition"]:
                for po in pr.children:
                    if po.dep_ in pdep["prepositional_object"] and po.i not in role_of:
                        passive_other[po.i] = other(passive_seat)
    heads: Dict[str, Any] = {}
    for c in cands:
        if c.start >= 0:
            h = _head(doc, tp(c.start - sent_start), tp(c.end - sent_start))
            if h is not None:
                heads[c.key] = h
    owner: Dict[int, str] = {}
    for c in cands:
        if c.start < 0:
            continue
        a, b = tp(c.start - sent_start), tp(c.end - sent_start)
        for t in doc:
            if a <= t.idx < b:
                owner.setdefault(t.i, c.key)
    # what a possessor may possess to cast `possessive`: what the CUE is about - a word of the cue itself, the noun a
    # cue word modifies inside one noun phrase ("<X>'s majority-owned unit"), or a role holder of the cue's OWN verb
    # frame. A role holder of the verb that merely governs a noun cue ("<X>'s chief leads a subsidiary of <Z>") is not
    # what the cue names, so its possessor speaks for no seat of this trigger
    in_cue = {t.i for t in doc if tp(cue_start - sent_start) <= t.idx < tp(cue_end - sent_start)}
    possessed_ok = (in_cue | {t.head.i for t in doc if t.i in in_cue and t.dep_ in _pf().dep["name_part"]}
                    | ((set(role_of) | set(passive_other)) if own_frame else set()))
    seats_of = {k: v for k, v in (anchor_seats or {}).items() if v in (SUBJECT, OBJECT, EITHER)}
    anchor = (_head(doc, tp(cue_start - sent_start), tp(cue_end - sent_start), root_heads=False)
              if seats_of else None)
    if anchor is not None and not _is_noun(anchor):
        anchor = None
    dep = _pf().dep
    for c in cands:
        h = heads.get(c.key)
        if h is None:
            continue
        # coordination: a conj member inherits the role of the name it is joined to; the chain is one group
        node, hops = _conj_head(h)
        c.group = ("conj", node.i)      # the group's tag (a name of this code's, not a parser label)
        hit = role_of.get(h.i) or role_of.get(node.i)
        p_other = passive_other.get(h.i) or passive_other.get(node.i)
        # aside: the first appositive / modifier clause on the way up to the frame's verb
        up = node
        for _ in range(ASIDE_CLIMB_MAX_HOPS):
            if up.dep_ in dep["aside_seat_choice"] and up.head.i != up.i:
                attach = up.head
                other_key = owner.get(attach.i)
                if other_key is not None and other_key != c.key:
                    c.put(SUBJECT, "aside", -1.0)
                    c.put(OBJECT, "aside", -1.0)
                elif up.dep_ in dep["apposition"] and other_key is None and hit is None:
                    hit = role_of.get(attach.i)          # the name for a non-candidate word takes its role
                break
            if up.head.i == up.i or (frame.verb is not None and up.head.i == frame.verb.i):
                break
            up = up.head
        if hit is not None:
            seat, label = hit
            # A passive clause's subject (a label of the pack's `passive_subject` group)
            # speaks for `passive_seat` where the caller passes one; None keeps the role table's reading
            if passive_seat in SEATS and label in dep["passive_subject"]:
                role_seat = passive_seat
            elif passive_seat in SEATS and label in dep["passive_agent"]:
                # The passive subject re-seated, its by-agent is the OTHER side ("X is rivalled
                # by Y" on an undirected predicate); read from the pack's `passive_agent` group
                role_seat = other(passive_seat)
            else:
                role_seat = _role_seat(label, seat)
            c.both("role", role_seat)
            if hops:
                c.both("coordination", role_seat)
        elif p_other is not None:
            c.both("role", p_other)
            if hops:
                c.both("coordination", p_other)
        if possessor_seat in SEATS and node.dep_ in dep["possessor"] and node.head.i in possessed_ok:
            c.both("possessive", possessor_seat)
        if anchor is not None and node.i != anchor.i:
            for sig, hit_ in (("anchor_complement", _complement_of(node, anchor)),
                              ("anchor_attachment", _attachment_of(node, anchor)),
                              ("anchor_possessor", _possessor_of(node, anchor))):
                if hit_:
                    _cast(c, sig, seats_of.get(sig))
    cue_preposition_vote(cands, doc, heads, role_of, tp(cue_start - sent_start), tp(cue_end - sent_start))


def cue_preposition_vote(cands: Sequence[SeatCandidate], doc: Sequence[Any], heads: Mapping[str, Any],
                         role_of: Mapping[int, Tuple[str, str]], cue_a: int, cue_b: int) -> None:
    """The CUE'S OWN PREPOSITION votes, in any voice. Where the anchor's last token carries a label of the pack's
    ``preposition`` or ``passive_agent`` group and depends on a word of the cue that is not a noun (``upon`` in "built
    upon", ``by`` in "is controlled by"; a noun anchor's preposition is ``anchor_attachment``'s, toward its declared
    seat), that preposition's objects and their conj chains vote OBJECT, and the frame's other role holders - and the
    head noun a participle cue modifies (the pack's ``clausal_modifier``: "X, built upon Y, ...") - vote SUBJECT.

    One more vote in the `role` row (its weight is the bundle's `role` weight; no new setting): ADDED to the frame's
    own role reading and clamped, so where the two agree the row is unchanged, where they disagree it cancels to 0 and
    the other signals decide, and where the frame is silent the vote stands alone. A conj member also adds the vote to
    its `coordination` row, as the frame's role does. Labels only, read through the pack: no word list, no
    part-of-speech tag on the preposition ("upon" is tagged SCONJ, labelled prep; "off" in "spun off" is prt and
    nothing fires). Each candidate the vote reaches records it (``cue_preposition``)."""
    dep = _pf().dep
    in_cue = [t for t in doc if cue_a <= t.idx < cue_b]
    if not in_cue:
        return
    last = max(in_cue, key=lambda t: t.idx)
    group = ("preposition" if last.dep_ in dep["preposition"]
             else "passive_agent" if last.dep_ in dep["passive_agent"] else None)
    head = last.head
    if group is None or head.i == last.i or not any(t.i == head.i for t in in_cue) or _is_noun(head):
        return
    vote: Dict[int, str] = {}
    for po in last.children:
        if po.dep_ in dep["prepositional_object"]:
            vote[po.i] = OBJECT
    if not vote:
        return
    for i in role_of:
        vote.setdefault(i, SUBJECT)
    if head.dep_ in dep["clausal_modifier"] and head.head.i != head.i:
        vote.setdefault(head.head.i, SUBJECT)
    record = {"label": last.dep_, "group": group, "token": last.text}
    for c in cands:
        h = heads.get(c.key)
        if h is None:
            continue
        node, hops = _conj_head(h)
        seat = vote.get(h.i) or vote.get(node.i)
        if seat is None:
            continue
        c.add_both("role", seat)
        if hops:
            c.add_both("coordination", seat)
        c.cue_preposition = {"seat": seat, **record}


#: The climbs' caps, named. A conj chain is climbed to its head at most
#: :data:`CONJ_CLIMB_MAX_HOPS` links (a member further down groups under the node reached - today's reading; climbing to
#: the chain root would regroup lists of more than five names, a behaviour change); the aside walk looks at most
#: :data:`ASIDE_CLIMB_MAX_HOPS` heads up from that node before it stops. Both walks also stop at the root.
CONJ_CLIMB_MAX_HOPS = 4
ASIDE_CLIMB_MAX_HOPS = 8


def _conj_head(h: Any) -> Tuple[Any, int]:
    """The head of ``h``'s conj chain, climbed at most :data:`CONJ_CLIMB_MAX_HOPS` links, and the hops taken."""
    conj = _pf().dep["conjunct"]
    node, hops = h, 0
    while node.dep_ in conj and node.head.i != node.i and hops < CONJ_CLIMB_MAX_HOPS:
        node, hops = node.head, hops + 1
    return node, hops


def _cast(c: SeatCandidate, sig: str, seat: Optional[str]) -> None:
    """A structural vote toward a DECLARED seat: ``subject`` / ``object`` (+1 there, -1 the other), ``either`` (+1 on
    both, nothing against), ``none`` / undeclared (nothing)."""
    if seat == EITHER:
        c.put(SUBJECT, sig, 1.0)
        c.put(OBJECT, sig, 1.0)
    elif seat in SEATS:
        c.both(sig, seat)


#: The cap on the links a noun cue climbs to the verb that governs it (never a clause boundary);
#: the links themselves are the pack's (`dependency_roles.governor_climb`)
GOVERNOR_MAX_HOPS = 4


def governing_frame(anchor: Optional[Any]) -> Optional[Any]:
    """The frame of the verb governing a NOUN cue anchor: climb from the anchor through ``pobj`` / ``prep`` / ``dobj``
    links, at most :data:`GOVERNOR_MAX_HOPS`, stopping at the first VERB / AUX; that verb's frame (its nsubj /
    nsubjpass / dobj / agent, read by the verb-frame readers). None: the anchor is not a noun, or no verb is reached
    on those links (a clause boundary, the root, or the cap)."""
    if anchor is None or not _is_noun(anchor):
        return None
    from kgspin_core.execution._dependency_seating import Frame, _object_role, _subject_role
    pf = _pf()
    climb, verbal = pf.dep["governor_climb"], pf.dep["verb_tags"] | pf.dep["auxiliary_tags"]
    node = anchor
    for _ in range(GOVERNOR_MAX_HOPS):
        if node.dep_ not in climb or node.head.i == node.i:
            return None
        node = node.head
        if getattr(node, "pos_", "") in verbal:
            subject, empty = _subject_role(node)
            return Frame(verb=node, subject=subject, object=_object_role(node), subject_empty=empty)
    return None


def _complement_of(node: Any, anchor: Any) -> bool:
    """``node`` is the anchor noun's complement: an appositive of it (or it of ``node``), or the two stand as the
    subject and the ``attr`` complement of one copula, either way round (dependency labels only)."""
    dep = _pf().dep
    if node.dep_ in dep["apposition"] and node.head.i == anchor.i:
        return True
    if anchor.dep_ in dep["apposition"] and anchor.head.i == node.i:
        return True
    if node.head.i == anchor.head.i and node.head.i != node.i and anchor.head.i != anchor.i:
        labels = {node.dep_, anchor.dep_}
        return bool(labels & dep["copula_complement"]) and bool(labels & dep["subject"])
    return False


def _possessor_of(node: Any, anchor: Any) -> bool:
    """``node`` is the possessor of the anchor noun — its spaCy ``poss`` child ("X's acquisition")."""
    return node.dep_ in _pf().dep["possessor"] and node.head.i == anchor.i and node.head.i != node.i


def _attachment_of(node: Any, anchor: Any) -> bool:
    """``node`` is the object of a preposition the anchor noun heads ("subsidiary of Y")."""
    dep = _pf().dep
    return (node.dep_ in dep["prepositional_object"] and node.head.dep_ in dep["preposition"]
            and node.head.head.i == anchor.i)


def apply_list_groups(cands: Sequence[SeatCandidate], lists: Iterable[Tuple[Any, Sequence[Tuple[int, int]]]]) -> None:
    """The list detector's list is the coordination group, first; the conj chain stands only
    where no list holds the candidate. ``lists``: ``(list_id, [(start, end) member spans, document offsets])``; a
    candidate whose occurrence lies inside a member span joins that list's group."""
    for lid, spans in lists:
        for c in cands:
            if c.start < 0:
                continue
            if any(a <= c.start and c.end <= b for a, b in spans):
                c.group = ("list", lid)


#: the signals that ORIENT a pair (say which seat a candidate takes); the others (type, self_reference, …) do not
ORIENTING = ("role", "position", "coordination")


def orient_by_type(cands: Sequence[SeatCandidate]) -> None:
    """A candidate the seat types admit to ONE seat only is not oriented by grammar or position: there the types
    already say where it sits, and a predicate's direction need not follow the voice ("<company> is advised by
    <person>" seats the company as subject of `bound_leader`). For such a candidate the orienting signals become
    salience for its own seat (their magnitude, never a vote against it) and are dropped for the seat it cannot
    take. A candidate admitted to both seats keeps them as they are: there they decide the orientation."""
    for c in cands:
        ts = c.raw[SUBJECT].get("type", 0.0)
        to = c.raw[OBJECT].get("type", 0.0)
        if (ts > 0) == (to > 0):
            continue
        own, lost = (SUBJECT, OBJECT) if ts > 0 else (OBJECT, SUBJECT)
        for sig in ORIENTING:
            vals = [abs(v) for v in (c.raw[own].get(sig), c.raw[lost].get(sig)) if v is not None]
            c.raw[lost].pop(sig, None)
            if vals:
                c.raw[own][sig] = max(vals)


def mark_detected_list_members(cands: Sequence[SeatCandidate], seat: str = LIST_MEMBER_SEAT_DEFAULT) -> None:
    """The trigger-site extension of the list-unit rule. A candidate inside a list the
    detector found (its group is a ``("list", …)`` group, :func:`apply_list_groups`) casts ``list_member`` toward the
    object seat — the same signal and weight row as at the list unit. A subject-side list is outweighed by its members'
    role; an undirected predicate's members are co-fillers.

    Precedence: a member that already carries a NOUN-FRAME vote (:data:`ANCHOR_FRAME_SIGNALS`, cast
    toward the seat the relationship declares) has its grammatical reason; the list vote is the structural default
    and applies only where the frame is silent — frame present, no list re-vote.

    The vote speaks for the predicate's declared ``list_member_seat`` (``seat``; the default
    is the object seat)."""
    for c in cands:
        if isinstance(c.group, tuple) and c.group and c.group[0] == "list":
            if any(c.raw[s].get(sig) for s in SEATS for sig in ANCHOR_FRAME_SIGNALS):
                continue
            _cast(c, "list_member", seat)


def mark_list_members(cands: Sequence[SeatCandidate], member_keys: Iterable[str],
                      seat: str = LIST_MEMBER_SEAT_DEFAULT) -> None:
    """The unit's members speak for the declared ``list_member_seat`` (``seat``; the default, the object seat),
    and the list is ONE coordination group."""
    keys = set(member_keys)
    for c in cands:
        if c.key in keys:
            _cast(c, "list_member", seat)
            c.group = ("list", 0)
