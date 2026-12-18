"""``InMemoryCandidateStore``: a reference candidate source held in Python dictionaries.

A level 2 :class:`~kgspin_interface.candidate_source.CandidateStore`: it searches its masters by
name, keeps what master growth writes (new masters, grown aliases, held rows, maker
observations) in a hash-chained log, and answers the holding-list counts. It exists to show
the protocol working end to end and to run the growth step without a database.

**A reference, not a production store.** Nothing is persisted (everything is gone when the
object is), there is no index and no size claim: every lookup scans every master. Use it in
tests, examples and small folders; plug a real source in behind the same protocol for anything
else. One check a real store needs too: ``apply`` takes the state the output was decided
against (``expected_state``) and refuses the output, changing nothing, when the store has moved
on since (compare and set), so two writers can never both apply against one state.

Search: the ``\\w+`` tokens of each name in the engine's comparison form
(:func:`~kgspin_interface.master_binding.raw_name_of`). A master is a hit when one of its names
shares a token with the query; ``search_score_ppm`` is the best token overlap (10^6 x shared //
all) over its names and ``search_hits`` the number of its names that share a token. The hits
are put in the one candidate order and cut at ``search_limit``, every tie at the cut kept; the
masters whose name equals the query, and the master whose id is the query's grown id, are
always added, however they score. More than the interface's ceiling is refused
(``candidate_overflow``), never cut. An optional scripted source score (``source_scores``:
query name -> master id -> raw score on ``score_scale``) stands in for an outside service's own
ranking; each candidate then carries the raw score as decimal text and its ppm.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from kgspin_interface.candidate_source import CandidateSourceInfo
from kgspin_interface.hashing import sha256_hex
from kgspin_interface.master_binding import raw_name_of
from kgspin_interface.master_growth import (
    ALIAS_GROW_OP,
    GROWN_AUTHORITY,
    HELD_OP,
    MASTER_CREATE_OP,
    PPM,
    GrowthCandidate,
    GrowthOutput,
    GrowthRefused,
    HeldEvidence,
    HeldRow,
    MakerCount,
    MasterStateRef,
    ScoreScale,
    candidate_order_key,
    decimal_text,
    grown_master_id,
    rank_candidates,
    source_score_ppm,
)

__all__ = ["DEFAULT_SEARCH_LIMIT", "InMemoryCandidateStore", "ReferenceMaster"]

#: How many search hits a lookup keeps before the exact-name masters are added (ties at the
#: cut are kept whole). A reference value, not a tuned one.
DEFAULT_SEARCH_LIMIT = 32

_TOKEN = re.compile(r"\w+")


def _tokens(name: str) -> frozenset:
    return frozenset(_TOKEN.findall(raw_name_of(name)))


def _field(master: Any, name: str, default: Any = None) -> Any:
    if isinstance(master, Mapping):
        return master.get(name, default)
    return getattr(master, name, default)


class ReferenceMaster:
    """One master the store starts with: id, canonical name, type, family, aliases, makers."""

    __slots__ = ("aliases", "canonical_name", "entity_type", "makers", "master_id",
                 "type_family")

    def __init__(self, *, master_id: str, canonical_name: str, entity_type: str,
                 type_family: str, aliases: Sequence[str] = (),
                 makers: Sequence[str] = ()) -> None:
        self.master_id, self.canonical_name = master_id, canonical_name
        self.entity_type, self.type_family = entity_type, type_family
        self.aliases, self.makers = tuple(aliases), tuple(makers)

    def __repr__(self) -> str:
        return f"ReferenceMaster({self.master_id!r}, {self.canonical_name!r})"


class InMemoryCandidateStore:
    """The reference level 2 candidate source (see the module docstring).

    ``masters``: the base snapshot's masters (:class:`ReferenceMaster`, or any object or
    mapping with ``master_id``, ``canonical_name``, ``entity_type``, ``type_family`` and optional
    ``aliases`` and ``makers``). ``snapshot_id``: the base snapshot's id (64 hex)."""

    capability = "lookup_and_store"

    def __init__(self, masters: Iterable[Any], *, snapshot_id: str,
                 name: str = "in-memory-reference", version: Optional[str] = None,
                 score_scale: Optional[ScoreScale] = None,
                 source_scores: Optional[Mapping[str, Mapping[str, float]]] = None,
                 search_limit: int = DEFAULT_SEARCH_LIMIT) -> None:
        if search_limit < 1:
            raise ValueError("search_limit must be at least 1")
        self.name, self.version, self.snapshot_id = name, version, snapshot_id
        self.score_scale = score_scale
        self.source_scores = {q: dict(v) for q, v in (source_scores or {}).items()}
        self.search_limit = search_limit
        self._rows: Dict[str, Dict[str, Any]] = {}
        for m in masters:
            master_id = str(_field(m, "master_id"))
            if master_id in self._rows:
                raise ValueError(f"master {master_id!r} is given twice")
            self._rows[master_id] = {
                "canonical_name": str(_field(m, "canonical_name")),
                "aliases": tuple(sorted(set(_field(m, "aliases", ()) or ()))),
                "grown_aliases": set(), "entity_type": str(_field(m, "entity_type")),
                "type_family": str(_field(m, "type_family")), "origin": "snapshot",
                "makers": set(_field(m, "makers", ()) or ())}
        self._log: List[Dict[str, Any]] = []
        self._held: List[HeldRow] = []

    # -- level 1 --------------------------------------------------------------------------

    def describe(self) -> CandidateSourceInfo:
        return CandidateSourceInfo(name=self.name, capability=self.capability,
                                   version=self.version, score_scale=self.score_scale)

    def lookup(self, name: str, entity_type: str, type_family: str, *,  # noqa: ARG002  # protocol-conformance
               doc_id: str) -> Tuple[GrowthCandidate, ...]:  # noqa: ARG002  # protocol-conformance
        query, raw = _tokens(name), raw_name_of(name)
        would_be = grown_master_id(GROWN_AUTHORITY, type_family, name)
        scripted = self.source_scores.get(name, {})
        hits: List[GrowthCandidate] = []
        exact: List[GrowthCandidate] = []
        for master_id in sorted(self._rows):
            row = self._rows[master_id]
            if row["type_family"] != type_family:
                continue
            names = (row["canonical_name"], *row["aliases"], *sorted(row["grown_aliases"]))
            shared = [len(query & _tokens(n)) for n in names]
            is_exact = master_id == would_be or any(raw_name_of(n) == raw for n in names)
            if not is_exact and not any(shared):
                continue
            score = max(PPM * k // len(query | _tokens(n)) if query | _tokens(n) else 0
                        for k, n in zip(shared, names))
            source = scripted.get(master_id)
            candidate = GrowthCandidate(
                master_id=master_id, canonical_name=row["canonical_name"],
                aliases=row["aliases"], grown_aliases=tuple(sorted(row["grown_aliases"])),
                entity_type=row["entity_type"], type_family=row["type_family"],
                origin=row["origin"], search_rank=1, search_score_ppm=score,
                search_hits=sum(1 for k in shared if k), makers=tuple(sorted(row["makers"])),
                source_score=None if source is None else decimal_text(source),
                source_score_ppm=None if source is None
                else source_score_ppm(source, self.score_scale))
            (exact if is_exact else hits).append(candidate)
        hits.sort(key=candidate_order_key)
        kept = hits[:self.search_limit]
        if len(hits) > self.search_limit:
            edge = candidate_order_key(kept[-1])[:2]
            kept += [c for c in hits[self.search_limit:] if candidate_order_key(c)[:2] == edge]
        return rank_candidates([*kept, *exact])

    # -- level 2 --------------------------------------------------------------------------

    def state(self) -> MasterStateRef:
        return MasterStateRef(snapshot_id=self.snapshot_id, growth_log_position=len(self._log),
                              growth_log_head=self._log[-1]["line_sha256"] if self._log else None)

    def held(self, would_be_id: str, *, doc_id: str) -> Optional[HeldEvidence]:
        rows = [h for h in self._held if h.would_be_id == would_be_id and h.doc_id != doc_id]
        if not rows:
            return None
        makers = sorted({m for h in rows for m in h.makers})
        return HeldEvidence(
            would_be_id=would_be_id, documents=len({h.doc_id for h in rows}),
            genres=tuple(sorted({h.genre for h in rows})),
            maker_documents=tuple(
                MakerCount(maker_id=m, documents=len({h.doc_id for h in rows if m in h.makers}))
                for m in makers))

    def apply(self, output: GrowthOutput, *,
              expected_state: Optional[MasterStateRef] = None) -> None:
        """Apply one call's output (see the protocol). ``expected_state``: the state the output
        was decided against; when given and not the current state, the output is refused and
        nothing changes (compare and set)."""
        if not isinstance(output, GrowthOutput):
            raise GrowthRefused("growth_refused", "apply takes a GrowthOutput")
        if expected_state is not None and expected_state != self.state():
            raise GrowthRefused("growth_refused", f"the output was decided against "
                                f"{expected_state!r}; the store is now at {self.state()!r}")
        rows, log, held = copy.deepcopy(self._rows), list(self._log), list(self._held)
        for op, item in output.log_ops():
            if op == MASTER_CREATE_OP:
                if item.master_id in rows:
                    raise GrowthRefused("growth_refused", f"master.create of {item.master_id!r}, "
                                        "which the store already holds")
                rows[item.master_id] = {
                    "canonical_name": item.name, "aliases": (), "grown_aliases": set(),
                    "entity_type": item.entity_type, "type_family": item.type_family,
                    "origin": "grown", "makers": set(item.makers)}
            elif op == HELD_OP:
                held.append(item)
            else:
                row = rows.get(item.master_id)
                if row is None:
                    raise GrowthRefused("growth_refused", f"{op} for {item.master_id!r}, which "
                                        "the store does not hold")
                if op == ALIAS_GROW_OP and item.type_family != row["type_family"]:
                    raise GrowthRefused("growth_refused", f"alias.grow of family "
                                        f"{item.type_family!r} onto {item.master_id!r}, of "
                                        f"family {row['type_family']!r}")
                if op == ALIAS_GROW_OP and item.name not in (row["canonical_name"],
                                                             *row["aliases"]):
                    row["grown_aliases"].add(item.name)
                row["makers"] |= set(item.makers)
            line = {"op": op, "position": len(log) + 1,
                    "prev_head": log[-1]["line_sha256"] if log else None,
                    "payload": item.model_dump(mode="json")}
            log.append({**line, "line_sha256": sha256_hex(line)})
        self._rows, self._log, self._held = rows, log, held

    # -- read-only views (for reports; not part of the protocol) -------------------------------

    def log_lines(self) -> List[Dict[str, Any]]:
        """The growth log, oldest first (copies)."""
        return copy.deepcopy(self._log)

    def masters(self) -> List[Dict[str, Any]]:
        """Every master the store holds, sorted by id: base masters with what growth added to
        them, and grown masters."""
        return [{"master_id": mid, "canonical_name": row["canonical_name"],
                 "aliases": list(row["aliases"]), "grown_aliases": sorted(row["grown_aliases"]),
                 "entity_type": row["entity_type"], "type_family": row["type_family"],
                 "origin": row["origin"], "makers": sorted(row["makers"])}
                for mid, row in sorted(self._rows.items())]
