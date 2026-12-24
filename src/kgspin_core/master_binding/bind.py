"""``bind_master`` — bind an extract's admitted entities to master records (post-extract).

ONE pure function with three callers:
the persist/load stage, the rebind tool and the migration bind phase B0. It is in no
flow, adds no step, never retypes and never reads prose: it reads the extract output (the
kg-dict shape plus the §1.4 export fields) and the master-binding service, and nothing
else. The same inputs give the same bytes.

It decides growth for the types a growth plan grows (``growth=``, see
:mod:`kgspin_core.master_binding.grow`): after the ladder, each due entity is bound to an
existing master, bound as a variant, given a new master's id by the interface's grown-id
rule, held, or left unbound. It never writes a master: the decisions and the output block
are returned for a candidate source to store. Without a growth plan every byte is as before.

THE DECISION, per admitted entity (§1.2):

1. **Rung (i), identity keys** — the run's protagonist identity, a structured-field key
   whose master the entity names, or a text identifier match recorded adjacent to one
   of its mentions. Rung (i) evidence proves coverage, so it overrides every
   out-of-coverage condition. A key kind that requires a qualifier is never accepted
   bare.
2. **Coverage** — the type's authorities and its declared conditions, in order. A
   candidate meeting a condition is never matched against masters
   (``unmastered:out_of_coverage``); a route condition narrows the authorities instead.
3. **Rung (ii), exact alias** (identity-kind aliases never), after the engine's
   ``_normalize``; short / corroboration-kind aliases need another mention of the
   document to name the master by a full alias or one of its locations.
4. **Rung (iii), normalized name** — both sides peeled of the SAFE suffix tier only.
5. Otherwise ``unmastered:no_match``.
6. Under a growth plan, the growth step decides the due entities (``grow.py``).

A rung that names more than one master is ``ambiguous``: a ``tie`` when one surface
named several, a ``cannot_link`` when two surfaces of one entity named different masters
(the in-document veto). Every non-bound entity takes a provisional key
(type, raw name, discriminator) — flagged parent, then declared attribute, then the
source document — and its id is :func:`kgspin_interface.master_binding.provisional_id`.

Entities of one document that end on one id become ONE entity (mentions unioned), and
edges are re-pointed and deduped by ``relation_direction.edge_key``. Nothing else in the document
changes: only entity ids, the bound entity's display fields, and edge endpoint ids.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import (Any, Callable, Dict, FrozenSet, Iterable, List, Mapping, Optional, Sequence,
                    Set, Tuple)

from kgspin_interface.master_binding import (
    AMBIGUOUS,
    BOUND,
    MASTER_BINDING_MECHANISM,
    MASTER_BINDING_STAGE,
    NO_MATCH,
    OUT_OF_COVERAGE,
    BindingCandidate,
    BindingEvidence,
    MasterBinding,
    Mention,
    ProvisionalKey,
    binding_state_summary,
    compound_key,
    master_binding_link_decision,
    provisional_id,
    raw_name_of,
)

from kgspin_core.master_binding.service import (
    HIERARCHY_CHILD_SEAT,
    RECORDED,
    TOKEN_ROUTE,
    TRAILING_TOKEN,
    MasterBindingService,
    MasterBindingUnavailable,
    needs_corroboration,
    punct_token,
    trailing_token,
)

__all__ = ["BIND_RULE_VERSION", "BindResult", "bind_master", "INPUT_TIERS"]

#: The binding rule's own version; the consumer folds it into its master-binding version.
BIND_RULE_VERSION = "bind-master-v1"

#: Where a bind input came from (§4.1). ``store_rows`` cannot recover per-document spellings.
INPUT_TIERS = ("extract", "kg_json", "store_rows")

#: the rules, in the order a merged entity's representative is chosen: the curated rungs, then
#: the growth step's two rules of its own
_RUNGS = ("identity_key", "exact_alias", "normalized_name", "fuzzy_alias", "grown_entity")
_EXPORT_FIELDS = ("structured_fields", "identifier_matches", "declared_attributes")
#: what a binding decision reads, named as service fields (the payload's ``reads``)
_SERVICE_READS = ("master_binding.policy_version", "master_binding.coverage_version",
                  "master_binding.snapshot_version")


@dataclass(frozen=True)
class BindResult:
    """What one ``bind_master`` call returns. Every field is plain JSON data."""

    #: the bound document: the input with entity ids / display fields and edge
    #: endpoint ids rewritten, entities ending on one id merged
    document: Dict[str, Any]
    #: old entity id -> new id (identity entries included, so the map is total)
    id_map: Dict[str, str]
    #: one ``master_binding`` event per admitted (pre-merge) entity, in input order
    decisions: List[Dict[str, Any]]
    #: counts for the gates (§6.1)
    summary: Dict[str, Any] = field(default_factory=dict)
    #: Suppression records -- the edges the re-pointing
    #: collapsed, one item each, in the ledger's ``suppression_record`` shape
    #: (``algebra.ledger.SuppressionRecord.to_ledger``). ADDITIVE and OUTSIDE ``as_dict``:
    #: ``summary`` keeps every key and value it had (``edges_deduped`` is still the count)
    #: and ``as_dict`` keeps its four pinned keys; the binder program
    #: (``python -m kgspin_core.master_binding``) writes the records beside them.
    suppression_records: List[Dict[str, Any]] = field(default_factory=list)
    #: the growth step's outcome (``grow.GrowthOutcome``) when a growth plan was given, else
    #: ``None``. OUTSIDE ``as_dict``, like the suppression records.
    growth: Optional[Any] = None

    def as_dict(self) -> Dict[str, Any]:
        return {"document": self.document, "id_map": self.id_map,
                "decisions": self.decisions, "summary": self.summary}


# ---------------------------------------------------------------------- input reading


def _endpoint_id(endpoint: Any) -> str:
    if isinstance(endpoint, Mapping):
        return str(endpoint.get("id") or "")
    return "" if endpoint is None else str(endpoint)


def _set_endpoint_id(rel: Dict[str, Any], side: str, new: str) -> None:
    if isinstance(rel.get(side), Mapping):
        rel[side] = {**rel[side], "id": new}
    else:
        rel[side] = new


def _mentions_of(entity: Mapping[str, Any]) -> Tuple[List[Mention], bool]:
    """The entity's mentions, and whether they came from the extract (True) or were
    reconstructed from its one surface / span (a legacy record)."""
    raw = entity.get("mentions")
    if raw:
        out = []
        for m in raw:
            m = m if isinstance(m, Mapping) else {"surface": str(m)}
            if not str(m.get("surface") or "").strip():
                continue
            out.append(Mention(surface=str(m["surface"]),
                               char_start=m.get("char_start"), char_end=m.get("char_end")))
        return out, True
    text = str(entity.get("text") or "")
    span = (entity.get("evidence") or {}).get("span") if isinstance(
        entity.get("evidence"), Mapping) else None
    if text.strip():
        if span and len(span) == 2 and all(isinstance(x, int) for x in span) \
                and 0 <= span[0] <= span[1]:
            return [Mention(surface=text, char_start=span[0], char_end=span[1])], False
        return [Mention(surface=text)], False
    return [], False


@dataclass
class _Entity:
    index: int
    old_id: str
    #: the id the binder keys this entity by: its id when that is present and unique in the
    #: document, else ``@<position>`` (an id-less or duplicated id cannot be re-pointed to)
    key: str
    entity_type: str
    text: str
    mentions: List[Mention]
    mentions_recorded: bool
    protagonist_identity: str
    attributes: Dict[str, str]


@dataclass
class _Decision:
    state: str
    master_id: Optional[str] = None
    rule: Optional[str] = None
    evidence: List[BindingEvidence] = field(default_factory=list)
    candidates: List[BindingCandidate] = field(default_factory=list)
    condition: Optional[str] = None
    reason: str = ""
    ambiguous_kind: Optional[str] = None


# ---------------------------------------------------------------------- the ladder


class _Binder:
    def __init__(self, doc: Mapping[str, Any], svc: MasterBindingService,
                 undirected: Iterable[str]) -> None:
        from kgspin_core.flow.spine_bindings import _normalize

        self.norm = _normalize
        self.doc = doc
        self.svc = svc
        self.ix = svc.index
        self.undirected = frozenset(str(p) for p in undirected)
        self.doc_id = str(doc.get("doc_id") or doc.get("source_document") or "")
        self.tier = str(doc.get("input_tier") or "extract")
        if self.tier not in INPUT_TIERS:
            raise ValueError(f"input_tier {self.tier!r} is not one of {INPUT_TIERS}")
        self.entities: List[_Entity] = []
        attrs_by_entity: Dict[str, Dict[str, str]] = {}
        for a in doc.get("declared_attributes") or ():
            attrs_by_entity.setdefault(str(a.get("entity_id")), {})[str(a.get("name"))] = \
                str(a.get("value"))
        for i, e in enumerate(doc.get("entities") or ()):
            ms, recorded = _mentions_of(e)
            prot = e.get("protagonist") if isinstance(e.get("protagonist"), Mapping) else {}
            self.entities.append(_Entity(
                index=i, old_id=str(e.get("id") or ""), key="", entity_type=str(e.get("entity_type") or ""),
                text=str(e.get("text") or ""), mentions=ms, mentions_recorded=recorded,
                protagonist_identity=str((prot or {}).get("identity") or ""),
                attributes=attrs_by_entity.get(str(e.get("id") or ""), {})))
        seen_ids = Counter(e.old_id for e in self.entities)
        for e in self.entities:
            e.key = e.old_id if e.old_id and seen_ids[e.old_id] == 1 else f"@{e.index}"
        self.keyless = sum(1 for e in self.entities if e.key != e.old_id)
        self.absent: List[str] = sorted(
            [f for f in _EXPORT_FIELDS if f not in doc]
            + (["mentions"] if self.entities and not any(
                e.mentions_recorded for e in self.entities) else [])
            + (["raw_name_per_doc"] if self.tier == "store_rows" else []))
        # every normalized surface the document's extract names (rung (ii) corroboration)
        self.doc_forms: Set[str] = set()
        for e in self.entities:
            for s in {e.text, *(m.surface for m in e.mentions)}:
                n = self.norm(s)
                if n:
                    self.doc_forms.add(n)
        self.rels = [r for r in doc.get("relationships") or () if isinstance(r, Mapping)]
        #: child id -> [(predicate, parent id, the edge's declared hierarchy-evidence kinds)]
        self.child_of: Dict[str, List[Tuple[str, str, FrozenSet[str]]]] = {}
        for r in self.rels:
            pred = str(r.get("predicate") or "")
            seat = svc.hierarchy.get(pred)
            if not seat:
                continue
            s, o = _endpoint_id(r.get("subject")), _endpoint_id(r.get("object"))
            parent, child = (s, o) if seat == "subject" else (o, s)
            if parent and child and parent != child:
                ev = frozenset(str(x) for x in r.get("hierarchy_evidence") or ())
                self.child_of.setdefault(child, []).append((pred, parent, ev))
        self.uncorroborated_hierarchy = 0
        self.bare_refusals = 0
        self.matches_by_entity = self._pair_identifier_matches()

    # -- rung (i) ---------------------------------------------------------------

    def _pair_identifier_matches(self) -> Dict[int, List[Tuple[Mapping[str, Any], Mention]]]:
        """Each recorded identifier match goes to the ONE nearest mention within the
        declared gap (ties: the mention before the match). Offsets only; no text.

        Mentions are sorted once by end and by start, and each match looks up its two
        neighbourhoods by bisection (no rescan of every mention per match).
        """
        import bisect

        out: Dict[int, List[Tuple[Mapping[str, Any], Mention]]] = {}
        gap = self.svc.adjacency_max_gap
        placed = [(men.char_start, men.char_end, e.index, men) for e in self.entities
                  for men in e.mentions if men.char_start is not None
                  and men.char_end is not None]
        by_end = sorted(placed, key=lambda x: (x[1], x[2], x[0]))
        ends = [x[1] for x in by_end]
        by_start = sorted(placed, key=lambda x: (x[0], x[2], x[1]))
        starts = [x[0] for x in by_start]
        for m in self.doc.get("identifier_matches") or ():
            try:
                ms, me = int(m["char_start"]), int(m["char_end"])
            except (KeyError, TypeError, ValueError):
                continue
            best: Optional[Tuple[int, int, int, Mention]] = None
            # mentions ending in [ms - gap, ms]: the match follows them
            for _s, end, ix, men in by_end[bisect.bisect_left(ends, ms - gap):
                                            bisect.bisect_right(ends, ms)]:
                cand = (ms - end, 0, ix, men)
                if best is None or cand[:3] < best[:3]:
                    best = cand
            # mentions starting in [me, me + gap]: the match precedes them
            for start, _e, ix, men in by_start[bisect.bisect_left(starts, me):
                                               bisect.bisect_right(starts, me + gap)]:
                cand = (start - me, 1, ix, men)
                if best is None or cand[:3] < best[:3]:
                    best = cand
            if best is not None:
                out.setdefault(best[2], []).append((m, best[3]))
        return out

    def _authority_of(self, master_id: str) -> Optional[str]:
        rec = self.svc.by_id(master_id)
        return rec.authority if rec is not None else None

    def _names_master(self, e: _Entity, master_id: str) -> bool:
        """Does the entity's own surface name this master (any non-identity alias, or the
        peeled name)? How a document-level structured key finds its entity."""
        for s in {e.text, *(x.surface for x in e.mentions)}:
            n = self.norm(s)
            if not n:
                continue
            if any(mid == master_id for mid, _k, _s in self.ix.exact.get(n, ())):
                return True
            if any(mid == master_id for mid, _s in self.ix.peeled.get(self.svc.peel(n), ())):
                return True
        return False

    def rung_identity(self, e: _Entity) -> Dict[str, List[BindingEvidence]]:
        found: Dict[str, List[BindingEvidence]] = {}

        def hit(mid: str, ev: BindingEvidence) -> None:
            found.setdefault(mid, []).append(ev)

        filer = self.svc.by_id(e.protagonist_identity) if e.protagonist_identity else None
        if filer is not None:
            hit(filer.master_id, BindingEvidence(key_kind=filer.authority,
                                                 value=filer.local_id, source="protagonist"))
        for fname, value in sorted((self.doc.get("structured_fields") or {}).items()):
            kind = self.svc.structured_fields.get(str(fname))
            if not kind or not str(value).strip():
                continue
            for mid in self.ix.identity.get((kind, self.svc.identity_value(kind, value)), ()):
                if e.protagonist_identity == mid or self._names_master(e, mid):
                    hit(mid, BindingEvidence(key_kind=kind, value=str(value),
                                             source="structured_field"))
        for m, men in self.matches_by_entity.get(e.index, ()):
            kind = str(m.get("key_kind") or "")
            if kind not in self.svc.identity_kinds:
                continue
            requires_q = self.svc.identity_kinds[kind][0]
            if requires_q and not str(m.get("qualifier") or "").strip():
                self.bare_refusals += 1
                continue
            for mid in self.ix.identity.get((kind, self.svc.identity_value(kind, m["value"])), ()):
                hit(mid, BindingEvidence(key_kind=kind, value=str(m["value"]), source="text",
                                         mention=men))
        return found

    # -- coverage ---------------------------------------------------------------

    def coverage(self, e: _Entity) -> Tuple[Optional[str], Tuple[str, ...], Optional[str]]:
        """``(out-of-coverage condition id, authorities to consult, route condition id)``."""
        cov = self.svc.coverage_of(e.entity_type)
        if not cov.authorities:
            return self.svc.uncovered_condition, (), None
        surfaces = {e.text, *(m.surface for m in e.mentions)}
        for c in cov.conditions:
            if c.kind == TRAILING_TOKEN:
                if any(trailing_token(s) in c.tokens for s in surfaces):
                    return c.id, (), None
            elif c.kind == HIERARCHY_CHILD_SEAT:
                edges = [(p, ev) for p, _parent, ev in self.child_of.get(e.key, ())
                         if not c.predicates or p in c.predicates]
                held = [p for p, ev in edges if not c.requires_evidence
                        or ev & c.requires_evidence]
                # an edge the declaration does not accept is never trusted to demote an
                # entity; it is counted, so the gate sees how often extracts emit one
                self.uncorroborated_hierarchy += len(edges) - len(held)
                if held:
                    return c.id, (), None
            elif c.kind == TOKEN_ROUTE:
                if any(punct_token(t) in c.tokens for s in surfaces for t in s.split()):
                    return None, c.to_authorities, c.id
        return None, cov.authorities, None

    # -- rungs (ii) and (iii) ---------------------------------------------------

    def _decide(self, rule: str, per_surface: Dict[str, Dict[str, str]]) -> Optional[_Decision]:
        masters = sorted({mid for hits in per_surface.values() for mid in hits})
        if not masters:
            return None
        if len(masters) == 1:
            mid = masters[0]
            ev = [BindingEvidence(key_kind=hits[mid], value=s,
                                  source="alias" if rule == "exact_alias" else "normalized")
                  for s, hits in sorted(per_surface.items()) if mid in hits]
            return _Decision(state=BOUND, master_id=mid, rule=rule, evidence=ev,
                             reason=f"{rule}: one master named by {len(ev)} surface(s)")
        tie = any(len(h) > 1 for h in per_surface.values())
        cands = sorted({(mid, s) for s, h in per_surface.items() for mid in h})
        return _Decision(
            state=AMBIGUOUS, ambiguous_kind="tie" if tie else "cannot_link",
            candidates=[BindingCandidate(master_id=mid, rule=rule, key=s) for mid, s in cands],
            reason=(f"{rule}: {len(masters)} masters survived "
                    + ("(one surface names several: tie)" if tie else
                       "(surfaces of one entity name different masters: cannot-link veto)")))

    def rung_alias(self, e: _Entity, authorities: Sequence[str]) -> Optional[_Decision]:
        allowed = set(authorities)
        per: Dict[str, Dict[str, str]] = {}
        for s in sorted({e.text, *(m.surface for m in e.mentions)}):
            n = self.norm(s)
            for mid, kind, _alias in self.ix.exact.get(n, ()) if n else ():
                m = self.svc.by_id(mid)
                if m is None or m.authority not in allowed:
                    continue
                if needs_corroboration(self.svc, kind, n) and not (
                        (self.ix.corroborators.get(mid, frozenset()) - {n}) & self.doc_forms):
                    continue
                per.setdefault(s, {})[mid] = kind
        return self._decide("exact_alias", per)

    def rung_name(self, e: _Entity, authorities: Sequence[str]) -> Optional[_Decision]:
        allowed = set(authorities)
        per: Dict[str, Dict[str, str]] = {}
        for s in sorted({e.text, *(m.surface for m in e.mentions)}):
            n = self.norm(s)
            p = self.svc.peel(n) if n else ""
            for mid, _src in self.ix.peeled.get(p, ()) if p else ():
                m = self.svc.by_id(mid)
                if m is not None and m.authority in allowed:
                    per.setdefault(s, {})[mid] = "normalized"
        return self._decide("normalized_name", per)

    def decide(self, e: _Entity) -> _Decision:
        cov = self.svc.coverage_of(e.entity_type)
        cond, authorities, route = self.coverage(e)
        if not cov.authorities:
            # A type no authority covers is never mastered. Rung (i) overrides a
            # covered type's out-of-coverage CONDITIONS (a filer's legal
            # form); it never binds an uncovered type to a master of another type
            return _Decision(state=OUT_OF_COVERAGE, condition=cond,
                             reason=f"coverage condition {cond} matched: type "
                                    f"{e.entity_type!r} declares no authority; no master "
                                    f"consulted")
        # ... and rung (i) names only masters of an authority this type declares
        ident = {mid: ev for mid, ev in self.rung_identity(e).items()
                 if self._authority_of(mid) in cov.authorities}
        if ident:
            masters = sorted(ident)
            if len(masters) == 1:
                mid = masters[0]
                override = f"; overrides coverage condition {cond}" if cond else ""
                return _Decision(state=BOUND, master_id=mid, rule="identity_key",
                                 evidence=ident[mid],
                                 reason=f"identity_key: {len(ident[mid])} key(s) name one "
                                        f"master{override}")
            return _Decision(
                state=AMBIGUOUS, ambiguous_kind="tie",
                candidates=[BindingCandidate(master_id=mid, rule="identity_key",
                                             key=ev.value) for mid in masters
                            for ev in ident[mid][:1]],
                reason=f"identity_key: {len(masters)} masters named by identity keys")
        if cond is not None:
            return _Decision(state=OUT_OF_COVERAGE, condition=cond,
                             reason=f"coverage condition {cond} matched; no master consulted")
        for rung in (self.rung_alias, self.rung_name):
            d = rung(e, authorities)
            if d is not None:
                if route:
                    d.reason += f" (routed by {route} to {list(authorities)})"
                return d
        under = f" under {list(authorities)}" + (f" (routed by {route})" if route else "")
        return _Decision(state=NO_MATCH,
                         reason=f"no rung matched{under}; snapshot {self.svc.snapshot_version}")


# ---------------------------------------------------------------------- provisional keys


def _discriminator(b: _Binder, e: _Entity, key_of: Callable[[str, Set[str]], str],
                   visiting: Set[str]) -> Tuple[str, str, str]:
    """``(rule, discriminator, note)`` for a non-bound entity (§1.2 item 7)."""
    parents = b.child_of.get(e.key, ())
    if parents:
        bindings = []
        for _pred, parent, _ev in parents:
            if parent in visiting:
                return ("source_document", f"doc:{b.doc_id}", "hierarchy_cycle")
            bindings.append(key_of(parent, visiting | {e.key}))
        bindings = sorted(set(x for x in bindings if x))
        if bindings:
            disc = bindings[0] if len(bindings) == 1 else json.dumps(bindings)
            return ("flagged_parent", disc, "")
    cov = b.svc.coverage_of(e.entity_type)
    parts = []
    for name, kind, tokens in cov.identity_attributes:
        if kind == TRAILING_TOKEN:
            tok = trailing_token(e.text)
            if tok and tok in tokens:
                parts.append(f"{name}={tok}")
        elif kind == RECORDED and str(e.attributes.get(name) or "").strip():
            parts.append(f"{name}={raw_name_of(e.attributes[name])}")
    if parts:
        return ("declared_attribute", ";".join(parts), "")
    return ("source_document", f"doc:{b.doc_id}", "")


# ---------------------------------------------------------------------- the function


def _final_ids(b: _Binder, decisions: Mapping[int, _Decision]
               ) -> Dict[str, Tuple[str, Optional[ProvisionalKey], str]]:
    """Every entity's final id (its master id, else its provisional id), from ONE fresh memo
    over ``decisions``: ``{key: (id, provisional key, note)}``."""
    memo: Dict[str, Tuple[str, Optional[ProvisionalKey], str]] = {}
    by_key = {e.key: e for e in b.entities}

    def key_of(key: str, visiting: Set[str]) -> str:
        """The final id of an entity (its master id, else its provisional id)."""
        if key in memo:
            return memo[key][0]
        e = by_key.get(key)
        if e is None:
            return ""
        d = decisions[e.index]
        if d.state == BOUND:
            memo[key] = (str(d.master_id), None, "")
            return str(d.master_id)
        rule, disc, note = _discriminator(b, e, key_of, visiting | {key})
        raw = raw_name_of(e.text) or raw_name_of(e.key)
        pk = ProvisionalKey(raw_name=raw, discriminator=disc, discriminator_rule=rule)
        memo[key] = (provisional_id(e.entity_type or "UNKNOWN", pk), pk, note)
        return memo[key][0]

    for e in b.entities:
        key_of(e.key, set())
    return memo


def _grow(b: _Binder, service: MasterBindingService, decisions: Dict[int, _Decision],
          growth: Any) -> Any:
    """Run the growth step over the ladder's decisions; replaces the due entities' decisions
    in ``decisions`` and returns the step's outcome."""
    from kgspin_core.master_binding.grow import GrowthEntity, decide_growth

    # MI1: the makers' ids are their LADDER-TIME ids, from a memo over the ladder decisions
    # only; growth never changes a maker id inside the call. A maker the ladder left with a
    # provisional id (no provisional key = bound to a master) is UNKNOWN: that id is scoped to
    # this document, so it could never agree with, or be counted with, another document's.
    ladder = _final_ids(b, decisions)
    makers: Dict[str, Tuple[str, ...]] = {}
    for e in b.entities:
        ids = {ladder[parent][0] for _pred, parent, _ev in b.child_of.get(e.key, ())
               if parent in ladder and ladder[parent][1] is None}
        makers[e.key] = tuple(sorted(i for i in ids if i))
    relationships: Counter = Counter()
    for r in b.rels:
        ends = {_endpoint_id(r.get("subject")), _endpoint_id(r.get("object"))}
        for end in ends:
            if end:
                relationships[end] += 1
    entities = [GrowthEntity(index=e.index, key=e.key, entity_type=e.entity_type, name=e.text,
                             ladder_state=decisions[e.index].state,
                             covered=bool(service.coverage_of(e.entity_type).authorities))
                for e in b.entities]

    def final_ids(bindings: Mapping[int, Mapping[str, Any]]) -> Dict[str, str]:
        trial = {**decisions, **{i: _Decision(**f) for i, f in bindings.items()}}
        return {k: v[0] for k, v in _final_ids(b, trial).items()}

    outcome = decide_growth(doc_id=b.doc_id, genre=growth.growth_input.genre, entities=entities,
                            makers=makers, relationships=dict(relationships),
                            snapshot_id=service.master_version, plan=growth,
                            final_ids=final_ids)
    for i, f in outcome.bindings.items():
        decisions[i] = _Decision(**f)
    return outcome


def bind_master(document: Mapping[str, Any], service: Optional[MasterBindingService], *,
                undirected: Iterable[str] = (), growth: Optional[Any] = None) -> BindResult:
    """Bind one extract's admitted entities to master records. Pure; see the module doc.

    ``document`` is the per-document extract in the kg-dict shape: ``doc_id``,
    ``entities`` (``id``, ``text``, ``entity_type``, optional ``mentions``,
    ``protagonist.identity``, ``evidence.span``), ``relationships`` (``subject`` /
    ``object`` as ids or ``{"id": ...}`` stubs, ``predicate``), and the §1.4 export
    fields when the extract recorded them. ``input_tier`` names a legacy source.
    ``undirected`` names the predicates the artifact declares undirected. ``growth`` (a
    :class:`~kgspin_core.master_binding.growth_settings.GrowthPlan`) runs the growth step
    after the ladder; ``None`` runs none.
    """
    if service is None:
        raise MasterBindingUnavailable(
            "bind_master was called with no master-binding service; a run that cannot load "
            "the service fails loud and never persists unbound")
    if not isinstance(document, Mapping):
        raise TypeError(f"document is a mapping; got {type(document).__name__}")
    doc = copy.deepcopy(dict(document))
    b = _Binder(doc, service, undirected)
    decisions = {e.index: b.decide(e) for e in b.entities}
    outcome = _grow(b, service, decisions, growth) if growth is not None else None

    # the final ids from a fresh memo over the (grown) decisions
    memo = _final_ids(b, decisions)
    final: Dict[str, str] = {e.key: memo[e.key][0] for e in b.entities}

    from kgspin_core.execution._rule_provenance import (
        decision_payload,
        event_content,
        event_id,
        payload_key,
    )

    events: List[Dict[str, Any]] = []
    bindings: Dict[int, MasterBinding] = {}
    for e in b.entities:
        d = decisions[e.index]
        new_id, pk, note = memo[e.key]
        absent = list(b.absent)
        reason = d.reason + (f"; {note}" if note else "") + "".join(
            f"; evidence_absent:{f}" for f in absent)
        mb = MasterBinding(
            state=d.state, master_id=d.master_id, rule=d.rule,
            binding_evidence=tuple(d.evidence), candidates_on_refusal=tuple(d.candidates),
            coverage_condition=d.condition, reason=reason, evidence_absent=tuple(absent),
            policy_version=service.policy_version, coverage_version=service.coverage_version,
            snapshot_version=service.snapshot_version, provisional=pk,
            # One service value, so interface D2 holds by construction
            **({"master_version": service.master_version} if service.master_version else {}))
        bindings[e.index] = mb
        inputs = {"doc_id": b.doc_id, "entity_id_before": e.key, "entity_id_after": new_id,
                  "input_tier": b.tier, "bind_rule_version": BIND_RULE_VERSION,
                  "binding": mb.model_dump(mode="json")}
        eid = event_id(MASTER_BINDING_STAGE, MASTER_BINDING_MECHANISM, d.state, inputs,
                       e.old_id or None)
        ev = SimpleNamespace(step=MASTER_BINDING_STAGE, mechanism=MASTER_BINDING_MECHANISM,
                             outcome=d.state, inputs=inputs, object_id=e.old_id or None)
        # the sidecar candidate in core's own canonical form (the decision payload):
        # what the store files under ``payload_key`` and an entity link's ``payload_ref`` names
        payload = decision_payload(ev, target="entity", reads=list(_SERVICE_READS), chain=[])
        events.append({
            "event_id": eid,
            "event": event_content(ev),
            "decision": master_binding_link_decision(eid, mb).model_dump(mode="json"),
            "decision_payload": payload,
            "payload_key": payload_key(payload),
        })

    # ---- merge entities that end on one id
    raw_entities = list(doc.get("entities") or ())
    groups: Dict[str, List[int]] = {}
    for e in b.entities:
        groups.setdefault(final[e.key], []).append(e.index)
    rung_rank = {r: i for i, r in enumerate(_RUNGS)}
    out_entities: List[Dict[str, Any]] = []
    for e in b.entities:
        new_id = final[e.key]
        members = groups[new_id]
        if members[0] != e.index:
            continue
        rep_ix = min(members, key=lambda i: (
            rung_rank.get(bindings[i].rule or "", len(_RUNGS)), i))
        rep = dict(raw_entities[members[0]])
        mentions: List[Mention] = []
        for i in members:
            for m in b.entities[i].mentions:
                if m not in mentions:
                    mentions.append(m)
        mentions.sort(key=lambda m: (m.char_start is None, m.char_start or 0,
                                     m.char_end or 0, m.surface))
        mb = bindings[rep_ix]
        rep["id"] = new_id
        master = service.by_id(str(mb.master_id)) if mb.state == BOUND else None
        key = (master.authority, master.local_id) if master else compound_key(new_id, ())
        rep["authority"], rep["local_id"] = key if key else (None, None)
        rep["identity_status"] = mb.identity_status
        rep["binding_state"] = binding_state_summary(mb.state, mb.rule)
        rep["binding"] = mb.model_dump(mode="json")
        rep["binding_event_ids"] = [events[i]["event_id"] for i in members]
        rep["mentions"] = [m.model_dump(mode="json", exclude_none=True) for m in mentions]
        if len(members) > 1 or new_id != e.old_id:
            rep["bound_from"] = [b.entities[i].key for i in members]
        grown_name = (outcome.display_names.get(str(mb.master_id))
                      if outcome is not None and mb.state == BOUND and master is None else None)
        if grown_name is not None:
            # a master the growth step bound to or created: its id is '<authority>:<local id>'
            rep["authority"], rep["local_id"] = str(mb.master_id).split(":", 1)
        if master is not None:
            rep["text"] = master.shown_name
            if master.legal_name:
                rep["legal_name"] = master.legal_name
        elif grown_name is not None:
            rep["text"] = grown_name
        else:
            counts = Counter(m.surface for m in mentions) or Counter([e.text])
            first: Dict[str, int] = {}
            for i, m in enumerate(mentions):
                first.setdefault(m.surface, i)
            rep["text"] = sorted(counts, key=lambda s: (-counts[s], s != e.text,
                                                        first.get(s, 0), s))[0]
        out_entities.append(rep)
    doc["entities"] = out_entities

    # ---- re-point edges, recompute the canonical pair, dedupe
    from kgspin_core.flow import _formations
    from kgspin_core.relation_direction import canonical_pair, edge_key

    id_map = {e.key: final[e.key] for e in b.entities}
    #: new edge key -> {pre-binding edge key: index of the edge kept for it}. Only a collision
    #: the id map CREATED is deduped: two edges that already shared a key before binding are
    #: the extract's own business and both stay.
    seen: Dict[str, Dict[str, int]] = {}
    out_rels: List[Any] = []
    deduped: List[Tuple[int, int]] = []
    dedupe_items: List[Dict[str, Any]] = []
    #: input index -> the edge written for it: a collapsed edge's formation records join the edge kept
    written: Dict[int, Dict[str, Any]] = {}
    self_loops = swapped = 0
    for i, r in enumerate(doc.get("relationships") or ()):
        if not isinstance(r, Mapping):
            out_rels.append(r)
            continue
        r = dict(r)
        s_old, o_old = _endpoint_id(r.get("subject")), _endpoint_id(r.get("object"))
        s_new, o_new = id_map.get(s_old, s_old), id_map.get(o_old, o_old)
        if s_new != s_old:
            _set_endpoint_id(r, "subject", s_new)
        if o_new != o_old:
            _set_endpoint_id(r, "object", o_new)
        pred = str(r.get("predicate") or "")
        if pred in b.undirected and (s_new, o_new) != (s_old, o_old):
            _first, _second, flip = canonical_pair((s_new, None), (o_new, None))
            if flip:
                r["subject"], r["object"] = r["object"], r["subject"]
                if r.get(_formations.FORMATIONS_KEY):       # what a record says of a seat goes with the endpoint
                    r[_formations.FORMATIONS_KEY] = _formations.flipped(r[_formations.FORMATIONS_KEY])
                swapped += 1
        s_fin, o_fin = _endpoint_id(r.get("subject")), _endpoint_id(r.get("object"))
        self_loops += bool(s_fin and s_fin == o_fin and s_old != o_old)
        k = edge_key(pred, s_fin, o_fin, b.undirected)
        k_before = edge_key(pred, s_old, o_old, b.undirected)
        kept = seen.setdefault(k, {})
        other = next((j for kb, j in kept.items() if kb != k_before), None)
        if other is not None:
            deduped.append((other, i))
            dedupe_items.append({
                "dropped_index": i, "kept_index": other, "edge_predicate": pred,
                "edge_subject": s_fin, "edge_object": o_fin,
                "before": [s_old, o_old], "reason_code": "collapsed_onto_master_id",
                "rule": "master_binding.bind_master edge re-point (canonical pair)"})
            stands, records = written[other], r.get(_formations.FORMATIONS_KEY) or ()
            if _endpoint_id(stands.get("subject")) != s_fin:            # the edge kept is written in the other order
                records = _formations.flipped(records)
            _formations.join(stands, {_formations.FORMATIONS_KEY: records})
            continue
        kept.setdefault(k_before, i)
        written[i] = r
        out_rels.append(r)
    if "relationships" in doc:
        doc["relationships"] = out_rels

    states = Counter(m.state for m in bindings.values())
    summary = {
        "doc_id": b.doc_id, "input_tier": b.tier, "bind_rule_version": BIND_RULE_VERSION,
        "policy_version": service.policy_version, "coverage_version": service.coverage_version,
        "snapshot_version": service.snapshot_version,
        **({"master_version": service.master_version} if service.master_version else {}),
        "admitted_entities": len(b.entities), "entities_out": len(out_entities),
        "states": {s: states.get(s, 0) for s in (BOUND, AMBIGUOUS, NO_MATCH, OUT_OF_COVERAGE)},
        "bound_by_rule": dict(sorted(Counter(m.rule for m in bindings.values()
                                             if m.rule).items())),
        "bound_by_identity_source": dict(sorted(Counter(
            ev.source for m in bindings.values() if m.rule == "identity_key"
            for ev in m.binding_evidence[:1]).items())),
        "out_of_coverage_by_condition": dict(sorted(Counter(
            m.coverage_condition for m in bindings.values() if m.coverage_condition).items())),
        "ambiguous_by_kind": dict(sorted(Counter(
            decisions[i].ambiguous_kind for i in decisions
            if decisions[i].ambiguous_kind).items())),
        "provisional_by_discriminator_rule": dict(sorted(Counter(
            m.provisional.discriminator_rule for m in bindings.values()
            if m.provisional).items())),
        "bare_key_refusals": b.bare_refusals,
        "merged_entities": len(b.entities) - len(out_entities),
        "edges_deduped": len(deduped), "edges_swapped": swapped,
        "self_loops_formed": self_loops,
        "evidence_absent": list(b.absent),
        "non_identity_ids": sum(1 for k, v in id_map.items() if k != v),
        "entities_without_unique_id": b.keyless,
        "uncorroborated_hierarchy_edges": b.uncorroborated_hierarchy,
        **(outcome.summary if outcome is not None else {}),
    }
    records: List[Dict[str, Any]] = []
    if dedupe_items:
        # the ledger shape (algebra.ledger.SuppressionRecord.to_ledger), written here as
        # plain data: this package imports nothing outside its pure allowlist, and the
        # boundary test constructs a SuppressionRecord from it to prove the shape
        records.append({
            "step": "bind_master", "mechanism": "master_edge_dedupe", "outcome": "withheld",
            "reason": "an edge whose endpoints the master id map re-pointed onto an existing "
                      "edge is collapsed into it",
            "inputs": {"bind_rule_version": BIND_RULE_VERSION, "items": dedupe_items}})
    return BindResult(document=doc, id_map=id_map, decisions=events, summary=summary,
                      suppression_records=records, growth=outcome)
