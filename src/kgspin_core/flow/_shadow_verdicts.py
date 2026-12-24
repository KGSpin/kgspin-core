"""What evidence-by-evidence judging WOULD decide, recorded and never applied (record only).

Today a relationship is judged on one headline: the producer that formed it first, or an anchor that took its place.
These records judge every formation of the edge (:mod:`._formations`) on what that formation itself read, and say what
would follow. They refuse nothing, change no value and are read by nothing. Four mechanisms, each one record per step
with an item per judgment (the ledger's part 5: no sequence number, no event count, outside every decision's chain):

* ``shadow_governance``: a contrast marker of the relationship's ``precision.licensing_cue.inversion_cues`` ("rather
  than", "without") governs the constituent it introduces (:func:`governed`, the sentence's parse). A formation that
  reads something inside it and something outside it takes the contrasted alternative for a party to the main
  statement, and would be refused. One that stands wholly inside states a fact of its own and would be kept.
* ``shadow_contrast_kill``: the constituent holds the relationship's own trigger word and names nobody ("leased, rather
  than acquired, Harvell"). The word is contradicted, and the relationship would be refused where a negated anchor
  refuses it (``_negated_edges``).
* ``shadow_worth``: each formation's worth, its confidence less the weighted terms that speak against it, never below 0
  (:func:`worth`): a trigger's failed licence, the clause licence, a declared contradictor, the sentences its parts lie
  apart; then whether the edge would stand on its formations, beside what the headline's judgment says today.
* ``shadow_independence``: whether each endpoint settles in its seat's types without the votes relationships and lists
  cast (``NOT_OWN_EVIDENCE``).

A failed licence and a failed clause licence have no declared weight yet. Each takes a formation to 0: on a summed
floor its weight is the producer's own, elsewhere 1.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from kgspin_core.flow import _formations as _FM
from kgspin_core.flow import _rel_producers as _RP

GOVERNANCE = "shadow_governance"
CONTRAST_KILL = "shadow_contrast_kill"
WORTH = "shadow_worth"
INDEPENDENCE = "shadow_independence"

#: The elements a declared trigger word forms; only these have a licence to lose.
TRIGGER_ELEMENTS = frozenset({_FM.ANCHOR_TOKEN, _FM.CUE_TOKENS, _FM.LIST_HEADER})

Span = Tuple[int, int]
SEATS = ("subject", "object")


def _sb() -> Any:
    from kgspin_core.flow import spine_bindings
    return spine_bindings


# ------------------------------------------------------------------ the constituent a contrast marker governs


class Governed(NamedTuple):
    """One marker's constituent, sentence-relative: its spans, the personal and possessive pronouns in it."""

    marker: str
    at: Span
    spans: Tuple[Span, ...]
    pronouns: Tuple[Span, ...]

    def holds(self, span: Sequence[int]) -> bool:
        return any(a <= int(span[0]) < b for a, b in self.spans)


def governed(doc: Any, text: str, markers: Sequence[str]) -> List[Governed]:
    """The constituent each marker in the sentence introduces, by the parse:

    * what depends on the marker and stands after it ("than <Orvik Corporation>"), a statement joined to it aside;
    * else the word it introduces ("<build its own plant>" in "rather than build its own plant");
    * else the conjunct it coordinates ("leased, rather than <acquired>, Harvell").

    A verb contrasted with a main verb that has no complement of its own before the marker shares its complements with
    it: in "leased, rather than acquired, Harvell" both verbs are about Harvell, which is outside the contrast. A
    marker the parse gives no constituent governs nothing. The markers found come in reading order."""
    from kgspin_core.execution._word_edges import lower_in_place, search_whole
    out: List[Governed] = []
    if doc is None:
        return out
    low = lower_in_place(text)
    for marker in sorted(markers, key=len, reverse=True):
        at = 0
        while (found := search_whole(low[at:], marker)) is not None:
            a, b = at + found.start(), at + found.end()
            at = b
            own = [t for t in doc if a <= t.idx < b]
            if not own or any(g.at[0] <= a and b <= g.at[1] for g in out):      # a longer marker holds this one
                continue
            inside, last = {t.i for t in own}, own[-1].i
            tops = [t.head for t in own if t.head.i not in inside]
            heads = [c for t in own for c in t.children if c.i > last and c.dep_ not in _JOINED]
            if not heads:
                heads = [h for h in tops if h.i > last]
            if not heads:
                heads = [c for h in tops for c in h.children if c.i > last and c.dep_ == "conj"][:1]
            held = {t.i for h in heads for t in h.subtree} - inside
            if tops and tops[0].i < own[0].i and not _complements(tops[0], tops[0].i, own[0].i):
                for h in heads:
                    if h.pos_ in ("VERB", "AUX"):
                        held -= {t.i for c in _complements(h, h.i, len(doc)) for t in c.subtree}
            tokens = [t for t in doc if t.i in held and t.i > last]
            spans: List[Span] = []
            for prev, t in zip([None, *tokens], tokens):
                end = t.idx + len(t.text)
                if prev is not None and prev.i == t.i - 1:
                    spans[-1] = (spans[-1][0], end)
                else:
                    spans.append((t.idx, end))
            if spans:
                out.append(Governed(marker, (a, b), tuple(spans), tuple(
                    (t.idx, t.idx + len(t.text)) for t in tokens if t.tag_ in ("PRP", "PRP$"))))
    return sorted(out, key=lambda g: g.at)


#: What stands beside a word without depending on what it says.
_JOINED = ("punct", "cc", "conj")


def _complements(verb: Any, after: int, before: int) -> List[Any]:
    """The verb's own dependents that stand between two tokens, punctuation and coordination aside."""
    return [c for c in verb.children if after < c.i < before and c.dep_ not in _JOINED]


# ------------------------------------------------------------------ one formation's terms


def licence(formation: Mapping[str, Any], text: str, start: int, policy: Any) -> Optional[str]:
    """Why a trigger-formed reading would lose its licence, or None where it keeps it (or has none to lose).

    The clause window read at the formation's own words: its trigger and both endpoints stand in one clause of
    ``text`` (which starts at the document offset ``start``) and no inversion cue stands right before the trigger. A
    list stands in its header's clause. An endpoint nothing wrote stands with the other one. One licensed trigger word
    is enough."""
    from kgspin_core.execution import _licensing_clause_window as W
    from kgspin_core.execution._word_edges import lower_in_place
    kind = formation["formation_reason"]["element"]
    if not policy.enabled or kind not in TRIGGER_ELEMENTS or not text:
        return None
    clauses = W.split_clauses(text, policy)
    low = lower_in_place(text)

    def clause(span: Optional[Sequence[int]]) -> Optional[Span]:
        return next(((a, b) for a, b in clauses if span and a <= int(span[0]) - start < b), None)
    ends = [clause(formation["endpoint_spans"][s]) for s in SEATS if formation["endpoint_spans"][s]]
    if kind != _FM.LIST_HEADER and len(set(ends)) > 1 and policy.refuse_cross_clause:
        return W.CROSS_CLAUSE_REASON
    why = W.NO_LICENSING_CUE_REASON if policy.require_cue_in_clause else None
    for span in formation["element"]["spans"]:
        here = clause(span)
        if here is None or (kind != _FM.LIST_HEADER and ends and here not in ends):
            continue
        if W.is_inverted(low[here[0]:here[1]], int(span[0]) - start - here[0], policy) is None:
            return None
        why = W.INVERTED_CUE_REASON
    return why


def worth(confidence: float, weight: float, terms: Mapping[str, float]) -> Tuple[float, bool]:
    """``(worth, cut)``: ``weight * confidence`` less every term, never below 0; ``cut`` when a term took it to 0, and
    then the formation adds nothing, whatever the floor."""
    against = sum(terms.values())
    value = round(max(0.0, weight * confidence - against), 6)
    return value, against > 0 and value <= 0


# ------------------------------------------------------------------ the judge


class _Reader:
    """What the judgments of one call read, each looked up once."""

    def __init__(self, state: Any, ctx: Any, bundle: Any) -> None:
        sb = _sb()
        flow = getattr(ctx, "flow", None)
        #: Only a flow that parses is read for contrasts: these records never load a parser a flow does not use.
        self.parses = any(s.capability.parses for s in getattr(flow, "steps", ()))
        self.state, self.bundle = state, bundle
        layout = (state.one("layout_document") if state.has("layout_document") else None) or {}
        self.text = str(layout.get("text") or "")
        self.sentences = {int(s["index"]): s for s in layout.get("sentences") or () if "end" in s}
        self._governed: Dict[Tuple[int, Tuple[str, ...]], List[Governed]] = {}
        self._policies: Dict[str, Any] = {}
        self._mentions: Dict[int, List[Tuple[Span, str]]] = {}
        self._sb = sb

    def policy(self, predicate: str) -> Any:
        from kgspin_core.execution._licensing_clause_window import policy_from_bundle
        if predicate not in self._policies:
            self._policies[predicate] = policy_from_bundle(self.bundle, predicate)
        return self._policies[predicate]

    def sentences_of(self, formation: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        return [self.sentences[i] for i in _FM._sentences(formation["sentence_index"]) if i in self.sentences]

    def stretch(self, formation: Mapping[str, Any]) -> Span:
        """The document span of the sentences the formation's support stands in."""
        here = self.sentences_of(formation)
        return (int(here[0]["start"]), int(here[-1]["end"])) if here else (0, 0)

    def contrasts(self, sentence: Mapping[str, Any], predicate: str) -> List[Governed]:
        from kgspin_core.execution._word_edges import lower_in_place
        policy = self.policy(predicate)
        if not self.parses or not policy.enabled or not policy.inversion_markers:
            return []
        text = str(sentence.get("text") or "")
        key = (int(sentence["index"]), policy.inversion_markers)
        if key not in self._governed:
            low = lower_in_place(text)
            armed = [m for m in policy.inversion_markers if m in low]           # no marker, no parse
            self._governed[key] = governed(self._sb._seat_parse(text), text, armed) if armed else []
        return self._governed[key]

    def mentions(self, sentence: Mapping[str, Any]) -> List[Tuple[Span, str]]:
        """Every candidate mention in the sentence, sentence-relative, with the identity it names."""
        key = int(sentence["index"])
        if key not in self._mentions:
            self._mentions[key] = sorted((sp, self._sb.identity_of(o)) for o in self.state.get("entity_candidate")
                                         for sp in self._sb._mention_spans(sentence, o))
        return self._mentions[key]


def _names(reader: _Reader, spans: Sequence[Sequence[int]]) -> List[str]:
    return [reader.text[int(a):int(b)] for a, b in spans]


def _contrast(reader: _Reader, rel: Mapping[str, Any], formation: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """The first contrast the formation stands in: across it (``mixed``) or wholly inside it (``inside``)."""
    predicate = str(rel.get("predicate") or "")
    read = [("element", s) for s in (formation["element"] or {}).get("spans") or ()]
    read += [(s, formation["endpoint_spans"][s]) for s in SEATS if formation["endpoint_spans"][s]]
    inside_of = None
    for sentence in reader.sentences_of(formation):
        s0 = int(sentence["start"])
        for g in reader.contrasts(sentence, predicate):
            inside, outside = [], []
            for what, span in read:
                if g.holds((int(span[0]) - s0, int(span[1]) - s0)):
                    inside.append(span)
                elif what not in SEATS or not g.pronouns or (
                        _pronoun_names(reader.mentions(sentence), g) != str(rel.get(what))):
                    outside.append(span)
                # else a pronoun inside names an endpoint written outside: it stands on whichever side the rest does
            if not inside:
                continue
            found = {"marker": g.marker, "governed": [[s0 + a, s0 + b] for a, b in g.spans],
                     "sentence_index": int(sentence["index"]), "inside": _names(reader, inside),
                     "outside": _names(reader, outside)}
            if outside:
                return {**found, "reading": "mixed"}
            inside_of = inside_of or {**found, "reading": "inside"}
    return inside_of


def _pronoun_names(mentions: Sequence[Tuple[Span, str]], g: Governed) -> Optional[str]:
    """Who a pronoun inside the constituent stands for: the last one named before the marker, or, where the contrast
    opens the sentence, the first one named after the constituent."""
    before = [who for (a, _b), who in mentions if a < g.at[0]]
    after = [who for (a, _b), who in mentions if a >= g.spans[-1][1]]
    return before[-1] if before else after[0] if after else None


def _killed(reader: _Reader, predicate: str, rels: Sequence[Mapping[str, Any]]) -> Tuple[List[Any], List[Dict]]:
    """``(the predicate's trigger hits, each marked negated where a contrast that names nobody holds it, one item per
    such trigger)``: the hits the scan put on the wire, and the trigger words the formations read."""
    places: Dict[Span, Tuple[Mapping[str, Any], str]] = {}
    for hit in reader.state.get("rel_signal") if reader.state.has("rel_signal") else ():
        s = reader.sentences.get(int(hit.sentence_index))
        if s is not None and str(hit.predicate) == predicate:
            a = int(s["start"]) + int(hit.anchor_start)
            places[(a, a + len(str(hit.anchor_span or "")))] = (s, str(hit.anchor_span or ""))
    for rel in rels:
        for f in rel.get(_FM.FORMATIONS_KEY) or ():
            if f["formation_reason"]["element"] in TRIGGER_ELEMENTS:
                for a, b in f["element"]["spans"]:
                    s = next((s for s in reader.sentences_of(f) if int(s["start"]) <= a < int(s["end"])), None)
                    if s is not None:
                        places.setdefault((a, b), (s, reader.text[a:b]))
    hits, items = [], []
    for (a, b), (s, word) in sorted(places.items(), key=lambda kv: kv[0]):
        s0 = int(s["start"])
        by = next((g for g in reader.contrasts(s, predicate) if g.holds((a - s0, b - s0)) and not g.pronouns
                   and not any(g.holds(sp) for sp, _who in reader.mentions(s))), None)
        hits.append(SimpleNamespace(predicate=predicate, sentence_index=int(s["index"]), anchor_start=a - s0,
                                    anchor_end=b - s0, anchor_span=word, negated=by is not None))
        if by is not None:
            items.append({"predicate": predicate, "element": [a, b], "word": word, "marker": by.marker,
                          "sentence_index": int(s["index"]), "governed": [[s0 + x, s0 + y] for x, y in by.spans]})
    return hits, items


class _KilledView:
    """The flow state as the negation gate would read it with the contrasted triggers marked negated. It takes the
    gate's own events and drops them."""

    verbose = False

    def __init__(self, state: Any, hits: Sequence[Any]) -> None:
        self._state, self._hits = state, list(hits)

    def has(self, port: str) -> bool:
        return port == "rel_signal" or self._state.has(port)

    def one(self, port: str) -> Any:
        return self._state.one(port)

    def get(self, port: str) -> Any:
        return self._hits if port == "rel_signal" else self._state.get(port)

    def emit(self, event: Any) -> Any:
        return event


def _refused_by_contrast(reader: _Reader, step: Any, rels: Sequence[Dict[str, Any]]) -> Tuple[set, List[Dict]]:
    """``(the edges a contradicted trigger would refuse, one item per contradicted trigger)``."""
    refused, items = set(), []
    for predicate in sorted({str(r.get("predicate") or "") for r in rels}):
        own = [r for r in rels if str(r.get("predicate") or "") == predicate]
        if not any(reader.contrasts(s, predicate) for r in own for f in r.get(_FM.FORMATIONS_KEY) or ()
                   for s in reader.sentences_of(f)):
            continue
        hits, found = _killed(reader, predicate, own)
        items.extend(found)
        if found:
            with reader.state.signals.sequencing():         # the gate's own events take no number of the run's
                kept = _sb()._negated_edges(_KilledView(reader.state, hits), step, [dict(r) for r in own])
            standing = {_key(r) for r in kept}
            refused |= {_key(r) for r in own} - standing
    return refused, items


def _key(rel: Mapping[str, Any]) -> Tuple[str, str, str]:
    return str(rel.get("subject")), str(rel.get("predicate")), str(rel.get("object"))


def _floor(cells: Optional[Mapping[str, Any]], producer: str) -> Optional[float]:
    """The declared floor a producer's formation meets, as admission reads it: its evidence source's own cell (a bind
    and a master's name are anchor evidence), and none where the relationship declares no cell for that source."""
    from kgspin_core.capabilities.relationship_sources import is_source
    return None if cells is None else cells.get(producer if is_source(producer) else _sb().SOURCE_ANCHOR)


def _today(bundle: Any, rel: Mapping[str, Any], cells: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """The headline's judgment on a per-source predicate, as admission makes it."""
    sb = _sb()
    source, value = sb.source_of(rel), rel.get("confidence")
    value = None if value is None else sb._judged_confidence(bundle, rel, float(value))
    floor = None if cells is None else cells.get(source)
    return {"source": source, "confidence": value, "floor": floor,
            "clears": floor is None or value is None or value >= floor}


def shadow(state: Any, step: Any, ctx: Any, rels: Sequence[Dict[str, Any]], *,
           refused_today: Optional[str] = None) -> None:
    """Record what evidence-by-evidence judging would decide on ``rels`` (the module's four records).

    ``refused_today``: the precision lever that has just refused the one edge given, where a sieve calls; only the
    licensing lever's refusals are weighed (the other levers stay refusals), and the endpoints are not observed for
    the last time there, so their independence is not judged."""
    from kgspin_core.execution import _licensing_clause_window as W
    if refused_today is not None and refused_today not in (W.CROSS_CLAUSE_REASON, W.NO_LICENSING_CUE_REASON,
                                                           W.INVERTED_CUE_REASON, W.ENDPOINT_UNLOCATED_REASON):
        return
    sb = _sb()
    bundle = sb._bundle(ctx)
    judged = [r for r in rels if r.get(_FM.FORMATIONS_KEY)]
    if not judged:
        return
    reader = _Reader(state, ctx, bundle)
    pairs: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
    for r in judged:
        pairs.setdefault(_key(r), []).append(r)
    floors, collapse = sb._rel_confidence_floors(bundle), sb._rel_collapse_table(bundle)
    clause = sb._clause_licence_reader(state, bundle, {k[1] for k in pairs})
    contradicted, kills = _refused_by_contrast(reader, step, judged)
    independent = (_independent(state, ctx, step, {i for k in pairs for i in (k[0], k[2])})
                   if refused_today is None else None)
    governance: List[Dict[str, Any]] = []
    worths: List[Dict[str, Any]] = []
    seats: List[Dict[str, Any]] = []
    for key, edges in pairs.items():
        subject, predicate, obj = key
        pair = {"predicate": predicate, "subject": subject, "object": obj}
        cells, summed = floors.get(predicate), collapse.get(predicate)
        spec, decl = sb._seat_spec_of(bundle, predicate), sb._seat_decl(bundle, predicate)
        contra = float(spec.weights.get("contradictor") or 0.0) if spec is not None else 0.0
        distance = sb._distance_weight(bundle, predicate) or 0.0
        rows, strongest = [], {}
        for rel in edges:
            for f in rel[_FM.FORMATIONS_KEY]:
                found = _contrast(reader, rel, f)
                if found is not None:
                    governance.append({**pair, "producer": f["producer"], "formation_reason": f["formation_reason"],
                                       **found, "would": "refused" if found["reading"] == "mixed" else "kept"})
                weight = float(summed[0].get(f["producer"], 0.0)) if summed is not None else 1.0
                carried = _carried(rel, f, summed)
                start, end = reader.stretch(f)
                terms: Dict[str, float] = {}
                why = licence(f, reader.text[start:end], start, reader.policy(predicate))
                if why is not None:
                    terms["licensing"] = weight if summed is not None else 1.0
                marked = None
                if clause is not None and f["formation_reason"]["element"] != _FM.ANCHOR_TOKEN:
                    marked = clause(rel, list(_FM._sentences(f["sentence_index"])))
                    if marked is not None:
                        terms["clause_licence"] = weight if summed is not None else 1.0
                token = sb._contradictor_in(reader.text[start:end], decl.get("contradictors") or ()) if contra else None
                if token is not None:
                    terms["contradictor"] = contra
                apart = max(0, len(_FM._sentences(f["sentence_index"])) - 1)
                if distance and apart:
                    terms["distance"] = round(distance * apart, 6)
                value, cut = worth(carried, weight, terms)
                stands = not (found is not None and found["reading"] == "mixed") and key not in contradicted
                floor = _floor(cells, f["producer"])
                rows.append({"producer": f["producer"], "formation_reason": f["formation_reason"],
                             "sentence_index": f["sentence_index"], "confidence": carried, "weight": weight,
                             "terms": terms, "licence": why, "clause_licence": marked and marked[0],
                             "contradictor": token, "sentences_apart": apart, "worth": value, "stands": stands,
                             "floor": floor, "clears": not cut and (floor is None or value >= floor)})
        rec: Dict[str, Any] = {**pair, "formations": rows, "contradicted": key in contradicted}
        if summed is not None:
            for name, only in (("mass", False), ("standing_mass", True)):
                strongest = {}
                for row in rows:
                    if row["stands"] or not only:
                        strongest[row["producer"]] = max(strongest.get(row["producer"], 0.0), row["worth"])
                rec[name] = round(sum(strongest.values()), 6)
            rec.update(arm="summed", floor=summed[1], would_admit_on_worth=_RP.admitted(rec["mass"], summed[1]),
                       would_admit=_RP.admitted(rec["standing_mass"], summed[1]))
        else:
            rec.update(arm="per_source", would_admit_on_worth=any(row["clears"] for row in rows),
                       would_admit=any(row["clears"] and row["stands"] for row in rows))
            today = [_today(bundle, rel, cells) for rel in edges]
            rec.update(today=today, admitted_by_another_formation=(
                rec["would_admit_on_worth"] and not any(t["clears"] for t in today)))
        if independent is not None:
            row, sides = _seat_independence(sb._rel_seats(bundle, predicate), key, independent)
            seats.append({**pair, "seats": sides, "would": "kept" if row else "refused"})
            rec["would_admit"] = rec["would_admit"] and row
            refused = clause and next((m for rel in edges if sb.source_of(rel) == sb.SOURCE_MODEL_PROPOSAL
                                       for m in [clause(rel, sb._edge_sentences(reader.sentences.values(), rel))]
                                       if m is not None), None)
            rec["refused_today_by"] = refused[0] if refused else None
        else:
            rec["refused_today_by"] = refused_today
        worths.append(rec)
    name = step.capability.name
    for mechanism, reason, items in (
            (GOVERNANCE, "each formation a contrast reaches: across it, it would be refused; inside it, kept",
             governance),
            (CONTRAST_KILL, "each trigger word a contrast that names nobody contradicts, and each edge it would refuse",
             kills + [{"predicate": k[1], "subject": k[0], "object": k[2], "would": "refused"}
                      for k in pairs if k in contradicted]),
            (WORTH, "each edge's formations at their own worth, against the floor each would meet", worths),
            (INDEPENDENCE, "each edge's endpoints on the evidence no relationship and no list cast", seats)):
        if items:
            state.signals.suppress(name, mechanism, f"recorded, not applied: {reason}", items, outcome="no_op")


def _carried(rel: Mapping[str, Any], f: Mapping[str, Any], summed: Any) -> float:
    """The confidence a formation is weighed at. One that declares none is read as today: 1.0 as a strength on a summed
    floor (every strength does, where the relationship declares none), else the number its edge carries."""
    if summed is not None and f["producer"] in _RP.STRENGTH_PRODUCERS and (f["confidence"] is None or not summed[2]):
        return 1.0
    return float(f["confidence"] if f["confidence"] is not None else rel.get("confidence") or 0.0)


def _independent(state: Any, ctx: Any, step: Any, who: set) -> Dict[str, Tuple[str, float]]:
    """Per endpoint identity, the type its own evidence settles (``_possessive_independent_types``)."""
    sb = _sb()
    own = [o for o in state.get("entity_candidate") if sb.identity_of(o) in who]
    return sb._possessive_independent_types(SimpleNamespace(get=lambda _port: own), ctx, step)


def _seat_independence(seats: Mapping[str, Any], key: Tuple[str, str, str], independent: Mapping[str, Tuple[str, float]]
                       ) -> Tuple[bool, Dict[str, Any]]:
    sides = {}
    for seat, who in (("subject", key[0]), ("object", key[2])):
        own = independent.get(who)
        types = list(seats[f"{seat}_types"])
        sides[seat] = {"types": types, "independent": list(own) if own else None,
                       "settled": own is not None and own[0] in types}
    return all(s["settled"] for s in sides.values()), sides


__all__: Sequence[str] = ("CONTRAST_KILL", "GOVERNANCE", "INDEPENDENCE", "WORTH", "Governed", "governed", "licence",
                          "shadow", "worth")
