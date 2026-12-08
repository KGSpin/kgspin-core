"""EVERY EXPORTED ENDPOINT CARRIES A POSITION OR A DECLARED BASIS.

Contract: ``docs/architecture/contracts/endpoint-provenance.md`` (format 1).

``edge_spans`` (:mod:`kgspin_core.execution._rule_provenance`) places a seat only from a
recorded mention or a written form found INSIDE THE QUOTE. 493 of 2,262 set-2 endpoints
fell through that test for reasons the engine knew and did not export (RCA classes):

* C7 — the producer cut the quote at ``_EVIDENCE_CHARS`` and the endpoint is written later
  in the same sentence;
* C8 — the quote's sentence occurs twice in the input, so the quote was placed nowhere;
* C1 — the registrant was seated from a declared self-reference token ("we", "our") that no
  candidate recorded;
* C2 / C2b — the registrant was seated at document level (a synthetic clause, an empty seat,
  a list unit's registrant seat): no token exists in the input;
* C5b — the exported surface carries declared brand symbols the text does not.

This module turns what the engine knew into one record per seat, ON THE EDGE, under
:data:`ENDPOINT_PROVENANCE_KEY`::

    {"format": 1, "subject": <record>, "object": <record>}

    record = {"basis": <one of BASES>, "origin": <one of ORIGINS>,
              "span": [start, end] | None, "surface": <doc_text[span]> | None,
              ["resolving_token"], ["declaration"], ["completion"], ["validation"],
              ["master_data"], ["candidates"]}

It is ADDITIVE: it reads what ``admit`` already decided and writes one new key. No span,
quote, seat, type or score changes, so the graph with this key stripped is byte-equal to the
graph without it (D3).

THE ENUM LIVES HERE AND NOWHERE ELSE. The backfill tool (``scripts/replay/provenance_backfill.py``)
imports these names; a basis written anywhere else is a defect.

Domain-agnostic: the self-reference tokens are the bundle's ``protagonist.self_reference``
(through the caller's one ``_self_reference_regex``), and the brand symbols are the pack's
``brand_symbols``. Nothing here names a domain.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

Span = Tuple[int, int]

#: The key on an admitted relationship.
ENDPOINT_PROVENANCE_KEY = "endpoint_provenance"
#: The per-run summary event (a NEW record kind; no existing event gains a key).
ENDPOINT_PROVENANCE_MECHANISM = "endpoint_provenance"
#: The record format.
FORMAT = 1
#: The entity attribute ``admit`` leaves the span-completion record on (LAYOUT offsets).
COMPLETION_RECORD_KEY = "span_completion_record"

ORIGIN_ENGINE = "engine"
ORIGIN_EXPORT_RECORDED = "export_recorded"
ORIGIN_BACKFILL = "backfill"
ORIGINS = (ORIGIN_ENGINE, ORIGIN_EXPORT_RECORDED, ORIGIN_BACKFILL)

ENGINE_MENTION = "engine:mention"
ENGINE_SELF_REF_TOKEN = "engine:self_ref_token"
ENGINE_DOCUMENT_PROTAGONIST = "engine:document_protagonist"
ENGINE_SPAN_COMPLETION = "engine:span_completion"
ENGINE_AGENTIC_VALIDATED = "engine:agentic_validated"
ENGINE_MASTER_DATA = "engine:master_data"
ENGINE_UNVERIFIED = "engine:unverified"
ENGINE_AMBIGUOUS = "engine:ambiguous"
ENGINE_UNRECOVERABLE = "engine:unrecoverable"
BACKFILL_SELF_REF_TOKEN = "backfill:self_ref_token"
BACKFILL_DOCUMENT_PROTAGONIST = "backfill:document_protagonist"
BACKFILL_EXPORTED_NAME_AT_OFFSET = "backfill:exported_name_at_offset"
BACKFILL_SURFACE_IN_SENTENCE = "backfill:surface_in_sentence"
BACKFILL_UNVERIFIED = "backfill:unverified"
BACKFILL_AMBIGUOUS = "backfill:ambiguous"
BACKFILL_UNRECOVERABLE = "backfill:unrecoverable"

BASES = (
    ENGINE_MENTION, ENGINE_SELF_REF_TOKEN, ENGINE_DOCUMENT_PROTAGONIST, ENGINE_SPAN_COMPLETION,
    ENGINE_AGENTIC_VALIDATED, ENGINE_MASTER_DATA, ENGINE_UNVERIFIED, ENGINE_AMBIGUOUS,
    ENGINE_UNRECOVERABLE,
    BACKFILL_SELF_REF_TOKEN, BACKFILL_DOCUMENT_PROTAGONIST, BACKFILL_EXPORTED_NAME_AT_OFFSET,
    BACKFILL_SURFACE_IN_SENTENCE, BACKFILL_UNVERIFIED, BACKFILL_AMBIGUOUS, BACKFILL_UNRECOVERABLE,
)
#: RESERVED in format 1 — named so the enum is complete, never emitted (completion travels in
#: ``completion`` and master data in ``master_data`` on whatever basis placed the seat).
RESERVED_BASES = (ENGINE_SPAN_COMPLETION, ENGINE_MASTER_DATA)
#: The residual bases: no position, and no positive explanation of why.
RESIDUAL_BASES = (ENGINE_UNVERIFIED, ENGINE_AMBIGUOUS, ENGINE_UNRECOVERABLE,
                  BACKFILL_UNVERIFIED, BACKFILL_AMBIGUOUS, BACKFILL_UNRECOVERABLE)

#: ``master_data.source``.
MASTER_DATA_SERVICE = "master_data_service"
MASTER_DATA_DECLARATION = "protagonist_declaration"
#: The marker family and derivations the master-data block is read from.
MASTER_DATA_FAMILY = "master_data"
MASTER_DATA_MATCH_DERIVATION = "master_data_match"
PROTAGONIST_DECLARATION_DERIVATION = "protagonist_declaration"

SEATS = ("subject", "object")

#: WHY the registrant holds a seat, read from the edge's own chain events (MAJOR-2, G1). The
#: seating reason decides the record BEFORE any placement: a registrant seated by a declared
#: self-reference token is ``engine:self_ref_token`` even where its name is also written.
SEAT_SELF_REFERENCE = "self_reference"
SEAT_DOCUMENT = "document"
#: the producers' reason codes (``endpoint_type_binding`` / ``sibling_vote``), engine vocabulary
_SUBJECT_COREFERENCE = "subject_coreference"
_OBJECT_COREFERENCE = "object_coreference"
_SUBJECT_GATE = "subject_gate"
_LIST_REGISTRANT = "registrant"
#: ``seat_basis`` for a registrant put into a seat no candidate filled (``_dependency_seating``)
_PROTAGONIST_EMPTY_SEAT = "protagonist:empty_seat"
_NOMINAL_SEATING = "nominal_seating"


# ------------------------------------------------------------------ small pieces

def span_of(value: Any) -> Optional[Span]:
    """``[s, e]`` / ``(s, e)`` / ``{"char_start", "char_end"}`` as a span, else ``None``."""
    if value is None:
        return None
    try:
        if isinstance(value, Mapping):
            s, e = int(value["char_start"]), int(value["char_end"])
        else:
            s, e = int(value[0]), int(value[1])
    except (KeyError, TypeError, ValueError, IndexError):
        return None
    return (s, e) if 0 <= s < e else None


def token(record: str, span: Span) -> Dict[str, Any]:
    """``{surface, span}`` — the input text at ``span`` and the span itself."""
    return {"surface": record[span[0]:span[1]], "span": [int(span[0]), int(span[1])]}


def _placed(record: str, span: Span, basis: str, origin: str) -> Dict[str, Any]:
    return {"basis": basis, "origin": origin, "span": [int(span[0]), int(span[1])],
            "surface": record[span[0]:span[1]]}


def _unplaced(basis: str, origin: str) -> Dict[str, Any]:
    return {"basis": basis, "origin": origin, "span": None, "surface": None}


def _ws_pattern(parts: Sequence[str], joiner: str) -> Optional["re.Pattern[str]"]:
    parts = [p for p in parts if p]
    if not parts:
        return None
    return re.compile(r"(?<!\w)" + joiner.join(re.escape(p) for p in parts) + r"(?!\w)", re.IGNORECASE)


def written_hits(record: str, window: Span, forms: Iterable[str],
                 brand_symbols: Sequence[str] = ()) -> List[Span]:
    """Every DISTINCT whole-token occurrence of any written form inside ``window`` (G1 r2 N2).

    Tiers, first non-empty wins: as written (case and all, whitespace-tolerant); then
    case-insensitive (the ``edge_spans`` fold); then with the pack's declared brand symbols
    optional. A hit lying inside a longer hit is the same mention and is dropped. More than
    one hit means the window does not say WHICH occurrence the endpoint is: the caller lists
    them, never takes the leftmost ("Services" the offering vs "services" the noun)."""
    ws, we = window
    text = record[ws:we]
    forms = [str(f) for f in forms if str(f or "").strip()]

    def _tier(flags: int, joiner: str, prep: Callable[[str], Optional[List[str]]]) -> List[Span]:
        found = set()
        for form in forms:
            parts = prep(form)
            if not parts:
                continue
            pat = re.compile(r"(?<!\w)" + joiner.join(re.escape(p) for p in parts) + r"(?!\w)", flags)
            found.update(m.span() for m in pat.finditer(text) if m.end() > m.start())
        outer = [h for h in found if not any(o != h and o[0] <= h[0] and h[1] <= o[1] for o in found)]
        return sorted((ws + a, ws + b) for a, b in outer)

    hits = _tier(0, r"[\s\u00a0]+", lambda f: f.split())
    if not hits:
        hits = _tier(re.IGNORECASE, r"[\s\u00a0]+", lambda f: f.split())
    if not hits and brand_symbols:
        sym = "".join(re.escape(x) for x in brand_symbols if x)
        if sym:
            strip = re.compile(f"[{sym}]")
            hits = _tier(re.IGNORECASE, rf"[\s\u00a0{sym}]*",
                         lambda f: strip.sub(" ", f).split() if strip.sub("", f) != f else None)
    return hits


def written_in(record: str, window: Span, forms: Iterable[str],
               brand_symbols: Sequence[str] = ()) -> Optional[Span]:
    """The first whole-token occurrence of any written form inside ``window``.

    Exact (whitespace-tolerant, case-insensitive: the ``edge_spans`` rule) first. Then the
    same forms with the pack's DECLARED brand symbols treated as optional, so a surface
    carrying a symbol the text omits ("<name>®" against "<name>") is found. The span
    returned is always where the text is written; the caller records that text."""
    ws, we = window
    text = record[ws:we]
    forms = [str(f) for f in forms if str(f or "").strip()]
    best: Optional[Span] = None
    for form in forms:
        pat = _ws_pattern(form.split(), r"[\s ]+")
        m = pat.search(text) if pat is not None else None
        if m is not None and (best is None or m.span() < best):
            best = m.span()
    if best is None and brand_symbols:
        sym = "".join(re.escape(s) for s in brand_symbols if s)
        if sym:
            strip = re.compile(f"[{sym}]")
            for form in forms:
                parts = strip.sub(" ", form).split()
                if strip.sub("", form) == form:
                    continue
                pat = _ws_pattern(parts, rf"[\s {sym}]*")
                m = pat.search(text) if pat is not None else None
                if m is not None and (best is None or m.span() < best):
                    best = m.span()
    return None if best is None else (ws + best[0], ws + best[1])


def self_reference_spans(record: str, window: Span, self_re: Optional["re.Pattern[str]"]) -> List[Span]:
    """Every declared self-reference token in ``window``, leftmost first.

    ``self_re`` is the producers' one construction (``_self_reference_regex``), which they
    run on ``text.lower()``; the leftmost match is what their ``self_re.search`` returned.
    Lower-casing that changes length (rare Unicode) falls back to the same pattern,
    case-insensitive, on the original text, so offsets always index ``record``."""
    if self_re is None:
        return []
    ws, we = window
    seg = record[ws:we]
    low = seg.lower()
    from kgspin_core.execution import _self_reference_case as _src_case
    if len(low) == len(seg):
        hits = [(ws + m.start(), ws + m.end()) for m in _src_case.finditer(self_re, low, seg)]
    elif isinstance(self_re, _src_case.SelfReferenceRe):     # BUG-979: a sensitive token reads the written text
        hits = [(ws + m.start(), ws + m.end()) for m in self_re.finditer_written(seg)]
    else:
        pat = re.compile(self_re.pattern, re.IGNORECASE)
        hits = [(ws + m.start(), ws + m.end()) for m in pat.finditer(seg)]
    return [h for h in hits if h[1] > h[0]]


def is_self_reference(record: str, span: Span, self_re: Optional["re.Pattern[str]"]) -> bool:
    """The text at ``span`` is one declared self-reference token, alone or after ONE leading
    word (a determiner-led recorded form such as "the <token>"). A name that merely ends in
    a token word ("<Name> <token>") is two words before it and is not one."""
    if self_re is None:
        return False
    from kgspin_core.execution import _self_reference_case as _src_case
    written = record[span[0]:span[1]].split()
    words = record[span[0]:span[1]].lower().split()
    return any(_src_case.fullmatch(self_re, " ".join(words[k:]), " ".join(written[k:])) is not None
               for k in range(min(2, len(words))))


# ------------------------------------------------------------------ sentences

class SentenceWindows:
    """The FULL input sentence(s) a quote was cut from.

    A producer writes ``sentence["text"][:N]``; the quote names every real layout sentence
    whose text starts with it (the lookup ``SentenceIndex.quote_spans`` and
    ``sieve_relationships`` already make). A synthetic clause's quote is its source block,
    which is its own window. Windows are INPUT spans; a sentence that does not map (text the
    engine inserted) contributes none."""

    def __init__(self, sentences: Sequence[Mapping[str, Any]],
                 to_input: Callable[[int, int], Optional[Span]]) -> None:
        self._real: List[Tuple[str, Span]] = []
        self._source: Dict[str, List[Span]] = {}
        for sent in sentences or ():
            if sent.get("synthetic"):
                src = str(sent.get("source_text") or "")
                sp = span_of(sent.get("source_span"))
                if src and sp is not None:
                    self._source.setdefault(src, []).append(sp)
                continue
            try:
                mapped = to_input(int(sent.get("start", 0)), int(sent.get("end", 0)))
            except (TypeError, ValueError):
                mapped = None
            if mapped is not None:
                self._real.append((str(sent.get("text") or ""), (int(mapped[0]), int(mapped[1]))))
        self._cache: Dict[Tuple[str, bool], List[Span]] = {}

    def of(self, quote: str, *, synthetic_source: bool) -> List[Span]:
        key = (quote, synthetic_source)
        if key not in self._cache:
            if not quote:
                out: List[Span] = []
            elif synthetic_source:
                out = list(self._source.get(quote, ()))
            else:
                out = [sp for text, sp in self._real if text.startswith(quote)]
            self._cache[key] = sorted(set(out))
        return self._cache[key]


# ------------------------------------------------------------------ blocks

def completion_block(rec: Optional[Mapping[str, Any]],
                     to_input: Callable[[int, int], Optional[Span]]) -> Optional[Dict[str, Any]]:
    """The completion record (LAYOUT offsets, written at ``admit``) in INPUT offsets."""
    if not rec:
        return None

    def _map(value: Any) -> Optional[List[int]]:
        sp = span_of(value)
        if sp is None:
            return None
        try:
            mapped = to_input(sp[0], sp[1])
        except (TypeError, ValueError, IndexError):
            return None
        return None if mapped is None else [int(mapped[0]), int(mapped[1])]

    return {"marked": rec.get("marked"), "marked_span": _map(rec.get("marked_span")),
            "extended_span": _map(rec.get("extended_span")),
            "fn": rec.get("fn"), "stop_reason": rec.get("stop_reason"),
            "completed": rec.get("completed")}


def validation_block(verdict: Optional[Mapping[str, Any]], seat: str,
                     to_input: Callable[[int, int], Optional[Span]]) -> Optional[Dict[str, Any]]:
    """The agentic validator's verdict for one seat (its spans index the LAYOUT text)."""
    if not isinstance(verdict, Mapping):
        return None
    sp = span_of(verdict.get(f"{seat}_span"))
    mapped = None
    if sp is not None:
        try:
            m = to_input(sp[0], sp[1])
        except (TypeError, ValueError, IndexError):
            m = None
        mapped = None if m is None else [int(m[0]), int(m[1])]
    return {"verified": verdict.get("evidence_status") == "verified",
            "evidence_status": verdict.get("evidence_status"),
            "reason": verdict.get("reason"), "match_span": mapped}


def master_data_block(members: Sequence[Any], *, record: str,
                      member_span: Callable[[Any], Optional[Span]],
                      service_records: Optional[Mapping[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Master data's part in the endpoint's typing, from its identity group's markers.

    A service match names the matched candidate (surface and document span) and the
    service record's OWN ``confidence`` — ``None`` when the record carries none, never the
    marker's 1.0 default or the bundle weight. The bundle's protagonist declaration is
    reported as such, with no match fields."""
    by_id: Dict[str, Any] = {}
    for rec in dict(service_records or {}).values():
        if isinstance(rec, Mapping) and rec.get("id") is not None:
            by_id.setdefault(str(rec["id"]), rec)
    declared = None
    for member in members:
        markers = member.markers.all() if getattr(member, "markers", None) is not None else ()
        for mk in markers:
            if str(getattr(mk, "family", "")) != MASTER_DATA_FAMILY:
                continue
            mech = str(getattr(getattr(mk, "derivation", None), "mechanism", "") or "")
            if mech == MASTER_DATA_MATCH_DERIVATION:
                detail = dict(getattr(mk.derivation, "detail", {}) or {})
                rid = detail.get("record")
                rec = by_id.get(str(rid)) if rid is not None else None
                conf = rec.get("confidence") if isinstance(rec, Mapping) else None
                sp = member_span(member)
                return {"source": MASTER_DATA_SERVICE,
                        "match_surface": (record[sp[0]:sp[1]] if sp is not None
                                          else str(member.attributes.get("surface") or "")),
                        "match_span": None if sp is None else [int(sp[0]), int(sp[1])],
                        "confidence": float(conf) if isinstance(conf, (int, float)) else None,
                        "record": rid}
            if mech == PROTAGONIST_DECLARATION_DERIVATION and declared is None:
                declared = {"source": MASTER_DATA_DECLARATION, "match_surface": None,
                            "match_span": None, "confidence": None, "record": None}
    return declared


def seat_reason(seat: str, chain: Iterable[Tuple[str, Mapping[str, Any]]]) -> Optional[Dict[str, Any]]:
    """The registrant's seating reason for ``seat``, from the edge's chain events
    (``(mechanism, inputs)`` pairs, ``EventIndex.edge_events``), or ``None``.

    * ``endpoint_type_binding`` ``self_reference`` (the registrant seated where a
      resolved self-reference stands, on either seat; it names the token) and, in a ledger written before
      that change, ``subject_coreference`` (trigger lever 2) / ``object_coreference`` →
      :data:`SEAT_SELF_REFERENCE`;
    * ``endpoint_type_binding`` ``subject_gate`` (the registrant takes a seat a refused subject
      left) and a list unit's ``sibling_vote`` with ``subject_basis: registrant`` →
      :data:`SEAT_DOCUMENT`.

    A self-reference read by a lever names no offset, and lever 2 reads a slice of the sentence
    (the head before the trigger, or the parse's subject phrase) the edge does not carry, so the
    caller searches the sentence and emits ``candidates`` unless exactly one token stands there."""
    for mech, inputs in chain:
        if not isinstance(inputs, Mapping):
            continue
        code = inputs.get("reason_code")
        if mech == "endpoint_type_binding" and inputs.get("seat") == seat:
            if code in (SEAT_SELF_REFERENCE, _SUBJECT_COREFERENCE if seat == "subject" else _OBJECT_COREFERENCE):
                tok = inputs.get("self_reference")
                return {"reason": SEAT_SELF_REFERENCE, "token": str(tok) if tok else None}
            if code == _SUBJECT_GATE and seat == "subject":
                return {"reason": SEAT_DOCUMENT, "token": None}
        if mech == "sibling_vote" and seat == "subject" and inputs.get("subject_basis") == _LIST_REGISTRANT:
            return {"reason": SEAT_DOCUMENT, "token": None}
    return None


class SeatReasonIndex:
    """Per-edge seating reasons, read from the run's events once (G1 r2 N1).

    ``EventIndex.edge_events`` (``chain_ix``) cannot carry them: it reaches only the edge's
    REAL sentences (a signature-block clause is synthetic) and keys formation events by
    (predicate, sentence), so two edges of one predicate in one sentence share them. This index
    is used for the seat reason only; ``chain_ix`` (reads, decision payload) is untouched.

    Per edge and seat: the ``seat_basis`` event naming the registrant in that seat
    (predicate, sentence — synthetic included — seat, object id) says the registrant was put
    into an EMPTY seat; the reason is the explaining event of the same predicate, sentence and
    seat: ``endpoint_type_binding`` ``subject_coreference`` / ``object_coreference`` (a
    self-reference; the object lever names its token), ``subject_gate``, or ``nominal_seating``
    with ``agent_filled_by`` (document level). A list unit's registrant seat is its own
    ``sibling_vote`` (subject, predicate, object) with ``subject_basis: registrant``."""

    def __init__(self, events: Sequence[Any], sentences: Sequence[Mapping[str, Any]]) -> None:
        self._seated: Dict[Tuple[Any, Any, Any, str], str] = {}
        self._why: Dict[Tuple[Any, Any, Any], List[Tuple[str, Mapping[str, Any]]]] = {}
        self._list_registrant: set = set()
        for e in events:
            if str(getattr(e, "outcome", "")) != "applied":
                continue
            mech = str(getattr(e, "mechanism", ""))
            inp = getattr(e, "inputs", None) or {}
            if not isinstance(inp, Mapping):
                continue
            pred, at = inp.get("predicate"), inp.get("sentence_index")
            if mech == "seat_basis" and getattr(e, "object_id", None):
                self._seated[(pred, at, inp.get("seat"), str(e.object_id))] = str(inp.get("basis"))
            elif mech == "endpoint_type_binding" and inp.get("seat"):
                self._why.setdefault((pred, at, inp.get("seat")), []).append((mech, inp))
            elif mech == _NOMINAL_SEATING and inp.get("agent_filled_by") and inp.get("agent_seat"):
                self._why.setdefault((pred, at, inp.get("agent_seat")), []).append((mech, inp))
            elif mech == "sibling_vote" and inp.get("subject_basis") == _LIST_REGISTRANT:
                self._list_registrant.add((str(inp.get("subject")), str(pred), str(inp.get("object"))))
        self._real: List[Tuple[str, int]] = []
        self._synth: Dict[str, List[int]] = {}
        for sent in sentences or ():
            try:
                idx = int(sent["index"])
            except (KeyError, TypeError, ValueError):
                continue
            if sent.get("synthetic"):
                self._synth.setdefault(str(sent.get("source_text") or ""), []).append(idx)
                # the synthetic clause's own text is a quote some producers cut too
                self._real.append((str(sent.get("text") or ""), idx))
            else:
                self._real.append((str(sent.get("text") or ""), idx))

    def sentences_of(self, quote: str, *, synthetic_source: bool) -> List[int]:
        if not quote:
            return []
        out = list(self._synth.get(quote, ())) if synthetic_source else []
        out += [i for text, i in self._real if text.startswith(quote)]
        return sorted(set(out))

    def reason(self, rel: Mapping[str, Any], seat: str, registrant: str) -> Optional[Dict[str, Any]]:
        pred = str(rel.get("predicate"))
        if seat == "subject" and (str(rel.get("subject")), pred, str(rel.get("object"))) in self._list_registrant:
            return {"reason": SEAT_DOCUMENT, "token": None}
        for at in self.sentences_of(str(rel.get("evidence") or ""),
                                    synthetic_source=bool(rel.get("evidence_is_synthetic_source"))):
            basis = self._seated.get((pred, at, seat, registrant))
            if basis is None:
                continue
            whys = self._why.get((pred, at, seat), [])
            if basis != _PROTAGONIST_EMPTY_SEAT:
                # A resolved self-reference seats the registrant as an ordinary
                # candidate, by position or by the parse; its own event names the token it stood on
                found = seat_reason(seat, [(m, i) for m, i in whys
                                           if i.get("reason_code") == SEAT_SELF_REFERENCE])
                if found is not None:
                    return found
                continue
            found = seat_reason(seat, whys)
            if found is not None:
                return found
            if any(m == _NOMINAL_SEATING for m, _ in whys):
                return {"reason": SEAT_DOCUMENT, "token": None}
        return None


def member_forms(members: Sequence[Any], completion: Optional[Mapping[str, Any]] = None) -> List[str]:
    """Every form the endpoint is WRITTEN in, for the provenance search only (C5c).

    ``edge_spans``' own list (surface + aliases) is left exactly as it is — the old span fields
    must not move. This one adds each member's recorded ``written_forms`` and the MARKED text a
    span completion presented under a longer name (``completion.marked``): the text the producer
    read, which admit's presentation replaced on ``surface``."""
    forms: List[str] = []
    for m in members:
        a = getattr(m, "attributes", {}) or {}
        forms.append(str(a.get("surface") or ""))
        forms.extend(str(x) for x in a.get("aliases") or ())
        forms.extend(str(x) for x in a.get("written_forms") or ())
    if completion and completion.get("marked"):
        forms.append(str(completion["marked"]))
    return [f for f in dict.fromkeys(forms) if f.strip()]


def _self_ref_record(record: str, windows: Sequence[Span], self_re: Optional["re.Pattern[str]"],
                     reason: Mapping[str, Any], seat_span: Optional[Span],
                     declaration: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    tok = str(reason.get("token") or "").lower().strip()
    hits = sorted({h for w in windows for h in self_reference_spans(record, w, self_re)
                   if not tok or record[h[0]:h[1]].lower().strip() == tok})
    if len(hits) == 1:
        origin = ORIGIN_EXPORT_RECORDED if seat_span == hits[0] else ORIGIN_ENGINE
        rec = _placed(record, hits[0], ENGINE_SELF_REF_TOKEN, origin)
        rec["resolving_token"] = token(record, hits[0])
        return rec
    if hits:
        rec = _unplaced(ENGINE_SELF_REF_TOKEN, ORIGIN_ENGINE)
        rec["candidates"] = [token(record, h) for h in hits]
        return rec
    # the token stands in no input text: a synthetic clause the engine wrote (signature render)
    rec = _unplaced(ENGINE_DOCUMENT_PROTAGONIST, ORIGIN_ENGINE)
    rec["declaration"] = dict(declaration) if declaration else {"surface": None, "span": None}
    if reason.get("token"):
        rec["resolving_token"] = {"surface": str(reason["token"]), "span": None}
    return rec


# ------------------------------------------------------------------ the record

def endpoint_record(*, record: str, seat_span: Any, windows: Sequence[Span],
                    mentions: Sequence[Span], forms: Sequence[str],
                    brand_symbols: Sequence[str] = (),
                    is_protagonist: bool = False,
                    self_re: Optional["re.Pattern[str]"] = None,
                    declaration: Optional[Mapping[str, Any]] = None,
                    validation: Optional[Mapping[str, Any]] = None,
                    completion: Optional[Mapping[str, Any]] = None,
                    master_data: Optional[Mapping[str, Any]] = None,
                    reason: Optional[Mapping[str, Any]] = None,
                    seat_span_basis: Optional[str] = None) -> Dict[str, Any]:
    """One seat's record.

    The registrant is routed by its SEATING REASON first (:func:`seat_reason`, MAJOR-2): a
    self-reference seat names the token (one in the window: its span; several: ``candidates``);
    a document-level seat names the declaration — whatever names the sentence also writes. A
    registrant with no recorded reason is placed only from a RECORDED mention in the window (a
    written form of its name that no candidate recorded is not what seated it), else from the
    leftmost declared token (the ``type_signature`` producer's ``self_re.search`` over the whole
    sentence), else the declaration; a recorded span the old export found only as a written form
    (``seat_span_basis == "written_form"``) is kept only when no token stands in the window.

    Every other endpoint, in the RCA's precedence:

    1. the span ``edge_spans`` already placed → ``export_recorded``;
    2. a recorded mention, else a written form, in each window (the full sentence(s) the
       quote was cut from) → one distinct span: ``engine:mention``; several:
       ``engine:ambiguous`` with every candidate;
    3. the registrant: a declared self-reference token in the window(s) →
       ``engine:self_ref_token`` (leftmost, as the producer's search; ``candidates`` when
       several); in several duplicate windows → ``engine:ambiguous``; none →
       ``engine:document_protagonist`` with the declaration;
    4. an agentic seat the validator located → ``engine:agentic_validated``; not located →
       ``engine:unverified``;
    5. otherwise ``engine:unrecoverable``.
    """
    placed = span_of(seat_span)
    if is_protagonist and reason is not None:
        if reason.get("reason") == SEAT_SELF_REFERENCE:
            rec = _self_ref_record(record, windows, self_re, reason, placed, declaration)
        else:
            rec = _unplaced(ENGINE_DOCUMENT_PROTAGONIST, ORIGIN_ENGINE)
            rec["declaration"] = dict(declaration) if declaration else {"surface": None, "span": None}
        return _finish(rec, validation, completion, master_data)
    if is_protagonist and placed is not None and seat_span_basis == "written_form" and any(
            self_reference_spans(record, w, self_re) for w in windows):
        placed = None
    if placed is not None:
        if is_protagonist and is_self_reference(record, placed, self_re):
            rec = _placed(record, placed, ENGINE_SELF_REF_TOKEN, ORIGIN_EXPORT_RECORDED)
            rec["resolving_token"] = token(record, placed)
        else:
            rec = _placed(record, placed, ENGINE_MENTION, ORIGIN_EXPORT_RECORDED)
    else:
        found: List[Span] = []
        for w in windows:
            inside = [m for m in mentions if w[0] <= m[0] and m[1] <= w[1]]
            if inside:
                # a RECORDED mention of this identity: every one is the endpoint itself
                found.append(min(inside))
            elif not is_protagonist:
                found.extend(written_hits(record, w, forms, brand_symbols))
        distinct = sorted(set(found))
        if len(distinct) == 1:
            sp = distinct[0]
            if is_protagonist and is_self_reference(record, sp, self_re):
                rec = _placed(record, sp, ENGINE_SELF_REF_TOKEN, ORIGIN_ENGINE)
                rec["resolving_token"] = token(record, sp)
            else:
                rec = _placed(record, sp, ENGINE_MENTION, ORIGIN_ENGINE)
        elif distinct:
            rec = _unplaced(ENGINE_AMBIGUOUS, ORIGIN_ENGINE)
            rec["candidates"] = [token(record, sp) for sp in distinct]
        elif is_protagonist:
            per_window = [h for h in (self_reference_spans(record, w, self_re) for w in windows) if h]
            if len(per_window) == 1:
                hits = per_window[0]
                rec = _placed(record, hits[0], ENGINE_SELF_REF_TOKEN, ORIGIN_ENGINE)
                rec["resolving_token"] = token(record, hits[0])
                if len(hits) > 1:
                    rec["candidates"] = [token(record, h) for h in hits]
            elif per_window:
                rec = _unplaced(ENGINE_AMBIGUOUS, ORIGIN_ENGINE)
                rec["candidates"] = [token(record, h[0]) for h in per_window]
            else:
                rec = _unplaced(ENGINE_DOCUMENT_PROTAGONIST, ORIGIN_ENGINE)
                rec["declaration"] = dict(declaration) if declaration else {"surface": None, "span": None}
        elif validation is not None and validation.get("match_span"):
            sp = span_of(validation["match_span"])
            rec = (_placed(record, sp, ENGINE_AGENTIC_VALIDATED, ORIGIN_ENGINE)
                   if sp is not None and sp[1] <= len(record) else
                   _unplaced(ENGINE_UNVERIFIED, ORIGIN_ENGINE))
        elif validation is not None:
            rec = _unplaced(ENGINE_UNVERIFIED, ORIGIN_ENGINE)
        else:
            rec = _unplaced(ENGINE_UNRECOVERABLE, ORIGIN_ENGINE)
    return _finish(rec, validation, completion, master_data)


def _finish(rec: Dict[str, Any], validation: Optional[Mapping[str, Any]],
            completion: Optional[Mapping[str, Any]],
            master_data: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    if validation is not None:
        rec["validation"] = dict(validation)
    if completion:
        rec["completion"] = {k: v for k, v in completion.items() if k != "marked"}
        rec["completion"].update(completion_scope(rec.get("span"), completion))
    if master_data:
        rec["master_data"] = dict(master_data)
    return rec


def completion_scope(edge_span: Any, completion: Mapping[str, Any]) -> Dict[str, Any]:
    """Where the name was derived, relative to THIS edge. The completion is the admitted
    ENTITY's, read at one occurrence: ``derivation_span`` is that occurrence (``extended_span``, else
    ``marked_span``); ``scope`` is ``"edge"`` when it is the edge's own mention (the endpoint's ``span`` overlaps
    it) and ``"entity"`` otherwise (another occurrence, or none recorded), so an auditor never has to infer that
    the name came from elsewhere."""
    derived = span_of(completion.get("extended_span")) or span_of(completion.get("marked_span"))
    own = span_of(edge_span)
    on_edge = derived is not None and own is not None and own[0] < derived[1] and derived[0] < own[1]
    return {"scope": "edge" if on_edge else "entity",
            "derivation_span": None if derived is None else [int(derived[0]), int(derived[1])]}


def _norm(text: str) -> str:
    return " ".join(str(text or "").split()).casefold()


def names_endpoint(text: str, basis: str, forms: Sequence[str], self_re: Optional["re.Pattern[str]"],
                   brand_symbols: Sequence[str] = ()) -> bool:
    """Does ``text`` (the input at a placed span) actually NAME the endpoint (G1 r2 N2)?

    A self-reference basis: the text is a declared self-reference (:func:`is_self_reference`).
    Any other: the text is one of the endpoint's written forms, or the leading part of one (a
    span recorded at detection, before completion — ``entity_occurrences``' ``leading``), under
    the ``edge_spans`` fold (whitespace, case), with the pack's brand symbols optional."""
    if basis == ENGINE_SELF_REF_TOKEN:
        return self_re is None or is_self_reference(text, (0, len(text)), self_re)
    sym = "".join(re.escape(x) for x in brand_symbols if x)
    fold = (lambda t: _norm(re.sub(f"[{sym}]", " ", t))) if sym else _norm
    got = {_norm(text), fold(text)}
    for f in forms:
        for want in {_norm(f), fold(f)}:
            if want and any(g and (g == want or want.startswith(g)) for g in got):
                return True
    return False


def invariant_failures(record: str, prov: Mapping[str, Any], *,
                       forms: Optional[Mapping[str, Sequence[str]]] = None,
                       self_re: Optional["re.Pattern[str]"] = None,
                       brand_symbols: Sequence[str] = (),
                       origins: Sequence[str] = (ORIGIN_ENGINE,)) -> List[str]:
    """The span-correctness invariant (D3, 100 %) for records of ``origins``.

    1. every span's text is its recorded surface (and so is every token, match, extension,
       candidate; a completion with no extension reads ``completed`` at ``marked_span``);
    2. (G1 r2 N2) with ``forms`` given — the seat's written forms — every placed span and
       candidate NAMES the endpoint (:func:`names_endpoint`); a self-reference token is a
       declared self-reference. Check 1 holds by construction (the surface is read off the
       span); check 2 is the one that can fail."""
    bad: List[str] = []

    def check(where: str, span: Any, surface: Any) -> None:
        sp = span_of(span)
        if sp is None:
            return
        if sp[1] > len(record) or record[sp[0]:sp[1]] != surface:
            bad.append(where)

    def names(where: str, span: Any, basis: str, seat_forms: Sequence[str]) -> None:
        sp = span_of(span)
        if sp is None or sp[1] > len(record):
            return
        if not names_endpoint(record[sp[0]:sp[1]], basis, seat_forms, self_re, brand_symbols):
            bad.append(f"{where}:names")

    for seat in SEATS:
        rec = prov.get(seat) or {}
        if rec.get("origin") not in origins:
            continue
        if forms is not None:
            seat_forms = list(forms.get(seat) or ())
            names(f"{seat}.span", rec.get("span"), rec.get("basis", ""), seat_forms)
            tok = rec.get("resolving_token") or {}
            names(f"{seat}.resolving_token", tok.get("span"), ENGINE_SELF_REF_TOKEN, ())
            for k, cand in enumerate(rec.get("candidates") or ()):
                sp = span_of(cand.get("span"))
                if sp is None or sp[1] > len(record):
                    continue
                text = record[sp[0]:sp[1]]
                # a candidate is either a written form of the endpoint or a declared token
                if not (names_endpoint(text, ENGINE_MENTION, seat_forms, self_re, brand_symbols)
                        or (self_re is not None and is_self_reference(text, (0, len(text)), self_re))):
                    bad.append(f"{seat}.candidates[{k}]:names")
        check(f"{seat}.span", rec.get("span"), rec.get("surface"))
        tok = rec.get("resolving_token") or {}
        check(f"{seat}.resolving_token", tok.get("span"), tok.get("surface"))
        md = rec.get("master_data") or {}
        if md.get("match_span") is not None:
            check(f"{seat}.master_data", md.get("match_span"), md.get("match_surface"))
        comp = rec.get("completion") or {}
        # the record holds its own name: ``completed`` is the text at ``extended_span``, else at ``marked_span``
        # (checking only an extension let a marked span shorter than the unextended name through)
        if comp.get("extended_span") is not None:
            check(f"{seat}.completion", comp.get("extended_span"), comp.get("completed"))
        elif comp.get("marked_span") is not None:
            check(f"{seat}.completion.marked", comp.get("marked_span"), comp.get("completed"))
        for k, cand in enumerate(rec.get("candidates") or ()):
            check(f"{seat}.candidates[{k}]", cand.get("span"), cand.get("surface"))
    return bad


__all__ = [
    "ENDPOINT_PROVENANCE_KEY", "ENDPOINT_PROVENANCE_MECHANISM", "FORMAT", "COMPLETION_RECORD_KEY",
    "ORIGINS", "ORIGIN_ENGINE", "ORIGIN_EXPORT_RECORDED", "ORIGIN_BACKFILL",
    "BASES", "RESIDUAL_BASES", "RESERVED_BASES", "SEAT_SELF_REFERENCE", "SEAT_DOCUMENT",
    "ENGINE_MENTION", "ENGINE_SELF_REF_TOKEN", "ENGINE_DOCUMENT_PROTAGONIST", "ENGINE_SPAN_COMPLETION",
    "ENGINE_AGENTIC_VALIDATED", "ENGINE_MASTER_DATA", "ENGINE_UNVERIFIED", "ENGINE_AMBIGUOUS",
    "ENGINE_UNRECOVERABLE",
    "BACKFILL_SELF_REF_TOKEN", "BACKFILL_DOCUMENT_PROTAGONIST", "BACKFILL_EXPORTED_NAME_AT_OFFSET",
    "BACKFILL_SURFACE_IN_SENTENCE", "BACKFILL_UNVERIFIED", "BACKFILL_AMBIGUOUS", "BACKFILL_UNRECOVERABLE",
    "MASTER_DATA_SERVICE", "MASTER_DATA_DECLARATION",
    "SEATS", "SentenceWindows", "span_of", "token", "written_in", "self_reference_spans",
    "is_self_reference", "seat_reason", "SeatReasonIndex", "member_forms", "written_hits",
    "names_endpoint", "completion_block", "validation_block", "master_data_block",
    "endpoint_record", "invariant_failures",
]
