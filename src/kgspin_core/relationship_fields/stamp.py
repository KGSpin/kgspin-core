"""Where the deterministic path writes relationship fields and the mentions record (EXPERIMENTAL): the end of ``admit``.

:func:`stamp_admitted` is the one call site. It runs after every admission decision and after the shipped spans are in
document offsets, reads only what was admitted, and decides nothing about an edge: an edge's subject, predicate,
object and confidence are never read for a decision and never changed. A bundle that declares no field and does not
switch the mentions record on returns its edges untouched (same objects, no event, no parse).

Each admitted edge of a predicate that declares fields gets ``fields``: its stating sentence's entries
(:mod:`.fillers`) in the interface's canonical payload form (``kgspin_interface.relationship_fields``,
``assertion_fields_container``), so the writer can put them on the edge's assertion as they are.

THE STATING SENTENCE is the whole layout sentence the edge was formed in, read from the document (input) text at that
sentence's place, never the edge's ``evidence`` quote, which its producer cut to a fixed length. It is found the way
``sieve_relationships`` recovers a sentence (:func:`stating_sentence`): an edge formed across sentences reads the
stretch its formation covers (``sentence_indexes``); any other edge reads the layout sentence its evidence opens
(compared up to whitespace, the equality the evidence offsets use) and that holds every endpoint the engine placed;
when the quote opens several sentences, the one of them that does. A quote that opens none, one sentence that does
not hold the endpoints, several that the endpoints do not tell apart, or a clause the layout pass wrote (a signature or officer-table render, which has no place in the document) gives no sentence: the run
record says which (``fields_sentence_unlocated``, ``fields_sentence_ambiguous``, ``fields_sentence_synthetic``) and
no field is written, as a wrong value is worse than none.

THE ENDPOINTS are read where the engine placed them, the edge's ``endpoint_provenance`` record
(:mod:`kgspin_core.execution._endpoint_provenance`, :func:`endpoint_span`): each seat's mention in the full sentence
the quote was cut from, so an endpoint written after the cut, or in a quote two sentences share, still has its place.
A seat that record leaves unplaced has none, and an edge with an unplaced endpoint gets no frame.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from kgspin_interface.relationship_fields import (
    MAX_AUXILIARIES, MAX_EDGE_IDS, MAX_EDGE_VERBS, MAX_LABELS, MAX_MENTIONS, MentionsRecord,
    assertion_fields_container)

from kgspin_core.execution._endpoint_provenance import ENDPOINT_PROVENANCE_KEY
from kgspin_core.execution._evidence_offsets import LayoutOffsetMap, normalise_ws
from kgspin_core.flow._rel_producers import SENTENCE_INDEXES_KEY, SENTENCES_APART_KEY
from kgspin_core.relationship_fields.data import SERVICE_KEY, FieldsData
from kgspin_core.relationship_fields.declared import declared_fields, mentions_settings
from kgspin_core.relationship_fields.fillers import (
    Grammar, StatingSentence, Tok, auxiliaries_of, fill, frame_of, tokens_of)

__all__ = ["FIELDS_KEY", "FIELDS_MECHANISM", "MENTIONS_MECHANISM", "DOCUMENT_TIME_SERVICE", "stamp_admitted",
           "document_date_of", "grammar_of", "stating_sentence", "endpoint_span", "LayoutSentence", "layout_sentences",
           "SENTENCE_UNLOCATED", "SENTENCE_AMBIGUOUS", "SENTENCE_SYNTHETIC", "FieldsUnavailable",
           "MentionsUnavailable", "at_admit"]

#: the admitted edge's key holding its sentence's field entries (the interface's payload ``fields``)
FIELDS_KEY = "fields"
FIELDS_MECHANISM = "relationship_fields"
MENTIONS_MECHANISM = "mentions_record"
#: the run service carrying the document's own date (ISO-8601), when the caller knows it
DOCUMENT_TIME_SERVICE = "document_time"
#: why an edge has no stating sentence (the run record's reason codes; module docstring)
SENTENCE_UNLOCATED = "fields_sentence_unlocated"
SENTENCE_AMBIGUOUS = "fields_sentence_ambiguous"
SENTENCE_SYNTHETIC = "fields_sentence_synthetic"

Mark = Callable[..., Any]


#: what the run record says of an edge with no stating sentence, by reason code
_NO_SENTENCE = {
    SENTENCE_UNLOCATED: "no layout sentence of the document starts with the edge's evidence and holds its placed "
                        "endpoints",
    SENTENCE_AMBIGUOUS: "several layout sentences start with the edge's evidence and its endpoints do not tell them "
                        "apart",
    SENTENCE_SYNTHETIC: "the edge's sentence is a clause the layout pass wrote (a signature or officer-table render), "
                        "which has no place in the document",
}


class FieldsUnavailable(RuntimeError):
    """The bundle declares relationship fields and the run has no field data: refused, never read as empty."""


class MentionsUnavailable(RuntimeError):
    """The bundle switches the mentions record on in a flow that does not parse: refused by name."""


def document_date_of(services: Mapping[str, Any]) -> Optional[str]:
    """The document's date as ``YYYY``, ``YYYY-MM`` or ``YYYY-MM-DD`` (from the ``document_time`` service), or
    ``None``. A date-only tense needs it; without it no such entry is written."""
    value = services.get(DOCUMENT_TIME_SERVICE)
    if not value:
        return None
    text = str(value)[:10]
    for n in (10, 7, 4):
        head = text[:n]
        if len(head) == n and head.replace("-", "").isdigit():
            return head
    return None


def grammar_of(facts: Any) -> Grammar:
    return Grammar(verb_tags=frozenset(facts.dep["verb_tags"]), auxiliary_tags=frozenset(facts.dep["auxiliary_tags"]),
                   noun_tags=frozenset(facts.dep["noun_tags"]),
                   preposition_labels=frozenset(facts.dep["preposition"]),
                   modifier_labels=frozenset(facts.dep["clausal_modifier"]) | frozenset(facts.dep["preposition"]),
                   conjunct_labels=frozenset(facts.dep["conjunct"]),
                   noun_part_labels=frozenset(facts.dep["name_part"]),
                   subject_labels=frozenset(facts.dep["subject"]),
                   complement_labels=frozenset(facts.dep["statement_complement"]),
                   object_labels=frozenset(facts.dep["object"]), agent_labels=frozenset(facts.dep["passive_agent"]),
                   relative_clause_labels=frozenset(facts.dep["relative_clause"]),
                   pronoun_tags=frozenset(facts.dep["pronoun_tags"]),
                   adposition_tags=frozenset(facts.dep["adposition_tags"]), relative_pronoun=facts.relative_pronoun)


def _pair(value: Any) -> Optional[Tuple[int, int]]:
    if isinstance(value, Mapping):
        value = (value.get("char_start"), value.get("char_end"))
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(
            isinstance(v, int) and not isinstance(v, bool) for v in value) and value[0] < value[1]:
        return int(value[0]), int(value[1])
    return None


@dataclass(frozen=True)
class LayoutSentence:
    """One layout sentence: its index, its span in the document (input) text (``None`` when it touches text the
    layout pass inserted) and whether the layout pass wrote it (a signature or officer-table render, or any sentence
    with no span: it has no place in the document)."""
    index: int
    span: Optional[Tuple[int, int]]
    synthetic: bool = False


def layout_sentences(layout: Mapping[str, Any]) -> List[LayoutSentence]:
    """The layout's sentences in document offsets (``layout_document``: its ``sentences`` and ``inserted_blocks``)."""
    offset_map = LayoutOffsetMap(layout.get("inserted_blocks") or ())
    out = []
    for n, s in enumerate(layout.get("sentences") or ()):
        span = offset_map.to_input(int(s["start"]), int(s["end"]))
        out.append(LayoutSentence(index=int(s.get("index", n)), span=span,
                                  synthetic=bool(s.get("synthetic")) or span is None))
    return out


class _Sentences:
    """The layout sentences of one document, each with its whitespace-normal text, built once per run."""

    def __init__(self, sentences: Sequence[LayoutSentence], record: str) -> None:
        self.record = record
        self.by_index = {s.index: s for s in sentences}
        self.real = [(s.span, normalise_ws(record[s.span[0]:s.span[1]])) for s in sentences
                     if s.span is not None and not s.synthetic]


def endpoint_span(rel: Mapping[str, Any], seat: str) -> Optional[Tuple[int, int]]:
    """Where the engine placed the edge's ``seat`` (``"subject"`` or ``"object"``) in the document: the span of its
    ``endpoint_provenance`` record, ``None`` when that record leaves it unplaced."""
    record = (rel.get(ENDPOINT_PROVENANCE_KEY) or {}).get(seat)
    return _pair(record.get("span")) if isinstance(record, Mapping) else None


def _holds(span: Tuple[int, int], inner: Optional[Tuple[int, int]]) -> bool:
    return inner is not None and span[0] <= inner[0] and inner[1] <= span[1]


def _locate(rel: Mapping[str, Any], table: _Sentences) -> Tuple[Optional[Tuple[int, int]], str]:
    """``(span, "")`` of the edge's stating sentence in the document, or ``(None, reason code)``."""
    if rel.get("evidence_is_synthetic_source"):
        return None, SENTENCE_SYNTHETIC
    indexes = rel.get(SENTENCE_INDEXES_KEY) if int(rel.get(SENTENCES_APART_KEY) or 0) > 0 else None
    if isinstance(indexes, Mapping):
        # formed across sentences: the stretch from the first of its sentences to the last (``_covered_span``)
        idx = [int(v) for v in indexes.values() if v is not None]
        first, last = (table.by_index.get(min(idx)), table.by_index.get(max(idx))) if idx else (None, None)
        if first is None or last is None:
            return None, SENTENCE_UNLOCATED
        if first.span is None or last.span is None or first.synthetic or last.synthetic:
            return None, SENTENCE_SYNTHETIC
        return (first.span[0], last.span[1]), ""
    quote = normalise_ws(str(rel.get("evidence") or ""))
    found: List[Tuple[int, int]] = [span for span, text in table.real if quote and text.startswith(quote)]
    if not found:
        return None, SENTENCE_UNLOCATED
    # the sentence must hold every endpoint the engine placed; of several, the endpoints must pick exactly one
    ends = (endpoint_span(rel, "subject"), endpoint_span(rel, "object"))
    held = [span for span in found if all(e is None or _holds(span, e) for e in ends)]
    if len(held) == 1:
        return held[0], ""
    return None, SENTENCE_UNLOCATED if len(found) == 1 else SENTENCE_AMBIGUOUS


def stating_sentence(rel: Mapping[str, Any], record: str, sentences: Sequence[LayoutSentence] | _Sentences
                     ) -> Tuple[Optional[StatingSentence], str]:
    """The edge's stating sentence (module docstring) and ``""``, or ``None`` and the reason code it has none.
    ``sentences``: the layout's sentences (:func:`layout_sentences`) in the document ``record``."""
    table = sentences if isinstance(sentences, _Sentences) else _Sentences(sentences, record)
    span, why = _locate(rel, table)
    if span is None:
        return None, why
    return StatingSentence(predicate=str(rel.get("predicate") or ""), text=record[span[0]:span[1]], start=span[0],
                           subject=endpoint_span(rel, "subject"), object=endpoint_span(rel, "object")), ""


def sentence_of_span(rel: Mapping[str, Any], record: str, span: Any) -> Optional[StatingSentence]:
    """The stating sentence a run located for an edge, from its document ``span`` (the run record's ``sentence_span``),
    or ``None`` when the run located none."""
    where = _pair(span)
    if where is None or where[1] > len(record):
        return None
    return StatingSentence(predicate=str(rel.get("predicate") or ""), text=record[where[0]:where[1]], start=where[0],
                           subject=endpoint_span(rel, "subject"), object=endpoint_span(rel, "object"))


@dataclass
class _Parser:
    """The run's pinned syntax model, one parse per distinct sentence text."""
    parse: Callable[[str], Any]

    def __post_init__(self) -> None:
        self._cache: Dict[str, Any] = {}

    def tokens(self, text: str, offset: int) -> Tuple[Tok, ...]:
        if text not in self._cache:
            self._cache[text] = self.parse(text)
        return tokens_of(self._cache[text], offset, text)

    def doc(self, text: str) -> Any:
        if text not in self._cache:
            self._cache[text] = self.parse(text)
        return self._cache[text]


def stamp_admitted(rels: List[Dict[str, Any]], *, bundle: Any, services: Mapping[str, Any], record: str,
                   mark: Mark, parse: Callable[[str], Any], facts: Any, model_by: str,
                   layout: Sequence[LayoutSentence], entities: Sequence[Any] = (),
                   sentences: Sequence[Tuple[int, int]] = (), cues: Mapping[str, Tuple[Tuple[int, int], ...]] = {},
                   doc_id: str = "") -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """``(edges, mentions record or None)``: the admitted edges with their ``fields`` written, and the document's
    mentions record when the bundle switches it on. ``mark(mechanism, outcome, reason, **inputs)`` records an event;
    ``parse`` is the run's syntax pipeline; ``facts`` the bound parser facts; ``model_by`` names that model;
    ``layout`` the layout's sentences in document offsets (:func:`layout_sentences`: each edge's stating sentence is
    one of them, or the stretch a formation across sentences covers); ``sentences`` are the document's sentence spans (the mentions record numbers them); ``entities`` the admitted
    entities (a mention on an admitted entity's span is ``linked`` to it); ``cues`` where the document writes the cues of
    each relationship that declares any (:func:`_cues_written`), in document offsets."""
    declared = declared_fields(bundle)
    enabled, labels = mentions_settings(bundle)
    if not declared and not enabled:
        return rels, None
    parser = _Parser(parse)
    grammar = grammar_of(facts)
    table = _Sentences(layout, record)
    out = rels
    if declared:
        data = services.get(SERVICE_KEY)
        if not isinstance(data, FieldsData):
            raise FieldsUnavailable(
                "the bundle declares relationship fields "
                f"({sorted(f'{p}.{f}' for p, fs in declared.items() for f in fs)}) and the run has no field data "
                "(--relationship-fields-data); a declared field is never read as empty")
        titles: Sequence[str] = ()
        if any("title" in fs for fs in declared.values()):
            titles = bundle.lists.require("office_titles", reader=FIELDS_MECHANISM)
        out = _stamp_fields(rels, declared=declared, data=data, grammar=grammar, table=table, parser=parser,
                            cues=cues, titles=titles, document_date=document_date_of(services), mark=mark)
    mentions = None
    if enabled:
        # the edge verbs see through the field data's membership participles; a run with no field data has none
        fields_data = services.get(SERVICE_KEY)
        see_through = (fields_data.folded_words("membership_participles") if isinstance(fields_data, FieldsData)
                       else frozenset())
        mentions = _mentions_record(out, labels=labels, record=record, table=table, parser=parser, grammar=grammar,
                                    see_through=see_through, cues=cues,
                                    sentences=sentences, entities=entities, doc_id=doc_id, by=model_by, mark=mark)
    return out, mentions


def _stamp_fields(rels: List[Dict[str, Any]], *, declared: Mapping[str, Mapping[str, bool]], data: FieldsData,
                  grammar: Grammar, table: _Sentences, parser: _Parser,
                  cues: Mapping[str, Tuple[Tuple[int, int], ...]], titles: Sequence[str],
                  document_date: Optional[str], mark: Mark) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    written = edges = 0
    for rel in rels:
        fields = declared.get(str(rel.get("predicate") or ""))
        if not fields:
            out.append(rel)
            continue
        edges += 1
        sentence, why = stating_sentence(rel, table.record, table)
        if sentence is None:
            mark(FIELDS_MECHANISM, "no_op",
                 f"{rel.get('predicate')!r} {rel.get('subject')!r} -> {rel.get('object')!r}: "
                 f"{_NO_SENTENCE[why]}, so it carries no field", predicate=rel.get("predicate"),
                 subject=rel.get("subject"), object=rel.get("object"), reason_code=why)
            out.append(rel)
            continue
        sentence = replace(sentence, cues=cues.get(sentence.predicate))
        result = fill(sentence, parser.tokens(sentence.text, sentence.start), declared=fields, data=data,
                      grammar=grammar, office_titles=titles, document_date=document_date)
        got = sorted({e.field for e in result.entries})
        mark(FIELDS_MECHANISM, "applied" if result.entries else "no_op",
             f"{rel.get('predicate')!r} {rel.get('subject')!r} -> {rel.get('object')!r}: {len(result.entries)} "
             f"field entr{'y' if len(result.entries) == 1 else 'ies'} ({', '.join(got) or 'none'}) read from its "
             f"stating sentence for the declared {sorted(fields)}", predicate=rel.get("predicate"),
             subject=rel.get("subject"), object=rel.get("object"), declared=sorted(fields), written=got,
             notes=result.notes, by=data.producer, sentence_span=[sentence.start, sentence.end],
             reason_code="fields_read")
        if result.entries:
            container = assertion_fields_container(str(rel.get("predicate")), result.entries)
            rel = {**rel, FIELDS_KEY: list(container.payload["fields"])}
            written += len(result.entries)
        out.append(rel)
    mark(FIELDS_MECHANISM, "applied" if written else "no_op",
         f"SUMMARY: {written} field entr{'y' if written == 1 else 'ies'} on {edges} admitted edge(s) whose predicate "
         f"declares fields (data {data.pin()})", edges=edges, entries=written, data=data.pin(),
         reason_code="fields_summary")
    return out


def _mentions_record(rels: Sequence[Mapping[str, Any]], *, labels: Sequence[str], record: str, table: _Sentences,
                     parser: _Parser, grammar: Grammar, see_through: FrozenSet[str],
                     cues: Mapping[str, Tuple[Tuple[int, int], ...]], sentences: Sequence[Tuple[int, int]], entities: Sequence[Any], doc_id: str,
                     by: str, mark: Mark) -> Optional[Dict[str, Any]]:
    """The document's mentions record (interface ``MentionsRecord``): every span the syntax model labels with a kept
    label in every sentence, and the governing verb of every sentence that carries an admitted edge. A record over any
    interface cap (mentions, edge verb lines, labels, edge ids per line, auxiliaries per line), or one the interface
    refuses for any other reason, is refused whole with a named reason (``mentions_over_cap``, ``mentions_invalid``);
    nothing is cut and the document's run goes on."""
    kept = sorted(set(labels))
    linked = {}
    for obj in entities:
        span = _pair((getattr(obj, "attributes", None) or {}).get("span"))
        if span is not None:
            linked[span] = getattr(obj, "object_id", None)
    mentions: List[Dict[str, Any]] = []
    for number, (a, b) in enumerate(sentences):
        doc = parser.doc(record[a:b])
        for ent in doc.ents:
            if ent.label_ not in kept:
                continue
            s, e = a + ent.start_char, a + ent.end_char
            mentions.append({"text": record[s:e], "span": {"char_start": s, "char_end": e}, "label": ent.label_,
                             "sentence": number, **({"linked": linked[(s, e)]} if linked.get((s, e)) else {})})
    verbs: Dict[Tuple[int, int], Dict[str, Any]] = {}
    for rel in rels:
        sentence, _why = stating_sentence(rel, record, table)
        event = str((rel.get("decision") or {}).get("ledger_event_id") or "")
        if sentence is None or not event:
            continue
        toks = parser.tokens(sentence.text, sentence.start)
        frame = frame_of(toks, replace(sentence, cues=cues.get(sentence.predicate)), grammar, see_through)
        if frame is None or frame.verb is None:
            continue
        number = next((n for n, (a, b) in enumerate(sentences) if a <= sentence.start < b), None)
        if number is None:
            continue
        v = toks[frame.verb]
        key = (number, v.start)
        line = verbs.setdefault(key, {
            "sentence": number, "verb": {"text": v.text, "span": {"char_start": v.start, "char_end": v.end}},
            "auxiliaries": [{"text": toks[i].text, "span": {"char_start": toks[i].start, "char_end": toks[i].end}}
                            for i in auxiliaries_of(toks, v.i, grammar)],
            "morphology": dict(sorted(v.morph.items())), "edge_ids": set()})
        line["edge_ids"].add(event)
    edge_verbs = [{**line, "edge_ids": sorted(line["edge_ids"])} for _, line in sorted(verbs.items())]
    mentions.sort(key=lambda m: (m["span"]["char_start"], m["span"]["char_end"], m["label"]))
    counts = {"mentions": (len(mentions), MAX_MENTIONS), "edge_verbs": (len(edge_verbs), MAX_EDGE_VERBS),
              "labels": (len(kept), MAX_LABELS),
              "edge_ids": (max((len(v["edge_ids"]) for v in edge_verbs), default=0), MAX_EDGE_IDS),
              "auxiliaries": (max((len(v["auxiliaries"]) for v in edge_verbs), default=0), MAX_AUXILIARIES)}
    over = {name: n for name, (n, cap) in counts.items() if n > cap}
    if over:
        said = ", ".join(f"{k} {v} > {counts[k][1]}" for k, v in sorted(over.items()))
        mark(MENTIONS_MECHANISM, "refused",
             f"the mentions record is over the interface's caps ({said}); a record over a cap is refused whole, "
             "never cut, so none is written", over=over,
             caps={k: cap for k, (_n, cap) in counts.items()}, reason_code="mentions_over_cap")
        return None
    digest = "sha256:" + hashlib.sha256(record.encode("utf-8")).hexdigest()
    try:
        rec = MentionsRecord.model_validate({
            "doc_id": doc_id or "document", "doc_text_digest": digest, "by": by, "labels": kept,
            "mentions": mentions, "edge_verbs": edge_verbs})
    except ValueError as exc:   # any other limit the interface holds (a text over its length, an id, a shape)
        first = str(exc).strip().splitlines()
        mark(MENTIONS_MECHANISM, "refused",
             "the interface refuses the mentions record; it is refused whole, never cut, so none is written: "
             + " ".join(first[:3])[:600], error=" ".join(first[:3])[:600], reason_code="mentions_invalid")
        return None
    mark(MENTIONS_MECHANISM, "applied",
         f"mentions record: {len(rec.mentions)} labelled mention(s) of {kept} in {len(sentences)} sentence(s), "
         f"{len(rec.edge_verbs)} edge verb line(s)", mentions=len(rec.mentions), edge_verbs=len(rec.edge_verbs),
         labels=kept, by=by, reason_code="mentions_written")
    return rec.model_dump(mode="json", exclude_none=True)


def _cues_written(state: Any, bundle: Any, layout: Mapping[str, Any]) -> Dict[str, Tuple[Tuple[int, int], ...]]:
    """Where the document writes the cues of each relationship that declares any: the anchor scan's own hits
    (``rel_signal``), in document offsets. A relationship with no declared cue is not in the result."""
    found: Dict[str, List[Tuple[int, int]]] = {
        str(name): [] for name in bundle.relationships if bundle.relationships[name].anchor_scan.get("keywords")}
    starts = {int(s["index"]): int(s["start"]) for s in layout.get("sentences") or ()}
    offset_map = LayoutOffsetMap(layout.get("inserted_blocks") or ())
    for hit in state.get("rel_signal"):
        at = starts.get(int(hit.sentence_index))
        if at is None or str(hit.predicate) not in found:
            continue
        a = at + int(hit.anchor_start)
        span = offset_map.to_input(a, a + len(str(hit.anchor_span or "")))
        if span is not None:
            found[str(hit.predicate)].append(span)
    return {name: tuple(sorted(set(spans))) for name, spans in found.items()}


def at_admit(state: Any, ctx: Any, bundle: Any, entities: Sequence[Any], rels: List[Dict[str, Any]], *,
             mark: Mark) -> List[Dict[str, Any]]:
    """The call ``admit`` makes, once, after the shipped spans are in document offsets: the edges with their
    ``fields``, and the run's mentions record put on ``state.mentions_record``. Nothing declared: ``rels`` itself,
    unread and unparsed.

    Both read the flow's own parse, so they run only in a flow that parses (a step whose capability ``parses``); they
    never load a parser a flow would not load. In a flow that does not parse (the agentic flows), declared fields are
    skipped with a recorded reason (``fields_flow_does_not_parse``; the agentic hook is their path there), and a
    bundle that switches the mentions record on is refused by name (:class:`MentionsUnavailable`), as a mechanism that
    needs the parser is refused where none is declared. In a flow that parses but whose syntax model cannot be read,
    both are refused for the run with a recorded reason (``fields_parser_unavailable``, ``mentions_parser_unavailable``)
    and the edges are returned as they came."""
    declared, (enabled, _labels) = declared_fields(bundle), mentions_settings(bundle)
    if not declared and not enabled:
        return rels
    if not any(s_.capability.parses for s_ in ctx.flow.steps):
        if enabled:
            raise MentionsUnavailable(
                f"the bundle switches the mentions record on and flow {ctx.flow.name!r} does not parse (no step's "
                "capability reads the sentence parse); the record is built from the flow's parse, so it is refused "
                "here, never built by loading a parser of its own")
        mark(FIELDS_MECHANISM, "no_op",
             f"flow {ctx.flow.name!r} does not parse, so the deterministic field readers do not run; the declared "
             f"fields {sorted(f'{p}.{f}' for p, fs in declared.items() for f in fs)} are the agentic hook's to fill "
             "here", flow=ctx.flow.name, declared={p: sorted(fs) for p, fs in declared.items()},
             reason_code="fields_flow_does_not_parse")
        return rels
    from kgspin_core.execution.ner_models import active_model_set
    from kgspin_core.nlp.segmentation import segment_sentences
    from kgspin_core.surface import parser_facts
    from kgspin_core.utils.nlp import get_nlp_full

    layout = state.one("layout_document") if state.has("layout_document") else {}
    record = str(layout.get("record") or "")
    model = active_model_set().syntax()
    try:
        parse = get_nlp_full()
    except OSError as exc:
        # the declared syntax model could not be read: nothing is read or written, and the run says so by name
        if declared:
            mark(FIELDS_MECHANISM, "refused", f"the syntax model could not be read ({exc}); the declared fields are "
                 "not read", error=str(exc)[:600], reason_code="fields_parser_unavailable")
        if enabled:
            mark(MENTIONS_MECHANISM, "refused", f"the syntax model could not be read ({exc}); no mentions record is "
                 "written", error=str(exc)[:600], reason_code="mentions_parser_unavailable")
        return rels
    sentences: Sequence[Tuple[int, int]] = ()
    if mentions_settings(bundle)[0]:
        sentences = tuple((s.start, s.end) for s in segment_sentences(record))
    out, mentions = stamp_admitted(
        rels, bundle=bundle, services=ctx.services, record=record, mark=mark, parse=parse,
        layout=layout_sentences(layout),
        facts=parser_facts.active(reader=FIELDS_MECHANISM), model_by=f"{model.name}@{model.version}",
        entities=entities, sentences=sentences,
        cues=_cues_written(state, bundle, layout), doc_id=str(ctx.services.get("doc_id") or ""))
    if mentions is not None:
        state.mentions_record = mentions
    return out
