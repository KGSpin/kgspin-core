"""Where the deterministic path writes relationship fields and the mentions record (EXPERIMENTAL): the end of ``admit``.

:func:`stamp_admitted` is the one call site. It runs after every admission decision and after the shipped spans are in
document offsets, reads only what was admitted, and decides nothing about an edge: an edge's subject, predicate,
object and confidence are never read for a decision and never changed. A bundle that declares no field and does not
switch the mentions record on returns its edges untouched (same objects, no event, no parse).

Each admitted edge of a predicate that declares fields gets ``fields``: its stating sentence's entries
(:mod:`.fillers`) in the interface's canonical payload form (``kgspin_interface.relationship_fields``,
``assertion_fields_container``), so the writer can put them on the edge's assertion as they are. The stating sentence
is the edge's own located sentence (``evidence_offsets``); an edge whose sentence is not the document's text at those
offsets carries no fields.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_interface.relationship_fields import (
    MAX_AUXILIARIES, MAX_EDGE_IDS, MAX_EDGE_VERBS, MAX_LABELS, MAX_MENTIONS, MentionsRecord,
    assertion_fields_container)

from kgspin_core.relationship_fields.data import SERVICE_KEY, FieldsData
from kgspin_core.relationship_fields.declared import declared_fields, mentions_settings
from kgspin_core.relationship_fields.fillers import (
    Grammar, StatingSentence, Tok, auxiliaries_of, fill, frame_of, tokens_of)

__all__ = ["FIELDS_KEY", "FIELDS_MECHANISM", "MENTIONS_MECHANISM", "DOCUMENT_TIME_SERVICE", "stamp_admitted",
           "document_date_of", "grammar_of", "stating_sentence", "FieldsUnavailable",
           "MentionsUnavailable", "at_admit"]

#: the admitted edge's key holding its sentence's field entries (the interface's payload ``fields``)
FIELDS_KEY = "fields"
FIELDS_MECHANISM = "relationship_fields"
MENTIONS_MECHANISM = "mentions_record"
#: the run service carrying the document's own date (ISO-8601), when the caller knows it
DOCUMENT_TIME_SERVICE = "document_time"

Mark = Callable[..., Any]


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
                   preposition_labels=frozenset(facts.dep["preposition"]))


def _pair(value: Any) -> Optional[Tuple[int, int]]:
    if isinstance(value, Mapping):
        value = (value.get("char_start"), value.get("char_end"))
    if isinstance(value, (list, tuple)) and len(value) == 2 and all(
            isinstance(v, int) and not isinstance(v, bool) for v in value) and value[0] < value[1]:
        return int(value[0]), int(value[1])
    return None


def stating_sentence(rel: Mapping[str, Any], record: str) -> Optional[StatingSentence]:
    """The edge's located stating sentence in the document, or ``None`` (no offsets, or the text at the offsets is not
    exactly the edge's sentence: the interface checks every field span against that exact text)."""
    where = _pair(rel.get("evidence_offsets"))
    if where is None or where[1] > len(record):
        return None
    text = record[where[0]:where[1]]
    if text != str(rel.get("evidence") or "").strip():
        return None
    return StatingSentence(predicate=str(rel.get("predicate") or ""), text=text, start=where[0],
                           subject=_pair(rel.get("subject_span")), object=_pair(rel.get("object_span")))


@dataclass
class _Parser:
    """The run's pinned syntax model, one parse per distinct sentence text."""
    parse: Callable[[str], Any]

    def __post_init__(self) -> None:
        self._cache: Dict[str, Any] = {}

    def tokens(self, text: str, offset: int) -> Tuple[Tok, ...]:
        if text not in self._cache:
            self._cache[text] = self.parse(text)
        return tokens_of(self._cache[text], offset)

    def doc(self, text: str) -> Any:
        if text not in self._cache:
            self._cache[text] = self.parse(text)
        return self._cache[text]


def stamp_admitted(rels: List[Dict[str, Any]], *, bundle: Any, services: Mapping[str, Any], record: str,
                   mark: Mark, parse: Callable[[str], Any], facts: Any, model_by: str,
                   entities: Sequence[Any] = (), sentences: Sequence[Tuple[int, int]] = (),
                   doc_id: str = "") -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """``(edges, mentions record or None)``: the admitted edges with their ``fields`` written, and the document's
    mentions record when the bundle switches it on. ``mark(mechanism, outcome, reason, **inputs)`` records an event;
    ``parse`` is the run's syntax pipeline; ``facts`` the bound parser facts; ``model_by`` names that model;
    ``sentences`` are the document's sentence spans (the mentions record numbers them); ``entities`` the admitted
    entities (a mention on an admitted entity's span is ``linked`` to it)."""
    declared = declared_fields(bundle)
    enabled, labels = mentions_settings(bundle)
    if not declared and not enabled:
        return rels, None
    parser = _Parser(parse)
    grammar = grammar_of(facts)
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
        out = _stamp_fields(rels, declared=declared, data=data, grammar=grammar, record=record, parser=parser,
                            titles=titles, document_date=document_date_of(services), mark=mark)
    mentions = None
    if enabled:
        mentions = _mentions_record(out, labels=labels, record=record, parser=parser, grammar=grammar,
                                    sentences=sentences, entities=entities, doc_id=doc_id, by=model_by, mark=mark)
    return out, mentions


def _stamp_fields(rels: List[Dict[str, Any]], *, declared: Mapping[str, Mapping[str, bool]], data: FieldsData,
                  grammar: Grammar, record: str, parser: _Parser, titles: Sequence[str],
                  document_date: Optional[str], mark: Mark) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    written = edges = 0
    for rel in rels:
        fields = declared.get(str(rel.get("predicate") or ""))
        if not fields:
            out.append(rel)
            continue
        edges += 1
        sentence = stating_sentence(rel, record)
        if sentence is None:
            mark(FIELDS_MECHANISM, "no_op",
                 f"{rel.get('predicate')!r} {rel.get('subject')!r} -> {rel.get('object')!r}: the edge has no located "
                 "stating sentence, so it carries no field", predicate=rel.get("predicate"),
                 subject=rel.get("subject"), object=rel.get("object"), reason_code="fields_sentence_unlocated")
            out.append(rel)
            continue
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


def _mentions_record(rels: Sequence[Mapping[str, Any]], *, labels: Sequence[str], record: str, parser: _Parser,
                     grammar: Grammar, sentences: Sequence[Tuple[int, int]], entities: Sequence[Any], doc_id: str,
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
        sentence = stating_sentence(rel, record)
        event = str((rel.get("decision") or {}).get("ledger_event_id") or "")
        if sentence is None or not event:
            continue
        toks = parser.tokens(sentence.text, sentence.start)
        frame = frame_of(toks, sentence, grammar)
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
    model = active_model_set().syntax(None)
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
        facts=parser_facts.active(reader=FIELDS_MECHANISM), model_by=f"{model.name}@{model.version}",
        entities=entities, sentences=sentences, doc_id=str(ctx.services.get("doc_id") or ""))
    if mentions is not None:
        state.mentions_record = mentions
    return out
