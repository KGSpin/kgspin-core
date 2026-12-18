"""Relationship fields and the mentions record, the engine side (EXPERIMENTAL, schema 6.3.49).

No model is loaded: every sentence's parse is written by hand (:func:`_parse`), as the run's syntax model gives it.
Every emitted object is checked by kgspin-interface's own checks.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pytest
import yaml

from kgspin_interface.graph_store import (EvidenceProvenance, FactAssertion, RelationshipDetail, SourceSpan,
                                          SpanStatus)
from kgspin_interface.relationship_fields import (
    REL_FIELDS_SCHEMA_REF, assertion_fields_container, build_fact_rollup, check_assertion_fields,
    check_declared_fields, check_fact_fields, check_mentions_text, load_mentions_record)

from kgspin_core.contract.graph import MENTIONS_KEY, canonical_graph, diff_graphs
from kgspin_core.contract.score import score_graph
from kgspin_core.relationship_fields import agentic, stamp
from kgspin_core.relationship_fields.data import FieldsData, FieldsDataRefused
from kgspin_core.relationship_fields.fillers import Grammar, StatingSentence, Tok, fill

# -- the data: a small English subset in the shapes kgspin-blueprint's data file uses ---------------------------------

_DATA = yaml.safe_load(r"""
months: {type: map, of: number, entries: {january: 1, march: 3, june: 6, september: 9, sept: 9}}
date_forms: {type: pattern, entries: [
  {key: month_day_year, pattern: '(?P<month>{month})\.?\s+(?P<day>\d{1,2}),?\s+(?P<year>\d{4})'},
  {key: iso_date, pattern: '(?P<year>\d{4})-(?P<month_number>\d{2})-(?P<day>\d{2})'},
  {key: month_year, pattern: '(?P<month>{month})\.?,?\s+(?P<year>\d{4})'}]}
year_form: {type: pattern, entries: [{key: year, pattern: '(?P<year>\d{4})'}]}
year_leads: {type: words, entries: [in, since, until, from, between, and, to]}
range_forms: {type: pattern, entries: [
  {key: from_until, pattern: 'from\s+{start}\s+(?:until|to)\s+{end}'},
  {key: since, pattern: 'since\s+{start}'}]}
unparsed_date_forms: {type: pattern, entries: [{key: relative_year, pattern: 'earlier\s+this\s+year'}]}
currency_symbols: {type: map, of: words, entries: {$: USD}}
currency_codes: {type: words, entries: [USD, EUR]}
currency_words: {type: map, of: words, entries: {dollars: USD}}
magnitudes: {type: map, of: number, entries: {million: 6, billion: 9}}
number_form: {type: pattern, entries: [{key: number, pattern: '\d{1,3}(?:{separator}\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?'}]}
thousands_separators: {type: words, entries: [',']}
money_forms: {type: pattern, entries: [
  {key: symbol_first, pattern: '(?P<symbol>{symbol})\s?(?P<number>{number})(?:\s+(?P<magnitude>{magnitude})\b)?'},
  {key: code_first, pattern: '(?P<code>{code})\s?(?P<number>{number})(?:\s+(?P<magnitude>{magnitude})\b)?'}]}
approximate_markers: {type: words, entries: [about, approximately]}
relationship_prepositions: {type: words, entries: [for, at, in, 'on', during, by]}
future_auxiliaries: {type: words, entries: [will, shall]}
perfect_auxiliaries: {type: words, entries: [has, have]}
past_markers: {type: words, entries: [no longer, formerly, former, previously]}
tense_morphology: {type: map, of: map, entries: {Tense: {past: [Past], present: [Pres]}}}
finite_morphology: {type: map, of: words, entries: {VerbForm: [Fin]}}
version_forms: {type: pattern, entries: [
  {key: generation, pattern: '\d+(?:st|nd|rd|th)\s+gen(?:eration)?\b'},
  {key: version_number, pattern: '(?:version|v\.?)\s?(?P<value>\d+(?:\.\d+)*)\b'}]}
""")

DATA = FieldsData.of(_DATA, manifest={"name": "test-fields", "version": "0.0.1", "pin": "test"})
GRAMMAR = Grammar(verb_tags=frozenset({"VERB"}), auxiliary_tags=frozenset({"AUX"}),
                  noun_tags=frozenset({"NOUN", "PROPN"}), preposition_labels=frozenset({"prep"}))
PROMPT = {"instruction": "Answer in JSON.", "answer_shape": {"fields": []}, "rules": ["only this sentence"],
          "field_guide": {f: f"the {f}" for f in ("when", "tense", "version", "amount", "title")}}
FACTS = SimpleNamespace(dep={"verb_tags": ["VERB"], "auxiliary_tags": ["AUX"], "noun_tags": ["NOUN", "PROPN"],
                             "preposition": ["prep"]})
ALL = {"when": True, "tense": True, "amount": True, "title": True, "version": True}
FIN_PAST = {"Tense": "Past", "VerbForm": "Fin"}
FIN_PRES = {"Tense": "Pres", "VerbForm": "Fin"}


def _parse(text: str, rows: Sequence[Tuple[str, str, str, int, Dict[str, str]]], offset: int = 0) -> List[Tok]:
    """Tokens written by hand: ``(text, pos, dep, head index, morphology)``, placed in ``text`` left to right."""
    out, at = [], 0
    for i, (word, pos, dep, head, morph) in enumerate(rows):
        start = text.index(word, at)
        at = start + len(word)
        out.append(Tok(i=i, start=offset + start, end=offset + at, text=word, pos=pos, dep=dep, head=head,
                       morph=morph))
    return out


def _span(text: str, words: str, offset: int = 0) -> Tuple[int, int]:
    start = text.index(words)
    return offset + start, offset + start + len(words)


def _sentence(text: str, predicate: str, subject: str, obj: str, offset: int = 0) -> StatingSentence:
    return StatingSentence(predicate=predicate, text=text, start=offset, subject=_span(text, subject, offset),
                           object=_span(text, obj, offset))


def _values(entries) -> List[Tuple[str, Any]]:
    return [(e.field, e.value.model_dump(mode="json") if hasattr(e.value, "model_dump") else e.value)
            for e in entries]


# "Talbrin Corporation acquired Orvel Corporation in 2020 for about $40 million."
ACQ = "Talbrin Corporation acquired Orvel Corporation in 2020 for about $40 million."
ACQ_ROWS = [("Talbrin", "PROPN", "compound", 1, {}), ("Corporation", "PROPN", "nsubj", 2, {}),
            ("acquired", "VERB", "ROOT", 2, FIN_PAST), ("Orvel", "PROPN", "compound", 4, {}),
            ("Corporation", "PROPN", "dobj", 2, {}), ("in", "ADP", "prep", 2, {}), ("2020", "NUM", "pobj", 5, {}),
            ("for", "ADP", "prep", 2, {}), ("about", "ADV", "advmod", 10, {}), ("$", "SYM", "nmod", 11, {}),
            ("40", "NUM", "compound", 11, {}), ("million", "NUM", "pobj", 7, {}), (".", "PUNCT", "punct", 2, {})]


def test_a_dated_priced_past_acquisition_reads_its_three_fields():
    sentence = _sentence(ACQ, "acquired", "Talbrin Corporation", "Orvel Corporation", offset=100)
    result = fill(sentence, _parse(ACQ, ACQ_ROWS, offset=100), declared=ALL, data=DATA, grammar=GRAMMAR)
    assert _values(result.entries) == [
        ("when", {"on": "2020"}),
        ("amount", {"value": "40000000", "currency": "USD", "approximate": True})]
    amount = result.entries[-1]
    assert amount.raw == "about $40 million" and amount.span.char_start == 100 + ACQ.index("about")
    assert {e.by for e in result.entries} == {"rules:fields/test-fields@0.0.1"}
    assert all(e.experimental for e in result.entries)


def test_only_declared_fields_are_written():
    sentence = _sentence(ACQ, "divested", "Talbrin Corporation", "Orvel Corporation")
    result = fill(sentence, _parse(ACQ, ACQ_ROWS), declared={"when": False}, data=DATA, grammar=GRAMMAR)
    assert _values(result.entries) == [("when", {"on": "2020"})]
    assert result.entries[0].experimental is False      # copied from the bundle's marker, never decided here


def test_a_date_in_another_clause_does_not_attach():
    text = "Talbrin Corporation, which was founded in 1998, acquired Orvel Corporation."
    rows = [("Talbrin", "PROPN", "compound", 1, {}), ("Corporation", "PROPN", "nsubj", 9, {}),
            (",", "PUNCT", "punct", 1, {}), ("which", "PRON", "nsubjpass", 5, {}), ("was", "AUX", "auxpass", 5, {}),
            ("founded", "VERB", "relcl", 1, {"Tense": "Past", "VerbForm": "Part"}), ("in", "ADP", "prep", 5, {}),
            ("1998", "NUM", "pobj", 6, {}), (",", "PUNCT", "punct", 1, {}), ("acquired", "VERB", "ROOT", 9, FIN_PAST),
            ("Orvel", "PROPN", "compound", 11, {}), ("Corporation", "PROPN", "dobj", 9, {}),
            (".", "PUNCT", "punct", 9, {})]
    result = fill(_sentence(text, "acquired", "Talbrin Corporation", "Orvel Corporation"), _parse(text, rows),
                  declared=ALL, data=DATA, grammar=GRAMMAR)
    assert _values(result.entries) == []
    assert result.notes["when"] == {"another_clause": 1}


def test_future_auxiliary_and_range():
    text = "Dana Quillon will serve as director of Brassvane Corporation from March 2027 until June 2029."
    rows = [("Dana", "PROPN", "compound", 1, {}), ("Quillon", "PROPN", "nsubj", 3, {}),
            ("will", "AUX", "aux", 3, {"VerbForm": "Fin"}), ("serve", "VERB", "ROOT", 3, {"VerbForm": "Inf"}),
            ("as", "ADP", "prep", 3, {}), ("director", "NOUN", "pobj", 4, {}), ("of", "ADP", "prep", 5, {}),
            ("Brassvane", "PROPN", "compound", 8, {}), ("Corporation", "PROPN", "pobj", 6, {}),
            ("from", "ADP", "prep", 3, {}), ("March", "PROPN", "pobj", 9, {}), ("2027", "NUM", "nummod", 10, {}),
            ("until", "ADP", "prep", 3, {}), ("June", "PROPN", "pobj", 12, {}), ("2029", "NUM", "nummod", 13, {}),
            (".", "PUNCT", "punct", 3, {})]
    result = fill(_sentence(text, "holds_position_at", "Dana Quillon", "Brassvane Corporation"), _parse(text, rows),
                  declared=ALL, data=DATA, grammar=GRAMMAR, office_titles=["director", "chairman"])
    assert _values(result.entries) == [("when", {"start": "2027-03", "end": "2029-06"}), ("tense", "future"),
                                       ("title", "director")]
    assert next(e for e in result.entries if e.field == "tense").raw == "will"


def _nominal(document_date: Optional[str]):
    text = "Dana Quillon, director of Brassvane Corporation since 2019, signed the schedule."
    rows = [("Dana", "PROPN", "compound", 1, {}), ("Quillon", "PROPN", "nsubj", 10, {}),
            (",", "PUNCT", "punct", 1, {}), ("director", "NOUN", "appos", 1, {}), ("of", "ADP", "prep", 3, {}),
            ("Brassvane", "PROPN", "compound", 6, {}), ("Corporation", "PROPN", "pobj", 4, {}),
            ("since", "ADP", "prep", 3, {}), ("2019", "NUM", "pobj", 7, {}), (",", "PUNCT", "punct", 1, {}),
            ("signed", "VERB", "ROOT", 10, FIN_PAST), ("the", "DET", "det", 12, {}),
            ("schedule", "NOUN", "dobj", 10, {}), (".", "PUNCT", "punct", 10, {})]
    return fill(_sentence(text, "holds_position_at", "Dana Quillon", "Brassvane Corporation"), _parse(text, rows),
                declared=ALL, data=DATA, grammar=GRAMMAR, office_titles=["director"], document_date=document_date)


def test_a_statement_with_no_verb_has_no_tense_without_a_document_date():
    result = _nominal(None)
    assert _values(result.entries) == [("when", {"start": "2019"}), ("title", "director")]
    assert result.notes["tense"] == {"undecided": 1}


def test_a_statement_with_no_verb_reads_its_tense_from_its_date_and_the_document_date():
    assert ("tense", "present") in _values(_nominal("2021-06-30").entries)   # the range is open and holds then
    assert ("tense", "past") not in _values(_nominal("2018-12-31").entries)  # it starts after: not past ...
    assert ("tense", "future") in _values(_nominal("2018-12-31").entries)    # ... but future
    assert not [v for v in _values(_nominal("2019").entries) if v[0] == "tense"]   # same year: no entry


def test_the_present_perfect_leaves_the_tense_open():
    text = "Dana Quillon has served as director of Brassvane Corporation."
    rows = [("Dana", "PROPN", "compound", 1, {}), ("Quillon", "PROPN", "nsubj", 3, {}),
            ("has", "AUX", "aux", 3, FIN_PRES), ("served", "VERB", "ROOT", 3, {"Tense": "Past", "VerbForm": "Part"}),
            ("as", "ADP", "prep", 3, {}), ("director", "NOUN", "pobj", 4, {}), ("of", "ADP", "prep", 5, {}),
            ("Brassvane", "PROPN", "compound", 8, {}), ("Corporation", "PROPN", "pobj", 6, {}),
            (".", "PUNCT", "punct", 3, {})]
    result = fill(_sentence(text, "holds_position_at", "Dana Quillon", "Brassvane Corporation"), _parse(text, rows),
                  declared={"tense": True}, data=DATA, grammar=GRAMMAR)
    assert result.entries == []


def test_a_title_in_a_relative_clause_and_a_conjoined_clause_are_not_the_relationship_s():
    text = "Dana Quillon, who reports to the chairman, serves as director of Brassvane Corporation, and the board is new."
    rows = [("Dana", "PROPN", "compound", 1, {}), ("Quillon", "PROPN", "nsubj", 9, {}), (",", "PUNCT", "punct", 1, {}),
            ("who", "PRON", "nsubj", 4, {}), ("reports", "VERB", "relcl", 1, FIN_PRES), ("to", "ADP", "prep", 4, {}),
            ("the", "DET", "det", 7, {}), ("chairman", "NOUN", "pobj", 5, {}), (",", "PUNCT", "punct", 1, {}),
            ("serves", "VERB", "ROOT", 9, FIN_PRES), ("as", "ADP", "prep", 9, {}), ("director", "NOUN", "pobj", 10, {}),
            ("of", "ADP", "prep", 11, {}), ("Brassvane", "PROPN", "compound", 14, {}),
            ("Corporation", "PROPN", "pobj", 12, {}), (",", "PUNCT", "punct", 9, {}), ("and", "CCONJ", "cc", 9, {}),
            ("the", "DET", "det", 18, {}), ("board", "NOUN", "nsubj", 19, {}), ("is", "AUX", "conj", 9, FIN_PRES),
            ("new", "ADJ", "acomp", 19, {}), (".", "PUNCT", "punct", 9, {})]
    result = fill(_sentence(text, "holds_position_at", "Dana Quillon", "Brassvane Corporation"), _parse(text, rows),
                  declared=ALL, data=DATA, grammar=GRAMMAR, office_titles=["director", "chairman"])
    assert _values(result.entries) == [("tense", "present"), ("title", "director")]
    assert next(e for e in result.entries if e.field == "tense").raw == "serves"   # not the conjoined "is"


@pytest.mark.parametrize("text, product, expected", [
    ("Corvane Corporation offers the 4th Gen Quellor Suite.", "4th Gen Quellor Suite", [("version", "4th Gen")]),
    ("Corvane Corporation offers the Quellor Suite version 3.2.", "Quellor Suite", [("version", "3.2")]),
    ("Corvane Corporation offers Quellor 10.", "Quellor 10", []),
    ("Corvane Corporation offers the Quellor Suite with a manual at version 2.", "Quellor Suite", []),
])
def test_a_version_is_read_only_beside_the_product_and_never_from_a_bare_number(text, product, expected):
    words = text.rstrip(".").split()
    rows = [(w, "PROPN", "dep", 2, {}) for w in words]
    rows[2] = ("offers", "VERB", "ROOT", 2, FIN_PRES)
    result = fill(_sentence(text, "offers", "Corvane Corporation", product), _parse(text, rows),
                  declared={"version": True}, data=DATA, grammar=GRAMMAR)
    assert _values(result.entries) == expected


def test_a_value_the_interface_refuses_is_kept_as_written():
    text = "Talbrin Corporation acquired Orvel Corporation on 2021-02-30."
    rows = [("Talbrin", "PROPN", "compound", 1, {}), ("Corporation", "PROPN", "nsubj", 2, {}),
            ("acquired", "VERB", "ROOT", 2, FIN_PAST), ("Orvel", "PROPN", "compound", 4, {}),
            ("Corporation", "PROPN", "dobj", 2, {}), ("on", "ADP", "prep", 2, {}), ("2021-02-30", "NUM", "pobj", 5, {}),
            (".", "PUNCT", "punct", 2, {})]
    result = fill(_sentence(text, "acquired", "Talbrin Corporation", "Orvel Corporation"), _parse(text, rows),
                  declared={"when": True}, data=DATA, grammar=GRAMMAR)
    [entry] = result.entries
    assert entry.status == "unparsed" and entry.value is None and entry.raw == "2021-02-30"


# -- the interface's own checks on what is emitted ------------------------------------------------------------------


def _assertion(text: str, start: int, entries) -> FactAssertion:
    return FactAssertion(
        provenance=EvidenceProvenance(source_span=SourceSpan(char_start=start, char_end=start + len(text)),
                                      source_sentence=text, source_doc_id="d", span_status=SpanStatus.LOCATED,
                                      doc_text_digest="0" * 64),
        typed_metadata=assertion_fields_container("acquired", entries))


def test_every_emitted_object_passes_the_interface_checks():
    sentence = _sentence(ACQ, "acquired", "Talbrin Corporation", "Orvel Corporation", offset=40)
    entries = fill(sentence, _parse(ACQ, ACQ_ROWS, offset=40), declared=ALL, data=DATA, grammar=GRAMMAR).entries
    second = "Talbrin Corporation acquired Orvel Corporation in 2021."
    rows2 = ACQ_ROWS[:7] + [(".", "PUNCT", "punct", 2, {})]
    rows2[6] = ("2021", "NUM", "pobj", 5, {})
    entries2 = fill(_sentence(second, "acquired", "Talbrin Corporation", "Orvel Corporation", offset=200),
                    _parse(second, rows2, offset=200), declared=ALL, data=DATA, grammar=GRAMMAR).entries
    assertions = (_assertion(ACQ, 40, entries), _assertion(second, 200, entries2))
    for a in assertions:
        assert check_assertion_fields(a) is not None
    rollup = build_fact_rollup("acquired", assertions)
    detail = RelationshipDetail(rel_id="r", subject_id="s", predicate="acquired", object_id="o",
                                provenance=assertions[0].provenance, assertions=assertions, typed_metadata=rollup)
    check_fact_fields(detail)
    check_declared_fields(detail, {"acquired": ["when", "tense", "amount"]})
    rows = rollup.payload["rollup"]
    assert [(r["field"], r["value"], r["assertions"]) for r in rows if r["field"] == "when"] == [
        ("when", {"on": "2020"}, [0]), ("when", {"on": "2021"}, [1])]
    assert [r["assertions"] for r in rows if r["field"] == "tense"] == []
    with pytest.raises(ValueError):
        check_declared_fields(detail, {"acquired": ["when"]})


def test_the_writer_puts_a_row_s_fields_on_its_assertion_and_rolls_them_up():
    from kgspin_core.execution.extract_document import _assertions
    sentence = _sentence(ACQ, "acquired", "Talbrin Corporation", "Orvel Corporation")
    entries = fill(sentence, _parse(ACQ, ACQ_ROWS), declared=ALL, data=DATA, grammar=GRAMMAR).entries
    row = {"predicate": "acquired", "evidence": ACQ, "confidence": 0.9,
           "evidence_offsets": {"char_start": 0, "char_end": len(ACQ)},
           "fields": list(assertion_fields_container("acquired", entries).payload["fields"])}
    digest = hashlib.sha256(ACQ.encode()).hexdigest()
    with_fields = _assertions([row], "d", ACQ, digest)
    assert with_fields[0].typed_metadata.schema_ref == REL_FIELDS_SCHEMA_REF
    assert build_fact_rollup("acquired", with_fields) is not None
    plain = {k: v for k, v in row.items() if k != "fields"}
    assert _assertions([plain], "d", ACQ, digest)[0].typed_metadata is None


# -- the one call site: nothing declared, nothing happens -----------------------------------------------------------


class _Bundle(SimpleNamespace):
    pass


def _bundle(fields: Dict[str, Dict[str, bool]], mentions: Optional[dict] = None, titles=()) -> Any:
    rels = {name: SimpleNamespace(fields=f) for name, f in fields.items()}
    lists = SimpleNamespace(require=lambda *_: list(titles))
    return _Bundle(relationships=rels, mentions_record=mentions or {}, lists=lists)


def test_a_bundle_that_declares_nothing_returns_its_edges_untouched_with_no_event_and_no_parse():
    rels = [{"predicate": "acquired", "evidence": ACQ}]
    calls: List[Any] = []
    out, mentions = stamp.stamp_admitted(
        rels, bundle=_bundle({"acquired": {}}), services={}, record=ACQ, mark=lambda *a, **_: calls.append(a),
        parse=lambda text: calls.append(text), facts=None, model_by="m")
    assert out is rels and mentions is None and calls == []


def test_declared_fields_without_field_data_are_refused_by_name():
    facts = FACTS
    with pytest.raises(stamp.FieldsUnavailable, match="relationship-fields-data"):
        stamp.stamp_admitted([], bundle=_bundle({"acquired": {"when": True}}), services={}, record="",
                             mark=lambda *_, **__: None, parse=lambda _: None, facts=facts, model_by="m")


class _Ent(SimpleNamespace):
    pass


class _Doc:
    """A parsed sentence as the stamp reads it: tokens (``tokens_of`` reads spaCy's attributes) and labelled spans."""

    def __init__(self, text: str, rows, ents=()):
        self.toks = []
        at = 0
        for i, (word, pos, dep, head, morph) in enumerate(rows):
            start = text.index(word, at)
            at = start + len(word)
            self.toks.append(SimpleNamespace(i=i, idx=start, text=word, pos_=pos, dep_=dep, head=None,
                                             morph="|".join(f"{k}={v}" for k, v in sorted(morph.items()))))
        for t, (_w, _p, _d, head, _m) in zip(self.toks, rows):
            t.head = self.toks[head]
        self.ents = [_Ent(label_=label, start_char=text.index(words), end_char=text.index(words) + len(words))
                     for label, words in ents]

    def __iter__(self):
        return iter(self.toks)


def _stamp_run(rels, record, docs, *, services, mentions=None, fields=None):
    events: List[Tuple[str, str]] = []
    facts = FACTS
    out, rec = stamp.stamp_admitted(
        rels, bundle=_bundle(fields or {}, mentions, titles=["director"]), services=services, record=record,
        mark=lambda mech, outcome, _reason, **_: events.append((mech, outcome)), parse=lambda text: docs[text],
        facts=facts, model_by="spacy-model@1", sentences=[(0, len(record))], doc_id="scenario:x")
    return out, rec, events


def _admitted_row(text: str) -> Dict[str, Any]:
    return {"subject": "s", "predicate": "acquired", "object": "o", "evidence": text,
            "evidence_offsets": {"char_start": 0, "char_end": len(text)},
            "subject_span": list(_span(text, "Talbrin Corporation")),
            "object_span": list(_span(text, "Orvel Corporation")), "decision": {"ledger_event_id": "e1"}}


def test_the_stamp_writes_fields_and_a_mentions_record_that_pass_the_interface():
    doc = _Doc(ACQ, ACQ_ROWS, ents=[("DATE", "2020"), ("MONEY", "about $40 million"), ("ORG", "Orvel Corporation")])
    out, rec, events = _stamp_run([_admitted_row(ACQ)], ACQ, {ACQ: doc},
                                  services={"relationship_fields_data": DATA},
                                  mentions={"enabled": True, "labels": ["DATE", "MONEY"]},
                                  fields={"acquired": {"when": True, "tense": True, "amount": True}})
    assert [f["field"] for f in out[0]["fields"]] == ["when", "amount"]     # a past verb form alone: no tense
    record = load_mentions_record(rec)
    check_mentions_text(record, ACQ)
    assert [(m.label, m.text) for m in record.mentions] == [("DATE", "2020"), ("MONEY", "about $40 million")]
    assert [(v.verb.text, v.edge_ids) for v in record.edge_verbs] == [("acquired", ("e1",))]
    assert ("relationship_fields", "applied") in events and ("mentions_record", "applied") in events


def test_a_mentions_record_over_a_cap_is_refused_whole(monkeypatch):
    monkeypatch.setattr(stamp, "MAX_MENTIONS", 1)
    doc = _Doc(ACQ, ACQ_ROWS, ents=[("DATE", "2020"), ("MONEY", "about $40 million")])
    out, rec, events = _stamp_run([_admitted_row(ACQ)], ACQ, {ACQ: doc}, services={},
                                  mentions={"enabled": True, "labels": ["DATE", "MONEY"]})
    assert rec is None and ("mentions_record", "refused") in events
    assert "fields" not in out[0]


def test_an_edge_whose_sentence_is_not_the_document_text_carries_no_field():
    row = {**_admitted_row(ACQ), "evidence": "Another sentence."}
    out, _rec, events = _stamp_run([row], ACQ, {ACQ: _Doc(ACQ, ACQ_ROWS)},
                                   services={"relationship_fields_data": DATA}, fields={"acquired": {"when": True}})
    assert "fields" not in out[0] and ("relationship_fields", "no_op") in events


def test_document_date_is_read_at_its_own_precision():
    assert stamp.document_date_of({"document_time": "2021-06-30T00:00:00Z"}) == "2021-06-30"
    assert stamp.document_date_of({"document_time": "2021"}) == "2021"
    assert stamp.document_date_of({}) is None


# -- the agentic hook, with a fake producer (no model) ---------------------------------------------------------------


def _producer(answer: Any):
    seen: List[Any] = []

    def produce(request):
        seen.append(request)
        return answer if isinstance(answer, str) else json.dumps(answer)
    return produce, seen


def test_the_agentic_hook_checks_every_answer_before_writing():
    sentence = _sentence(ACQ, "acquired", "Talbrin Corporation", "Orvel Corporation", offset=10)
    declared = {"when": True, "amount": True, "tense": True}
    produce, seen = _producer({"fields": [
        {"field": "when", "value": {"on": "2020"}, "raw": "2020"},                       # good
        {"field": "title", "value": "director", "raw": "Corporation"},                   # undeclared
        {"field": "amount", "value": {"value": "40000000", "currency": "USD"}, "raw": "$41 million"},  # not in it
        {"field": "tense", "value": "past", "raw": "Corporation"},                       # twice in it
        {"field": "amount", "value": {"value": "40e6", "currency": "USD"}, "raw": "$40 million"},     # bad shape
    ]})
    result = agentic.fill_with_producer(sentence, subject="s", obj="o", declared=declared, producer=produce,
                                        by="agentic@test", prompt=PROMPT, data=DATA)
    assert seen[0]["sentence"] == ACQ and sorted(seen[0]["fields"]) == ["amount", "tense", "when"]
    assert [(e.field, e.status, e.span.char_start - 10) for e in result.entries] == [
        ("when", "parsed", ACQ.index("2020")), ("amount", "unparsed", ACQ.index("$40 million"))]
    assert {e.by for e in result.entries} == {"agentic@test"}
    assert result.dropped == {"undeclared": 1, "raw_not_in_sentence": 1, "raw_ambiguous": 1, "kept_unparsed": 1}
    container = assertion_fields_container("acquired", result.entries)
    assert check_assertion_fields(_assertion(ACQ, 10, result.entries)) is not None
    assert container.schema_ref == REL_FIELDS_SCHEMA_REF


def test_the_agentic_hook_asks_nothing_for_an_unlocated_sentence_and_writes_nothing_for_a_malformed_answer():
    produce, seen = _producer("not json")
    unlocated = agentic.fill_with_producer(None, subject="s", obj="o", declared={"when": True}, producer=produce,
                                           by="agentic@test", prompt=PROMPT, data=DATA)
    assert unlocated.entries == [] and unlocated.dropped == {"sentence_unlocated": 1} and seen == []
    sentence = _sentence(ACQ, "acquired", "Talbrin Corporation", "Orvel Corporation")
    malformed = agentic.fill_with_producer(sentence, subject="s", obj="o", declared={"when": True},
                                           producer=produce, by="agentic@test", prompt=PROMPT, data=DATA)
    assert malformed.entries == [] and malformed.dropped == {"answer_malformed": 1}


def test_the_agentic_hook_reads_json_written_among_words():
    sentence = _sentence(ACQ, "acquired", "Talbrin Corporation", "Orvel Corporation")
    body = json.dumps({"fields": [{"field": "when", "value": {"on": "2020"}, "raw": "2020"}]})
    produce, _ = _producer("Here is the answer:\n```json\n" + body + "\n```\nEach value is read from the sentence.")
    result = agentic.fill_with_producer(sentence, subject="s", obj="o", declared={"when": True}, producer=produce,
                                        by="agentic@test", prompt=PROMPT, data=DATA)
    assert [(e.field, e.status) for e in result.entries] == [("when", "parsed")] and result.dropped == {}
    wrapped, _ = _producer({"answer_shape": json.loads(body)})        # the right JSON under another key: not read
    result = agentic.fill_with_producer(sentence, subject="s", obj="o", declared={"when": True}, producer=wrapped,
                                        by="agentic@test", prompt=PROMPT, data=DATA)
    assert result.entries == [] and result.dropped == {"answer_malformed": 1}



#: Replies a model wrote to the request for three lorem sentences (invented text), kept as written
REPLIES = json.loads((Path(__file__).parent / "fixtures/agentic_replies/lorem_replies.json").read_text())


def _replied(name: str) -> "agentic.AgenticResult":
    reply = REPLIES[name]
    produce, _ = _producer(reply["answer"])
    sentence = _sentence(reply["sentence"], "acquired", "Talbrin Corporation", "Orvel Corporation")
    return agentic.fill_with_producer(sentence, subject="s", obj="o", declared={"when": True, "tense": True,
                                      "amount": True}, producer=produce, by="agentic@test", prompt=PROMPT, data=DATA)


def test_a_value_must_be_read_from_its_own_raw_text_and_raw_is_never_the_whole_relationship():
    whole = _replied("invented_date_whole_sentence")             # 2023, tense and $12 for the whole sentence
    assert whole.entries == [] and whole.dropped == {"raw_holds_the_relationship": 3}
    other = _replied("invented_date_other_phrase")               # 2022 from "with $3 billion in assets"
    assert ("when", "parsed") not in [(e.field, e.status) for e in other.entries]
    assert other.dropped["value_not_in_raw"] == 1
    dated = _replied("dated_priced")                             # 2021 from "On September 1, 2021": coarser, kept
    assert [(e.field, e.value.model_dump() if hasattr(e.value, "model_dump") else e.value) for e in dated.entries
            if e.field == "when"] == [("when", {"on": "2021"})]


def test_a_date_finer_than_the_raw_text_or_an_amount_it_does_not_write_is_dropped():
    sentence = _sentence(ACQ, "acquired", "Talbrin Corporation", "Orvel Corporation")
    produce, _ = _producer({"fields": [
        {"field": "when", "value": {"on": "2020-03"}, "raw": "in 2020"},
        {"field": "amount", "value": {"value": "4000000", "currency": "USD", "approximate": True},
         "raw": "about $40 million"},
        {"field": "amount", "value": {"value": "40000000", "currency": "EUR", "approximate": True},
         "raw": "for about $40 million"}]})
    result = agentic.fill_with_producer(sentence, subject="s", obj="o", declared={"when": True, "amount": True},
                                        producer=produce, by="agentic@test", prompt=PROMPT, data=DATA)
    assert result.entries == [] and result.dropped == {"value_not_in_raw": 3}

# -- the data ----------------------------------------------------------------------------------------------------


def test_field_data_is_refused_when_it_does_not_match_its_manifest(tmp_path):
    body = yaml.safe_dump({"name": "t", "version": "1", "lists": _DATA}).encode()
    (tmp_path / "fields.yaml").write_bytes(body)
    manifest = {"name": "t", "version": "1", "pin": "t@1",
                "files": {"fields.yaml": {"sha256": hashlib.sha256(body).hexdigest()}}}
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    assert FieldsData.load(tmp_path).producer == "rules:fields/t@1"
    (tmp_path / "fields.yaml").write_bytes(body + b"\n")
    with pytest.raises(FieldsDataRefused, match="sha256"):
        FieldsData.load(tmp_path)
    with pytest.raises(FieldsDataRefused, match="no list"):
        FieldsData.of({k: v for k, v in _DATA.items() if k != "months"})


# -- the contract graph and score ----------------------------------------------------------------------------------


def _output(fields=None, mentions=None) -> Dict[str, Any]:
    rel = {"subject": "a", "predicate": "acquired", "object": "b", "confidence": 0.9, "producers": {"anchor": 0.9}}
    if fields:
        rel["fields"] = fields
    out = {"admitted_entities": [{"surface": "A", "object_id": "a", "verdict": "typed:COMPANY"},
                                 {"surface": "B", "object_id": "b", "verdict": "typed:COMPANY"}],
           "relationships": [rel]}
    if mentions:
        out[MENTIONS_KEY] = {"mentions": mentions}
    return out


def test_a_graph_without_fields_or_mentions_keeps_its_recorded_shape():
    graph = canonical_graph(_output())
    assert set(graph) == {"format", "entities", "relationships"} and "fields" not in graph["relationships"][0]


def test_fields_and_mentions_are_graded_and_diffed():
    fields = [{"field": "when", "value": {"on": "2020"}, "raw": "2020", "status": "parsed", "by": "r",
               "span": {"char_start": 0, "char_end": 4}, "experimental": True}]
    mentions = [{"label": "DATE", "text": "2020", "span": {"char_start": 0, "char_end": 4}}]
    graph = canonical_graph(_output(fields, mentions))
    ideal = {"format": "kgspin-lorem-ideal/2", "passage": "P1", "entities": [], "relationships": [
        {"subject": "A", "predicate": "acquired", "object": "B", "passages": ["P1"],
         "fields": [{"field": "when", "value": {"on": "2020"}}, {"field": "tense", "value": "past"}]}],
        "mentions": [{"label": "DATE", "text": "2020", "passages": ["P1"]}]}
    score = score_graph(graph, ideal)
    assert (score.satisfied, score.total) == (4, 5)
    assert score.misses == ('field tense="past" on A -acquired-> B: not written',)
    diff = diff_graphs(canonical_graph(_output()), graph)
    assert [line[:2] for line in diff.lines()] == ["~ ", "+ "]


# -- review round 1: sentences parsed by the run's syntax model, written down as it parsed them ----------------------


def _spec(text: str, spec: str) -> List[Tok]:
    """``word/POS/dep>head[;Feature=Value...]`` per token, as the syntax model parsed ``text``."""
    rows = []
    for item in spec.split():
        head_part, *feats = item.split(";")
        word, pos, rest = head_part.split("/", 2)
        dep, head = rest.rsplit(">", 1)
        rows.append((word, pos, dep, int(head), dict(f.split("=") for f in feats)))
    return _parse(text, rows)


PARSED = {
    "said": ("Talbrin Corporation said in 2020 that it acquired Orvel Corporation.",
             "Talbrin/PROPN/compound>1 Corporation/PROPN/nsubj>2 said/VERB/ROOT>2;Tense=Past;VerbForm=Fin "
             "in/ADP/prep>2 2020/NUM/pobj>3 that/SCONJ/mark>7 it/PRON/nsubj>7 "
             "acquired/VERB/ccomp>2;Tense=Past;VerbForm=Fin Orvel/PROPN/compound>9 Corporation/PROPN/dobj>7 "
             "./PUNCT/punct>2"),
    "two_dates": ("Talbrin Corporation acquired Orvel Corporation in 2019 and Kesh Corporation in 2021.",
                  "Talbrin/PROPN/compound>1 Corporation/PROPN/nsubj>2 acquired/VERB/ROOT>2;Tense=Past;VerbForm=Fin "
                  "Orvel/PROPN/compound>4 Corporation/PROPN/dobj>2 in/ADP/prep>2 2019/NUM/pobj>5 and/CCONJ/cc>2 "
                  "Kesh/PROPN/compound>9 Corporation/PROPN/conj>2 in/ADP/prep>2 2021/NUM/pobj>10 ./PUNCT/punct>2"),
    "with_revenue": ("Talbrin Corporation, with $3 billion in revenue, acquired Orvel Corporation.",
                     "Talbrin/PROPN/compound>1 Corporation/PROPN/nsubj>10 ,/PUNCT/punct>1 with/ADP/prep>1 "
                     "$/SYM/quantmod>6 3/NUM/compound>6 billion/NUM/pobj>3 in/ADP/prep>6 revenue/NOUN/pobj>7 "
                     ",/PUNCT/punct>1 acquired/VERB/ROOT>10;Tense=Past;VerbForm=Fin Orvel/PROPN/compound>12 "
                     "Corporation/PROPN/dobj>10 ./PUNCT/punct>10"),
    "company_of": ("Talbrin Corporation acquired Orvel Corporation, a $3 billion company.",
                   "Talbrin/PROPN/compound>1 Corporation/PROPN/nsubj>2 acquired/VERB/ROOT>2;Tense=Past;VerbForm=Fin "
                   "Orvel/PROPN/compound>4 Corporation/PROPN/dobj>2 ,/PUNCT/punct>4 a/DET/det>10 "
                   "$/SYM/quantmod>9 3/NUM/compound>9 billion/NUM/nummod>10 company/NOUN/appos>4 ./PUNCT/punct>2"),
    "ceo_joined": ("Dana Quillon, chief executive officer of Talbrin Corporation, joined Brassvane Corporation.",
                   "Dana/PROPN/compound>1 Quillon/PROPN/nsubj>10 ,/PUNCT/punct>1 chief/ADJ/amod>5 "
                   "executive/ADJ/amod>5 officer/NOUN/appos>1 of/ADP/prep>5 Talbrin/PROPN/compound>8 "
                   "Corporation/PROPN/pobj>6 ,/PUNCT/punct>1 joined/VERB/ROOT>10;Tense=Past;VerbForm=Fin "
                   "Brassvane/PROPN/compound>12 Corporation/PROPN/dobj>10 ./PUNCT/punct>10"),
    "merger": ("After its merger in 2019, Talbrin Corporation acquired Orvel Corporation.",
               "After/ADP/prep>8 its/PRON/poss>2 merger/NOUN/pobj>0 in/ADP/prep>2 2019/NUM/pobj>3 ,/PUNCT/punct>8 "
               "Talbrin/PROPN/compound>7 Corporation/PROPN/nsubj>8 acquired/VERB/ROOT>8;Tense=Past;VerbForm=Fin "
               "Orvel/PROPN/compound>10 Corporation/PROPN/dobj>8 ./PUNCT/punct>8"),
    "no_longer": ("Corvane Corporation no longer offers the Quellor Suite.",
                  "Corvane/PROPN/compound>1 Corporation/PROPN/nsubj>4 no/ADV/neg>3 longer/ADV/advmod>4 "
                  "offers/VERB/ROOT>4;Tense=Pres;VerbForm=Fin the/DET/det>7 Quellor/PROPN/compound>7 "
                  "Suite/PROPN/dobj>4 ./PUNCT/punct>4"),
    "conjuncts": ("Corvane Corporation previously offered the Quellor Suite and now offers the Sarnet Suite.",
                  "Corvane/PROPN/compound>1 Corporation/PROPN/nsubj>3 previously/ADV/advmod>3 "
                  "offered/VERB/ROOT>3;Tense=Past;VerbForm=Fin the/DET/det>6 Quellor/PROPN/compound>6 "
                  "Suite/PROPN/dobj>3 and/CCONJ/cc>3 now/ADV/advmod>9 offers/VERB/conj>3;Tense=Pres;VerbForm=Fin "
                  "the/DET/det>12 Sarnet/PROPN/compound>12 Suite/PROPN/dobj>9 ./PUNCT/punct>3"),
    "with_assets": ("Talbrin Corporation acquired Orvel Corporation, with $3 billion in assets.",
                    "Talbrin/PROPN/compound>1 Corporation/PROPN/nsubj>2 acquired/VERB/ROOT>2;Tense=Past;VerbForm=Fin "
                    "Orvel/PROPN/compound>4 Corporation/PROPN/dobj>2 ,/PUNCT/punct>2 with/ADP/prep>2 "
                    "$/SYM/quantmod>9 3/NUM/compound>9 billion/NUM/pobj>6 in/ADP/prep>9 assets/NOUN/pobj>10 "
                    "./PUNCT/punct>2"),
    "chairman_of": ("Chairman Dana Quillon of Brassvane Corporation signed the schedule.",
                    "Chairman/PROPN/compound>2 Dana/PROPN/compound>2 Quillon/PROPN/nsubj>6 of/ADP/prep>2 "
                    "Brassvane/PROPN/compound>5 Corporation/PROPN/pobj>3 signed/VERB/ROOT>6;Tense=Past;VerbForm=Fin "
                    "the/DET/det>8 schedule/NOUN/dobj>6 ./PUNCT/punct>6"),
    "formerly": ("Dana Quillon formerly served as director of Brassvane Corporation.",
                 "Dana/PROPN/compound>1 Quillon/PROPN/nsubj>3 formerly/ADV/advmod>3 "
                 "served/VERB/ROOT>3;Tense=Past;VerbForm=Fin as/ADP/prep>3 director/NOUN/pobj>4 of/ADP/prep>5 "
                 "Brassvane/PROPN/compound>8 Corporation/PROPN/pobj>6 ./PUNCT/punct>3"),
    "in_2019": ("Talbrin Corporation acquired Orvel Corporation in 2019.",
                "Talbrin/PROPN/compound>1 Corporation/PROPN/nsubj>2 acquired/VERB/ROOT>2;Tense=Past;VerbForm=Fin "
                "Orvel/PROPN/compound>4 Corporation/PROPN/dobj>2 in/ADP/prep>2 2019/NUM/pobj>5 ./PUNCT/punct>2"),
    "for_eur": ("Brassvane Corporation divested Orvik Corporation for EUR 12.5 million in 2022.",
                "Brassvane/PROPN/compound>1 Corporation/PROPN/nsubj>2 divested/VERB/ROOT>2;Tense=Past;VerbForm=Fin "
                "Orvik/PROPN/compound>4 Corporation/PROPN/dobj>2 for/ADP/prep>4 EUR/PROPN/compound>8 "
                "12.5/NUM/compound>8 million/NUM/pobj>5 in/ADP/prep>2 2022/NUM/pobj>9 ./PUNCT/punct>2"),
}


def _fill_parsed(key: str, predicate: str, subject: str, obj: str, **kw):
    text, spec = PARSED[key]
    return fill(_sentence(text, predicate, subject, obj), _spec(text, spec), data=DATA, grammar=GRAMMAR,
                declared=kw.pop("declared", ALL), **kw)


def test_a_verb_on_the_path_other_than_the_governing_verb_is_a_clause_boundary():
    result = _fill_parsed("said", "acquired", "Talbrin Corporation", "Orvel Corporation")
    assert _values(result.entries) == []
    assert result.notes["when"] == {"another_clause": 1}


def test_two_distinct_values_on_one_edge_write_none():
    for obj in ("Orvel Corporation", "Kesh Corporation"):
        result = _fill_parsed("two_dates", "acquired", "Talbrin Corporation", obj)
        assert _values(result.entries) == []
        assert result.notes["when"] == {"ambiguous": 2}


@pytest.mark.parametrize("key", ["with_revenue", "company_of", "merger"])
def test_a_value_describing_an_endpoint_or_another_event_does_not_attach(key):
    result = _fill_parsed(key, "acquired", "Talbrin Corporation", "Orvel Corporation")
    assert _values(result.entries) == []


def test_a_preposition_the_parser_hangs_on_the_object_still_attaches():
    result = _fill_parsed("for_eur", "divested", "Brassvane Corporation", "Orvik Corporation")
    assert _values(result.entries) == [("when", {"on": "2022"}),
                                       ("amount", {"value": "12500000", "currency": "EUR", "approximate": False})]


def test_a_title_on_the_subject_s_apposition_belongs_to_that_role_only():
    titles = ["chief executive officer", "director"]
    joined = _fill_parsed("ceo_joined", "holds_position_at", "Dana Quillon", "Brassvane Corporation",
                          office_titles=titles)
    assert _values(joined.entries) == []
    held = _fill_parsed("ceo_joined", "holds_position_at", "Dana Quillon", "Talbrin Corporation",
                        office_titles=titles)
    assert _values(held.entries) == [("title", "chief executive officer")]


def test_no_longer_marks_an_ended_relationship_past():
    result = _fill_parsed("no_longer", "offers", "Corvane Corporation", "Quellor Suite")
    assert _values(result.entries) == [("tense", "past")]
    assert result.entries[0].raw == "no longer"


def test_a_past_marker_applies_only_within_its_own_conjunct():
    first = _fill_parsed("conjuncts", "offers", "Corvane Corporation", "Quellor Suite", declared={"tense": True})
    second = _fill_parsed("conjuncts", "offers", "Corvane Corporation", "Sarnet Suite", declared={"tense": True})
    assert [(e.value, e.raw) for e in first.entries] == [("past", "previously")]
    assert [(e.value, e.raw) for e in second.entries] == [("present", "offers")]


def test_thousands_separators_are_data():
    assert _values(fill(_sentence("Talbrin Corporation acquired Orvel Corporation for $1,250,000.", "acquired",
                                  "Talbrin Corporation", "Orvel Corporation"),
                        _parse("Talbrin Corporation acquired Orvel Corporation for $1,250,000.",
                               ACQ_ROWS[:5] + [("for", "ADP", "prep", 2, {}), ("$", "SYM", "nmod", 7, {}),
                                               ("1,250,000", "NUM", "pobj", 5, {}),
                                               (".", "PUNCT", "punct", 2, {})]),
                        declared={"amount": True}, data=DATA, grammar=GRAMMAR).entries) == [
        ("amount", {"value": "1250000", "currency": "USD", "approximate": False})]


def test_a_list_sentence_over_the_edge_id_cap_refuses_the_mentions_record_and_runs_on():
    rows = [{**_admitted_row(ACQ), "decision": {"ledger_event_id": f"e{i:04d}"}} for i in range(257)]
    doc = _Doc(ACQ, ACQ_ROWS, ents=[("DATE", "2020")])
    out, rec, events = _stamp_run(rows, ACQ, {ACQ: doc}, services={},
                                  mentions={"enabled": True, "labels": ["DATE"]})
    assert rec is None and ("mentions_record", "refused") in events and len(out) == 257


def test_any_other_refusal_by_the_interface_refuses_the_record_by_name():
    events: List[Tuple[str, str, Any]] = []
    out, rec = stamp.stamp_admitted(
        [_admitted_row(ACQ)], bundle=_bundle({}, {"enabled": True, "labels": ["DATE"]}), services={}, record=ACQ,
        mark=lambda mech, outcome, _reason, **k: events.append((mech, outcome, k.get("reason_code"))),
        parse=lambda _: _Doc(ACQ, ACQ_ROWS, ents=[("DATE", "2020")]), facts=FACTS, model_by="m",
        sentences=[(0, len(ACQ))], doc_id="d" * 300)      # over the interface's id length
    assert rec is None and events == [("mentions_record", "refused", "mentions_invalid")]


def _flow(*parses: bool):
    steps = [SimpleNamespace(capability=SimpleNamespace(parses=p)) for p in parses]
    return SimpleNamespace(name="a_flow", steps=steps)


def test_a_flow_that_does_not_parse_skips_fields_and_refuses_the_mentions_record():
    events: List[Tuple[str, str]] = []
    ctx = SimpleNamespace(flow=_flow(False, False), services={})
    rels = [_admitted_row(ACQ)]
    out = stamp.at_admit(None, ctx, _bundle({"acquired": {"when": True}}), [], rels,
                         mark=lambda mech, outcome, _reason, **_: events.append((mech, outcome)))
    assert out is rels and events == [("relationship_fields", "no_op")]
    with pytest.raises(stamp.MentionsUnavailable, match="does not parse"):
        stamp.at_admit(None, ctx, _bundle({}, {"enabled": True, "labels": ["DATE"]}), [], rels,
                       mark=lambda *_, **__: None)


def test_an_unreadable_syntax_model_refuses_fields_and_mentions_by_name_and_never_crashes(monkeypatch):
    import kgspin_core.execution.ner_models as ner_models
    import kgspin_core.utils.nlp as nlp

    def missing():
        raise OSError("no such model")
    monkeypatch.setattr(nlp, "get_nlp_full", missing)
    monkeypatch.setattr(ner_models, "active_model_set",
                        lambda: SimpleNamespace(syntax=lambda _: SimpleNamespace(name="m", version="1")))
    events: List[Tuple[str, str, Any]] = []
    rels = [_admitted_row(ACQ)]
    state = SimpleNamespace(has=lambda _: False)
    out = stamp.at_admit(state, SimpleNamespace(flow=_flow(True), services={}),
                         _bundle({"acquired": {"when": True}}, {"enabled": True, "labels": ["DATE"]}), [], rels,
                         mark=lambda mech, outcome, _reason, **k: events.append((mech, outcome, k["reason_code"])))
    assert out is rels and "fields" not in rels[0]
    assert events == [("relationship_fields", "refused", "fields_parser_unavailable"),
                      ("mentions_record", "refused", "mentions_parser_unavailable")]


def test_only_capabilities_whose_rule_reads_the_parse_are_marked():
    from kgspin_core.capabilities.registry import CAPABILITIES
    marked = sorted(name for name, cap in CAPABILITIES.items() if cap.parses)
    assert marked == ["bind_relationships", "discover_relationship_candidates", "extract_relationships_hmodule",
                      "extract_relationships_trigger"]


def test_no_other_field_is_not_earned_by_a_missing_edge():
    ideal = {"format": "kgspin-lorem-ideal/2", "passage": "P1", "entities": [],
             "relationships": [{"subject": "A", "predicate": "acquired", "object": "C", "passages": ["P1"],
                                "fields": [{"field": "tense", "value": "past"}]}]}
    score = score_graph(canonical_graph(_output()), ideal)
    assert (score.satisfied, score.total) == (0, 3)


def test_the_agentic_request_text_is_data():
    sentence = _sentence(ACQ, "acquired", "Talbrin Corporation", "Orvel Corporation")
    request = agentic.build_request(sentence, subject="s", obj="o", declared=["when"], prompt=PROMPT)
    assert request["fields"] == {"when": "the when"} and request["rules"] == ["only this sentence"]
    assert agentic.render_prompt(request, PROMPT).startswith("Answer in JSON.\n")
    with pytest.raises(ValueError, match="agentic_prompt"):
        agentic.build_request(sentence, subject="s", obj="o", declared=["when"], prompt={})


def test_a_bed_variant_is_an_overlay_maps_merge_and_any_other_value_replaces():
    from kgspin_core.contract.bed import merge_overlay
    base = {"mentions_record": {"enabled": False, "labels": ["DATE", "MONEY"]}, "other": {"x": 1}}
    merged = merge_overlay(base, {"mentions_record": {"enabled": True, "labels": ["DATE"]}})
    assert merged == {"mentions_record": {"enabled": True, "labels": ["DATE"]}, "other": {"x": 1}}
    assert base["mentions_record"]["enabled"] is False


def test_a_value_reached_through_a_preposition_outside_the_data_list_does_not_attach():
    result = _fill_parsed("with_assets", "acquired", "Talbrin Corporation", "Orvel Corporation")
    assert result.entries == [] and result.notes["amount"] == {"another_preposition": 1}


def test_a_title_written_right_before_the_name_with_no_verb_between_the_names_attaches():
    result = _fill_parsed("chairman_of", "holds_position_at", "Dana Quillon", "Brassvane Corporation",
                          office_titles=["chairman"])
    assert _values(result.entries) == [("title", "Chairman")]


def test_a_past_verb_form_alone_writes_no_tense_a_marker_or_a_dated_past_does():
    assert _values(_fill_parsed("formerly", "holds_position_at", "Dana Quillon", "Brassvane Corporation",
                                office_titles=["director"]).entries) == [("tense", "past"), ("title", "director")]
    undated = _fill_parsed("in_2019", "acquired", "Talbrin Corporation", "Orvel Corporation")
    assert _values(undated.entries) == [("when", {"on": "2019"})]
    dated = _fill_parsed("in_2019", "acquired", "Talbrin Corporation", "Orvel Corporation", document_date="2021-06-30")
    assert _values(dated.entries) == [("when", {"on": "2019"}), ("tense", "past")]
