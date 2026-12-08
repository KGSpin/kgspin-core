"""The dropped-label vote's CAST, per pair: which candidate, which type, which row.

`spine_bindings._cast_label_votes` reads the dropped model label spans carried onto the state and casts one
`model_label_drop` marker per (candidate, type) whose row `evidence_weights.<T>.model_label_drop.<LABEL>` is above
0, naming the strongest row seen. Model-free: label spans and candidates are built by hand; the bundle is a minimal
double carrying only `ontology.<T>.evidence_weights`.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from kgspin_core.algebra import Derivation, EvidenceMarker, TypedObject
from kgspin_core.capabilities.evidence_families import MODEL_LABEL_DROP, MODEL_LABEL_DROP_KEY
from kgspin_core.execution import _honorific_coalescence
from kgspin_core.execution._name_core import Decorations
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.state import FlowState

TEXT = "Lorem Corp said Ipsum Fields of Dolor sat in Amet Ltd on Monday under the Sherman Act."
STEP = SimpleNamespace(capability=SimpleNamespace(name="observe_type"), label="observe_type")
TYPES = ("COMPANY", "PERSON", "CORPORATE_LEADER", "COMMERCIAL_OFFERING")


def _bundle(rows=None):
    """``rows``: {type: {LABEL: weight}} — the per-pair rows; a type missing from it declares no row."""
    rows = rows or {}

    def spec(t):
        w = {"keyword": 1.0, "spacy": 0.7}
        if t in rows:
            w[MODEL_LABEL_DROP] = dict(rows[t])
        return SimpleNamespace(evidence_weights=w)
    return SimpleNamespace(ontology=SimpleNamespace(items=lambda: [(t, spec(t)) for t in TYPES]))


@pytest.fixture(autouse=True)
def _no_decorations(monkeypatch):
    monkeypatch.setattr(sb, "_declared_decorations", lambda *_a: Decorations.of())
    monkeypatch.setattr(_honorific_coalescence, "get_bundle_honorifics", lambda *_a: ())


def _span(word):
    a = TEXT.index(word)
    return [a, a + len(word)]


def _cand(surface, *types):
    sp = _span(surface)
    o = TypedObject(object_id=f"default:{surface.lower()}",
                    attributes={"surface": surface, "span": tuple(sp), "all_spans": [tuple(sp)]})
    for t in types:
        o.markers.append(EvidenceMarker(source_id=f"keyword:{t}", family="keyword", type_name=t, raw_score=1.0,
                                        derivation=Derivation("lorem", detail={})))
    return o


def _state(cands, labels):
    st = FlowState()
    st.put("layout_document", [{"text": TEXT, "sentences": []}])
    st.put("entity_candidate", cands)
    for word, label in labels:
        st.model_label_spans.append({"model": "m", "label": label, "target": "drop", "span": _span(word),
                                     "text": word})
    return st


def _against(o):
    return sorted((m.type_name, m.derivation.detail[MODEL_LABEL_DROP_KEY]) for m in o.markers
                  if m.family == MODEL_LABEL_DROP)


def test_no_row_or_a_zero_row_casts_nothing_and_emits_nothing():
    for b in (_bundle(), _bundle({"COMPANY": {"DATE": 0.0}}), _bundle({"COMPANY": {}})):
        c = _cand("Monday", "COMPANY")
        st = _state([c], [("Monday", "DATE")])
        assert sb._cast_label_votes(st, STEP, b) == []
        assert _against(c) == [] and not list(st.signals.events)


def test_a_row_votes_only_against_its_own_type():
    """DATE x COMPANY declared, DATE x COMMERCIAL_OFFERING not: one vote, against COMPANY."""
    c = _cand("Monday", "COMPANY", "COMMERCIAL_OFFERING")
    st = _state([c], [("Monday", "DATE")])
    sb._cast_label_votes(st, STEP, _bundle({"COMPANY": {"DATE": 0.5}}))
    assert _against(c) == [("COMPANY", "DATE")]
    ev = [e for e in st.signals.events if e.mechanism == sb.LABEL_VOTE]
    assert ev and ev[0].outcome == "applied" and ev[0].inputs["votes"] == 1


def test_a_row_for_another_label_is_not_this_labels_row():
    c = _cand("Monday", "COMPANY")
    st = _state([c], [("Monday", "DATE")])
    sb._cast_label_votes(st, STEP, _bundle({"COMPANY": {"LAW": 1.0}}))
    assert _against(c) == []


def test_one_vote_per_type_at_the_strongest_row_seen():
    """Two dropped labels on the candidate's mentions: the type gets ONE vote, naming the stronger row."""
    c = _cand("Sherman Act", "COMPANY")
    st = _state([c], [("Sherman Act", "LAW"), ("Sherman Act", "WORK_OF_ART")])
    sb._cast_label_votes(st, STEP, _bundle({"COMPANY": {"LAW": 0.75, "WORK_OF_ART": 0.5}}))
    assert _against(c) == [("COMPANY", "LAW")]
    mk = [m for m in c.markers if m.family == MODEL_LABEL_DROP][0]
    assert mk.derivation.detail["rows_seen"] == {"LAW": 0.75, "WORK_OF_ART": 0.5}


def test_a_label_on_part_of_a_name_casts_nothing():
    """'Amet' inside the candidate 'Amet Ltd': not the same span."""
    c = _cand("Amet Ltd", "COMPANY")
    st = _state([c], [("Amet", "GPE")])
    sb._cast_label_votes(st, STEP, _bundle({"COMPANY": {"GPE": 1.0}}))
    assert _against(c) == []


def test_a_label_on_a_span_holding_the_name_and_more_casts_nothing():
    c = _cand("Ipsum Fields", "COMPANY")
    st = _state([c], [("Ipsum Fields of Dolor", "FAC")])
    sb._cast_label_votes(st, STEP, _bundle({"COMPANY": {"FAC": 1.0}}))
    assert _against(c) == []


def test_the_cast_is_idempotent_and_adds_only_new_pool_types():
    rows = {"COMPANY": {"DATE": 0.5}, "PERSON": {"DATE": 0.5}}
    c = _cand("Monday", "COMPANY")
    st = _state([c], [("Monday", "DATE")])
    sb._cast_label_votes(st, STEP, _bundle(rows))
    sb._cast_label_votes(st, STEP, _bundle(rows))
    assert _against(c) == [("COMPANY", "DATE")]
    c.markers.append(EvidenceMarker(source_id="seat_prior:x:object", family="seat_prior", type_name="PERSON",
                                    raw_score=1.0, derivation=Derivation("lorem", detail={})))
    sb._cast_label_votes(st, STEP, _bundle(rows))
    assert _against(c) == [("COMPANY", "DATE"), ("PERSON", "DATE")]


def test_the_vote_creates_no_candidate():
    c = _cand("Lorem Corp", "COMPANY")
    st = _state([c], [("Monday", "DATE"), ("Amet Ltd", "GPE")])
    sb._cast_label_votes(st, STEP, _bundle({"COMPANY": {"DATE": 1.0, "GPE": 1.0}}))
    assert [o.object_id for o in st.get("entity_candidate")] == ["default:lorem corp"]
    assert _against(c) == []


def test_carry_keeps_only_dropped_labels_whose_text_is_the_documents():
    st = _state([], [])
    rows = [{"start": 0, "end": 10, "text": "Lorem Corp", "label": "LAW", "model": "m", "target": "drop"},
            {"start": 0, "end": 10, "text": "Lorem Corq", "label": "LAW", "model": "m", "target": "drop"},
            {"start": 0, "end": 10, "text": "Lorem Corp", "label": "LAW", "model": "m", "target": "drop"},
            {"start": 0, "end": 10, "text": "Lorem Corp", "label": "ORG", "model": "m", "target": "ORG"}]
    sb._carry_label_spans(st, rows, lambda r: int(r["start"]))
    assert st.model_label_spans == [{"model": "m", "label": "LAW", "target": "drop", "span": [0, 10],
                                     "text": "Lorem Corp"}]
