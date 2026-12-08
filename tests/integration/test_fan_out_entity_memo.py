"""BUG-804 (sprint adr108-master-data-layer-s2) — a fan-out run RECORDS its entity-model calls
and a re-run with the recorded memo SERVES them: hits ≥ 1, 0 misses on unchanged inputs, the
same output; and the memo-unbound run is the run it always was.

Executor level, fan_out_balanced fixture flow, fake spaCy/GLiNER (no model is loaded).
Synthetic names only."""

from __future__ import annotations

import json

import pytest

from kgspin_core.algebra import Calibrator
from kgspin_core.flow import spine_bindings as sb
from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
from kgspin_core.flow.executor import Executor
from kgspin_core.flow.spine_bindings import SPINE_BINDINGS
from kgspin_core.replay.entity_memo import ENTITY_MODEL_MEMO, EntityModelMemo

from tests.flow.test_fan_out_restore_20260927 import _ELIG, _Bundle, _flow

DOC = ("Acme Holdings Inc. sells the Zq Widget and cloud services worldwide. "
       "Acme Holdings Inc. acquired Beta Corp last year. "
       "Our rivals market the Yv Gadget in stores.")
CALLS = {"spacy": 0, "gliner": 0}


def _fake_spacy(text, _label_map, **_kw):
    CALLS["spacy"] += 1
    out = []
    for surface, t in (("Zq Widget", "COMMERCIAL_OFFERING"), ("Beta Corp", "COMPANY"),
                       ("Acme Holdings Inc.", "COMPANY")):
        at = text.find(surface)
        if at >= 0:
            out.append({"text": surface, "start": at, "end": at + len(surface), "spacy_type": t})
    return out


def _fake_spacy_batch(texts, label_map, **_kw):
    n = CALLS["spacy"]
    out = [_fake_spacy(t, label_map) for t in texts]
    CALLS["spacy"] = n + 1                     # one batched call
    return out


def _fake_batch(texts, _plan):
    CALLS["gliner"] += 1
    out = []
    for t in texts:
        at = t.find("Zq Widget")
        out.append([{"text": "Zq Widget", "start": at, "end": at + len("Zq Widget"),
                     "gliner_type": "COMMERCIAL_OFFERING", "gliner_confidence": 0.875}]
                   if at >= 0 else [])
    return out


@pytest.fixture
def fakes(monkeypatch):
    monkeypatch.setattr("kgspin_core.execution.ner.spacy._spacy_extract_entities", _fake_spacy)
    monkeypatch.setattr("kgspin_core.execution.ner.spacy._spacy_extract_batch", _fake_spacy_batch)
    monkeypatch.setattr("kgspin_core.execution._gliner_labels.gliner_hits_batch", _fake_batch)
    monkeypatch.setattr(sb, "_assert_attempted_detectors_placed", lambda *a, **k: None)
    CALLS.update(spacy=0, gliner=0)


def _run(flow, memo=None):
    weights = {t: {f: 0.8 for f in ("spacy", "gliner", "keyword", "anchor", "master_data")}
               for t in ("COMPANY", "PERSON", "COMMERCIAL_OFFERING")}
    svc = {"bundle": _Bundle(), "calibrator": Calibrator(weights),
           "main_entity": _Bundle.MAIN_ENTITY, "doc_id": "bug804"}
    if memo is not None:
        svc[ENTITY_MODEL_MEMO] = memo
    st = Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(flow, DOC, ontology=_ELIG,
                                                               services=svc)
    return st


def _out(st):
    """The run's output, as bytes: every object's attributes + markers + verdict, and the
    mechanism events (the ledger)."""
    objs = {oid: (repr(o.attributes), repr(o.markers), repr(o.verdict))
            for oid, o in sorted(st.objects.items())}
    return json.dumps({"objects": objs, "events": st.signal_ledger()["mechanism_events"]},
                      sort_keys=True, default=repr)


@pytest.mark.parametrize("batch", [1, 4])
def test_record_then_serve_a_fan_out_run(tmp_path, fakes, batch):
    flow = _flow(tmp_path, f"bug804_{batch}", scan={"fan_window": 0},
                 components=("spacy", "gliner"), ner={"batch_sentences": batch})
    unbound = _out(_run(flow))
    n_unbound = dict(CALLS)
    assert n_unbound["spacy"] > 0 and n_unbound["gliner"] > 0, "the fixture must reach the models"

    CALLS.update(spacy=0, gliner=0)
    rec = EntityModelMemo()
    recorded = _out(_run(flow, rec))
    assert recorded == unbound, "a recording run is the run without the memo"
    comps = {k for k in rec.entries}
    assert rec.misses > 0 and rec.hits == 0 and comps, "the fan-out step recorded its calls"

    # the export round trip (state_export writes `to_json`, replay reads `from_json`)
    served = EntityModelMemo.from_json(json.loads(json.dumps(rec.to_json())))
    CALLS.update(spacy=0, gliner=0)
    replayed = _out(_run(flow, served))
    assert served.hits >= 1 and served.misses == 0
    assert CALLS == {"spacy": 0, "gliner": 0}, "nothing re-scored on unchanged inputs"
    assert replayed == unbound


def test_a_changed_sentence_misses_only_its_own_spacy_call(tmp_path, fakes):
    flow = _flow(tmp_path, "bug804_edit", scan={"fan_window": 0}, components=("spacy",))
    rec = EntityModelMemo()
    _run(flow, rec)
    global DOC
    saved = DOC
    try:
        DOC = saved.replace("cloud services worldwide", "cloud services globally")  # a windowed sentence
        served = EntityModelMemo.from_json(rec.to_json())
        _run(flow, served)
    finally:
        DOC = saved
    assert served.misses == 1 and served.hits >= 1
