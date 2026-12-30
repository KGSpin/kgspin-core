"""``run_extract.py --extract-document``: the run's own graph, on disk, in kgspin-interface's shape.

The flow is replaced by a finished state (no model), so these tests pin what is written, when, and what the caller's
date and genre become. That the graph itself is unchanged is the wiring check's to show."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from kgspin_interface.ingest import ExtractDocument

from kgspin_core.execution.extract_document import run_triple

RUNNER = Path(__file__).resolve().parents[2] / "scripts" / "spec" / "run_extract.py"
TEXT = "Talbrin acquired Orvel."


class _State:
    objects = [1, 2]
    ledger: list = []

    def __init__(self, events=(), rows=None, ran=()):
        self.models_ran = SimpleNamespace(records=list(ran))
        def named(oid, surface):
            return SimpleNamespace(object_id=oid, attributes={"surface": surface},
                                   verdict=SimpleNamespace(typed=True, type_name="COMPANY", state_label="COMPANY"))
        self.events = list(events)
        self.kinds = {"admitted_entity": [named("m1", "Talbrin"), named("m2", "Orvel")],
                      "admitted_relationship": rows if rows is not None else [
                          {"subject": "m1", "predicate": "acquired", "object": "m2", "confidence": 0.9,
                           "evidence": TEXT, "evidence_offsets": {"char_start": 0, "char_end": len(TEXT)}}],
                      "children_by_parent": [], "entity_candidate": []}

    def get(self, kind):
        return self.kinds[kind]

    def signal_ledger(self):
        return {"attributions": {"log_level": "default", "cap": 0, "byte_budget": 0, "recorded": 0, "dropped": 0,
                                 "truncated_by": None, "records": []},
                "marker_arrays": {}, "verdicts": {}, "mechanism_events": self.events}


@pytest.fixture()
def run(monkeypatch, tmp_path):
    """Runs the per-document function of the runner over a finished state; returns its status and its files."""
    spec = importlib.util.spec_from_file_location("_t_run_extract_writes_extract", RUNNER)
    rx = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rx)
    (tmp_path / "f.yaml").write_text("flow")
    monkeypatch.setattr(rx, "feature_states", lambda *_: {})
    monkeypatch.setattr(rx, "genre_digest", lambda *_: "g" * 64)
    bundle = SimpleNamespace(compile_provenance=SimpleNamespace(digest="b" * 64, tuned_with=None), protagonist=SimpleNamespace(self_reference=[]),
                             identity=SimpleNamespace(domain="d", bundle_schema_version="6.3"))
    ctx = {"bundle": bundle, "bundle_sha256": "c" * 64, "weights": {}, "type_paths": {}, "ontology": None, "pipeline": None,
           "flow_path": tmp_path / "f.yaml", "flow": SimpleNamespace(name="f", identity={"name": "f", "version": "2"}),
           "genre": None, "master_data": {}, "md_header": "master_data: none", "master_version": None,
           "master_stoplist": None, "master_services": {}, "lexicon_services": {},
           "run_services": {}, "replay_backend": None}
    seen = {}

    def go(*, state=None, found=True, **over):
        args = argparse.Namespace(**{**dict(
            scenario_dir=None, tag="", out=tmp_path / "out", native=tmp_path / "b.json", flow="f", log_level="default",
            main_entity_alias=[], main_entity_identity="", provider="", model="", upstream="", reasoning=None, model_slot=[],
            dump_kind=[], document_date=None, document_genre=None, extract_document=True), **over})

        class Engine:
            def __init__(self, *_):
                pass

            def run(self, *_, services, **__):
                seen["services"] = services
                return state or _State()
        monkeypatch.setattr(rx, "Executor", Engine)
        monkeypatch.setattr(rx, "strong_core_metrics", lambda *_: {"protagonist_found_as_candidate": found})
        status = rx._run_doc(ctx, args, None, "Doc-1", TEXT, "" if found else "Nobody Corporation")
        files = {f.name.removeprefix("doc-1-"): f for f in sorted((tmp_path / "out").glob("*"))}
        return status, files
    go.seen, go.rx, go.bundle = seen, rx, bundle
    return go


def _output(files):
    return json.loads(files["output.json"].read_text())


def test_the_extract_document_is_written_beside_the_other_two(run):
    status, files = run(document_date="2024-03-15", document_genre="news")
    assert status["rc"] == 0 and set(files) == {"extract.json", "ledger.jsonl", "output.json"}
    extract = ExtractDocument.model_validate_json(files["extract.json"].read_bytes())
    header = json.loads(files["ledger.jsonl"].read_text().splitlines()[0])
    assert (extract.doc_id, extract.text, extract.chunk_map) == ("Doc-1", TEXT, None)
    assert extract.provenance_triple == run_triple(header) and extract.provenance_triple.pipeline_version == "f@2"
    [fact] = extract.relationships
    assert (fact.predicate, fact.confidence, fact.document_time) == ("acquired", 0.9, "2024-03-15")
    assert fact.assertions[0].provenance.source_sentence == TEXT
    assert _output(files)["document"] == {"published": "2024-03-15", "genre": "news"}
    assert run.seen["services"]["document_time"] == "2024-03-15"


def test_without_the_option_there_is_no_extract_and_none_is_left_from_an_earlier_run(run):
    assert "extract.json" in run()[1]
    assert set(run(extract_document=False)[1]) == {"ledger.jsonl", "output.json"}


def test_what_the_caller_does_not_say_is_absent(run):
    _, files = run()
    assert "document" not in _output(files) and "document_time" not in run.seen["services"]
    assert '"document_time":null' in files["extract.json"].read_text().replace(" ", "")


@pytest.mark.parametrize("date,on_the_fact", [("2024", None), ("2024-03", None), ("2024-03-15T08:00:00Z", "2024-03-15T08:00:00Z")])
def test_a_date_is_kept_at_its_own_precision(run, date, on_the_fact):
    _, files = run(document_date=date)
    assert _output(files)["document"] == {"published": date}
    assert ExtractDocument.model_validate_json(files["extract.json"].read_bytes()).relationships[0].document_time == on_the_fact


def test_the_output_says_when_the_run_was_how_long_it_took_and_which_bundle_file_it_read(run):
    out = _output(run()[1])
    start, end = (datetime.fromisoformat(out[k]) for k in ("started_at", "finished_at"))
    assert start.utcoffset() == timedelta(0) and abs((end - start).total_seconds() - out["elapsed_s"]) < 0.002
    assert out["cpu_s"] >= 0 and out["bundle_sha256"] == "c" * 64


def test_a_refused_or_degraded_run_writes_no_extract_and_its_output_says_why(run):
    run()
    status, files = run(found=False)
    assert status["registrant_absent"] and "extract.json" not in files and "run_refused" in _output(files)
    status, files = run(state=_State(events=[{"mechanism": "x", "reason": "no model", "inputs": {"family_state": "DEGRADED"}}]))
    assert status["degraded"] is True and "extract.json" not in files and _output(files)["run_degraded"] == ["no model"]


def test_an_edge_the_contract_cannot_hold_fails_the_document(run, capsys):
    status, files = run(state=_State(rows=[{"subject": "m1", "predicate": "acquired", "object": "nobody"}]))
    assert status["rc"] == run.rx.RUN_RAISED_RC and "extract.json" not in files
    assert "nobody" in capsys.readouterr().err


@pytest.mark.parametrize("date", ["May 2020", "2022-Q1", "2022-13", "2022-02-30", "20220301", "2022-03-01T08:00:00", "", 2022])
def test_a_date_that_cannot_be_compared_is_refused_before_anything_loads(run, tmp_path, monkeypatch, capsys, date):
    monkeypatch.setattr(run.rx, "_load_run_context", lambda *_: pytest.fail("loaded"))
    (tmp_path / "a.txt").write_text(TEXT)
    listed = tmp_path / "docs.json"
    listed.write_text(json.dumps([{"doc": "a", "path": str(tmp_path / "a.txt"), "no_protagonist": True, "document_date": date}]))
    assert run.rx.main(["--native", "b.json", "--docs", str(listed), "--out", str(tmp_path)]) == 2
    assert "document date" in capsys.readouterr().err


def test_each_document_of_a_list_has_its_own_date_and_genre(run):
    base = argparse.Namespace(main_entity_alias=[], document_date="2020", document_genre=None)
    first, second = run.rx._docs_args(base, [{"doc": "a", "document_date": "2021-02-03", "document_genre": "filing"}, {"doc": "b"}])
    assert (first.document_date, first.document_genre) == ("2021-02-03", "filing")
    assert (second.document_date, second.document_genre) == ("2020", None)


@pytest.mark.parametrize("engine,code", [("0123456789ab-dirty", "0123456789ab-dirty"), ("kgspin-core==1.2", "dist-1.2"), ("unknown", "source:5d")])
def test_the_extract_names_its_engine(engine, code):
    header = {"engine_sha": engine, "source_digest": "5d", "bundle_digest": hashlib.sha256(b"").hexdigest(), "flow_id": "f@1"}
    assert run_triple(header).code_sha == code


RAN = {"role": "detector", "step": "detect_entities", "model": "acme/detector", "named_revision": "r7", "revision": "c7"}


@pytest.mark.parametrize("tuned,result,line", [
    (None, "no_stamp", "models: no tuned record in the bundle"),
    ("c7", "same", "models: the same as the bundle's tuning record"),
    ("c6", "different", "models: detector differs (tuned with acme/detector@c6, ran acme/detector@c7)")])
def test_the_models_that_ran_and_their_difference_from_the_tuning_record_are_reported_and_change_no_status(
        run, capsys, tuned, result, line):
    run.bundle.compile_provenance.tuned_with = tuned and {
        "models": [{"role": "detector", "model": "acme/detector", "revision": tuned, "flows": ["f"]}]}
    status, files = run(state=_State(ran=[RAN]))
    assert status == run(state=_State())[0] and status["rc"] == 0, "the same status whatever the difference"
    status, files = run(state=_State(ran=[RAN]))
    header = json.loads(files["ledger.jsonl"].read_text().splitlines()[0])
    for where in (_output(files)["provenance"], header):
        assert where["models_ran"] == [RAN] and [r["result"] for r in where["model_differences"]] == [result]
    assert f"Doc-1: {line}" in capsys.readouterr().out and "extract.json" in files
