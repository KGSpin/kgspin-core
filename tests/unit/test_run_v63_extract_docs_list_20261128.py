"""run_v63_extract.py --docs: a list of documents in one process .

The run's document-independent half (bundle, flow, genre, services, the model preflight) is loaded ONCE; each entry's
document then runs through the same per-document function a one-document run uses, so it writes the same files. A
document that fails is reported with the rc its own run would have exited with and the next document still runs. The
byte-identity of the outputs against one-document runs is proved on real passages (run-v63-docs-list-proof); these
tests pin the loop, the manifest and the refusals with the loaders replaced.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "scripts" / "spec" / "run_v63_extract.py"


@pytest.fixture()
def rx():
    spec = importlib.util.spec_from_file_location("_t_run_v63_extract_docs_list", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture()
def fake_run(rx, monkeypatch):
    """Replace the slot, the load and the per-document run; record what each saw."""
    seen = {"loads": 0, "docs": []}
    import kgspin_core.tools.extract_slots as slots
    monkeypatch.setattr(slots, "acquire_extract_slot", lambda **_kw: object())

    def load(args, run_services, replay_backend):
        seen["loads"] += 1
        return {"run_services": run_services, "replay_backend": replay_backend}
    monkeypatch.setattr(rx, "_load_run_context", load)
    monkeypatch.setattr(rx, "_finish", lambda n, deg, reg: 3 if deg else (4 if reg else 0))
    return seen


def _manifest(tmp_path, entries, jsonl=False):
    p = tmp_path / ("docs.jsonl" if jsonl else "docs.json")
    p.write_text("\n".join(json.dumps(e) for e in entries) if jsonl else json.dumps(entries))
    return p


def _texts(tmp_path, *names):
    out = {}
    for n in names:
        (tmp_path / f"{n}.txt").write_text(f"{n} text.")
        out[n] = str(tmp_path / f"{n}.txt")
    return out


def test_models_load_once_and_every_entry_runs_with_its_own_arguments(rx, fake_run, tmp_path, monkeypatch):
    t = _texts(tmp_path, "A1", "B2", "C3")
    calls = []

    def run_doc(ctx, args, normalizer_record, doc_id, text, main_entity):
        calls.append((doc_id, text, main_entity, args.out, args.tag, list(args.main_entity_alias), normalizer_record))
        return {"rc": 0, "degraded": False, "registrant_absent": None}
    monkeypatch.setattr(rx, "_run_doc", run_doc)
    man = _manifest(tmp_path, [
        {"doc": "A1", "path": t["A1"], "no_protagonist": True, "out": str(tmp_path / "oa")},
        {"doc": "B2", "path": t["B2"], "main_entity": "Bravo Corp", "main_entity_alias": ["Bravo"]},
        {"doc": "C3", "path": t["C3"], "no_protagonist": True, "tag": "-x", "max_chars": 2},
    ])
    res = tmp_path / "res.json"
    rc = rx.main(["--native", "b.json", "--docs", str(man), "--out", str(tmp_path / "common"),
                  "--docs-results", str(res)])
    assert rc == 0
    assert fake_run["loads"] == 1
    assert [c[0] for c in calls] == ["A1", "B2", "C3"]
    assert calls[0][3] == tmp_path / "oa" and calls[1][3] == tmp_path / "common"     # entry out, else --out
    assert calls[1][2] == "Bravo Corp" and calls[1][5] == ["Bravo"] and calls[0][5] == []
    assert calls[2][1] == "C3" and calls[2][4] == "-x"                                # max_chars and tag per entry
    doc = json.loads(res.read_text())
    assert doc["rc"] == 0 and [d["doc"] for d in doc["documents"]] == ["A1", "B2", "C3"]
    assert all(d["rc"] == 0 for d in doc["documents"])


def test_a_failed_document_is_reported_and_the_next_one_runs(rx, fake_run, tmp_path, monkeypatch):
    t = _texts(tmp_path, "A1", "B2", "C3", "D4")

    def run_doc(ctx, args, normalizer_record, doc_id, text, main_entity):
        if doc_id == "A1":
            raise RuntimeError("written after the flow")
        if doc_id == "B2":
            return {"rc": rx.RUN_RAISED_RC, "degraded": False, "registrant_absent": None}
        if doc_id == "C3":
            return {"rc": 0, "degraded": True, "registrant_absent": None}
        return {"rc": 0, "degraded": False, "registrant_absent": "D4:registrant_absent_from_text"}
    monkeypatch.setattr(rx, "_run_doc", run_doc)
    man = _manifest(tmp_path, [{"doc": d, "path": t[d], "no_protagonist": True} for d in t], jsonl=True)
    res = tmp_path / "res.json"
    rc = rx.main(["--native", "b.json", "--docs", str(man), "--out", str(tmp_path), "--docs-results", str(res)])
    doc = json.loads(res.read_text())
    assert {d["doc"]: d["rc"] for d in doc["documents"]} == {"A1": 5, "B2": 5, "C3": 3, "D4": 4}
    assert rc == rx.RUN_RAISED_RC == doc["rc"]


@pytest.mark.parametrize("rcs,final", [((0, 3, 4), 3), ((4, 0), 4), ((2, 3), 2), ((0, 0), 0)])
def test_the_exit_status_is_the_most_severe_document(rx, fake_run, tmp_path, monkeypatch, rcs, final):
    names = [f"D{i}" for i in range(len(rcs))]
    t = _texts(tmp_path, *names)
    by = dict(zip(names, rcs))

    def run_doc(ctx, args, normalizer_record, doc_id, text, main_entity):
        r = by[doc_id]
        return {"rc": r if r in (2, 5) else 0, "degraded": r == 3,
                "registrant_absent": f"{doc_id}:x" if r == 4 else None}
    monkeypatch.setattr(rx, "_run_doc", run_doc)
    man = _manifest(tmp_path, [{"doc": d, "path": t[d], "no_protagonist": True} for d in names])
    assert rx.main(["--native", "b.json", "--docs", str(man), "--out", str(tmp_path)]) == final


def test_the_one_document_run_is_the_same_function_and_still_stops_at_a_raise(rx, fake_run, tmp_path, monkeypatch):
    t = _texts(tmp_path, "A1")
    calls = []

    def run_doc(ctx, args, normalizer_record, doc_id, text, main_entity):
        calls.append(doc_id)
        return {"rc": rx.RUN_RAISED_RC, "degraded": False, "registrant_absent": None}
    monkeypatch.setattr(rx, "_run_doc", run_doc)
    rc = rx.main(["--native", "b.json", "--doc", "A1", "--path", t["A1"], "--no-protagonist", "--out", str(tmp_path)])
    assert rc == rx.RUN_RAISED_RC and calls == ["A1"] and fake_run["loads"] == 1


@pytest.mark.parametrize("entries,needle", [
    ([{"doc": "a", "bogus": 1}], "not per-document flags"),
    ([{"path": "a.txt", "no_protagonist": True}], "names no doc"),
    ([], "non-empty list of objects"),
    ([1, 2], "non-empty list of objects"),
])
def test_a_bad_manifest_is_refused_before_anything_loads(rx, fake_run, tmp_path, capsys, entries, needle):
    man = _manifest(tmp_path, entries)
    assert rx.main(["--native", "b.json", "--docs", str(man)]) == 2
    assert needle in capsys.readouterr().err and fake_run["loads"] == 0


@pytest.mark.parametrize("extra", [["--path", "x.txt"], ["--scenario-dir", "d"], ["--normalizer-record", "n.json"]])
def test_docs_does_not_combine_with_single_document_inputs(rx, fake_run, tmp_path, extra, capsys):
    man = _manifest(tmp_path, [{"doc": "a", "path": "a.txt", "no_protagonist": True}])
    assert rx.main(["--native", "b.json", "--docs", str(man), *extra]) == 2
    assert "cannot be combined" in capsys.readouterr().err and fake_run["loads"] == 0


def test_an_entry_without_a_protagonist_declaration_is_refused_bug347(rx, fake_run, tmp_path, capsys):
    t = _texts(tmp_path, "A1", "B2")
    man = _manifest(tmp_path, [{"doc": "A1", "path": t["A1"], "no_protagonist": True}, {"doc": "B2", "path": t["B2"]}])
    assert rx.main(["--native", "b.json", "--docs", str(man)]) == 2
    assert "NO PROTAGONIST" in capsys.readouterr().err and fake_run["loads"] == 0


def test_entry_namespaces_do_not_share_mutable_state(rx, tmp_path):
    import argparse
    base = argparse.Namespace(main_entity_alias=["X"], docs=Path("m.json"), docs_results=None, tag="", out=tmp_path)
    a, b = rx._docs_args(base, [{"doc": "a", "main_entity_alias": ["A"]}, {"doc": "b"}])
    a.main_entity_alias.append("more")
    assert b.main_entity_alias == ["X"] and base.main_entity_alias == ["X"]
    assert a.docs is None and isinstance(rx._docs_args(base, [{"doc": "c", "out": "o"}])[0].out, Path)


def test_every_entry_key_is_a_flag_of_the_one_document_run(rx):
    """An entry sets exactly what the per-document flags set; a key that is not one cannot slip in."""
    src = RUNNER.read_text(encoding="utf-8")
    for k in rx.DOCS_KEYS:
        assert f'"--{k.replace("_", "-")}"' in src, k
