"""FLEET-ADR-108 §6.5–6.6 (sprint adr108-master-data-layer-s2, T3) — the master-diff detector.

Synthetic, domain-free ledgers from the fixture builder (``tests/fixtures/master_diff/build.py``);
placeholder masters only."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kgspin_core.provenance import master_diff as MD
from tests.fixtures.master_diff import build as B

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "master_diff"


@pytest.fixture(scope="module")
def plain():
    return MD.affected_documents(FIX / "changes.json", FIX / "extracts")


@pytest.fixture(scope="module")
def narrow():
    return MD.affected_documents(FIX / "changes.json", FIX / "extracts", assume_from=B.FROM,
                                 narrow={"text_root": str(FIX / "texts"), "max_documents": 50})


def _classes(res):
    return {d["doc_id"]: d["class"] for d in res.report["documents"]}


def test_the_committed_fixture_is_the_builders_output(tmp_path):
    B.build(tmp_path)
    for p in sorted(tmp_path.rglob("*")):
        if p.is_file():
            rel = p.relative_to(tmp_path)
            assert (FIX / rel).read_bytes() == p.read_bytes(), f"{rel} is stale: re-run build.py"


def test_one_document_per_reason_class(plain):
    exp = json.loads((FIX / "expected.json").read_text())
    assert _classes(plain) == exp["documents"]
    assert plain.report["totals"]["by_class"] == exp["by_class"]
    assert plain.report["totals"]["by_change_kind"] == exp["by_change_kind"]


def test_every_change_kind_is_handled(plain):
    kinds = {c["change"] for c in plain.report["changes"].values() if c["count"]}
    assert kinds == {"alias_added", "alias_dropped", "alias_kind_changed", "masters_merged",
                     "alias_stoplisted", "alias_unstoplisted"}


def test_a_document_whose_only_trace_is_an_embedded_master_refusal_is_evidence(plain):
    assert _classes(plain)["doc03"] == MD.EVIDENCE


def test_version_mismatch_and_unrecorded_are_listed_never_included(plain):
    flagged = {d.doc_id for d in plain.impact.documents}
    assert "doc08" not in flagged and "doc09" not in flagged
    assert [d["doc_id"] for d in plain.report[MD.VERSION_MISMATCH]] == ["doc08"]
    assert plain.report[MD.VERSION_MISMATCH][0]["extracted_with"] == B.OTHER
    assert plain.impact.documents_without_master_version == ("doc09",)
    assert plain.impact.documents_scanned == 10


def test_assume_from_flags_the_unrecorded_document_and_says_so(narrow):
    exp = json.loads((FIX / "expected.json").read_text())["runs"]["narrow_assume"]
    assert _classes(narrow) == exp["documents"]
    assert narrow.report["totals"]["by_class"] == exp["by_class"]
    d9 = next(d for d in narrow.report["documents"] if d["doc_id"] == "doc09")
    assert d9[MD.ASSUMED_FROM] == B.FROM
    assert narrow.impact.documents_without_master_version == ()
    assert next(d for d in narrow.impact.documents if d.doc_id == "doc09").extracted_with == B.FROM


def test_text_occurrence_needs_narrow_and_asks_for_a_re_extract(plain, narrow):
    assert "doc07" not in _classes(plain)
    d7 = next(d for d in narrow.impact.documents if d.doc_id == "doc07")
    assert d7.action == "re_extract"
    assert {d.action for d in narrow.impact.documents if d.doc_id != "doc07"} == {"re_resolve"}


def test_narrow_refuses_past_its_ceiling():
    with pytest.raises(MD.MasterDiffInputError, match="ceiling"):
        MD.affected_documents(FIX / "changes.json", FIX / "extracts",
                              narrow={"text_root": str(FIX / "texts"), "max_documents": 2})


def test_ledger_contract_drift_is_refused(tmp_path):
    led = tmp_path / "x-ledger.jsonl"
    lines = (FIX / "extracts" / "doc01-ledger.jsonl").read_text().splitlines()
    hdr = json.loads(lines[0]); hdr["contract"] = "kgspin-ledger/9.9"
    led.write_text("\n".join([json.dumps(hdr), *lines[1:]]) + "\n")
    with pytest.raises(MD.MasterDiffInputError, match="contract drift"):
        MD.affected_documents(FIX / "changes.json", tmp_path)


def test_a_diff_that_is_not_the_contract_is_refused(tmp_path):
    bad = json.loads((FIX / "changes.json").read_text()); bad["diff_id"] = "f" * 64
    p = tmp_path / "d.json"; p.write_text(json.dumps(bad))
    with pytest.raises(MD.MasterDiffInputError, match="MasterDiff"):
        MD.affected_documents(p, FIX / "extracts")


def test_streaming_holds_no_ledger_after_its_document(monkeypatch):
    """Each ledger is opened, read to its end and closed before the next is opened."""
    import builtins
    real_open, open_now, seen = builtins.open, [], []

    class Tracked:
        def __init__(self, fh, name):
            self.fh, self.name = fh, name
        def __enter__(self):
            open_now.append(self.name); seen.append(list(open_now)); return self.fh
        def __exit__(self, *a):
            open_now.remove(self.name); return self.fh.__exit__(*a)

    def fake_open(path, *a, **k):
        fh = real_open(path, *a, **k)
        return Tracked(fh, str(path)) if str(path).endswith("-ledger.jsonl") else fh
    monkeypatch.setattr(builtins, "open", fake_open)
    MD.affected_documents(FIX / "changes.json", FIX / "extracts")
    assert seen and all(len(s) == 1 for s in seen) and open_now == []


def test_the_impact_is_the_interface_model_and_checks_against_its_diff(plain):
    from kgspin_interface.master_diff import check_impact_against_diff
    assert check_impact_against_diff(plain.impact, MD.load_diff(FIX / "changes.json")) is None
    assert plain.replay == [d["stem"] for d in plain.report["documents"]]


def test_bug812_formation_summary_refused_count_is_not_iterated(tmp_path):
    """BUG-812: the round-2 ledgers carry BOTH embedded_master summaries. The TRIGGER summary
    lists refused heads (`refused` = list); the FORMATION summary writes `refused` as a COUNT
    (int). The detector raised `TypeError: 'int' object is not iterable` on the count. Shapes as
    written by flow/spine_bindings.py (inputs + top-level reason_code)."""
    formation = ("relation_formation", "embedded_master",
                 {"module": "synthetic", "formed": 0, "occurrences": 2, "support": 0,
                  "refused": 5, "reason_code": "embedded_master_formation_summary"},
                 None, "embedded_master_formation_summary")
    trigger = ("coalesce_slugs", "embedded_master",
               {"claims": 0, "refused": [{"alias": "Tq Systems", "master_id": "m:tq",
                                          "head_span": [0, 10], "run_span": None,
                                          "reason_code": "head_not_name_shaped"}],
                "refused_by_reason": {"head_not_name_shaped": 1},
                "reason_code": "embedded_master_summary"},
               None, "embedded_master_summary")
    ext = tmp_path / "extracts"
    ext.mkdir()
    specs = {
        # the formation count alone: indexed without error, names no head
        "formation_only": {"mv": B.FROM, "objects": {"alpha item": []}, "events": [formation],
                           "text": "x"},
        # both summaries: the trigger's listed head is evidence; the count is ignored
        "both": {"mv": B.FROM, "objects": {"alpha item": []}, "events": [formation, trigger],
                 "text": "x"},
    }
    for stem, spec in specs.items():
        with open(ext / f"{stem}-ledger.jsonl", "w", encoding="utf-8") as fh:
            for rec in B._ledger_lines(stem, spec):
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
    res = MD.affected_documents(FIX / "changes.json", ext)
    assert _classes(res) == {"both": MD.EVIDENCE}
    assert res.report["totals"]["documents_in_scope"] == 2
    # a list-shaped `refused` on any OTHER embedded_master event is not read as heads either
    idx = MD.index_ledger(ext / "formation_only-ledger.jsonl", __import__(
        "kgspin_core.flow.spine_bindings", fromlist=["_normalize"])._normalize)
    assert idx.embedded == set()
