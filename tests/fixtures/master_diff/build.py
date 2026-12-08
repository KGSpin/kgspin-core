"""Builder of the master-diff detector's fixture set (sprint adr108-master-data-layer-s2, T3).

Generates, never hand-written JSON:

* ``changes.json`` — a sealed ``MasterDiff`` (kgspin-interface) with one change of every kind;
* ``extracts/`` — ten synthetic documents' ``*-ledger.jsonl`` (headers minted through
  ``ledger_contract.mint_header``) + ``*-output.json`` (``elapsed_s``), one per reason class
  and per exclusion;
* ``texts/`` — the stored texts the ``--narrow`` pass reads;
* ``expected.json`` — the per-class and per-change-kind counts the detector must report, for
  the plain run (top-level ``by_class`` / ``by_change_kind``) and for
  ``--narrow --assume-from <from>`` (``runs.narrow_assume``).

Synthetic and domain-free: placeholder names (``Zq Corp``, alias ``ZQ``), ``m:`` master ids.

    python tests/fixtures/master_diff/build.py [OUT_DIR]     # default: this directory
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

HERE = Path(__file__).resolve().parent
FROM = "1" * 64
TO = "2" * 64
OTHER = "3" * 64
DOMAIN = "synthetic"


def changes() -> Any:
    from kgspin_interface.master_diff import MasterAliasChange, MasterDiff
    seal = MasterAliasChange.seal
    return MasterDiff.seal(domain=DOMAIN, from_snapshot=FROM, to_snapshot=TO, changes=(
        seal(change="alias_stoplisted", surface="ZQ", master_id="m:zq", alias_kind_after="ticker"),
        seal(change="alias_unstoplisted", surface="YV", alias_kind_after="ticker"),
        seal(change="alias_added", surface="Wx Labs", master_id="m:wx", alias_kind_after="name"),
        seal(change="alias_dropped", surface="Vu Group", master_id="m:vu", alias_kind_before="name"),
        seal(change="masters_merged", surface="Tq Systems", master_id="m:tq", merged_into="m:tq2"),
        seal(change="alias_kind_changed", surface="Sr", master_id="m:sr", alias_kind_before="name",
             alias_kind_after="ticker"),
    ))


def _marker(i: int, family: str, detail: Dict[str, Any], span=(0, 2)) -> Dict[str, Any]:
    mech = {"master_data": "master_data_match", "embedded_master": "embedded_master"}.get(
        family, "model_ner")
    return {"marker_id": i, "source_id": family, "family": family, "type": "COMPANY",
            "raw_score": 1.0, "claim_class": "typing",
            "derivation": {"mechanism": mech, "depends_on": [], "detail": detail},
            "cast_span": list(span), "retracted": False, "retraction": None}


def _event(seq: int, step: str, mechanism: str, inputs: Dict[str, Any], *,
           object_id: Optional[str] = None, reason_code: Optional[str] = None) -> Dict[str, Any]:
    out = {"_record": "event", "seq": seq, "step": step, "mechanism": mechanism, "inputs": inputs,
           "outcome": "applied", "reason": "synthetic", "object_id": object_id}
    if reason_code:
        out["reason_code"] = reason_code
    return out


#: doc stem -> (header master_version or None, objects {key: [markers]}, events, text)
def documents() -> Dict[str, Dict[str, Any]]:
    filler = {"alpha item": [_marker(1, "spacy", {"score_source": "absent"})]}
    return {
        # evidence: a master_data snap at the stoplisted alias
        "doc01": {"mv": FROM, "objects": {**filler, "zq": [
            _marker(1, "spacy", {}), _marker(2, "master_data", {"record": "m:zq"})]},
                  "events": [], "text": "ZQ reported results."},
        # evidence: an embedded_master CLAIM at the dropped alias
        "doc02": {"mv": FROM, "objects": {**filler, "vu group labs": [
            _marker(1, "embedded_master", {"master_id": "m:vu", "alias": "Vu Group"})]},
                  "events": [("coalesce_slugs", "embedded_master",
                              {"alias": "Vu Group", "master_id": "m:vu", "head": "Vu Group"},
                              "default:vu group labs", "embedded_master_claim")],
                  "text": "Vu Group Labs shipped."},
        # evidence whose ONLY trace is an embedded_master REFUSAL (the per-document summary)
        "doc03": {"mv": FROM, "objects": dict(filler),
                  "events": [("coalesce_slugs", "embedded_master",
                              {"claims": 0, "refused": [{"alias": "Tq Systems", "master_id": "m:tq",
                                                         "reason_code": "seat_unseated"}]},
                              None, "embedded_master_summary")],
                  "text": "Tq Systems was mentioned."},
        # evidence: a master_stoplist hit at the unstoplisted alias
        "doc04": {"mv": FROM, "objects": dict(filler),
                  "events": [("identity_snap", "master_stoplist",
                              {"site": "identity_snap", "suppressed_hits": [
                                  {"alias": "YV", "master_id": "m:yv", "span": [0, 2]}]},
                              None, "stoplist_applied")],
                  "text": "YV was suppressed."},
        # candidate_present: a candidate at the added alias, no master read
        "doc05": {"mv": FROM, "objects": {**filler, "wx labs": [_marker(1, "gliner", {})]},
                  "events": [], "text": "Wx Labs grew."},
        # candidate_present: a candidate at the kind-changed alias
        "doc06": {"mv": FROM, "objects": {**filler, "sr": [_marker(1, "spacy", {})]},
                  "events": [], "text": "SR rose."},
        # text_occurrence (--narrow only): the added alias in the text, no candidate
        "doc07": {"mv": FROM, "objects": dict(filler), "events": [],
                  "text": "Analysts compared it with Wx Labs last year."},
        # version_mismatch: extracted under another snapshot (evidence it would otherwise have)
        "doc08": {"mv": OTHER, "objects": {**filler, "zq": [
            _marker(1, "master_data", {"record": "m:zq"})]}, "events": [], "text": "ZQ again."},
        # master_version_unrecorded: a pre-FLEET-ADR-108 header (evidence under --assume-from)
        "doc09": {"mv": None, "objects": {**filler, "zq": [
            _marker(1, "master_data", {"record": "m:zq"})]}, "events": [], "text": "ZQ once more."},
        # in scope, unaffected
        "doc10": {"mv": FROM, "objects": dict(filler), "events": [], "text": "Nothing here."},
    }


def _ledger_lines(stem: str, spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    from kgspin_core.provenance.ledger_contract import mint_header
    extra = {"master_version": spec["mv"]} if spec["mv"] else {}
    events = []
    for n, (step, mech, inputs, oid, rc) in enumerate(spec["events"]):
        events.append(_event(n + 1, step, mech, inputs, object_id=oid, reason_code=rc))
    header = mint_header(doc=stem, doc_digest="d" * 64, bundle_digest="b" * 64, genre_digest="",
                         flow_id="synthetic@1", engine_sha="synthetic", verdicts=len(spec["objects"]),
                         events=len(events), extra=extra)
    lines: List[Dict[str, Any]] = [header, *events]
    for key, markers in sorted(spec["objects"].items()):
        lines.append({"_record": "markers", "object_id": f"default:{key}", "markers": markers})
        lines.append({"_record": "verdict", "object_id": f"default:{key}",
                      "verdict": {"state": "typed", "resolved_type": "COMPANY"}})
    return lines


def expected() -> Dict[str, Any]:
    d = changes()
    kind_of = {c.change: c.change for c in d.changes}
    plain_kinds = {k: 1 for k in kind_of}                 # one in-scope document per change
    return {
        "schema": "kgspin-core.master-diff-fixture-expected/1",
        "command": "master_diff_detector.py --diff changes.json --extracts extracts --out OUT",
        "diff_id": d.diff_id,
        "affected_documents": 6,
        "by_class": {"evidence": 4, "candidate_present": 2, "text_occurrence": 0,
                     "version_mismatch": 1, "master_version_unrecorded": 1, "assumed_from": 0},
        "by_change_kind": dict(sorted(plain_kinds.items())),
        "documents": {"doc01": "evidence", "doc02": "evidence", "doc03": "evidence",
                      "doc04": "evidence", "doc05": "candidate_present",
                      "doc06": "candidate_present"},
        "runs": {"narrow_assume": {
            "command": ("master_diff_detector.py --diff changes.json --extracts extracts --out OUT "
                        f"--narrow --text-root texts --assume-from {FROM}"),
            "affected_documents": 8,
            "by_class": {"evidence": 5, "candidate_present": 2, "text_occurrence": 1,
                         "version_mismatch": 1, "master_version_unrecorded": 0,
                         "assumed_from": 1},
            "by_change_kind": dict(sorted({**plain_kinds, "alias_added": 2,
                                           "alias_stoplisted": 2}.items())),
            "documents": {"doc01": "evidence", "doc02": "evidence", "doc03": "evidence",
                          "doc04": "evidence", "doc05": "candidate_present",
                          "doc06": "candidate_present", "doc07": "text_occurrence",
                          "doc09": "evidence"}}},
    }


def _dump(path: Path, doc: Any) -> None:
    path.write_text(json.dumps(doc, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def build(out: Path) -> None:
    out = Path(out)
    for sub in ("extracts", "texts"):
        if (out / sub).exists():
            shutil.rmtree(out / sub)
        (out / sub).mkdir(parents=True)
    d = changes()
    (out / "changes.json").write_text(d.model_dump_json(indent=1) + "\n", encoding="utf-8")
    for n, (stem, spec) in enumerate(sorted(documents().items())):
        with open(out / "extracts" / f"{stem}-ledger.jsonl", "w", encoding="utf-8") as fh:
            for rec in _ledger_lines(stem, spec):
                fh.write(json.dumps(rec, sort_keys=True) + "\n")
        _dump(out / "extracts" / f"{stem}-output.json", {"doc": stem, "elapsed_s": float(n + 1)})
        (out / "texts" / f"{stem}.txt").write_text(spec["text"] + "\n", encoding="utf-8")
    _dump(out / "expected.json", expected())


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE)
