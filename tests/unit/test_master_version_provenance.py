"""FLEET-ADR-108 §2, §6.1 (T1, T4) — the master version taken in, checked and recorded.

* omit-on-None: with no master version, the identity event, the ledger header, the
  output's ``provenance`` and the ``_provenance`` block carry no ``master_version`` key;
* ``@current`` (and every non-id) is refused (``master_version_invalid``);
* a manifest whose id does not recompute, and a manifest that disagrees with the pack,
  are refused as ``contract_violation`` with a specific detail.

Synthetic, domain-free manifests (``MasterSnapshot.seal``)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest
from kgspin_interface.master_snapshot import MasterSnapshot

from kgspin_core.execution import _master_stoplist as MSL
from kgspin_core.models.lineage import Provenance
from kgspin_core.provenance import master_version as MV
from kgspin_core.provenance.envelope import build_provenance_block

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "scripts" / "spec" / "run_v63_extract.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("_t_run_v63_extract_adr108", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def manifest(stoplist_hash=None, rule="r1"):
    return MasterSnapshot.seal(
        domain="synthetic", content_hash="a" * 64, rule_version=rule,
        sources=[{"name": "registry-a", "kind": "company_master", "export_hash": "b" * 64,
                  "entity_count": 2}],
        stoplist_hash=stoplist_hash)


def _json(path: Path, doc) -> Path:
    path.write_text(json.dumps(doc))
    return path


RECORDS = {"zq": {"id": "m:zq", "master_id": "m:zq", "type": "COMPANY", "surface": "ZQ"},
           "zq corp": {"id": "m:zq", "type": "COMPANY", "surface": "Zq Corp"}}


def _args(**kw):
    base = dict(master_snapshot=None, master_stoplist=None, master_stoplist_sha256=None)
    base.update(kw)
    return argparse.Namespace(**base)


# ------------------------------------------------------------------ omit-on-None


def test_omit_provenance_block_without_master_version():
    prov = Provenance(extraction_bundle_version="v", timestamp=datetime(2026, 10, 31),
                      source_document="d")
    assert "master_version" not in build_provenance_block(prov)
    assert "master_version" not in prov.to_dict()
    prov.master_version = "1" * 64
    assert build_provenance_block(prov)["master_version"] == "1" * 64
    assert "master_version" not in prov.to_dict()   # the informational block is unchanged


def test_omit_identity_event_input_without_master_version():
    from kgspin_core.flow.spine_bindings import _master_version_input
    assert _master_version_input({}) == {} and _master_version_input(None) == {}
    assert _master_version_input({"master_version": None}) == {}
    assert _master_version_input({"master_version": "1" * 64}) == {"master_version": "1" * 64}


def test_omit_runner_inputs_without_master(runner, tmp_path):
    pack = _json(tmp_path / "pack.json", {"records": RECORDS})
    mv, sl, snap = runner._master_inputs(_args(), pack, RECORDS, "synthetic")
    assert (mv, sl, snap) == (None, None, None)
    assert runner._master_pack_meta(pack) == {}
    assert runner._master_inputs(_args(), None, {}, "synthetic") == (None, None, None)


def test_omit_header_and_output_keys_are_conditional_in_the_runner():
    """The runner adds each key only under ``if master_version`` (read at the source:
    the full runner is exercised by the W1 parity run)."""
    src = RUNNER.read_text()
    assert src.count('**({"master_version": master_version} if master_version else {})') == 2


# ------------------------------------------------------------------ intake and refusals


def test_pack_master_version_is_read(runner, tmp_path):
    m = manifest()
    pack = _json(tmp_path / "pack.json", {"records": RECORDS, "master_version": m.snapshot_id})
    mv, _sl, snap = runner._master_inputs(_args(), pack, RECORDS, "synthetic")
    assert mv == m.snapshot_id and snap is None


@pytest.mark.parametrize("bad", ["@current", "@latest", "abc", "A" * 64, "unknown"])
def test_current_and_non_ids_are_refused(runner, tmp_path, bad):
    pack = _json(tmp_path / "pack.json", {"records": RECORDS, "master_version": bad})
    with pytest.raises(MV.MasterVersionRefused) as exc:
        runner._master_inputs(_args(), pack, RECORDS, "synthetic")
    assert exc.value.reason == MV.MASTER_VERSION_INVALID


def test_manifest_is_verified_and_becomes_the_master_version(runner, tmp_path):
    m = manifest()
    mpath = _json(tmp_path / "m.json", m.model_dump(mode="json"))
    pack = _json(tmp_path / "pack.json", {"records": RECORDS})
    mv, _sl, snap = runner._master_inputs(_args(master_snapshot=mpath), pack, RECORDS, "synthetic")
    assert mv == m.snapshot_id == snap.snapshot_id


def test_tampered_manifest_id_is_a_contract_violation(runner, tmp_path):
    doc = dict(manifest().model_dump(mode="json"), snapshot_id="c" * 64)
    mpath = _json(tmp_path / "m.json", doc)
    with pytest.raises(MV.MasterVersionRefused) as exc:
        runner._master_inputs(_args(master_snapshot=mpath), None, {}, "synthetic")
    assert (exc.value.reason, exc.value.detail) == (MV.CONTRACT_VIOLATION, MV.SNAPSHOT_ID_MISMATCH)


def test_manifest_with_current_pointer_is_refused(runner, tmp_path):
    doc = dict(manifest().model_dump(mode="json"), snapshot_id="@current")
    with pytest.raises(MV.MasterVersionRefused) as exc:
        runner._master_inputs(_args(master_snapshot=_json(tmp_path / "m.json", doc)), None, {},
                              "synthetic")
    assert exc.value.reason == MV.MASTER_VERSION_INVALID


def test_manifest_and_pack_disagreement_is_a_contract_violation(runner, tmp_path):
    a, b = manifest(rule="r1"), manifest(rule="r2")
    pack = _json(tmp_path / "pack.json", {"records": RECORDS, "master_version": a.snapshot_id})
    mpath = _json(tmp_path / "m.json", b.model_dump(mode="json"))
    with pytest.raises(MV.MasterVersionRefused) as exc:
        runner._master_inputs(_args(master_snapshot=mpath), pack, RECORDS, "synthetic")
    assert (exc.value.reason, exc.value.detail) == (MV.CONTRACT_VIOLATION, MV.VERSION_DISAGREES)
    assert str(exc.value).startswith("contract_violation: master_version_disagrees")


def _stoplist(tmp_path):
    p = _json(tmp_path / "sl.json", {"version": "v1", "entries": [
        {"alias": "ZQ", "kind": "ticker", "master_id": "m:zq", "ruling": "test"}]})
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


def test_stoplist_must_be_the_one_the_snapshot_id_covers(runner, tmp_path):
    p, sha = _stoplist(tmp_path)
    pack = _json(tmp_path / "pack.json", {"records": RECORDS})
    good = _json(tmp_path / "good.json", manifest(stoplist_hash=sha).model_dump(mode="json"))
    mv, sl, _snap = runner._master_inputs(
        _args(master_snapshot=good, master_stoplist=p, master_stoplist_sha256=sha),
        pack, RECORDS, "synthetic")
    assert sl.sha256 == sha and sl.master_version == mv
    bare = _json(tmp_path / "bare.json", manifest().model_dump(mode="json"))
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        runner._master_inputs(
            _args(master_snapshot=bare, master_stoplist=p, master_stoplist_sha256=sha),
            pack, RECORDS, "synthetic")
    assert exc.value.reason == MSL.CONTRACT_VIOLATION and exc.value.code == MSL.MANIFEST_DISAGREES


def test_stoplist_flags_are_both_or_neither_and_stale_is_refused(runner, tmp_path):
    p, sha = _stoplist(tmp_path)
    with pytest.raises(MSL.MasterStoplistRefused):
        runner._master_inputs(_args(master_stoplist=p), None, RECORDS, "synthetic")
    pack = _json(tmp_path / "pack.json", {"records": {"yv": {"id": "m:yv", "type": "COMPANY"}}})
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        runner._master_inputs(_args(master_stoplist=p, master_stoplist_sha256=sha), pack,
                              {"yv": {"id": "m:yv", "type": "COMPANY"}}, "synthetic")
    assert exc.value.code == MSL.STALE


def test_pack_with_the_same_baked_stoplist_is_a_no_op(runner, tmp_path):
    # R90 / D-2 (sprint adr108-master-data-layer-s2): the baked claim is VERIFIED — the pack's
    # records no longer answer at the entry's (alias, master); one that still does is refused
    p, sha = _stoplist(tmp_path)
    applied = {k: v for k, v in RECORDS.items() if k != "zq"}
    pack = _json(tmp_path / "pack.json", {"records": applied, "stoplist": {"sha256": sha}})
    _mv, sl, _snap = runner._master_inputs(_args(master_stoplist=p, master_stoplist_sha256=sha),
                                           pack, applied, "synthetic")
    assert sl.pack_disposition == MSL.ALREADY_APPLIED_BY_PACK
    lying = _json(tmp_path / "lying.json", {"records": RECORDS, "stoplist": {"sha256": sha}})
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        runner._master_inputs(_args(master_stoplist=p, master_stoplist_sha256=sha),
                              lying, RECORDS, "synthetic")
    assert exc.value.code == MSL.CONFLICT and MSL.PACK_STILL_ANSWERS in exc.value.detail


def test_pack_naming_the_stoplists_snapshot_is_accepted_by_snapshot(runner, tmp_path):
    # R90: no baked block, but the pack names the snapshot whose manifest covers the stoplist
    p, sha = _stoplist(tmp_path)
    m = manifest(stoplist_hash=sha)
    snap = _json(tmp_path / "m.json", m.model_dump(mode="json"))
    applied = {k: v for k, v in RECORDS.items() if k != "zq"}
    pack = _json(tmp_path / "pack.json", {"records": applied, "master_version": m.snapshot_id})
    mv, sl, _snap = runner._master_inputs(
        _args(master_snapshot=snap, master_stoplist=p, master_stoplist_sha256=sha),
        pack, applied, "synthetic")
    assert mv == m.snapshot_id and sl.pack_disposition == MSL.ALREADY_APPLIED_BY_SNAPSHOT
    # without the manifest nothing verifies the claim: the entry suppresses nothing (stale)
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        runner._master_inputs(_args(master_stoplist=p, master_stoplist_sha256=sha),
                              pack, applied, "synthetic")
    assert exc.value.code == MSL.STALE
