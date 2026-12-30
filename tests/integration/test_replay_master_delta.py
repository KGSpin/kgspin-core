"""Replay under a MASTER delta reproduces the full run.

A base run writes its cuts (each records the master it was computed under, and every cut
after the first master reader is keyed by it). ``replay.apply(..., master=...)`` with a
stoplist candidate:

* records ``master_delta``, ``first_master_step`` and the gate's frame
  (``axis:master_version``), and its graph equals a full run under the stoplist;
* never resumes from a cut taken after the first master reader under another master, nor
  from one whose master is unrecorded (a stale cut);
* is refused by the comparison gate under a frame that does not declare the master axis.

Probe flow ``d`` (discovery, spaCy only); every name is invented.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json

import pytest

from kgspin_core import replay as RP
from kgspin_core.flow import state_export as SE
from kgspin_core.flow.compiler import compile_flow
from kgspin_core.replay import cache as C
from tests._starting_values import with_starting_values
from tests.flow.test_prd139_embedded_master_flow import TEXT, artifact
from tests.integration.test_master_stoplist_sites import MASTER

MV = "2" * 64
SERVICES = {"genre": None, "master_data": MASTER, "main_entity": "Pellwater Corporation",
            "doc_id": "adr108-replay"}
BOUNDARIES = ("pretyping", "post_typing")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from tests.fixtures.unread_levers.synthetic import flow as probe_flow
    tmp = tmp_path_factory.mktemp("replay-master")
    flow = compile_flow(probe_flow("d"))
    art = with_starting_values(artifact(cell=1.0))
    sl_path = tmp / "stoplist.json"
    sl_path.write_text(json.dumps({"version": "v1", "entries": [
        {"alias": "Orlith Corporation", "kind": "name", "master_id": "M-ORL", "ruling": "test"}]}))
    sha = hashlib.sha256(sl_path.read_bytes()).hexdigest()
    master = {"version": MV, "stoplist": {"path": str(sl_path), "sha256": sha}}

    def base_run(sub, services):
        d = tmp / sub
        d.mkdir()
        paths = {n: d / f"doc-state.{n}.json.gz" for n in BOUNDARIES}
        cp = SE.checkpoint_writers(paths, flow, bundle_identity={"t": 1}, services=services,
                                   doc={"doc": "adr108", "doc_digest": "d"}, bundle_data=art)
        st = RP.full_run(TEXT, art, flow, services=services, checkpoint=cp)
        return paths, SE.graph_of(st)

    base_paths, base_graph = base_run("base", dict(SERVICES))
    cand_services = {**SERVICES, **RP._master_services(master, SERVICES)}
    cand_paths, cand_graph = base_run("cand", cand_services)
    full = SE.graph_of(RP.full_run(TEXT, art, flow, services=cand_services))
    return dict(flow=flow, art=art, master=master, sha=sha, base_paths=base_paths,
                base_graph=base_graph, cand_paths=cand_paths, full=full)


def _cached(paths, art, graph):
    return RP.CachedDocument(exports={k: v for k, v in paths.items()}, base_bundle=art,
                             base_graph=graph)


def test_the_export_records_its_master_and_keys_cuts_after_the_reader(setup):
    with gzip.open(setup["cand_paths"]["pretyping"], "rb") as fh:
        doc = json.loads(fh.read())
    assert doc["services"]["master"] == {"version": MV, "stoplist_sha256": setup["sha"]}
    assert doc["identity"]["cut_key"]["master"] == {"version": MV, "stoplist_sha256": setup["sha"]}
    with gzip.open(setup["base_paths"]["pretyping"], "rb") as fh:
        base = json.loads(fh.read())
    assert base["services"]["master"] == {"version": None, "stoplist_sha256": None}


def test_replay_under_a_stoplist_delta_equals_the_full_run(setup):
    res = RP.apply(setup["art"], _cached(setup["base_paths"], setup["art"], setup["base_graph"]),
                   flow=setup["flow"], services=dict(SERVICES), master=setup["master"])
    d = res.decision
    assert d["frame"] == "axis:master_version" and d["comparison"]["comparable"] is True
    assert d["master_delta"] == {"from": {"version": None, "stoplist_sha256": None},
                                 "to": {"version": MV, "stoplist_sha256": setup["sha"]},
                                 "recorded": True}
    assert d["first_master_step"] == "detect_entities"
    # every cut lies after the first master reader, under another master: none holds
    assert res.mode == RP.RERUN_FULL and all(not c["master_ok"] for c in d["cut_checks"])
    assert "entity_model_memo" in d and "relation_model_memo" in d
    assert RP.comparable_graph(res.graph) == RP.comparable_graph(setup["full"])
    assert RP.comparable_graph(res.graph) != RP.comparable_graph(setup["base_graph"])


def test_a_cut_under_the_same_master_is_resumed(setup):
    # with the base graph at hand, no field and no master differs: the graph is returned as is
    res = RP.apply(setup["art"], _cached(setup["cand_paths"], setup["art"], setup["full"]),
                   flow=setup["flow"], services=dict(SERVICES), master=setup["master"])
    assert res.decision["master_delta"] is None and res.mode == RP.UNCHANGED
    # without it, the latest cut is resumed: its key (and its master) holds
    res = RP.apply(setup["art"], _cached(setup["cand_paths"], setup["art"], None),
                   flow=setup["flow"], services=dict(SERVICES), master=setup["master"])
    assert res.decision["master_delta"] is None
    assert res.mode.startswith(RP.REPLAY)
    assert RP.comparable_graph(res.graph) == RP.comparable_graph(setup["full"])


def test_a_cut_with_no_recorded_master_is_refused_after_the_reader(setup, tmp_path):
    stale = {}
    for name, path in setup["cand_paths"].items():
        with gzip.open(path, "rb") as fh:
            doc = json.loads(fh.read())
        doc = copy.deepcopy(doc)
        doc["services"].pop("master")
        doc["identity"]["cut_key"].pop("master")
        stale[name] = doc
    res = RP.apply(setup["art"], RP.CachedDocument(exports=stale, base_bundle=setup["art"],
                                                   base_graph=setup["full"]),
                   flow=setup["flow"], services=dict(SERVICES), master=setup["master"])
    assert res.decision["master_delta"]["recorded"] is False
    assert res.mode == RP.RERUN_FULL
    assert all(c["master_ok"] is False for c in res.decision["cut_checks"])
    assert RP.comparable_graph(res.graph) == RP.comparable_graph(setup["full"])


def test_the_gate_refuses_a_master_delta_under_frame_same(setup):
    with pytest.raises(RP.ReplayError, match="master_version"):
        RP.apply(setup["art"], _cached(setup["base_paths"], setup["art"], setup["base_graph"]),
                 flow=setup["flow"], services=dict(SERVICES), master=setup["master"], frame="same")


def test_first_master_reader_is_the_declared_reader():
    assert C.master_reader_index(["preprocess_layout", "scan_relationship_signals", "birth_slugs",
                                  "coalesce_slugs"]) == 3


# ------------------------------------------------- R90 / D-3: replay runs the script's intake
# sprint adr108-master-data-layer-s2 T1: `replay.apply(master=…)` and the extraction script
# both call `_master_stoplist.check_intake`; a replay refuses what an extraction refuses.

def _runner():
    import importlib.util
    import sys
    from pathlib import Path
    path = Path(__file__).resolve().parents[2] / "scripts" / "spec" / "run_extract.py"
    spec = importlib.util.spec_from_file_location("_t_run_extract_replay", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _r90_inputs(tmp_path):
    from kgspin_interface.master_snapshot import MasterSnapshot
    sl = tmp_path / "sl.json"
    sl.write_text(json.dumps({"version": "v1", "entries": [
        {"alias": "Orlith Corporation", "kind": "name", "master_id": "M-ORL", "ruling": "test"}]}))
    sha = hashlib.sha256(sl.read_bytes()).hexdigest()
    m = MasterSnapshot.seal(domain="synthetic", content_hash="a" * 64, rule_version="r1",
                            sources=[{"name": "registry-a", "kind": "company_master",
                                      "export_hash": "b" * 64, "entity_count": 2}],
                            stoplist_hash=sha)
    snap = tmp_path / "manifest.json"
    snap.write_text(json.dumps(m.model_dump(mode="json")))
    without = {k: v for k, v in MASTER.items() if k != "orlith corporation"}
    packs = {}
    for name, doc in {
        "by_snapshot": {"records": without, "master_version": m.snapshot_id},
        "by_pack": {"records": without, "master_version": m.snapshot_id,
                    "stoplist": {"sha256": sha}},
        "lying": {"records": MASTER, "master_version": m.snapshot_id,
                  "stoplist": {"sha256": sha}},
        "other_snapshot": {"records": without, "master_version": "7" * 64},
    }.items():
        p = tmp_path / f"pack-{name}.json"
        p.write_text(json.dumps(doc))
        packs[name] = (p, doc["records"])
    return sl, sha, snap, m.snapshot_id, packs


def _script_outcome(rv, sl, sha, snap, pack, records):
    import argparse
    from kgspin_core.execution import _master_stoplist as MSL
    args = argparse.Namespace(master_stoplist=sl, master_stoplist_sha256=sha,
                              master_snapshot=snap)
    try:
        _mv, stop, _s = rv._master_inputs(args, pack, records, None)
        return ("accept", stop.pack_disposition)
    except MSL.MasterStoplistRefused as exc:
        return ("refuse", exc.code)


def _replay_outcome(sl, sha, snap, mv, pack, records):
    from kgspin_core.execution import _master_stoplist as MSL
    master = {"version": mv, "stoplist": {"path": str(sl), "sha256": sha}, "pack": str(pack)}
    if snap is not None:
        master["snapshot"] = str(snap)
    try:
        out = RP._master_services(master, {"master_data": records})
        return ("accept", out[MSL.SERVICE_KEY].pack_disposition)
    except RP.ReplayError as exc:
        for code in (MSL.STALE, MSL.CONFLICT, MSL.MANIFEST_DISAGREES):
            if code in str(exc):
                return ("refuse", code)
        raise


@pytest.mark.parametrize("case,with_snapshot,expected", [
    ("by_snapshot", True, ("accept", "already_applied_by_snapshot")),
    ("by_pack", True, ("accept", "already_applied_by_pack")),
    ("lying", True, ("refuse", "master_stoplist_conflict")),
    ("other_snapshot", False, ("refuse", "master_stoplist_stale")),
    ("by_snapshot", False, ("refuse", "master_stoplist_stale")),
])
def test_replay_intake_equals_the_script_intake(tmp_path, case, with_snapshot, expected):
    sl, sha, snap, mv, packs = _r90_inputs(tmp_path)
    pack, records = packs[case]
    snap = snap if with_snapshot else None
    script = _script_outcome(_runner(), sl, sha, snap, pack, records)
    replay = _replay_outcome(sl, sha, snap, mv, pack, records)
    assert script == replay == expected


def test_apply_refuses_before_running_anything(tmp_path):
    sl, sha, snap, mv, packs = _r90_inputs(tmp_path)
    pack, records = packs["lying"]
    master = {"version": mv, "stoplist": {"path": str(sl), "sha256": sha}, "pack": str(pack),
              "snapshot": str(snap)}
    with pytest.raises(RP.ReplayError, match="master_stoplist_conflict: pack_still_answers"):
        RP.apply({}, RP.CachedDocument(exports={}, base_bundle={}, base_graph=None), flow=None,
                 services={"master_data": records}, master=master)
