"""FLEET-ADR-108 §4.3–4.4 (T2) — the stoplist loader and the one filtered master view.

Synthetic, domain-free: placeholder masters (``Zq Corp``, alias ``zq``)."""

from __future__ import annotations

import hashlib
import json

import pytest

from kgspin_core.execution import _master_stoplist as MSL
from kgspin_core.flow.spine_bindings import _normalize


def _write(tmp_path, doc, name="stoplist.json"):
    p = tmp_path / name
    p.write_text(json.dumps(doc) if not isinstance(doc, str) else doc)
    return p, hashlib.sha256(p.read_bytes()).hexdigest()


ENTRY = {"alias": "ZQ", "kind": "ticker", "master_id": "m:zq", "evidence": "synthetic",
         "ruling": "test"}
DOC = {"schema": "synthetic/1", "version": "v1", "status": "in-sample-derived; promotion-blocked",
       "entries": [ENTRY]}


def records():
    return {"zq": {"id": "m:zq", "master_id": "m:zq", "type": "COMPANY", "surface": "ZQ"},
            "zq corp": {"id": "m:zq", "master_id": "m:zq", "type": "COMPANY",
                        "surface": "Zq Corp"},
            "yv": {"id": "m:yv", "type": "COMPANY", "surface": "YV"}}


@pytest.fixture
def stoplist(tmp_path):
    p, sha = _write(tmp_path, DOC)
    return MSL.load_stoplist(p, sha)


def test_load_reads_version_status_and_entries(stoplist):
    assert stoplist.version == "v1" and len(stoplist.entries) == 1
    assert stoplist.status == "in-sample-derived; promotion-blocked"
    assert stoplist.entries[0].as_event() == {"alias": "ZQ", "kind": "ticker",
                                              "master_id": "m:zq", "ruling": "test"}


def test_hash_mismatch_is_refused(tmp_path):
    p, _sha = _write(tmp_path, DOC)
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        MSL.load_stoplist(p, "0" * 64)
    assert exc.value.code == MSL.HASH_MISMATCH
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        MSL.load_stoplist(p, "not-hex")
    assert exc.value.code == MSL.HASH_MISMATCH


@pytest.mark.parametrize("doc", [
    "not json", [1], {"entries": [ENTRY]}, {"version": "v1", "entries": []},
    {"version": "v1", "entries": [{"alias": "ZQ", "kind": "ticker"}]},
    {"version": "v1", "entries": [ENTRY, ENTRY]},
])
def test_malformed_is_refused(tmp_path, doc):
    p, sha = _write(tmp_path, doc)
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        MSL.load_stoplist(p, sha)
    assert exc.value.code == MSL.MALFORMED


def test_view_suppresses_only_the_named_alias_of_the_named_master(stoplist):
    recs = records()
    view = MSL.build_view(recs, stoplist, _normalize)
    assert set(view.records) == {"zq corp", "yv"}          # the master's other alias survives
    assert [(k, e.master_id) for k, _r, e in view.suppressed] == [("zq", "m:zq")]
    assert view.stale == [] and view.kind_unverified is True
    assert set(recs) == {"zq", "zq corp", "yv"}               # the records are never edited


def test_another_masters_alias_with_the_same_spelling_survives_and_the_entry_is_stale(tmp_path):
    p, sha = _write(tmp_path, dict(DOC, entries=[dict(ENTRY, master_id="m:other")]))
    view = MSL.build_view(records(), MSL.load_stoplist(p, sha), _normalize)
    assert "zq" in view.records and view.suppressed == []
    assert [e.master_id for e in view.stale] == ["m:other"]


def test_record_kind_is_checked_when_carried(stoplist):
    recs = records()
    recs["zq"] = dict(recs["zq"], kind="name")              # another kind: not this entry
    view = MSL.build_view(recs, stoplist, _normalize)
    assert "zq" in view.records and len(view.stale) == 1
    recs["zq"] = dict(recs["zq"], kind="ticker")
    view = MSL.build_view(recs, stoplist, _normalize)
    assert "zq" not in view.records and view.kind_unverified is False


def test_view_is_cached_by_identity(stoplist):
    recs = records()
    v1 = MSL.view_for(recs, stoplist, _normalize)
    assert MSL.view_for(recs, stoplist, _normalize) is v1
    # an equal but distinct records object is a different service: a different view
    assert MSL.view_for(records(), stoplist, _normalize) is not v1
    # the same records under another stoplist object: a different view
    assert MSL.view_for(recs, stoplist.with_(), _normalize) is not v1


def test_already_applied_by_pack_is_a_no_op_view(stoplist):
    sl = MSL.check_pack(stoplist, {"stoplist": {"sha256": stoplist.sha256}})
    assert sl.pack_disposition == MSL.ALREADY_APPLIED_BY_PACK
    recs = records()
    view = MSL.build_view(recs, sl, _normalize)
    assert view.records is recs and view.suppressed == [] and view.stale == []
    ev = MSL.event_inputs(view, MSL.SITE_IDENTITY_SNAP, [])
    assert ev["reason_code"] == MSL.ALREADY_APPLIED_BY_PACK


def test_a_different_baked_stoplist_conflicts(stoplist):
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        MSL.check_pack(stoplist, {"stoplist": {"sha256": "e" * 64}})
    assert exc.value.code == MSL.CONFLICT
    assert MSL.check_pack(stoplist, {}) is stoplist


def test_domain_mismatch(tmp_path):
    p, sha = _write(tmp_path, dict(DOC, domain="synthetic-a"))
    sl = MSL.load_stoplist(p, sha)
    MSL.check_domain(sl, "synthetic-a")
    MSL.check_domain(sl, None)
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        MSL.check_domain(sl, "synthetic-b")
    assert exc.value.code == MSL.DOMAIN_MISMATCH


def test_manifest_disagreement_is_a_contract_violation(stoplist):
    MSL.check_manifest(stoplist, {}, stoplist.sha256)
    MSL.check_manifest(None, {}, None)
    MSL.check_manifest(None, {"stoplist": {"sha256": stoplist.sha256}}, stoplist.sha256)
    for sl, meta, want in ((stoplist, {}, None), (None, {}, stoplist.sha256),
                           (stoplist, {}, "d" * 64)):
        with pytest.raises(MSL.MasterStoplistRefused) as exc:
            MSL.check_manifest(sl, meta, want)
        assert exc.value.code == MSL.MANIFEST_DISAGREES
        assert exc.value.reason == MSL.CONTRACT_VIOLATION
        assert str(exc.value).startswith("contract_violation: master_stoplist_manifest_disagrees")


def test_event_inputs_record_master_version_only_when_present(stoplist):
    view = MSL.build_view(records(), stoplist, _normalize)
    ev = MSL.event_inputs(view, MSL.SITE_EMBEDDED_MASTER, [{"alias": "zq", "span": [0, 2]}])
    assert "master_version" not in ev
    assert ev["suppressed_hits"] == [{"alias": "zq", "span": [0, 2], "site": "embedded_master"}]
    assert ev["kind_check"] == MSL.KIND_UNVERIFIED
    view2 = MSL.build_view(records(), stoplist.with_(master_version="1" * 64), _normalize)
    assert MSL.event_inputs(view2, "identity_snap", [])["master_version"] == "1" * 64


# ---------------------------------------------------------------- R90: the one intake
# sprint adr108-master-data-layer-s2 T1: `check_intake` is called by the extraction script
# and by replay.apply; every disposition and refusal by name.

SNAP_ID = "5" * 64
OTHER_ID = "6" * 64


def _snap(sid, stoplist_hash):
    from types import SimpleNamespace
    return SimpleNamespace(snapshot_id=sid, stoplist_hash=stoplist_hash, path="synthetic")


def _after(recs):
    """The pack the builder writes with the stoplist applied: the stoplisted record dropped."""
    return {k: v for k, v in recs.items() if k != "zq"}


def test_intake_applies_a_stoplist_to_a_pack_that_still_answers(stoplist):
    sl = MSL.check_intake(stoplist, {}, records(), None, _normalize, master_version=SNAP_ID)
    assert sl.pack_disposition is None and sl.master_version == SNAP_ID
    view = MSL.view_for(records(), sl, _normalize)
    ev = MSL.event_inputs(view, MSL.SITE_IDENTITY_SNAP, [])
    assert ev["reason_code"] == "stoplist_applied"


def test_intake_without_records_is_stale(stoplist):
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        MSL.check_intake(stoplist, {}, {}, None, _normalize)
    assert exc.value.code == MSL.STALE


def test_intake_refuses_an_entry_that_suppresses_nothing_without_a_claim(stoplist):
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        MSL.check_intake(stoplist, {"master_version": SNAP_ID}, _after(records()), None, _normalize)
    assert exc.value.code == MSL.STALE


def test_intake_accepts_already_applied_by_pack_and_verifies_it(stoplist):
    meta = {"master_version": SNAP_ID, "stoplist": {"sha256": stoplist.sha256}}
    sl = MSL.check_intake(stoplist, meta, _after(records()), None, _normalize)
    assert sl.pack_disposition == MSL.ALREADY_APPLIED_BY_PACK
    with pytest.raises(MSL.MasterStoplistRefused) as exc:        # the baked claim is false
        MSL.check_intake(stoplist, meta, records(), None, _normalize)
    assert exc.value.code == MSL.CONFLICT and MSL.PACK_STILL_ANSWERS in exc.value.detail


def test_intake_accepts_already_applied_by_snapshot_and_verifies_it(stoplist):
    meta = {"master_version": SNAP_ID}                           # names the snapshot, no block
    snap = _snap(SNAP_ID, stoplist.sha256)
    sl = MSL.check_intake(stoplist, meta, _after(records()), snap, _normalize,
                          master_version=SNAP_ID)
    assert sl.pack_disposition == MSL.ALREADY_APPLIED_BY_SNAPSHOT
    view = MSL.view_for(_after(records()), sl, _normalize)
    assert view.suppressed == [] and view.stale == []
    assert MSL.event_inputs(view, MSL.SITE_EMBEDDED_MASTER, [])["reason_code"] == \
        MSL.ALREADY_APPLIED_BY_SNAPSHOT
    with pytest.raises(MSL.MasterStoplistRefused) as exc:        # the snapshot claim is false
        MSL.check_intake(stoplist, meta, records(), snap, _normalize)
    assert exc.value.code == MSL.CONFLICT and MSL.PACK_STILL_ANSWERS in exc.value.detail


def test_a_pack_naming_another_snapshot_is_not_accepted_by_snapshot(stoplist):
    # the manifest covers this stoplist, but the pack was built from another snapshot: the
    # by-snapshot claim does not hold, and the entry that suppresses nothing is stale
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        MSL.check_intake(stoplist, {"master_version": OTHER_ID}, _after(records()),
                         _snap(SNAP_ID, stoplist.sha256), _normalize)
    assert exc.value.code == MSL.STALE


def test_a_manifest_over_another_stoplist_is_not_accepted_by_snapshot(stoplist):
    with pytest.raises(MSL.MasterStoplistRefused) as exc:
        MSL.check_intake(stoplist, {"master_version": SNAP_ID}, _after(records()),
                         _snap(SNAP_ID, "d" * 64), _normalize)
    assert exc.value.code == MSL.MANIFEST_DISAGREES and exc.value.reason == MSL.CONTRACT_VIOLATION


def test_t10_shaped_pair(stoplist):
    """S0 = the pack before the stoplist; S1 = the builder's pack after it (stoplisted
    records dropped), with and without its baked block, under S1's manifest."""
    s0 = records()
    s1 = _after(s0)
    snap1 = _snap(SNAP_ID, stoplist.sha256)
    # S0 + the stoplist (the extraction applies it at read): applied
    assert MSL.check_intake(stoplist, {"master_version": OTHER_ID}, s0, None,
                            _normalize).pack_disposition is None
    # S1 with its block, under S1's manifest: already applied by the pack
    meta_block = {"master_version": SNAP_ID, "stoplist": {"sha256": stoplist.sha256}}
    assert MSL.check_intake(stoplist, meta_block, s1, snap1, _normalize).pack_disposition == \
        MSL.ALREADY_APPLIED_BY_PACK
    # S1 with the block removed, under S1's manifest: already applied by the snapshot
    assert MSL.check_intake(stoplist, {"master_version": SNAP_ID}, s1, snap1,
                            _normalize).pack_disposition == MSL.ALREADY_APPLIED_BY_SNAPSHOT


def test_pack_meta_of_reads_only_the_pack_fields(tmp_path):
    p = tmp_path / "pack.json"
    p.write_text(json.dumps({"records": records(), "master_version": SNAP_ID, "other": 1,
                             "stoplist": {"sha256": "a" * 64}}))
    assert MSL.pack_meta_of(p) == {"master_version": SNAP_ID, "stoplist": {"sha256": "a" * 64}}
    p.write_text(json.dumps(records()))
    assert MSL.pack_meta_of(p) == {} and MSL.pack_meta_of(None) == {}
