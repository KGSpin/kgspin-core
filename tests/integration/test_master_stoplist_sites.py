"""The stoplist is read at EVERY master read site.

One synthetic document where a stoplisted master alias would fire at all three readers —
the embedded-master head (``_embedded_master_setup``), the decoration context
(``_decoration_context``: the maker split on fan-out, discovery's decoration) and
``identity_snap`` — on both flow families. With the stoplist, each site writes one
``master_stoplist`` event and none of them answers at the suppressed alias; the graph
equals the graph of a run whose master simply lacks that alias (core-side ≡ builder-side).
With no stoplist, no event is written and nothing changes.

Probe flows ``f`` (fan-out) and ``d`` (discovery), spaCy only; every name is invented.
"""

from __future__ import annotations

import hashlib
import json

import pytest

from kgspin_core.execution import _master_stoplist as MSL
from tests.flow.test_prd139_embedded_master_flow import TEXT, artifact, outputs

FLOWS = ("f", "d")
MV = "1" * 64
MASTER = {
    "orlith corporation": {"id": "M-ORL", "type": "COMPANY", "surface": "Orlith Corporation",
                           "source": "probe", "confidence": 1.0, "common": False},
    "pellwater corporation": {"id": "M-PEL", "type": "COMPANY", "surface": "Pellwater Corporation",
                              "source": "probe", "confidence": 1.0, "common": False},
}
WITHOUT = {k: v for k, v in MASTER.items() if k != "orlith corporation"}


def _stoplist(tmp_path, master_version=None):
    p = tmp_path / "stoplist.json"
    p.write_text(json.dumps({"version": "v1", "status": "synthetic", "entries": [
        {"alias": "Orlith Corporation", "kind": "name", "master_id": "M-ORL",
         "ruling": "test"}]}))
    sl = MSL.load_stoplist(p, hashlib.sha256(p.read_bytes()).hexdigest())
    return sl.with_(master_version=master_version)


def run(name, master, **extra):
    from kgspin_core.algebra import Calibrator
    from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
    from kgspin_core.flow.compiler import compile_flow
    from kgspin_core.flow.executor import Executor
    from kgspin_core.flow.native_bundle import NativeBundle
    from kgspin_core.flow.spine_bindings import SPINE_BINDINGS
    from tests.fixtures.unread_levers.synthetic import flow

    bundle = NativeBundle(artifact(cell=1.0))
    weights = {n: s.evidence_weights for n, s in bundle.ontology.items()
               if s.evidence_weights is not None}
    services = {"bundle": bundle,
                "calibrator": Calibrator(weights, type_paths={
                    n: s.key_path for n, s in bundle.ontology.items()}),
                "main_entity": "Pellwater Corporation", "genre": None, "master_data": master,
                "doc_id": f"adr108-{name}", **extra}
    return Executor(ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)).run(
        compile_flow(flow(name)), TEXT, ontology=bundle.ontology.eligibility, services=services)


def ev(state, mechanism):
    return [e for e in state.signals.events if e.mechanism == mechanism]


@pytest.fixture(scope="module", params=FLOWS)
def arms(request, tmp_path_factory):
    name = request.param
    sl = _stoplist(tmp_path_factory.mktemp(f"sl-{name}"), MV)
    return name, {"plain": run(name, MASTER),
                  "stoplist": run(name, MASTER, master_stoplist=sl, master_version=MV),
                  "without": run(name, WITHOUT)}


def test_every_master_read_site_writes_one_event(arms):
    _name, st = arms
    events = ev(st["stoplist"], MSL.MASTER_STOPLIST)
    assert sorted(e.inputs["site"] for e in events) == sorted(MSL.SITES)
    for e in events:
        assert e.outcome == "applied" and e.inputs["reason_code"] == "stoplist_applied"
        assert e.inputs["master_version"] == MV
        assert e.inputs["entries"] == [{"alias": "Orlith Corporation", "kind": "name",
                                        "master_id": "M-ORL", "ruling": "test"}]
        assert e.inputs["kind_check"] == MSL.KIND_UNVERIFIED and e.inputs["suppressed_records"] == 1
    by_site = {e.inputs["site"]: e for e in events}
    # the alias is written three times in the text: both text-scanning sites see each one
    for site in (MSL.SITE_EMBEDDED_MASTER, MSL.SITE_DECORATION_CONTEXT):
        hits = by_site[site].inputs["suppressed_hits"]
        assert by_site[site].inputs["suppressed_hit_count"] == len(hits) == TEXT.count("Orlith Corporation")
        assert {h["master_id"] for h in hits} == {"M-ORL"} and {h["site"] for h in hits} == {site}


def test_no_site_answers_at_the_suppressed_alias(arms):
    _name, st = arms
    s = st["stoplist"]
    assert not any(o.attributes.get("embedded_master") for o in s.get("entity_candidate"))
    snapped = [m.derivation.detail.get("record") for o in s.get("entity_candidate")
               for m in o.markers.all() if m.family == "master_data"
               and m.derivation.mechanism == "master_data_match"]
    assert "M-ORL" not in snapped
    # without the stoplist the same alias DOES fire (the document exercises the sites)
    p = st["plain"]
    assert any(o.attributes.get("embedded_master") for o in p.get("entity_candidate"))


def test_stoplist_graph_equals_master_without_the_alias(arms):
    _name, st = arms
    assert outputs(st["stoplist"]) == outputs(st["without"])


def test_no_stoplist_writes_no_event_and_no_master_version(arms):
    _name, st = arms
    p = st["plain"]
    assert ev(p, MSL.MASTER_STOPLIST) == []
    for mech in ("master_data_match", "embedded_master"):
        assert all("master_version" not in e.inputs for e in ev(p, mech))


def test_master_version_rides_on_per_document_events_only(arms):
    """Per-object events stay byte-identical (their content ids feed decision
    chains); the version rides on the per-document embedded_master summary and the
    master_stoplist events (and the ledger header / output, at the runner)."""
    _name, st = arms
    applied = ev(st["stoplist"], "master_data_match")
    assert applied and all("master_version" not in e.inputs for e in applied)
    claims = [e for e in ev(st["stoplist"], "embedded_master") if e.object_id]
    assert all("master_version" not in e.inputs for e in claims)
    summaries = [e for e in ev(st["stoplist"], "embedded_master")
                 if e.inputs.get("reason_code") == "embedded_master_summary"]
    assert summaries and all(e.inputs.get("master_version") == MV for e in summaries)
    plain = [e for e in ev(st["plain"], "embedded_master")
             if e.inputs.get("reason_code") == "embedded_master_summary"]
    assert plain and all("master_version" not in e.inputs for e in plain)


def test_the_no_op_identity_event_carries_the_version():
    st = run("f", {}, master_version=MV)
    (noop,) = [e for e in ev(st, "master_data_match") if e.outcome == "no_op"]
    assert noop.inputs["master_version"] == MV
