#!/usr/bin/env python3
"""Resume a run from its state export: from the export's boundary on
(``pretyping``: typing → seating → edge formation → admission; ``post_typing``:
seating → edge formation → admission).

    KGSPIN_STATE_EXPORT=1 python scripts/spec/run_extract.py ... --out DIR   # writes DIR/<doc>-state.json.gz
    python scripts/spec/resume_from_state.py --state DIR/<doc>-state.json.gz \\
        --native <bundle.json> --flow discovery_rapid --flow-dir <flows> --genre <genre.yaml> \\
        [--master-data <md.json>] [--oracle-typing <oracle.json>] --out RESUME_DIR

Writes ``<doc>-output.json``
with the graph (``admitted_entities`` + ``relationships``) in the same shape the
extraction runner writes, plus the identity block the resume ran under, so a
graph digest compares directly. ``--native`` may name a DIFFERENT bundle (the
replay's point); a state exported by another ENGINE is refused.

``--oracle-typing``
supplies the entity verdicts of a ``kgspin.oracle_typing`` file instead of
re-executing typing for them (``pretyping`` exports only). The run also writes
``<doc>-ledger.jsonl``: a header record carrying ``typing_source``
(``oracle`` | ``deterministic``) and the oracle's sha256, then one verdict
record per candidate with ``typed_by``, then the mechanism events.

``--unit``
reads a ``kgspin.unit_context`` envelope: the resumed state is restricted to the
unit's candidates (with all their mentions) and the sentences its spans cover,
and only ``steps.from`` .. ``steps.to`` run. A unit run stamps
``unit_context: {version, sha256}`` in the output and ledger headers, writes the
restriction record, and also writes the formation wire
(``relationship_candidates``), because a range ending before ``admit`` admits
nothing. ``--timing`` adds the load / restriction / step-range / write split.
``--allow-engine-change`` resumes an export taken by another engine (a named,
deliberate cross-version experiment; refused otherwise).

``--normalizer-record``:
the resume carries the export's ``identity.normalizer`` stamp forward unchanged
into the output and ledger headers; a record given here must be the export's,
else the resume is refused (``normalizer_resume_mismatch``, code and field
printed, exit 2).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main(argv) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, required=True)
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--flow", required=True)
    ap.add_argument("--flow-dir", type=Path, action="append", default=[])
    ap.add_argument("--genre", type=Path, default=None)
    ap.add_argument("--master-data", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boundary", default=None,
                    help="assert the export's boundary (pretyping | post_typing); "
                         "default: whatever the export records")
    ap.add_argument("--oracle-typing", type=Path, default=None,
                    help="a kgspin.oracle_typing JSON file: supplied entity verdicts "
                         "(pretyping boundary only)")
    ap.add_argument("--unit", type=Path, default=None,
                    help="a kgspin.unit_context JSON envelope: restrict the resumed state to "
                         "the unit and run only its declared step range")
    ap.add_argument("--allow-engine-change", action="store_true",
                    help="resume an export taken by another engine (named experiment)")
    ap.add_argument("--normalizer-record", type=Path, default=None,
                    help="the normalizer record JSON the export was taken under; refused "
                         "unless it equals the export's stamp")
    ap.add_argument("--timing", action="store_true",
                    help="write the load / restriction / step range / write split")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()

    from kgspin_core.flow.compiler import compile_flow_file
    from kgspin_core.flow.native_bundle import load_native_bundle
    from kgspin_core.flow import state_export as SE
    from kgspin_core.provenance.models_ran import difference_line, differences

    flow_path = next((d / f"{args.flow}.FLOW.yaml" for d in args.flow_dir
                      if (d / f"{args.flow}.FLOW.yaml").exists()), None)
    if flow_path is None:
        raise SystemExit(f"no flow file for {args.flow!r}")
    flow = compile_flow_file(flow_path)
    bundle = load_native_bundle(args.native)
    services = {}
    if args.genre:
        from kgspin_core.flow.native_genre import load_native_genre
        services["genre"] = load_native_genre(args.genre)
    if args.master_data:
        spec = __import__("importlib.util").util.spec_from_file_location(
            "rv", REPO / "scripts/spec/run_extract.py")
        rv = __import__("importlib.util").util.module_from_spec(spec)
        spec.loader.exec_module(rv)
        weights = {n: s.evidence_weights for n, s in bundle.ontology.items() if s.evidence_weights}
        services["master_data"], _ = rv._load_master_data(args.master_data, weights)
    else:
        services["master_data"] = {}
    doc = SE.read_state(args.state)
    started = time.time()
    ident = {"digest": bundle.compile_provenance.digest, "domain": bundle.identity.domain,
             "schema_version": bundle.identity.bundle_schema_version}
    t_load = time.perf_counter() - t0
    from kgspin_core.flow.agentic_bindings import ProviderUnbuildable
    from kgspin_core.provenance.normalizer_record import NormalizerRecordRefused
    try:
        state = SE.resume_from_state(doc, bundle, flow, services=services, bundle_identity=ident,
                                     boundary=args.boundary, oracle_typing=args.oracle_typing,
                                     allow_engine_change=args.allow_engine_change,
                                     **({"unit_context": args.unit} if args.unit else {}),
                                     **({"normalizer_record": args.normalizer_record}
                                        if args.normalizer_record else {}))
    except NormalizerRecordRefused as exc:
        print(f"REFUSED normalizer record: code={exc.code} field={exc.field}: {exc.detail}",
              file=sys.stderr)
        return 2
    except ProviderUnbuildable as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 2
    t_resumed = time.perf_counter()
    graph = SE.graph_of(state)
    unit_header = getattr(state, "unit_context_header", None)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = str(doc["identity"]["doc"].get("doc") or args.state.name.split("-state")[0]).lower()
    from kgspin_core.flow import oracle_typing as OT
    oracle_header = getattr(state, "oracle_typing_header", None)
    typing_source = (oracle_header or {}).get("typing_source", OT.DETERMINISTIC)
    model_differences = differences(state.models_ran.records, bundle.compile_provenance.tuned_with, flow.name)
    header = {"_record": "header", "resumed_from": str(args.state), "boundary": doc["boundary"],
              "doc": doc["identity"].get("doc"), "resume_bundle": ident,
              "typing_source": typing_source,
              "oracle_typing": (oracle_header or {}).get("oracle_typing"),
              "normalizer": state.normalizer_stamp,
              "models_ran": state.models_ran.records, "model_differences": model_differences,
              **({"unit_context": unit_header["unit_context"]} if unit_header else {})}
    out = {"resumed_from": str(args.state), "boundary": doc["boundary"],
           "export_identity": doc["identity"], "resume_bundle": ident,
           "typing_source": typing_source, "oracle_typing": oracle_header,
           "normalizer": state.normalizer_stamp,
           "provenance": {"models_ran": state.models_ran.records, "model_differences": model_differences},
           # the relationship_candidate wire at the end of the run, by predicate (the
           # admitted ones are `relationships`), so a relation lever read under
           # oracle typing shows formation and admission apart
           "candidates_by_predicate": dict(sorted(Counter(
               str(r.get("predicate")) for r in state.get("relationship_candidate")).items())),
           "elapsed_s": round(time.time() - started, 1), **graph}
    if unit_header:
        # the version-pinned stamp beside the feature stamps
        # the restriction record, and the formation wire
        out["unit_context"] = unit_header["unit_context"]
        out["unit_restriction"] = unit_header
        out["relationship_candidates"] = [
            {k: r.get(k) for k in ("subject", "predicate", "object", "confidence", "source",
                                   "evidence_source", "evidence")}
            for r in state.get("relationship_candidate")]
    (args.out / f"{stem}-output.json").write_text(json.dumps(out, indent=1, allow_nan=False,
                                                             default=str))
    ledger = state.signal_ledger()
    with (args.out / f"{stem}-ledger.jsonl").open("w") as fh:
        fh.write(json.dumps(header, allow_nan=False) + "\n")
        for oid, v in ledger["verdicts"].items():
            obj = state.objects[oid]
            fh.write(json.dumps({"_record": "verdict", "object_id": oid,
                                 OT.TYPED_BY: (OT.ORACLE if OT.held(obj) else OT.DETERMINISTIC),
                                 "verdict": v}, allow_nan=False) + "\n")
        for e in ledger["mechanism_events"]:
            fh.write(json.dumps({"_record": "event", **e}, allow_nan=False, default=str) + "\n")
        # part 5, last (see run_extract)
        for r in ledger.get("suppression_records") or ():
            fh.write(json.dumps({"_record": "suppression_record", **r}, allow_nan=False,
                                default=str) + "\n")
    if args.timing:
        # the split (AC5); restriction and step range are timed
        # inside the resume, the rest of the resume (engine identity, rehydrate,
        # checks) is `setup_s`
        ut = getattr(state, "unit_timing", None) or {}
        resume_s = t_resumed - t0 - t_load
        timing = {"load_s": round(t_load, 4),
                  "setup_s": round(resume_s - sum(ut.values()), 4),
                  "restriction_s": round(ut.get("restriction_s", 0.0), 4),
                  "step_range_s": round(ut.get("step_range_s", resume_s), 4),
                  "write_s": round(time.perf_counter() - t_resumed, 4)}
        (args.out / f"{stem}-timing.json").write_text(json.dumps(timing, indent=1))
    print(f"{stem}: resumed at step {doc['boundary']['step_index']} "
          f"({doc['boundary']['capability']}): {len(graph['admitted_entities'])} admitted, "
          f"{len(graph['relationships'])} rels, typing_source={typing_source} -> {args.out}")
    print(f"{stem}: {difference_line(model_differences)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
