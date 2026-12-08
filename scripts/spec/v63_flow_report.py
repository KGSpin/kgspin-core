#!/usr/bin/env python3
"""Compile (and optionally run) the ratified v6.3 flows; print what happened.

    python scripts/spec/v63_flow_report.py            # compile report
    python scripts/spec/v63_flow_report.py --run      # + execute each flow
    python scripts/spec/v63_flow_report.py --ledger discovery_rapid

``--run`` uses the REFERENCE bindings from ``tests/flow/_reference_bindings``
for the twenty capabilities the engine has not converged yet, and the real
implementations for ``observe_type`` / ``re_observe``.  The report says so on
every line, because a run that looked like production extraction and was not
would be the most expensive kind of misleading output this sprint could ship.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from kgspin_core.capabilities import CAPABILITIES, REGISTRY_VERSION, SPEC_VERSION  # noqa: E402
from kgspin_core.flow.compiler import FlowCompileError, compile_flow_file  # noqa: E402
from kgspin_core.flow.executor import Executor  # noqa: E402

FIXTURES = REPO / "tests" / "fixtures" / "flows" / "v63"


def flows():
    return sorted(FIXTURES.glob("*.FLOW-v6.3.yaml"))


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="execute each compiled flow")
    parser.add_argument("--ledger", metavar="FLOW", help="dump one flow's signal ledger")
    args = parser.parse_args(argv)

    print(f"engine capability registry v{REGISTRY_VERSION} (spec v{SPEC_VERSION})")
    print(f"{len(CAPABILITIES)} capabilities declared\n")

    if args.ledger:
        return dump_ledger(args.ledger)

    print(f"{'flow':24s} {'steps':>5s} {'dec':>4s}  status")
    print("-" * 78)
    compiled, failed = [], []
    for path in flows():
        try:
            flow = compile_flow_file(path)
        except FlowCompileError as exc:
            failed.append((path.name, str(exc)))
            print(f"{path.name.split('.')[0]:24s} {'-':>5s} {'-':>4s}  COMPILE ERROR")
            continue
        compiled.append(flow)
        print(f"{flow.name:24s} {len(flow.steps):5d} {len(flow.decorators):4d}  ok")

    print(f"\n{len(compiled)} of {len(flows())} ratified flows compile.")
    for name, message in failed:
        print(f"\n  {name}\n    {message}")

    if args.run:
        run_all(compiled)
    return 1 if failed else 0


def run_all(compiled):
    sys.path.insert(0, str(REPO / "tests"))
    from flow._reference_bindings import CORPUS, ontology, reference_bindings, services

    print("\nexecution (REFERENCE bindings for unconverged steps; real algebra "
          "for observe_type / re_observe)")
    print(f"{'flow':24s} {'steps':>5s} {'objects':>8s} {'typed':>6s} {'abstained':>10s}")
    print("-" * 78)
    executor = Executor(reference_bindings())
    for flow in compiled:
        state = executor.run(flow, CORPUS, ontology=ontology(), services=services())
        objects = list(state.objects.values())
        typed = sum(1 for o in objects if o.verdict is not None and o.verdict.typed)
        abstained = sum(1 for o in objects if o.verdict is not None and not o.verdict.typed)
        print(f"{flow.name:24s} {len(flow.steps):5d} {len(objects):8d} {typed:6d} {abstained:10d}")


def dump_ledger(name):
    sys.path.insert(0, str(REPO / "tests"))
    from flow._reference_bindings import CORPUS, ontology, reference_bindings, services

    flow = compile_flow_file(FIXTURES / f"{name}.FLOW-v6.3.yaml")
    state = Executor(reference_bindings()).run(
        flow, CORPUS, ontology=ontology(), services=services()
    )
    ledger = state.signal_ledger()
    if not ledger["mechanism_events"]:
        print(f"{name} runs no gate-bearing bound step -- no mechanism events.")
    first = next(iter(ledger["verdicts"]))
    print("# SIGNAL LEDGER (WORKS-DEFINITION Amendment 1) -- three parts")
    print(f"\n## part 1 - marker array for {first!r}")
    print(json.dumps(ledger["marker_arrays"][first], indent=2))
    print(f"\n## part 2 - observation verdict for {first!r}")
    print(json.dumps(ledger["verdicts"][first], indent=2))
    print("\n## part 3 - mechanism events (R10), all objects")
    for e in ledger["mechanism_events"]:
        print(f"  {e['seq']:3d} {e['step']:14s} {e['mechanism']:22s} "
              f"{e['outcome']:10s} {e['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
