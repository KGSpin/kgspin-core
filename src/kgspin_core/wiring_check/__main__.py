"""Command line of the wiring check.

    python -m kgspin_core.wiring_check coverage [--blueprint DIR] [--json FILE]
    python -m kgspin_core.wiring_check responses [--blueprint DIR] [--fields TEXT ...]
    python -m kgspin_core.wiring_check lorem    [--blueprint DIR] [--flow NAME] [--record] [--json FILE]
                                                [--markdown FILE]

``--blueprint`` is a kgspin-blueprint checkout at the version ``tests/wiring_check/blueprint.pin`` names (default:
``$KGSPIN_BLUEPRINT``, else ``../kgspin-blueprint`` beside this repository). The lorem check's ordinary-word lexicon
is ``--ordinary-lexicon DIR``, else ``$KGSPIN_ORDINARY_LEXICON``, else the WordNet 3.0 list that blueprint ships at
``references/lexicon/wordnet-3.0/``; kgspin-core ships no word list. ``--flow NAME`` runs every passage on one of the
bed's flow variants and reads and records that flow's own baselines, ``tests/wiring_check/baseline-NAME/``. Exit 0
when the check passes, 1 when it fails, 2 on a usage error.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

from .bed import BedError, load_bed
from .coverage import ACCEPTED, CONTAINER, NOT_ENGINE, CoverageReport, check_coverage, schema_slot_docs
from .reads import Reads, asked_at_load
from .responses import Bench, load_responses, measure, write_responses
from .runner import run_lorem

CORE_ROOT = Path(__file__).resolve().parents[3]
KNOWN_GAPS = Path("tests/wiring_check/field-coverage-known-gaps.json")
BASELINE = Path("tests/wiring_check/baseline")
RESPONSES = Path("tests/wiring_check/field-responses.json")
DEBT = Path("tests/wiring_check/field-debt.json")
DEBT_FORMAT = "kgspin-field-debt/1"
KNOWN_GAPS_FORMAT = "kgspin-wiring-known-gaps/2"
#: the ordinary-word lexicon kgspin-blueprint ships (WordNet 3.0); the lorem check's default when none is given
BLUEPRINT_LEXICON = Path("references/lexicon/wordnet-3.0")
#: the relationship-field data kgspin-blueprint ships (experimental); the lorem check's default when none is given
BLUEPRINT_FIELDS_DATA = Path("references/lexicon/relationship-fields-en-0.2.0")


def _blueprint(arg: str | None, core_root: Path) -> Path:
    if arg:
        return Path(arg)
    if os.environ.get("KGSPIN_BLUEPRINT"):
        return Path(os.environ["KGSPIN_BLUEPRINT"])
    return core_root.parent / "kgspin-blueprint"


def _ordinary_lexicon(arg: Path | None, blueprint_root: Path) -> Path | None:
    """The lexicon given, else the blueprint checkout's own copy when it has one, else None."""
    if arg:
        return Path(arg)
    shipped = Path(blueprint_root) / BLUEPRINT_LEXICON
    return shipped if (shipped / "manifest.json").is_file() else None


def _fields_data(arg: Path | None, blueprint_root: Path) -> Path | None:
    """The relationship-field data given, else the blueprint checkout's own copy when it has one, else None."""
    if arg:
        return Path(arg)
    shipped = Path(blueprint_root) / BLUEPRINT_FIELDS_DATA
    return shipped if (shipped / "manifest.json").is_file() else None


def load_known_gaps(path: Path) -> dict:
    """The accepted list: field id -> ``{class, reason[, basis][, step][, overrides]}`` (a bare string reason is kept
    as it is). A missing file, or one that is not format :data:`KNOWN_GAPS_FORMAT`, is refused (:class:`BedError`):
    read as empty, it would turn every accepted gap into a failure with no word on why."""
    if not path.is_file():
        raise BedError(f"no accepted list at {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != KNOWN_GAPS_FORMAT:
        raise BedError(f"the accepted list {path} is format {doc.get('format')!r}, not {KNOWN_GAPS_FORMAT}")
    return dict(doc.get("fields") or {})


def load_debt(path: Path) -> dict:
    """The fields no passage is known to prove: ``{format, max, fields}``."""
    if not path.is_file():
        raise BedError(f"no debt list at {path}")
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc.get("format") != DEBT_FORMAT:
        raise BedError(f"the debt list {path} is format {doc.get('format')!r}, not {DEBT_FORMAT}")
    return doc


def full_coverage(core: Path, blueprint_root: Path, known_gaps: dict) -> CoverageReport:
    """The field-coverage check with the records this repository keeps for it."""
    bed = load_bed(blueprint_root)
    return check_coverage(blueprint_root=blueprint_root, core_root=core, known_gaps=known_gaps,
                          responses=load_responses(core / RESPONSES), debt=load_debt(core / DEBT),
                          reads=asked_at_load(bed.compiled))


def cmd_responses(a) -> int:
    """Measure which fields move a passage's graph, and record it. The debt list is edited by hand from the result."""
    core, blueprint_root = Path(a.core_root), _blueprint(a.blueprint, Path(a.core_root))
    bed = load_bed(blueprint_root)
    rep = check_coverage(blueprint_root=blueprint_root, core_root=core, known_gaps=load_known_gaps(core / KNOWN_GAPS))
    wanted = [f.field for f in rep.fields if f.status not in (NOT_ENGINE, CONTAINER, ACCEPTED) and f.passages
              and (not a.fields or any(text in f.field for text in a.fields))]
    texts = schema_slot_docs(blueprint_root / rep.inputs["schema"].replace(".surface.json", ".yaml"), wanted)
    out = core / RESPONSES
    kept = load_responses(out) if out.is_file() and a.fields else {}
    bench = Bench(bed, core, Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="kgspin-responses-")),
                  ordinary_lexicon=_ordinary_lexicon(None, blueprint_root),
                  relationship_fields_data=_fields_data(None, blueprint_root))
    flows = [bed.flow, *(bed.flow_variant(name) for name in a.flows)]
    found = measure(bench, {f: str((texts.get(f) or {}).get("value") or "") for f in wanted}, flows, tries=a.tries,
                    say=lambda line: print(line, flush=True))
    # a field the schema no longer has leaves the record
    old = {k: v for k, v in (kept.get("fields") or {}).items() if k not in wanted and k in {f.field for f in rep.fields}}
    reads = Reads({tuple(p.split("/")) for p in kept.get("reads") or ()} | bench.reads.declared, bench.reads.undeclared)
    write_responses(out, schema_version=rep.schema_version, found={**old, **found}, reads=reads)
    print(f"{len(found)} of {len(wanted)} fields move a graph; {bench.runs} runs; recorded in {out}")
    for path in sorted("/".join(p) for p in reads.undeclared):
        print(f"FAIL the engine asks a bundle for {path}, which the schema does not declare", file=sys.stderr)
    return 1 if reads.undeclared else 0


def cmd_coverage(a) -> int:
    core = Path(a.core_root)
    what = "the accepted list"
    try:
        known_gaps = load_known_gaps(core / a.known_gaps)
        what = "the lorem bed and its records"
        rep = full_coverage(core, _blueprint(a.blueprint, core), known_gaps)
    except BedError as exc:
        print(f"FAIL {what}: {exc}", file=sys.stderr)
        return 1
    c = rep.counts()
    if a.json:
        Path(a.json).write_text(json.dumps(rep.as_dict(), indent=1) + "\n")
    print(f"field coverage, schema {rep.schema_version}, flow {rep.flow}:")
    print(f"  behavioural fields:          {c['behavioural_fields']}  (of {c['schema_fields']} schema fields; not "
          f"counted: {c['not_engine']} outside the engine, {c['containers']} containers)")
    print(f"  move a passage's graph:      {c['moves_a_graph']}  ({c['moves_only_a_number']} only a confidence)")
    print(f"  known debt:                  {c['known_debt']}  (tagged and read; no passage's graph is known to move)")
    print(f"  accepted, by class:          {c['accepted']}  ("
          + ", ".join(f"{k} {n}" for k, n in c["accepted_by_class"].items()) + ")")
    print(f"  failing:                     {c['failing']}")
    print(f"  read sites on the flow:      {c['mechanisms_covered']}/{c['mechanisms']} reached by a field that "
          "moves a passage's graph")
    for f in rep.failing:
        print(f"  FAIL {f.field}: {', '.join(f.failures)}")
    for p in rep.problems:
        print(f"  FAIL {p}")
    return 0 if rep.ok else 1


def cmd_lorem(a) -> int:
    core = Path(a.core_root)
    what = "the lorem bed"
    try:
        bed = load_bed(_blueprint(a.blueprint, core))
        flow = bed.flow_variant(a.flow) if a.flow else None
        what = "the accepted list"
        # read before the lorem run, so a missing or old-format list is refused before any extraction
        known_gaps = load_known_gaps(core / KNOWN_GAPS) if a.coverage else None
    except BedError as exc:
        print(f"FAIL {what}: {exc}", file=sys.stderr)
        return 1
    work = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="kgspin-lorem-"))
    baseline = core / (a.baseline or (f"{BASELINE}-{a.flow}" if a.flow else BASELINE))
    res = run_lorem(bed, core_root=core, baseline_dir=baseline, work_dir=work, record=a.record, flow=flow,
                    allow_download=a.allow_model_download, only=a.only or None,
                    extra_env={"PYTHONPATH": a.engine_src} if a.engine_src else None,
                    ordinary_lexicon=_ordinary_lexicon(a.ordinary_lexicon, bed.blueprint_root),
                    relationship_fields_data=_fields_data(a.relationship_fields_data, bed.blueprint_root))
    if a.coverage:
        cov = full_coverage(core, bed.blueprint_root, known_gaps)
        res.report.coverage = {"counts": cov.counts(), "summary": cov.summary(), "ok": cov.ok}
    if a.json:
        res.report.write_json(Path(a.json))
    md = res.report.markdown()
    if a.markdown:
        Path(a.markdown).write_text(md)
    t = res.report.totals()
    print(f"lorem: {t['passages']} passages, {t['by_status']}, {t['baseline_differences']} baseline differences, "
          f"score {t['score_before']['satisfied']}/{t['score_before']['total']} before -> "
          f"{t['score']['satisfied']}/{t['score']['total']} now, {res.report.header['elapsed_s']} s; work {work}")
    for r in res.report.rows:
        if r.status != "ok":
            print(f"  {r.status.upper()} {r.passage}" + (f": {r.error.splitlines()[0]}" if r.error else ""))
            for line in r.baseline_diff:
                print(f"      {line}")
    if a.record:
        if not res.recorded:
            n = t["by_status"]
            print(f"recorded nothing: {n.get('crashed', 0)} passage(s) did not run, {n.get('unread', 0)} did not make a "
                  f"reading they are there for; {baseline} is unchanged", file=sys.stderr)
            return 1
        print(f"recorded {len(res.graphs)} baselines in {baseline}")
        return 0
    return 0 if res.ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kgspin_core.wiring_check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--core-root", default=str(CORE_ROOT), help="the kgspin-core tree under test (default: this one)")
    ap.add_argument("--blueprint", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("coverage", help="the static field-coverage check")
    c.add_argument("--known-gaps", default=str(KNOWN_GAPS))
    c.add_argument("--json")
    c.set_defaults(fn=cmd_coverage)
    re_ = sub.add_parser("responses", help="change each field alone and record which passage's graph moves")
    re_.add_argument("--fields", nargs="*", default=(), metavar="TEXT", help="only the fields whose path has this text")
    re_.add_argument("--flows", nargs="*", default=("lorem_rapid", "lorem_fan_out"), metavar="NAME",
                     help="the bed's flow variants to try after its own flow")
    re_.add_argument("--tries", type=int, default=60, help="the most runs to spend on one field")
    re_.add_argument("--work", default=None, help="scratch folder (default: a temp dir)")
    re_.set_defaults(fn=cmd_responses)
    lo = sub.add_parser("lorem", help="extract every lorem passage; compare with the baselines; score")
    lo.add_argument("--flow", default=None, metavar="NAME",
                    help="run every passage on this flow variant of the bed (flow/variants/NAME.FLOW.yaml) in place of "
                         "the bed's flow and the passages' own variants")
    lo.add_argument("--baseline", default=None,
                    help=f"the baseline folder, under the core root (default {BASELINE}, with --flow {BASELINE}-NAME)")
    lo.add_argument("--work", default=None, help="scratch folder for the extractor's output (default: a temp dir)")
    lo.add_argument("--record", action="store_true", help="write this run's graphs as the baselines")
    lo.add_argument("--only", nargs="*", help="run only these passage ids")
    lo.add_argument("--coverage", action="store_true", help="add the coverage summary to the report")
    lo.add_argument("--allow-model-download", action="store_true")
    lo.add_argument("--ordinary-lexicon", type=Path, default=os.environ.get("KGSPIN_ORDINARY_LEXICON") or None,
                    help="the lexicon directory the extractor's --ordinary-lexicon takes (default "
                         "$KGSPIN_ORDINARY_LEXICON, else the blueprint's references/lexicon/wordnet-3.0); the lorem "
                         "bundle is refused without one")
    lo.add_argument("--relationship-fields-data", type=Path, default=None,
                    help="the relationship-field data directory the extractor's --relationship-fields-data takes "
                         "(default: the blueprint's references/lexicon/relationship-fields-en-0.2.0, when present)")
    lo.add_argument("--engine-src", default=None,
                    help="put this engine source folder first on the extractor's PYTHONPATH (replay on another engine "
                         "tree given as --core-root; the runner itself stays this one)")
    lo.add_argument("--json")
    lo.add_argument("--markdown")
    lo.set_defaults(fn=cmd_lorem)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
