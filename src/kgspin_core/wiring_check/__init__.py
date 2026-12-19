"""The wiring check: the lorem passages, the field-coverage check, and the shared report.

Two checks protect the engine from two harms:

* **Silent drift.** A change alters what the engine extracts without anyone meaning it to. The lorem runner
  (:mod:`.runner`) extracts every lorem passage alone, with the lorem bundle, and compares the graph with the
  recorded baseline graph (:mod:`.graph`, exact, confidence values rounded) and with the passage's ideal graph
  (:mod:`.score`, a score, never a failure on its own).
* **Settings nothing reads.** A bundle schema field that no passage tags or that core does not read on the lorem
  flow. The coverage check (:mod:`.coverage`) runs statically: every engine-read field of the schema of record needs
  a lorem passage tagged at it, a read site in core's field-step map or list table, and a call path in core's call
  graph (:mod:`.codegraph`) from a step of the lorem flow to that read site, unless the accepted list
  (``tests/wiring_check/field-coverage-known-gaps.json``) gives it a class and a reason. It does not read the ideal
  graphs, so it does not show that a fact depends on a field.

The inputs other than the engine (the lorem bundle, flow, genre, master data, passages and ideal graphs, and the
schema of record) live in kgspin-blueprint, under ``references/beds/lorem/`` and ``references/schemas/``; core
pins the blueprint version it is tested against (``tests/wiring_check/blueprint.pin``). The baseline graphs live in
``tests/wiring_check/baseline/``, because they change with the engine.

Every module here is a library: another tool may import them and add columns of its own to the same report
(:mod:`.report`) instead of keeping a second runner. Command line: ``python -m kgspin_core.wiring_check --help``.
"""

from .bed import LoremBed, Passage, load_bed
from .coverage import CoverageReport, FieldStatus, check_coverage
from .graph import GraphDiff, canonical_graph, diff_graphs
from .report import REPORT_FORMAT, REPORT_SCHEMA_VERSION, PassageRow, WiringReport
from .runner import RunResult, run_lorem
from .score import Score, score_graph

__all__ = [
    "LoremBed", "Passage", "load_bed",
    "CoverageReport", "FieldStatus", "check_coverage",
    "GraphDiff", "canonical_graph", "diff_graphs",
    "REPORT_FORMAT", "REPORT_SCHEMA_VERSION", "PassageRow", "WiringReport",
    "RunResult", "run_lorem",
    "Score", "score_graph",
]
