"""The one report format of the wiring check, versioned, and its writers.

A report is JSON (``kgspin-wiring-report``, :data:`REPORT_SCHEMA_VERSION`) with a Markdown rendering for people.
It has a header (what ran: engine, bed, bundle, flow, pins), the coverage summary, and one row per passage:

=================  =====================================================================================
column             meaning
=================  =====================================================================================
passage            the passage id (its bed path is ``references/beds/lorem/passages/<id>``)
fields             the bundle fields the passage exercises (bed manifest ids)
status             ``ok`` (ran, baseline equal), ``changed`` (ran, baseline differs), ``unrecorded`` (ran, no
                   baseline recorded), ``crashed`` (the extractor failed or wrote no output), ``missing``
                   (a baseline exists for a passage the bed no longer has), ``unread`` (EXPERIMENTAL: ran, and a
                   reading the passage is there to show was not made; ``error`` names it)
baseline_diff      the differences from the baseline graph, one line each
score              facts of the ideal graph satisfied / total, and the misses
score_before       the same score on the baseline graph, so a change shows as before -> after
=================  =====================================================================================

**Extension.** Another tool may report the same rows with more columns of its own.
It declares them in ``extensions``: ``{"name": ..., "version": ..., "columns": {column: meaning}}``, and puts each
row's values under ``row["ext"][<extension name>]``. A reader that does not know an extension ignores it; the core
columns keep their meaning in every report of this major version. A change to a core column's meaning is a new
major version.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

REPORT_FORMAT = "kgspin-wiring-report"
REPORT_SCHEMA_VERSION = "1.0.0"
STATUSES = ("ok", "changed", "unrecorded", "crashed", "missing", "unread")
#: a crash, a test that cannot be judged (a passage with no baseline, or a baseline with no passage), or a passage that
#: does not exercise the reading it is there for
FAILING_STATUSES = ("crashed", "missing", "unrecorded", "unread")


@dataclass
class PassageRow:
    passage: str
    status: str
    fields: List[str] = field(default_factory=list)
    baseline_diff: List[str] = field(default_factory=list)
    score: Optional[Dict[str, Any]] = None
    score_before: Optional[Dict[str, Any]] = None
    error: str = ""
    ext: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        d = {"passage": self.passage, "status": self.status, "fields": self.fields,
             "baseline_diff": self.baseline_diff, "score": self.score, "score_before": self.score_before}
        if self.error:
            d["error"] = self.error
        if self.ext:
            d["ext"] = self.ext
        return d


@dataclass
class WiringReport:
    header: Dict[str, Any]
    rows: List[PassageRow]
    coverage: Optional[Dict[str, Any]] = None
    extensions: List[Dict[str, Any]] = field(default_factory=list)

    def totals(self) -> Dict[str, Any]:
        by: Dict[str, int] = {s: 0 for s in STATUSES}
        for r in self.rows:
            by[r.status] = by.get(r.status, 0) + 1
        def tot(key):
            rows = [getattr(r, key) for r in self.rows if getattr(r, key)]
            return {"satisfied": sum(s["satisfied"] for s in rows), "total": sum(s["total"] for s in rows)}
        return {"passages": len(self.rows), "by_status": by,
                "baseline_differences": sum(len(r.baseline_diff) for r in self.rows),
                "score": tot("score"), "score_before": tot("score_before")}

    @property
    def failing(self) -> List[PassageRow]:
        """Rows that fail the check by themselves: a crash, a missing test (no baseline, or no passage), or a
        reading its passage is there to show and did not. A baseline difference or a lower score
        never fails it; the reviewer decides on those."""
        return [r for r in self.rows if r.status in FAILING_STATUSES]

    def as_dict(self) -> Dict[str, Any]:
        return {"format": REPORT_FORMAT, "schema_version": REPORT_SCHEMA_VERSION, "header": self.header,
                "extensions": self.extensions, "totals": self.totals(), "coverage": self.coverage,
                "rows": [r.as_dict() for r in self.rows]}

    def write_json(self, path: Path) -> None:
        Path(path).write_text(json.dumps(self.as_dict(), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    def markdown(self) -> str:
        t = self.totals()
        h = self.header
        s, sb = t["score"], t["score_before"]
        out = [f"# Wiring-check report ({REPORT_FORMAT} {REPORT_SCHEMA_VERSION})", ""]
        for k in ("engine", "blueprint", "bundle_sha256", "flow", "baseline", "elapsed_s"):
            if k in h:
                out.append(f"- **{k}**: `{h[k]}`")
        out += ["", f"**Passages:** {t['passages']} — " + ", ".join(f"{k} {v}" for k, v in t["by_status"].items() if v),
                f"**Baseline differences:** {t['baseline_differences']}",
                f"**Ideal-graph score:** {sb['satisfied']}/{sb['total']} before -> {s['satisfied']}/{s['total']} now", ""]
        if self.coverage:
            c = self.coverage.get("counts", {})
            by = c.get("accepted_by_class") or {}
            out += ["**Field coverage** (containers and fields outside the engine are in no count):", "",
                    f"- behavioural fields: {c.get('behavioural_fields')}",
                    f"- move a passage's graph when changed: {c.get('moves_a_graph')} "
                    f"({c.get('moves_only_a_number')} only a confidence)",
                    f"- known debt, tagged and read with no graph known to move: {c.get('known_debt')}",
                    f"- accepted, by class: {c.get('accepted')} (" + ", ".join(f"{k} {n}" for k, n in by.items())
                    + ")",
                    f"- failing: {c.get('failing')}",
                    f"- read sites on the flow reached by a field that moves a graph: "
                    f"{c.get('mechanisms_covered')}/{c.get('mechanisms')}", ""]
        out += ["| passage | status | baseline diff | score before | score now |", "|---|---|---:|---:|---:|"]
        for r in self.rows:
            fmt = (lambda x: f"{x['satisfied']}/{x['total']}" if x else "")
            out.append(f"| {r.passage} | {r.status} | {len(r.baseline_diff)} | {fmt(r.score_before)} | {fmt(r.score)} |")
        detail = [r for r in self.rows if r.baseline_diff or r.error or (r.score and r.score.get("misses"))]
        if detail:
            out += ["", "## Details", ""]
            for r in detail:
                out.append(f"### {r.passage} ({r.status})")
                if r.error:
                    out.append(f"- error: {r.error}")
                out += [f"- diff: `{line}`" for line in r.baseline_diff]
                out += [f"- miss: {m}" for m in (r.score or {}).get("misses", [])]
                out.append("")
        return "\n".join(out) + "\n"
