"""The lorem runner: extract every lorem passage alone, compare with the baseline, score against the ideal graph.

Each passage is its own document: the extractor runs over a folder of ``<id>.txt`` files (``--scenario-dir``), one
document per file, with the lorem bundle, the lorem flow, the lorem genre and the bed's master data. Passages that
name a main entity run in a batch of their own with ``--main-entity``; the rest run with ``--no-protagonist``. The
extractor is the one the quickstart runs, ``scripts/spec/run_extract.py`` of the core tree under test, so the
graph a contributor sees is the graph a user gets. CPU inference (``KGSPIN_INFERENCE_BACKEND=torch-cpu``).

The run fails by itself only on what it cannot judge: a crash (the extractor failed or wrote no graph for a passage),
a passage with no recorded baseline, a baseline whose passage is gone, or (EXPERIMENTAL) a reading the passage is there
to show (its ``readings``) that no relationship's ``formations`` carries. A baseline difference or a lower score is
reported, with every difference, and the reviewer decides; a change that is meant re-records the baselines
(``record=True``) in the same pull request and says why.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .bed import BedError, LoremBed, Passage, flow_name_of, merge_overlay, sha256_file
from .graph import CONFIDENCE_DP, GRAPH_FORMAT, MENTIONS_KEY, canonical_graph, diff_graphs, missing_readings
from .report import PassageRow, WiringReport
from .score import score_graph

BASELINE_META = "meta.json"


@dataclass
class RunResult:
    report: WiringReport
    #: the graph of every passage that ran: a crashed or refused passage has none
    graphs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    out_dir: Optional[Path] = None
    #: True when ``record=True`` wrote the baselines; a record run with a crashed or unread passage writes nothing
    recorded: bool = False

    @property
    def ok(self) -> bool:
        return not self.report.failing


def engine_identity(core_root: Path) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        out["commit"] = subprocess.run(["git", "-C", str(core_root), "rev-parse", "HEAD"], capture_output=True,
                                       text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(core_root), "status", "--porcelain", "--", "src", "scripts/spec"],
                               capture_output=True, text=True, check=True).stdout.strip()
        out["dirty"] = bool(dirty)
    except (OSError, subprocess.CalledProcessError):
        out["commit"] = None
    try:
        from kgspin_core import __version__
        out["version"] = __version__
    except ImportError:  # pragma: no cover
        pass
    return out


def blueprint_identity(blueprint_root: Path) -> Dict[str, Any]:
    try:
        commit = subprocess.run(["git", "-C", str(blueprint_root), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"commit": commit}


def lexicon_identity(root: Optional[Path]) -> Optional[str]:
    """The lexicon's pin from its manifest (``<name>-<version>@sha256:…``), or None when no lexicon is given."""
    if not root:
        return None
    try:
        return json.loads((Path(root) / "manifest.json").read_text(encoding="utf-8")).get("pin")
    except (OSError, ValueError):
        return f"unreadable: {root}"


def _batches(passages: Sequence[Passage]) -> Dict[tuple, List[Passage]]:
    """Passages by (main entity, bundle variant, document date, flow variant, genre, the main entity's aliases): one
    extractor run per batch."""
    out: Dict[tuple, List[Passage]] = {}
    for p in passages:
        out.setdefault((p.main_entity or "", p.bundle_variant or "", p.document_date or "", p.flow_variant or "",
                        p.genre or "", *p.main_entity_aliases), []).append(p)
    return out


def variant_bundle(bed: LoremBed, name: str, work: Path, *, python: str) -> Path:
    """Compile a bed variant (EXPERIMENTAL) into ``work``: ``lorem.yaml`` with the variant's overlay merged on
    (:func:`~.bed.merge_overlay`), compiled by the blueprint checkout's own compiler against this engine (the compiler
    reads the engine's table of required settings). Nothing is written to the bed."""
    import yaml
    source = merge_overlay(yaml.safe_load(bed.instance.read_text(encoding="utf-8")),
                           yaml.safe_load(bed.variant(name).read_text(encoding="utf-8")) or {})
    folder = work / "variants"
    folder.mkdir(parents=True, exist_ok=True)
    instance, compiled = folder / f"{name}.yaml", folder / f"{name}.compiled.json"
    instance.write_text(yaml.safe_dump(source, sort_keys=False, allow_unicode=True), encoding="utf-8")
    root = bed.blueprint_root
    engine = Path(__file__).resolve().parents[2]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(root / "src"), str(root), str(engine)]))
    proc = subprocess.run([python, "-m", "kgspin_blueprint", "compile", "--instance", str(instance), "--output",
                           str(compiled)], cwd=str(root), env=env, capture_output=True, text=True)
    if proc.returncode != 0 or not compiled.is_file():
        raise BedError(f"bed variant {name!r} did not compile: {(proc.stderr or proc.stdout)[-800:]}")
    return compiled


def _extract(bed: LoremBed, core_root: Path, passages: Sequence[Passage], work: Path, *, python: str,
             allow_download: bool, timeout_s: int, extra_env: Optional[Dict[str, str]] = None,
             bundle: Optional[Path] = None, flow: Optional[Path] = None,
             ordinary_lexicon: Optional[Path] = None,
             relationship_fields_data: Optional[Path] = None) -> Dict[str, Any]:
    """Run the extractor over the passages, batched by main entity, bundle variant, document date, flow variant and genre
    (a ``bundle`` given here replaces the bed's bundle and its variants alike, a ``flow`` the bed's flow and its
    variants). Returns {pid: output dict | error string}."""
    extractor = core_root / "scripts/spec/run_extract.py"
    results: Dict[str, Any] = {}
    env = dict(os.environ, KGSPIN_INFERENCE_BACKEND="torch-cpu", PYTHONHASHSEED="0", TOKENIZERS_PARALLELISM="false",
               **(extra_env or {}))
    variants = {v: variant_bundle(bed, v, work, python=python)
                for v in sorted({p.bundle_variant for p in passages if p.bundle_variant}) if not bundle}
    for i, ((main_entity, variant, document_date, flow_variant, genre, *aliases), group) in enumerate(
            sorted(_batches(passages).items())):
        batch, out = work / f"batch-{i}" / "in", work / f"batch-{i}" / "out"
        batch.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        for p in group:
            (batch / f"{p.id}.txt").write_text(p.text, encoding="utf-8")
        flow_path = Path(flow or (bed.flow_variant(flow_variant) if flow_variant else bed.flow))
        native = bundle or (variants[variant] if variant else bed.compiled)
        argv = [python, str(extractor), "--scenario-dir", str(batch), "--native", str(native),
                "--flow", flow_name_of(flow_path), "--flow-dir", str(flow_path.parent), "--genre", str(bed.genre_file(genre)),
                "--master-data", str(bed.master_data), "--out", str(out)]
        argv += ["--main-entity", main_entity] if main_entity else ["--no-protagonist"]
        for alias in aliases:
            argv += ["--main-entity-alias", alias]
        if ordinary_lexicon:
            argv += ["--ordinary-lexicon", str(ordinary_lexicon)]
        if relationship_fields_data:
            argv += ["--relationship-fields-data", str(relationship_fields_data)]
        if document_date:
            argv += ["--document-date", document_date]
        if allow_download:
            argv.append("--allow-model-download")
        log = work / f"batch-{i}" / "run.log"
        try:
            with open(log, "w") as lf:
                proc = subprocess.run(argv, cwd=str(core_root), env=env, stdout=lf, stderr=subprocess.STDOUT,
                                      timeout=timeout_s)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        lines = log.read_text(errors="replace").splitlines() if log.exists() else []
        refused = [ln for ln in lines if ln.startswith("REFUSED")]
        tail = "\n".join(refused[:3] or lines[-15:])
        for p in group:
            f = out / f"{p.id}-output.json"
            if f.is_file():
                try:
                    results[p.id] = json.loads(f.read_text(encoding="utf-8"))
                    mentions = out / f"{p.id}-mentions.json"
                    if mentions.is_file():   # the experimental mentions record, its own file
                        results[p.id][MENTIONS_KEY] = json.loads(mentions.read_text(encoding="utf-8"))
                    continue
                except ValueError as exc:
                    results[p.id] = f"unreadable output: {exc}"
                    continue
            results[p.id] = f"no output (extractor exit {rc}); log {log}:\n{tail}"
    return results


def load_baselines(baseline_dir: Path) -> Dict[str, Dict[str, Any]]:
    out = {}
    if baseline_dir.is_dir():
        for f in sorted(baseline_dir.glob("*.json")):
            if f.name != BASELINE_META:
                out[f.stem] = json.loads(f.read_text(encoding="utf-8"))
    return out


def run_lorem(bed: LoremBed, *, core_root: Path, baseline_dir: Path, work_dir: Path, record: bool = False,
              python: Optional[str] = None, allow_download: bool = False, timeout_s: int = 3600,
              only: Optional[Sequence[str]] = None, extra_env: Optional[Dict[str, str]] = None,
              bundle: Optional[Path] = None, flow: Optional[Path] = None,
              ordinary_lexicon: Optional[Path] = None,
              relationship_fields_data: Optional[Path] = None) -> RunResult:
    """Extract the bed's passages on the core tree at ``core_root`` and build the report.

    ``record=True`` writes the run's graphs as the new baselines (and ``meta.json``) after the report is built, so
    the report still shows what changed. It writes only when every passage ran and made the
    readings it is there for: if one crashed, was refused (for instance, no ordinary-word lexicon) or is ``unread``,
    nothing is written, not even the graphs of the other passages, and
    :attr:`RunResult.recorded` stays False. ``only`` restricts the run to some passage ids (the missing-baseline check
    is then skipped). ``extra_env`` is added to the extractor's environment (e.g. a ``PYTHONPATH`` that puts another
    engine tree's ``src`` first, to replay the passages on that engine with this runner). ``bundle`` and ``flow``
    replace the bed's compiled bundle and flow for this run, so another tool can run the same passages on another
    bundle or flow and read the result through the same report (its baselines are then its own, never
    ``tests/wiring_check/baseline``). ``relationship_fields_data`` is the extractor's ``--relationship-fields-data``
    (experimental; the lorem bundle declares relationship fields, so a run without it is refused), its pin recorded
    like the lexicon's. ``ordinary_lexicon`` is the lexicon directory the extractor's ``--ordinary-lexicon`` takes; a bundle that declares ``embedded_master_factors.tail_common_penalty`` (the lorem
    bundle does) is refused without one, and its pin is recorded in the header and the baseline meta."""
    core_root, baseline_dir, work_dir = Path(core_root).resolve(), Path(baseline_dir), Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    passages = [p for p in bed.passages if not only or p.id in set(only)]
    t0 = time.time()
    outputs = _extract(bed, core_root, passages, work_dir, python=python or sys.executable,
                       allow_download=allow_download, timeout_s=timeout_s, extra_env=extra_env,
                       bundle=bundle, flow=flow, ordinary_lexicon=ordinary_lexicon,
                       relationship_fields_data=relationship_fields_data)
    elapsed = round(time.time() - t0, 1)
    baselines = load_baselines(baseline_dir)
    rows: List[PassageRow] = []
    graphs: Dict[str, Dict[str, Any]] = {}
    for p in passages:
        out = outputs.get(p.id)
        before = baselines.get(p.id)
        row = PassageRow(passage=p.id, status="ok", fields=list(p.fields))
        if before is not None:
            row.score_before = score_graph(before, p.ideal).as_dict()
        if not isinstance(out, dict):
            row.status, row.error = "crashed", str(out)
            rows.append(row)
            continue
        if out.get("run_refused"):
            row.status, row.error = "crashed", f"run refused: {out['run_refused']}"
        g = canonical_graph(out)
        if row.status != "crashed":
            graphs[p.id] = g
        row.score = score_graph(g, p.ideal).as_dict()
        if row.status != "crashed":
            if before is None:
                row.status = "unrecorded"
            else:
                d = diff_graphs(before, g)
                row.baseline_diff = d.lines()
                row.status = "ok" if d.empty else "changed"
            unread = missing_readings(out, p.readings, flow_name_of(
                flow or (bed.flow_variant(p.flow_variant) if p.flow_variant else bed.flow)))
            if unread:
                row.status, row.error = "unread", "; ".join(unread)
        rows.append(row)
    if not only:
        for pid in sorted(set(baselines) - {p.id for p in bed.passages}):
            rows.append(PassageRow(passage=pid, status="missing",
                                   error="a baseline is recorded for a passage the bed does not have"))
    meta = json.loads((baseline_dir / BASELINE_META).read_text()) if (baseline_dir / BASELINE_META).is_file() else None
    used_bundle, used_flow = Path(bundle or bed.compiled), Path(flow or bed.flow)
    header = {"engine": engine_identity(core_root), "blueprint": blueprint_identity(bed.blueprint_root),
              "bundle": used_bundle.name, "bundle_sha256": sha256_file(used_bundle),
              "flow": flow_name_of(used_flow),
              "inputs": bed.digests(), "confidence_dp": CONFIDENCE_DP, "baseline": meta, "elapsed_s": elapsed,
              "python": sys.version.split()[0], "ordinary_lexicon": lexicon_identity(ordinary_lexicon),
              **({"relationship_fields_data": lexicon_identity(relationship_fields_data)}
                 if relationship_fields_data else {})}
    report = WiringReport(header=header, rows=rows)
    recorded = record and not any(r.status in ("crashed", "unread") for r in rows)
    if recorded:
        baseline_dir.mkdir(parents=True, exist_ok=True)
        for pid, g in graphs.items():
            (baseline_dir / f"{pid}.json").write_text(json.dumps(g, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        if not only:  # a passage the bed no longer has
            for pid in set(baselines) - {p.id for p in bed.passages}:
                (baseline_dir / f"{pid}.json").unlink()
        (baseline_dir / BASELINE_META).write_text(json.dumps({
            "format": GRAPH_FORMAT, "engine": header["engine"], "blueprint": header["blueprint"],
            "bundle_sha256": header["bundle_sha256"], "flow": header["flow"], "inputs": header["inputs"],
            "confidence_dp": CONFIDENCE_DP, "ordinary_lexicon": header["ordinary_lexicon"],
            **({"relationship_fields_data": header["relationship_fields_data"]}
               if "relationship_fields_data" in header else {}),
            "passages": len(graphs)}, indent=1) + "\n", encoding="utf-8")
    return RunResult(report=report, graphs=graphs, out_dir=work_dir, recorded=recorded)
