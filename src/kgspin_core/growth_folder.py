"""``python -m kgspin_core.growth_folder``: master growth over a folder of extracts, in memory.

Runs the binder's growth step over every extract a manifest lists, one document at a time, with
the in-memory reference candidate source (:class:`~kgspin_core.master_sources.InMemoryCandidateStore`)
seeded from a staged master snapshot. Each document is bound with
:func:`~kgspin_core.master_binding.bind_with_source`; the store keeps what each document grew,
so a later document sees the masters, aliases and held names of the earlier ones.

    python -m kgspin_core.growth_folder --manifest <manifest.json> --snapshot <snapshot dir>
        --artifact <compiled bundle.json> --growth-settings <growth-settings.json>
        --genre-of-record <genre id> [...] --out <new folder> [--order-as-given]

* ``--manifest``: a JSON list of ``{"file": <ExtractDocument JSON, relative to the manifest>,
  "genre": <genre id of record>}``. Documents load sorted by ``doc_id`` (the grown masters
  depend on load order); ``--order-as-given`` loads them in manifest order instead.
* ``--snapshot``, ``--artifact``: as for the binder program (``python -m kgspin_core.master_binding``).
  A snapshot master becomes a candidate under the first type (sorted) whose coverage names its
  authority, in that type's family; a master no growing family can reach is not loaded.
* ``--growth-settings``, ``--genre-of-record``: as for the binder program.
* ``--out``: a folder that does not exist yet (or is empty). Written, canonical JSON:
  ``bindings.json`` (doc id -> entity id -> binding record), ``decisions.json`` (every growth
  decision, in load and ``seq`` order), ``growth.json`` (each document's output block: writes,
  held rows, observations), ``log.json`` (the store's growth log), ``masters.json`` (every
  master the store holds at the end, read-only) and ``summary.json``.
* exit: ``0`` written; ``1`` refused (stderr's last line is one JSON object ``{"error", "exit",
  "file", "message"}``; nothing is written); ``2`` usage.

The same manifest, snapshot, artifact and settings give the same bytes. The store is a reference:
nothing persists after the program ends except the files it writes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["main", "run_folder"]

MANIFEST_KEYS = ("file", "genre")


def _seed_masters(service: Any, compiled: Any) -> List[Any]:
    """The snapshot's masters as reference rows: each under the first covering type with a
    family. Identity-kind aliases (keys, not names) are left out."""
    from kgspin_interface.master_growth import GrowthRefused, type_family_of

    from kgspin_core.master_sources import ReferenceMaster

    types_of: Dict[str, List[str]] = {}
    for type_name, cov in sorted(service.types.items()):
        for authority in cov.authorities:
            types_of.setdefault(authority, []).append(type_name)
    rows = []
    for m in service.masters:
        for type_name in types_of.get(m.authority, ()):
            try:
                family = type_family_of(compiled, type_name)
            except GrowthRefused:
                continue
            names = sorted({s for s, kind in m.aliases if kind not in service.identity_kinds
                            and s != m.name})
            rows.append(ReferenceMaster(master_id=m.master_id, canonical_name=m.name,
                                        entity_type=type_name, type_family=family,
                                        aliases=names))
            break
    return rows


def _read_manifest(path: Path) -> List[Tuple[Path, str]]:
    from kgspin_core.binder_program import BinderRefused, _no_constants

    try:
        data = json.loads(path.read_bytes().decode("utf-8"), parse_constant=_no_constants)
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise BinderRefused("manifest", str(path), f"manifest: not UTF-8 JSON: {exc}") from None
    if not isinstance(data, list) or not data:
        raise BinderRefused("manifest", str(path), "manifest: a non-empty list of {file, genre}")
    out = []
    for i, row in enumerate(data):
        if not isinstance(row, dict) or sorted(row) != sorted(MANIFEST_KEYS):
            raise BinderRefused("manifest", str(path), f"manifest[{i}]: exactly the keys "
                                f"{list(MANIFEST_KEYS)}; got {row!r}")
        out.append((path.parent / str(row["file"]), str(row["genre"])))
    return out


def run_folder(manifest: Path, snapshot: Path, artifact: Path, settings: Path,
               genres_of_record: Sequence[str], *, order_as_given: bool = False
               ) -> Dict[str, Any]:
    """The program's work, returning ``{file name: JSON value}`` (nothing written). Raises
    ``BinderRefused`` or ``GrowthRefused``."""
    from kgspin_interface.ingest import ExtractDocument

    from kgspin_core.binder_program import (
        BinderRefused,
        _read_json,
        _records,
        _sha256,
        growth_block,
        kg_dict,
        load_snapshot_service,
    )
    from kgspin_core.master_binding import (
        MalformedMasterBindingService,
        bind_with_source,
        undirected_of,
    )
    from kgspin_core.master_sources import InMemoryCandidateStore

    compiled = _read_json(artifact, "artifact")
    try:
        undirected = undirected_of(compiled)
    except MalformedMasterBindingService as exc:
        raise BinderRefused("artifact", str(artifact), f"artifact: {exc}") from None
    service, sid = load_snapshot_service(snapshot, compiled)
    settings_raw = _read_json(settings, "settings")
    settings_sha = _sha256(settings)
    documents: List[Tuple[Any, str, Path]] = []
    for file, genre in _read_manifest(manifest):
        raw = _read_json(file, "extract")
        try:
            documents.append((ExtractDocument.model_validate(raw), genre, file))
        except ValueError as exc:
            raise BinderRefused("extract", str(file), f"extract: not an ExtractDocument: "
                                f"{str(exc).splitlines()[0]}") from None
    ids = [d.doc_id for d, _g, _f in documents]
    repeated = sorted({i for i in ids if ids.count(i) > 1})
    if repeated:
        raise BinderRefused("manifest", str(manifest), f"manifest: doc_id(s) {repeated} repeat")
    if not order_as_given:
        documents.sort(key=lambda row: row[0].doc_id)
    store = InMemoryCandidateStore(_seed_masters(service, compiled), snapshot_id=sid)
    bindings: Dict[str, Any] = {}
    decisions: List[Any] = []
    growth: List[Dict[str, Any]] = []
    steps: Dict[str, int] = {}
    reasons: Dict[str, int] = {}
    for document, genre, _file in documents:
        bound = bind_with_source(kg_dict(document), service, compiled, settings_raw, genre, store,
                                 genres_of_record=genres_of_record, undirected=undirected,
                                 settings_source=f"file:{settings_sha}")
        records = _records(bound.result)
        bindings[document.doc_id] = {k: v.model_dump(mode="json") for k, v in sorted(records.items())}
        for _key, decision in sorted(bound.result.growth.decisions.items(),
                                     key=lambda kv: kv[1].seq):
            decisions.append(decision.model_dump(mode="json"))
            steps[decision.step] = steps.get(decision.step, 0) + 1
            reasons[decision.reason] = reasons.get(decision.reason, 0) + 1
        growth.append({"doc_id": document.doc_id, "genre": genre,
                       "growth": growth_block(bound.result.growth.output)})
    summary = {"documents": len(documents), "load_order": [d.doc_id for d, _g, _f in documents],
               "master_version": sid, "settings_source": f"file:{settings_sha}",
               "growth_by_step": dict(sorted(steps.items())),
               "growth_by_reason": dict(sorted(reasons.items())),
               "growth_log_position": store.state().growth_log_position,
               "source": store.describe().model_dump(mode="json")}
    return {"bindings.json": bindings, "decisions.json": decisions, "growth.json": growth,
            "log.json": store.log_lines(), "masters.json": store.masters(),
            "summary.json": summary}


def main(argv: Optional[List[str]] = None) -> int:
    from kgspin_interface.master_growth import GrowthRefused

    from kgspin_core.binder_program import BinderRefused, _fail, canonical_bytes

    parser = argparse.ArgumentParser(
        prog="python -m kgspin_core.growth_folder",
        description="Run master growth over a folder of extracts with the in-memory reference source.")
    parser.add_argument("--manifest", required=True, help="a JSON list of {file, genre}")
    parser.add_argument("--snapshot", required=True, help="a staged snapshot directory")
    parser.add_argument("--artifact", required=True, help="the compiled artifact (bundle.json)")
    parser.add_argument("--growth-settings", required=True,
                        help="the growth settings file (kgspin-growth-settings/1)")
    parser.add_argument("--genre-of-record", action="append", required=True,
                        help="a genre id of record (repeatable)")
    parser.add_argument("--out", required=True, help="a new (or empty) folder for the results")
    parser.add_argument("--order-as-given", action="store_true",
                        help="load in manifest order, not sorted by doc_id")
    args = parser.parse_args(argv)
    out = Path(args.out)
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"--out {args.out!r} exists and is not an empty folder")
    try:
        files = run_folder(Path(args.manifest), Path(args.snapshot), Path(args.artifact),
                           Path(args.growth_settings), args.genre_of_record,
                           order_as_given=args.order_as_given)
    except BinderRefused as exc:
        return _fail(f"{exc.name}_refused", exc.path, str(exc))
    except GrowthRefused as exc:
        return _fail(exc.reason, args.manifest, str(exc))
    out.mkdir(parents=True, exist_ok=True)
    for name, value in sorted(files.items()):
        (out / name).write_bytes(canonical_bytes(value))
    return 0


if __name__ == "__main__":
    sys.exit(main())
