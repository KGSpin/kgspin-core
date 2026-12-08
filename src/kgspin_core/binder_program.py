"""The BINDER PROGRAM — ``python -m kgspin_core.master_binding``.

Master data is bound AT INGEST (option (b)). The adapter never imports core (R-107):
it runs this program through the argv hook ``KGSPIN_SURREAL_BINDER_ARGV`` (the chunker precedent)
and reads its stdout. This module is the program's I/O shell. The binding itself is
:func:`kgspin_core.master_binding.bind_master`, unchanged and the single implementation; the program
adds no decision. Its output equals what :func:`ingest_bindings` computes in process.

It lives OUTSIDE the ``master_binding`` package on purpose: that package is a pure function of
(extract, service), with no file, no environment and no flow, and its import-boundary test pins that.
``master_binding/__main__.py`` is a shim that calls :func:`main`.

WIRE CONTRACT — exactly what a calling ingest adapter consumes::

    python -m kgspin_core.master_binding --extract-json <extract.json> --snapshot <snapshot dir>
        --artifact <compiled bundle.json> [--undirected <predicate> ...]

* ``--artifact`` (set 4, rule 7): the COMPILED artifact the extract was made with. The
  hierarchy predicates and their parent seats are its ``relationships.<REL>.hierarchy`` (never the
  declaration's ``hierarchy[]``, which must agree when present), and the undirected predicates are its
  ``direction: undirected`` ones; ``--undirected``, when given, must equal them or the program refuses.

* ``--extract-json``: one ``kgspin_interface.ingest.ExtractDocument`` (interface 0.56.0) as JSON, the
  adapter's ``document.model_dump(mode="json")``. Validated by the interface model itself.
* ``--snapshot``: a STAGED SNAPSHOT DIRECTORY (``masterdata/snapshots/<domain>/<snapshot id>``). The
  program builds the master-binding service from it (``MasterBindingService.from_mapping``, service.py)
  and no caller ever hands it a service. It reads:

  - ``snapshot.json``: ``snapshot_id`` (64 lowercase hex), which must equal the directory's name;
  - ``binding-service.json`` (:data:`SERVICE_FILE`): blueprint's DECLARATION (coverage, key shapes,
    name-alias guards, suffix tiers; ``references/masterdata/<domain>/binding-service.json``, copied
    in by the adapter's snapshot). REQUIRED: without it the program refuses;
  - the master-set exports (``<source>.masterset.json``) — the masters — and the snapshot's stoplist;
  - versions from ``snapshot.json``. The service is COMPOSED from these (:func:`compose_service_mapping`);
    no caller hands the program a service.

* stdout: ONE JSON object, canonical (UTF-8, keys sorted, separators ``(",", ":")``, newline-terminated)::

      {"binder_fingerprint": <str>, "master_version": <64-hex snapshot id>, "doc_id": <str>,
       "bindings": {<entity_id>: <BindingRecord JSON, interface 0.56.0>}}

  Every entity of the extract gets exactly one record. A record is that entity's own ``MasterBinding``
  (the decision ``bind_master`` made for it, before any merge) and ``ledger_event_id`` = that decision's
  ``event_id``. Entities are NOT re-keyed, merged or rewritten here: the re-keying stays on the
  extract-time path (``bind_master``'s document). ``binder_fingerprint`` names the program format,
  core's version, the binder source digest, ``BIND_RULE_VERSION`` and the binder config.
* exit: ``0`` decisions written; ``2`` usage error (argparse); ``1`` binder error (an extract or
  snapshot refused at the trust boundary, or ``bind_master`` raised). On a non-zero exit nothing is
  written to stdout, and stderr's last line is one JSON object ``{"error", "exit", "file", "message"}``.

VALIDATION AT THE TRUST BOUNDARY. Every file is a regular file of at most
:data:`MAX_INPUT_BYTES`, UTF-8 JSON with an object at the top and no NaN/Infinity literal. The extract
must validate as an ``ExtractDocument``. The snapshot id must be 64 lowercase hex and match the directory
name and the declaration. The declaration must be accepted by ``from_mapping``, which refuses by name.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = ["PROGRAM_FORMAT", "SERVICE_FILE", "SNAPSHOT_FILE", "MAX_INPUT_BYTES", "EXIT_OK",
           "EXIT_BINDER_ERROR", "DECLARATION_SCHEMA", "BinderRefused", "canonical_bytes",
           "binder_fingerprint", "kg_dict", "compose_service_mapping", "load_snapshot_service",
           "ingest_bindings", "program_output", "main"]

PROGRAM_FORMAT = "kgspin-core-binder/3"
SERVICE_FILE = "binding-service.json"
SNAPSHOT_FILE = "snapshot.json"
MAX_INPUT_BYTES = 512 * 1024 * 1024
EXIT_OK = 0
EXIT_BINDER_ERROR = 1
_HEX64 = re.compile(r"[0-9a-f]{64}")


class BinderRefused(ValueError):
    """An input the program will not bind from (exit 1)."""

    def __init__(self, name: str, path: str, message: str) -> None:
        super().__init__(message)
        self.name, self.path = name, path


def canonical_bytes(obj: Any) -> bytes:
    """The program's one serialisation: sorted keys, compact separators, UTF-8, no NaN, newline."""
    return (json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                       allow_nan=False) + "\n").encode("utf-8")


def _src_digest() -> str:
    import kgspin_core.master_binding as mb

    pkg = Path(mb.__file__).resolve().parent
    h = hashlib.sha256()
    for path in [Path(__file__).resolve(), *sorted(pkg.glob("*.py"))]:
        rel = path.name if path.parent != pkg else f"master_binding/{path.name}"
        h.update(rel.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()


def _core_version() -> str:
    try:
        from importlib.metadata import version
        return version("kgspin-core")
    except Exception as exc:  # noqa: BLE001 - an uninstalled export has no distribution; the digest identifies it
        from kgspin_core.surface.refusal import record_swallow
        record_swallow("binder_program._core_version", exc)
        return "unknown"


def binder_fingerprint(undirected: Sequence[str]) -> str:
    """One string naming what decided: format, core version, binder source digest, bind rule, config."""
    from kgspin_core.master_binding import BIND_RULE_VERSION

    und = ",".join(sorted({str(p) for p in undirected}))
    return (f"{PROGRAM_FORMAT};core={_core_version()};src={_src_digest()[:16]};"
            f"bind_rule={BIND_RULE_VERSION};undirected={und}")


def _no_constants(token: str) -> Any:
    raise ValueError(f"non-finite JSON literal {token!r}")


def _read_json(path: Path, name: str) -> Dict[str, Any]:
    if not path.is_file():
        raise BinderRefused(name, str(path), f"{name}: {str(path)!r} is not a regular file")
    size = path.stat().st_size
    if size > MAX_INPUT_BYTES:
        raise BinderRefused(name, str(path), f"{name}: {size} bytes is over the limit of {MAX_INPUT_BYTES}")
    try:
        data = json.loads(path.read_bytes().decode("utf-8"), parse_constant=_no_constants)
    except (UnicodeDecodeError, ValueError) as exc:
        raise BinderRefused(name, str(path), f"{name}: not UTF-8 JSON: {exc}") from None
    if not isinstance(data, dict):
        raise BinderRefused(name, str(path), f"{name}: the top level is {type(data).__name__}, not an object")
    return data


def kg_dict(document: Any) -> Dict[str, Any]:
    """An ``ExtractDocument`` as ``bind_master``'s kg-dict: ids, names, types and edges, as extracted."""
    return {
        "doc_id": document.doc_id,
        "entities": [{"id": e.entity_id, "text": e.name, "entity_type": e.entity_type}
                     for e in document.entities],
        "relationships": [{"subject": {"id": r.subject_id}, "object": {"id": r.object_id},
                           "predicate": r.predicate} for r in document.relationships],
        "structured_fields": {}, "identifier_matches": [], "declared_attributes": [],
    }


#: blueprint's declaration file id (references/contracts/masterdata-binding-service.schema.json)
DECLARATION_SCHEMA = "kgspin.blueprint.masterdata-binding-service/1"
MASTERSET_SUFFIX = ".masterset.json"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compose_service_mapping(snapshot_dir: Path) -> Tuple[Dict[str, Any], str]:
    """``(MasterBindingService.from_mapping input, snapshot_id)`` COMPOSED from a staged snapshot
    directory. Nobody hands the program a service. Three inputs, each read
    where it lives:

    1. ``binding-service.json``: blueprint's DECLARATION only (schema :data:`DECLARATION_SCHEMA`:
       ``types``, ``hierarchy``, ``uncovered_condition``, ``key_shapes``, ``suffix_tiers``,
       ``name_alias_guards``). Mapped here onto the service's ``coverage`` / ``key_shapes`` /
       ``policy.suffix_tiers``; blueprint's file shape is never changed to fit core.
       ``name_alias_guards`` has no reader in core's binder (the demo used it to DERIVE aliases), so
       it is carried as provenance only. When ``snapshot.json`` records the file's sha256 (the
       adapter's J6 ``binding_service`` block), the bytes must match.
    2. The MASTERS, from the snapshot's own master-set exports (``<source>.masterset.json`` for every
       source ``snapshot.json`` ``sets`` names; every ``*.masterset.json`` when it names none). One
       master per entity: ``master_id`` = ``entity_id``, ``authority`` = its prefix, ``name``, and
       ``aliases`` = ``alias_entries`` verbatim. The snapshot's stoplist (``snapshot.json``
       ``stoplist.file``) is applied at this master read site: an alias entry
       whose surface (casefolded), kind and master (when the row names one) match a row is dropped.
    3. VERSIONS from ``snapshot.json``: ``snapshot_version`` and ``master_version`` = ``snapshot_id``;
       ``policy_version`` = ``snapshot.json`` ``policy_version`` when present, else the rule set's
       version (``rule_set.version``); ``coverage_version`` = the declaration's schema, version and
       sha256.
    """
    snapshot_dir = Path(snapshot_dir)
    if not snapshot_dir.is_dir():
        raise BinderRefused("snapshot", str(snapshot_dir), f"snapshot: {str(snapshot_dir)!r} is not a directory")
    meta = _read_json(snapshot_dir / SNAPSHOT_FILE, "snapshot")
    sid = meta.get("snapshot_id")
    if not isinstance(sid, str) or not _HEX64.fullmatch(sid):
        raise BinderRefused("snapshot", str(snapshot_dir / SNAPSHOT_FILE),
                            f"snapshot: snapshot_id {sid!r} is not 64 lowercase hex")
    if snapshot_dir.name != sid:
        raise BinderRefused("snapshot", str(snapshot_dir),
                            f"snapshot: directory {snapshot_dir.name!r} does not name snapshot_id {sid!r}")
    # 1. the declaration
    decl_path = snapshot_dir / SERVICE_FILE
    decl = _read_json(decl_path, "snapshot")
    if decl.get("schema") != DECLARATION_SCHEMA:
        raise BinderRefused("snapshot", str(decl_path),
                            f"snapshot: {SERVICE_FILE} is schema {decl.get('schema')!r}, not "
                            f"{DECLARATION_SCHEMA!r} (blueprint's declaration)")
    recorded = (meta.get("binding_service") or {}).get("sha256") if isinstance(
        meta.get("binding_service"), dict) else None
    decl_sha = _sha256(decl_path)
    if recorded is not None and recorded != decl_sha:
        raise BinderRefused("snapshot", str(decl_path),
                            f"snapshot: {SERVICE_FILE} sha256 {decl_sha} is not the {recorded} "
                            f"snapshot.json records")
    # 3. versions
    rule_set = meta.get("rule_set") if isinstance(meta.get("rule_set"), dict) else {}
    policy_version = meta.get("policy_version") or rule_set.get("version")
    if not policy_version:
        raise BinderRefused("snapshot", str(snapshot_dir / SNAPSHOT_FILE),
                            "snapshot: snapshot.json names no policy_version and no rule_set.version")
    versions = {"snapshot_version": sid, "master_version": sid, "policy_version": str(policy_version),
                "coverage_version": f"{DECLARATION_SCHEMA}#v{decl.get('version')}@sha256-{decl_sha}"}
    # 2. masters (+ the stoplist)
    sources: List[str] = []
    for members in (meta.get("sets") or {}).values() if isinstance(meta.get("sets"), dict) else ():
        for m in members or ():
            src = str((m or {}).get("source") or "")
            if src and src not in sources:
                sources.append(src)
    files = ([snapshot_dir / f"{s}{MASTERSET_SUFFIX}" for s in sources] if sources
             else sorted(snapshot_dir.glob(f"*{MASTERSET_SUFFIX}")))
    if not files:
        raise BinderRefused("snapshot", str(snapshot_dir), "snapshot: no master-set export to bind against")
    stop: List[Tuple[str, str, Optional[str]]] = []
    st = meta.get("stoplist") if isinstance(meta.get("stoplist"), dict) else None
    if st and st.get("file"):
        for row in _read_json(snapshot_dir / str(st["file"]), "snapshot").get("entries") or ():
            stop.append((str(row.get("alias") or "").casefold(), str(row.get("kind") or ""),
                         row.get("master_id")))
    masters: List[Dict[str, Any]] = []
    for f in files:
        doc = _read_json(f, "snapshot")
        for e in doc.get("entities") or ():
            mid = str(e.get("entity_id") or "")
            if ":" not in mid:
                raise BinderRefused("snapshot", str(f), f"snapshot: master {mid!r} is not '<authority>:<id>'")
            aliases = [{"surface": str(a.get("surface")), "kind": str(a.get("kind"))}
                       for a in e.get("alias_entries") or ()
                       if not any(str(a.get("surface") or "").casefold() == s and str(a.get("kind")) == k
                                  and (m is None or m == mid) for s, k, m in stop)]
            masters.append({"master_id": mid, "authority": mid.split(":", 1)[0],
                            "name": str(e.get("name") or ""), "aliases": aliases})
    mapping = {
        "versions": versions,
        "masters": masters,
        "policy": {"suffix_tiers": dict(decl.get("suffix_tiers") or {})},
        "coverage": {"uncovered_condition": decl.get("uncovered_condition") or "type_not_covered",
                     "hierarchy": list(decl.get("hierarchy") or ()),
                     "types": dict(decl.get("types") or {})},
        "key_shapes": dict(decl.get("key_shapes") or {}),
    }
    return mapping, sid


def load_snapshot_service(snapshot_dir: Path, compiled: Any) -> Tuple[Any, str]:
    """``(MasterBindingService, snapshot_id)``: :func:`compose_service_mapping`, built by service.py against the
    compiled artifact ``compiled`` (its ``relationships.<REL>.hierarchy``, rule 7)."""
    from kgspin_core.master_binding import MalformedMasterBindingService, MasterBindingService

    mapping, sid = compose_service_mapping(snapshot_dir)
    try:
        return MasterBindingService.from_mapping(mapping, compiled=compiled), sid
    except MalformedMasterBindingService as exc:
        raise BinderRefused("snapshot", str(Path(snapshot_dir) / SERVICE_FILE), f"snapshot: {exc}") from None


def ingest_bindings(document: Any, service: Any, *,
                    undirected: Sequence[str] = ()) -> Dict[str, Any]:
    """``{entity_id: BindingRecord}`` for one ``ExtractDocument`` — ``bind_master``'s own per-entity
    decision for every entity, keyed by the extract's entity id, never re-keyed."""
    from kgspin_interface.ingest import BindingRecord

    from kgspin_core.master_binding import bind_master

    result = bind_master(kg_dict(document), service, undirected=tuple(undirected))
    out: Dict[str, Any] = {}
    for d in result.decisions:
        inputs = d["event"]["inputs"]
        out[str(inputs["entity_id_before"])] = BindingRecord.model_validate(
            {"ledger_event_id": d["event_id"], "binding": inputs["binding"]})
    missing = sorted({e.entity_id for e in document.entities} - set(out))
    if missing:
        raise RuntimeError(f"bind_master decided no binding for {len(missing)} entities "
                           f"(first {missing[0]!r})")
    return out


def program_output(document: Any, service: Any, snapshot_id: str, *,
                   undirected: Sequence[str] = ()) -> Dict[str, Any]:
    """The program's stdout object."""
    bindings = ingest_bindings(document, service, undirected=undirected)
    return {"binder_fingerprint": binder_fingerprint(undirected), "master_version": snapshot_id,
            "doc_id": document.doc_id,
            "bindings": {k: v.model_dump(mode="json") for k, v in sorted(bindings.items())}}


def _fail(name: str, path: Optional[str], message: str) -> int:
    sys.stderr.write(json.dumps({"error": name, "exit": EXIT_BINDER_ERROR, "file": path,
                                 "message": message}, sort_keys=True) + "\n")
    return EXIT_BINDER_ERROR


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m kgspin_core.master_binding",
        description="Bind one ExtractDocument's entities against a staged master snapshot (bind_master).")
    parser.add_argument("--extract-json", required=True, help="one ExtractDocument (JSON)")
    parser.add_argument("--snapshot", required=True, help="a staged snapshot directory")
    parser.add_argument("--artifact", required=True,
                        help="the compiled artifact (bundle.json) the extract was made with")
    parser.add_argument("--undirected", action="append", default=None,
                        help="a predicate the artifact declares undirected (repeatable; must equal the artifact's)")
    args = parser.parse_args(argv)
    from kgspin_interface.ingest import ExtractDocument

    try:
        raw = _read_json(Path(args.extract_json), "extract")
        try:
            document = ExtractDocument.model_validate(raw)
        except Exception as exc:  # noqa: BLE001 - pydantic's ValidationError, named in the refusal
            from kgspin_core.surface.refusal import record_swallow
            record_swallow("binder_program.main.extract_validate", exc)
            raise BinderRefused("extract", args.extract_json,
                                f"extract: not an ExtractDocument: {str(exc).splitlines()[0]}") from None
        compiled = _read_json(Path(args.artifact), "artifact")
        from kgspin_core.master_binding import MalformedMasterBindingService, undirected_of
        try:
            undirected = list(undirected_of(compiled))
        except MalformedMasterBindingService as exc:
            raise BinderRefused("artifact", args.artifact, f"artifact: {exc}") from None
        if args.undirected is not None and sorted(set(args.undirected)) != undirected:
            raise BinderRefused("artifact", args.artifact,
                                f"artifact: --undirected {sorted(set(args.undirected))} is not the artifact's "
                                f"direction: undirected predicates {undirected} (rule 7: the artifact is the one source)")
        service, sid = load_snapshot_service(Path(args.snapshot), compiled)
    except BinderRefused as exc:
        return _fail(f"{exc.name}_refused", exc.path, str(exc))
    try:
        data = canonical_bytes(program_output(document, service, sid, undirected=undirected))
    except Exception as exc:  # noqa: BLE001 - the program's contract: a bind failure is exit 1, named
        from kgspin_core.surface.refusal import record_swallow
        record_swallow("binder_program.main.bind_master", exc)
        return _fail("bind_failed", args.extract_json, f"{type(exc).__name__}: {str(exc)[:500]}")
    sys.stdout.buffer.write(data)
    sys.stdout.flush()
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover - the module entry is master_binding/__main__.py
    sys.exit(main())
