"""Shared helpers for the master growth lorem cases (``tests/fixtures/binder_program/growth/<case>/``).

Each case folder holds ``case.json``, written by hand: the invented document (entities, relationships,
genre), the candidate sets a source would offer, the settings, and the IDEAL outcome per entity as a careful
reader states it (never copied from engine output). From it these helpers build the three wire files the
binder program reads (``extract.json``, ``growth-input.json``, ``growth-settings.json``); ``expected.json`` is
the program's recorded stdout (or refusal) for the case.
"""

from __future__ import annotations

import io
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "binder_program"
GROWTH = FIXTURES / "growth"
SNAPSHOT_ID = "7" * 64
SNAPSHOT = FIXTURES / "snapshots" / "lorem" / SNAPSHOT_ID
ARTIFACT = FIXTURES / "artifact-lorem.json"
#: the genre ids of record the cases use (kgspin-blueprint's references/genres)
GENRES_OF_RECORD = ("arxiv_paper", "news_article", "sec_filing")
FAMILY = {"GADGET": "PRODUCT", "WORK": "PRODUCT", "ORG": "ORG"}
STATE_HEAD = "ab" * 32
STATE_POSITION = 3
FINGERPRINT_PLACEHOLDER = "<binder_fingerprint: checked apart>"


def case_names() -> List[str]:
    return sorted(p.name for p in GROWTH.iterdir() if (p / "case.json").is_file())


def load_case(name: str) -> Dict[str, Any]:
    return json.loads((GROWTH / name / "case.json").read_text())


def _json(obj: Any) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def grown_id(name: str, family: str = "PRODUCT") -> str:
    from kgspin_interface.master_growth import GROWN_AUTHORITY, grown_master_id

    return grown_master_id(GROWN_AUTHORITY, family, name)


def extract_of(spec: Dict[str, Any], doc_id: str) -> Dict[str, Any]:
    from kgspin_interface.ingest import ExtractDocument

    base = json.loads((FIXTURES / "extract-document-lorem.json").read_text())
    entities = [{"entity_id": eid, "entity_type": typ, "name": name, "trusted": True}
                for eid, typ, name in spec["entities"]]
    rels = [{"rel_id": f"r{i}", "subject_id": s, "predicate": p, "object_id": o, "trusted": True}
            for i, (s, p, o) in enumerate(spec["relationships"], start=1)]
    raw = {**{k: base[k] for k in ("schema_version", "provenance_triple", "text")},
           "doc_id": doc_id, "entities": entities, "relationships": rels}
    return ExtractDocument.model_validate(raw).model_dump(mode="json")


def _candidate(row: Dict[str, Any], scale: Optional[Dict[str, str]]) -> Dict[str, Any]:
    from kgspin_interface.master_growth import GrowthRefused, ScoreScale, source_score_ppm

    out = {k: v for k, v in row.items() if k != "grown"}
    out["master_id"] = grown_id(row["grown"]) if "grown" in row else row["master_id"]
    out["entity_type"], out["type_family"] = "GADGET", "PRODUCT"
    out["origin"] = "grown" if "grown" in row else "snapshot"
    if row.get("source_score") is not None:
        try:
            out["source_score_ppm"] = source_score_ppm(row["source_score"], ScoreScale(**scale))
        except GrowthRefused:
            out["source_score_ppm"] = 1_000_000  # a refusal case: the raw score is off the scale
    return out


def growth_input_of(spec: Dict[str, Any], doc_id: str) -> Dict[str, Any]:
    from kgspin_interface.master_growth import candidate_order_key, GrowthCandidate

    names = {eid: (typ, name) for eid, typ, name in spec["entities"]}
    entities = {}
    for eid, s in sorted(spec["sets"].items()):
        typ, name = names.get(eid, ("GADGET", s.get("name", eid)))
        cands = [_candidate(c, spec.get("score_scale")) for c in s["candidates"]]
        ordered = sorted(cands, key=lambda c: candidate_order_key(GrowthCandidate.model_validate(
            {**c, "search_rank": 1})))
        for rank, c in enumerate(ordered, start=1):
            c["search_rank"] = rank
        position = s.get("position", STATE_POSITION)
        row = {"format_version": 2, "doc_id": doc_id, "entity_id": eid, "name": s.get("name", name),
               "entity_type": typ, "type_family": s.get("type_family", FAMILY[typ]),
               "master_before": {"snapshot_id": s.get("snapshot_id", SNAPSHOT_ID),
                                 "growth_log_position": position,
                                 "growth_log_head": STATE_HEAD if position else None},
               "candidates": ordered}
        if spec.get("score_scale"):
            row["score_scale"] = spec["score_scale"]
        if "held" in s:
            h = s["held"]
            row["held"] = {"would_be_id": grown_id(name, FAMILY[typ]), "documents": h["documents"],
                           "genres": h["genres"],
                           "maker_documents": [{"maker_id": m, "documents": n}
                                               for m, n in sorted(h["maker_documents"].items())]}
        entities[eid] = row
    out = {"format": "kgspin-core-growth-input/1", "doc_id": doc_id, "genre": spec["genre"],
           "entities": entities}
    out.update(spec.get("input_extra") or {})
    return out


def wire_files(name: str) -> Dict[str, str]:
    """``{file name: text}`` of the three files the case's program run reads."""
    spec = load_case(name)
    doc_id = f"lorem-growth-{name}"
    files = {"extract.json": _json(extract_of(spec, doc_id)),
             "growth-input.json": _json(growth_input_of(spec, doc_id))}
    if spec["settings"] is not None:
        files["growth-settings.json"] = _json(spec["settings"])
    return files


@contextmanager
def _captured() -> Iterator[Tuple[io.BytesIO, io.BytesIO]]:
    out, err = io.BytesIO(), io.BytesIO()
    old = sys.stdout, sys.stderr
    sys.stdout = io.TextIOWrapper(out, encoding="utf-8", write_through=True)
    sys.stderr = io.TextIOWrapper(err, encoding="utf-8", write_through=True)
    wrappers = sys.stdout, sys.stderr
    try:
        yield out, err
    finally:
        sys.stdout, sys.stderr = old
        for wrapper in wrappers:
            wrapper.detach()


def run_program(argv: List[str]) -> Tuple[int, bytes, bytes]:
    from kgspin_core.binder_program import main

    with _captured() as (out, err):
        try:
            code = main(argv)
        except SystemExit as exc:
            code = int(exc.code or 0)
        sys.stdout.flush()
        sys.stderr.flush()
        values = out.getvalue(), err.getvalue()
    return code, values[0], values[1]


def program_argv(folder: Path, *, with_settings: bool = True) -> List[str]:
    argv = ["--extract-json", str(folder / "extract.json"), "--snapshot", str(SNAPSHOT),
            "--artifact", str(ARTIFACT), "--growth", str(folder / "growth-input.json")]
    if with_settings and (folder / "growth-settings.json").is_file():
        argv += ["--growth-settings", str(folder / "growth-settings.json")]
    for genre in GENRES_OF_RECORD:
        argv += ["--genre-of-record", genre]
    return argv


def recorded_form(code: int, out: bytes, err: bytes) -> Dict[str, Any]:
    """What ``expected.json`` holds: the stdout object with the fingerprint set apart, or the refusal."""
    if code != 0:
        last = json.loads(err.decode().strip().splitlines()[-1])
        return {"exit": code, "error": last["error"]}
    data = json.loads(out)
    data["binder_fingerprint"] = FINGERPRINT_PLACEHOLDER
    return data
