"""The corrector behind ``agentic_correct`` (arm M4).

The corrector shows the model a PRIOR extraction of each chunk (another run's own output, the
A0 extract) beside the numbered chunk text, and reads back ``drop[]`` (each needs a reason) and
``add[]`` (each needs located evidence). The output is a CORRECTION RECORD, never a mutated
extract; nothing here writes to the prior extract or to any store.

The prior extract is opened read-only (``"rb"``). Its sha256 is pinned in a sidecar
``<doc>.a0.sha256`` beside it BEFORE the model is called and recomputed AFTER (plan T3, Eng M3):
a mismatch is a refusal by name, and the runner exits non-zero on it.

Per item, refused by name and counted, never silently kept:

* ``drop_without_reason``: a drop with no non-empty ``reason``;
* ``drop_unknown_edge``: a drop that names no prior relationship shown in that chunk;
* ``add_without_evidence``: an add with no ``evidence`` object carrying a quote and a sentence number;
* ``add_malformed``: an add whose subject, predicate or object is missing.

Offsets and surfaces only: no type name and no vocabulary appears here.
"""
from __future__ import annotations

import bisect
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = ["PRIOR_SOURCE", "PriorRefused", "PriorEdge", "PriorExtract", "read_prior", "sidecar_path",
           "pin_prior", "verify_prior", "prior_edges", "assign_edges", "prior_block", "parse_reply",
           "check_reply", "REFUSAL_CODES"]

#: Run service: the path of the prior extract (the A0 ``<doc>-output.json``) the corrector checks.
PRIOR_SOURCE = "prior_extraction_source"
SIDECAR_SUFFIX = ".a0.sha256"
REFUSAL_CODES = ("drop_without_reason", "drop_unknown_edge", "add_without_evidence", "add_malformed")


class PriorRefused(ValueError):
    """The prior extract cannot be read or has changed; the message names why."""


@dataclass(frozen=True)
class PriorEdge:
    index: int
    subject: str
    predicate: str
    object: str
    span: Optional[Tuple[int, int]]
    sentence: Optional[int]

    def key(self) -> Tuple[str, str, str]:
        return (self.subject.strip().lower(), self.predicate.strip(), self.object.strip().lower())


@dataclass(frozen=True)
class PriorExtract:
    path: str
    sha256: str
    doc: Mapping[str, Any]


def _sha_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def read_prior(path: Path) -> PriorExtract:
    """The prior extract, read through a read-only handle, with the sha256 of its bytes."""
    path = Path(path)
    if not path.is_file():
        raise PriorRefused(f"the prior extract {str(path)!r} is not a file")
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PriorRefused(f"{path.name}: not a JSON extract ({type(exc).__name__})") from exc
    if not isinstance(doc, Mapping) or not isinstance(doc.get("relationships", []), list):
        raise PriorRefused(f"{path.name}: carries no relationships list")
    return PriorExtract(path=str(path), sha256=_sha_bytes(raw), doc=doc)


def sidecar_path(path: Path) -> Path:
    """``<doc>.a0.sha256`` beside the extract (``<doc>-output.json`` or ``<doc>.json``)."""
    path = Path(path)
    name = path.name
    for suffix in ("-output.json", ".json"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return path.with_name(name + SIDECAR_SUFFIX)


def pin_prior(prior: PriorExtract) -> Path:
    """Write the sidecar BEFORE the corrector runs. A sidecar already on disk with another sha is a
    refusal: the extract changed since it was pinned."""
    side = sidecar_path(Path(prior.path))
    if side.is_file():
        pinned = side.read_text(encoding="utf-8").split()[0] if side.read_text(encoding="utf-8").strip() else ""
        if pinned != prior.sha256:
            raise PriorRefused(f"{side.name} pins {pinned[:12] or '?'} but the extract now hashes "
                               f"{prior.sha256[:12]}: the prior extract changed since it was pinned")
        return side
    side.write_text(f"{prior.sha256}  {Path(prior.path).name}\n", encoding="utf-8")
    return side


def verify_prior(prior: PriorExtract) -> Tuple[bool, str]:
    """``(unchanged, sha_now)``: the extract's bytes recomputed AFTER the run, against the sidecar."""
    path = Path(prior.path)
    with open(path, "rb") as fh:
        now = _sha_bytes(fh.read())
    side = sidecar_path(path)
    pinned = side.read_text(encoding="utf-8").split()[0] if side.is_file() else ""
    return (now == prior.sha256 == pinned), now


def _surface(value: Any, span: Any, layout_text: str) -> str:
    if isinstance(value, Mapping):
        return str(value.get("text") or value.get("surface") or "").strip()
    if isinstance(span, (list, tuple)) and len(span) == 2 and layout_text:
        a, b = int(span[0]), int(span[1])
        if 0 <= a < b <= len(layout_text):
            return layout_text[a:b]
    text = str(value or "")
    return text.split(":", 1)[-1] if ":" in text else text


def _edge_span(rel: Mapping[str, Any]) -> Optional[Tuple[int, int]]:
    prov = rel.get("provenance") if isinstance(rel.get("provenance"), Mapping) else {}
    for cand in (rel.get("source_span"), prov.get("source_span")):
        if isinstance(cand, (list, tuple)) and len(cand) == 2:
            return int(cand[0]), int(cand[1])
    off = rel.get("evidence_offsets")
    if isinstance(off, Mapping) and off.get("char_start") is not None and off.get("char_end") is not None:
        return int(off["char_start"]), int(off["char_end"])
    return None


def prior_edges(doc: Mapping[str, Any], layout_text: str, sentence_starts: Sequence[int]) -> List[PriorEdge]:
    """The prior extract's relationships, each with its surfaces, span and sentence number.

    Surfaces: a member object's ``text``; else the text at the edge's ``subject_span`` /
    ``object_span``; else an object id's key. The sentence: the extract's own
    ``provenance.source_sentence``; else the sentence its span starts in; else none (unlocated)."""
    out: List[PriorEdge] = []
    for i, rel in enumerate(doc.get("relationships") or ()):
        if not isinstance(rel, Mapping):
            continue
        span = _edge_span(rel)
        prov = rel.get("provenance") if isinstance(rel.get("provenance"), Mapping) else {}
        sentence = prov.get("source_sentence")
        if sentence is None and span is not None and sentence_starts:
            j = bisect.bisect_right(list(sentence_starts), span[0]) - 1
            sentence = j if j >= 0 else None
        out.append(PriorEdge(index=i, subject=_surface(rel.get("subject"), rel.get("subject_span"), layout_text),
                             predicate=str(rel.get("predicate") or ""),
                             object=_surface(rel.get("object"), rel.get("object_span"), layout_text),
                             span=span, sentence=int(sentence) if sentence is not None else None))
    return out


def assign_edges(edges: Sequence[PriorEdge], windows: Sequence[Tuple[int, int]]) -> List[List[PriorEdge]]:
    """Each edge into exactly ONE window: the first whose [start, end) holds its span's start; an
    unlocated edge (no span, or none holds it) into the first window. ``windows`` are document spans."""
    out: List[List[PriorEdge]] = [[] for _ in windows]
    if not windows:
        return out
    for e in edges:
        at = 0
        if e.span is not None:
            at = next((k for k, (a, b) in enumerate(windows) if a <= e.span[0] < b), 0)
        out[at].append(e)
    return out


def prior_block(edges: Sequence[PriorEdge]) -> str:
    """One JSON object per line; ``(none)`` when the chunk has no prior relationship."""
    if not edges:
        return "(none)"
    return "\n".join(json.dumps({"subject": e.subject, "predicate": e.predicate, "object": e.object,
                                 "sentence_index": e.sentence}, ensure_ascii=False) for e in edges)


def parse_reply(text: str) -> Dict[str, Any]:
    """``{"drop": [...], "add": [...], "parsed": bool}`` from a model reply (one JSON object)."""
    from kgspin_core.execution._agentic_helpers import parse_entities_rels_map
    doc = parse_entities_rels_map(text or "")
    drop, add = doc.get("drop"), doc.get("add")
    return {"drop": drop if isinstance(drop, list) else [], "add": add if isinstance(add, list) else [],
            "parsed": isinstance(drop, list) or isinstance(add, list)}


def _member(value: Any) -> Optional[Dict[str, str]]:
    if isinstance(value, Mapping):
        text = str(value.get("text") or "").strip()
        return {"text": text, "entity_type": str(value.get("entity_type") or "")} if text else None
    if isinstance(value, str) and value.strip():
        return {"text": value.strip(), "entity_type": ""}
    return None


def check_reply(reply: Mapping[str, Any], shown: Sequence[PriorEdge]) -> Dict[str, Any]:
    """The reply's items, kept or refused by name (indices are positions in the reply's lists)."""
    by_key = {e.key(): e for e in shown}
    drops, drops_refused, adds, adds_refused = [], [], [], []
    for i, item in enumerate(reply.get("drop") or ()):
        if not isinstance(item, Mapping) or not str(item.get("reason") or "").strip():
            drops_refused.append({"index": i, "reason": "drop_without_reason", "item": item})
            continue
        key = (str(item.get("subject") or "").strip().lower(), str(item.get("predicate") or "").strip(),
               str(item.get("object") or "").strip().lower())
        edge = by_key.get(key)
        if edge is None:
            drops_refused.append({"index": i, "reason": "drop_unknown_edge", "item": item})
            continue
        drops.append({"index": i, "prior_index": edge.index, "subject": edge.subject, "predicate": edge.predicate,
                      "object": edge.object, "reason": str(item["reason"]).strip()})
    for i, item in enumerate(reply.get("add") or ()):
        subj = _member(item.get("subject")) if isinstance(item, Mapping) else None
        obj = _member(item.get("object")) if isinstance(item, Mapping) else None
        pred = str(item.get("predicate") or "").strip() if isinstance(item, Mapping) else ""
        if subj is None or obj is None or not pred:
            adds_refused.append({"index": i, "reason": "add_malformed", "item": item})
            continue
        ev = item.get("evidence")
        if (not isinstance(ev, Mapping) or not str(ev.get("quote") or "").strip()
                or not isinstance(ev.get("sentence_index"), int) or isinstance(ev.get("sentence_index"), bool)):
            adds_refused.append({"index": i, "reason": "add_without_evidence", "item": item})
            continue
        adds.append({"index": i, "subject": subj, "predicate": pred, "object": obj, "evidence": dict(ev)})
    return {"drops": drops, "drops_refused": drops_refused, "adds": adds, "adds_refused": adds_refused}
