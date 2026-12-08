"""The master-diff detector, core half (R88/R88a).

Input: a per-alias change set between two master snapshots (the interface's
:class:`kgspin_interface.master_diff.MasterDiff`, produced by the adapter's
``masterdata diff``) and a directory of stored extracts (``*-ledger.jsonl`` +
``*-output.json``). Output: for every change, the documents it affects, as the
interface's :class:`~kgspin_interface.master_diff.MasterDiffImpact`, plus core's
REPORT beside it (the contract has no slot for the reason
class, the version-mismatch list or the ``assumed_from`` marking, so they live
in the report and nowhere in the impact).

THE JOIN (R88a). A document is in scope for a change from snapshot A only when
its ledger header's ``master_version`` is A. Its identity evidence is then read
from that same document's ledger. A document extracted under another snapshot is
``version_mismatch``; one whose header names none (an extract from before master versions) is
``master_version_unrecorded``. Both are LISTED, never silently included or
dropped. ``assume_from=<id>`` resolves the unrecorded ones as extracted under
``<id>`` (said per document, ``assumed_from``), the NER detector's ``--assume-old``
precedent.

WHAT THE LEDGER CARRIES, AND WHAT IS READ. Nothing is added to any event (R88a).
* ``_record: "markers"``: per object, every ``master_data`` marker
  (``derivation.detail.record`` = the master id it snapped to) and every
  ``embedded_master`` marker (``detail.alias`` + ``detail.master_id``). The object
  key (``<ns>:<key>``) is the engine's normalized surface.
* ``embedded_master`` events: the claim events carry ``alias`` + ``master_id``; the
  per-document TRIGGER summary (``reason_code: embedded_master_summary``) lists the
  refused heads (``refused[]``: ``alias``, ``master_id``, ``reason_code``). The
  FORMATION summary (``embedded_master_formation_summary``) writes ``refused`` as a
  count; it names no head and is read as such.
* ``master_stoplist`` events: each suppressed hit (``suppressed_hits[]``: ``alias``,
  ``master_id``, ``site``).
Per-object ``master_data_match`` events carry only ``object_id`` (the surface is
prose), so the detector reads the MARKERS, not the prose.

REASON CLASSES (per document, per change; the strongest wins):
* ``evidence`` — a recorded master read used this (alias, master) pair: a marker
  on the object keyed at that alias naming the master, an ``embedded_master``
  claim or refusal, or a ``master_stoplist`` hit;
* ``candidate_present`` — an entity candidate keyed at the alias exists with no
  master evidence for the change (what an added alias or a removed stoplist
  entry can change; and a site that leaves no trace, plan risk R3);
* ``text_occurrence`` — ``narrow`` only, for the additive kinds: the normalized
  alias occurs in the stored document text, word-bounded, with no candidate (a
  coarse superset; no model).

ACTION (ADR §6.5): ``re_resolve`` when every change reaching the document has a
candidate in its ledger (evidence or candidate_present: only the master's
resolution of an existing candidate moves); ``re_extract`` when one reaches it
by text occurrence alone (no candidate exists to re-resolve). Either may be
served by replay from the first master step (§5 erratum, R67): core's mechanism,
not a contract value.

Read-only, no model, no engine run, stdlib + the interface. Streams one ledger
at a time: nothing of a document is held once its index is built. No alias,
master id or word of any domain lives here.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Set, Tuple

__all__ = [
    "EVIDENCE", "CANDIDATE_PRESENT", "TEXT_OCCURRENCE", "VERSION_MISMATCH",
    "MASTER_VERSION_UNRECORDED", "ASSUMED_FROM", "REASON_CLASSES", "REPORT_SCHEMA",
    "MasterDiffInputError", "DocumentIndex", "MasterDiffResult", "index_ledger",
    "iter_ledgers", "classify", "affected_documents", "load_diff",
]

EVIDENCE = "evidence"
CANDIDATE_PRESENT = "candidate_present"
TEXT_OCCURRENCE = "text_occurrence"
VERSION_MISMATCH = "version_mismatch"
MASTER_VERSION_UNRECORDED = "master_version_unrecorded"
ASSUMED_FROM = "assumed_from"
#: every class the report counts, in the order it prints them
REASON_CLASSES = (EVIDENCE, CANDIDATE_PRESENT, TEXT_OCCURRENCE, VERSION_MISMATCH,
                  MASTER_VERSION_UNRECORDED, ASSUMED_FROM)
_RANK = {EVIDENCE: 0, CANDIDATE_PRESENT: 1, TEXT_OCCURRENCE: 2}
REPORT_SCHEMA = "kgspin-core.master-diff-report/1"

#: change kinds whose new state can make an alias answer where it did not
_ADDITIVE = frozenset({"alias_added", "alias_unstoplisted", "alias_kind_changed"})
#: the marker families that record a master read
_MASTER_DATA = "master_data"
_EMBEDDED = "embedded_master"
_STOPLIST = "master_stoplist"
#: the one embedded_master event that LISTS refused heads
_EMBEDDED_TRIGGER_SUMMARY = "embedded_master_summary"
_LEDGER_SUFFIX = "-ledger.jsonl"


class MasterDiffInputError(ValueError):
    """An input the detector will not read: an unreadable file, a diff that is not the
    interface's contract, a ledger that drifts from the contract this reader is built for,
    or a narrowing pass past its declared ceiling. The CLI exits 2 on it."""


@dataclass
class DocumentIndex:
    """What one ledger says about master reads — small, built by streaming."""

    doc: str
    stem: str
    master_version: Optional[str]
    #: object key -> the master ids its master_data / embedded_master markers name
    snaps: Dict[str, Set[str]] = field(default_factory=dict)
    #: (normalized alias, master id) pairs an embedded_master claim/refusal read
    embedded: Set[Tuple[str, str]] = field(default_factory=set)
    #: (normalized alias, master id or "") pairs a master_stoplist event suppressed
    stoplisted: Set[Tuple[str, str]] = field(default_factory=set)
    #: every object key with an entity candidate
    candidates: Set[str] = field(default_factory=set)
    #: object keys whose key is NOT its own normalization (plan risk R4), reported
    key_exceptions: List[str] = field(default_factory=list)
    elapsed_s: Optional[float] = None
    ledger: str = ""


@dataclass
class MasterDiffResult:
    """The interface's impact, and core's report beside it."""

    impact: Any
    report: Dict[str, Any]
    #: stems to replay, in doc order (``master-diff.replay.txt``)
    replay: List[str]

    def to_json(self) -> Dict[str, Any]:
        return {"impact": self.impact.model_dump(mode="json"), "report": self.report}


def _engine_normalize() -> Callable[[str], str]:
    # the engine's identity rule, imported (never re-implemented): the object key IS it
    from kgspin_core.flow.spine_bindings import _normalize
    return _normalize


def _object_key(object_id: str) -> str:
    return object_id.split(":", 1)[1] if ":" in object_id else object_id


def _get(ev: Mapping[str, Any], key: str) -> Any:
    inputs = ev.get("inputs") or {}
    return inputs.get(key, ev.get(key)) if isinstance(inputs, Mapping) else ev.get(key)


def iter_ledgers(directory: Any) -> Iterator[Path]:
    d = Path(directory)
    if not d.is_dir():
        raise MasterDiffInputError(f"--extracts {d}: not a directory")
    yield from sorted(d.glob(f"*{_LEDGER_SUFFIX}"))


def index_ledger(path: Path, normalize: Callable[[str], str], *,
                 reader: Any = None) -> DocumentIndex:
    """Stream one ledger into its :class:`DocumentIndex`; refuses contract drift."""
    from kgspin_core.provenance.ledger_contract import LedgerContractDrift, LedgerReader
    reader = reader or LedgerReader()
    stem = path.name[: -len(_LEDGER_SUFFIX)]
    idx: Optional[DocumentIndex] = None
    try:
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh):
                if not line.strip():
                    continue
                rec = json.loads(line)
                kind = rec.get("_record")
                if idx is None:
                    reader.header(rec)
                    mv = rec.get("master_version")
                    idx = DocumentIndex(doc=str(rec.get("doc") or stem), stem=stem,
                                        master_version=str(mv) if mv else None,
                                        ledger=str(path))
                    continue
                if kind == "markers":
                    key = _object_key(str(rec.get("object_id") or ""))
                    idx.candidates.add(key)
                    if normalize(key) != key and key not in idx.key_exceptions:
                        idx.key_exceptions.append(key)
                    for mk in rec.get("markers") or ():
                        der = mk.get("derivation") or {}
                        detail = der.get("detail") or {}
                        if mk.get("family") == _MASTER_DATA and detail.get("record") is not None:
                            idx.snaps.setdefault(key, set()).add(str(detail["record"]))
                        elif mk.get("family") == _EMBEDDED and detail.get("master_id") is not None:
                            idx.snaps.setdefault(key, set()).add(str(detail["master_id"]))
                            if detail.get("alias"):
                                idx.embedded.add((normalize(str(detail["alias"])),
                                                  str(detail["master_id"])))
                elif kind == "verdict":
                    idx.candidates.add(_object_key(str(rec.get("object_id") or "")))
                elif kind == "event":
                    reader.event(rec)
                    mech = rec.get("mechanism")
                    if mech == _EMBEDDED:
                        alias, mid = _get(rec, "alias"), _get(rec, "master_id")
                        if alias and mid:
                            idx.embedded.add((normalize(str(alias)), str(mid)))
                        # The refused HEADS are listed only by the trigger summary
                        # (`embedded_master_summary`: refused = [{alias, master_id, ...}]); the
                        # formation summary (`embedded_master_formation_summary`) writes
                        # `refused` as a COUNT, which names no head and is not iterated
                        refused = _get(rec, "refused")
                        if (_get(rec, "reason_code") == _EMBEDDED_TRIGGER_SUMMARY
                                and isinstance(refused, (list, tuple))):
                            for r in refused:
                                if isinstance(r, Mapping) and r.get("alias") and r.get("master_id"):
                                    idx.embedded.add((normalize(str(r["alias"])),
                                                      str(r["master_id"])))
                    elif mech == _STOPLIST:
                        for h in _get(rec, "suppressed_hits") or ():
                            if isinstance(h, Mapping) and h.get("alias"):
                                idx.stoplisted.add((normalize(str(h["alias"])),
                                                    str(h.get("master_id") or "")))
    except LedgerContractDrift as exc:
        raise MasterDiffInputError(f"{path}: ledger contract drift: {exc}") from None
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise MasterDiffInputError(f"{path}: unreadable ledger ({exc})") from None
    if idx is None:
        raise MasterDiffInputError(f"{path}: empty ledger (no header)")
    out_json = path.with_name(f"{stem}-output.json")
    if out_json.is_file():
        try:
            el = json.loads(out_json.read_text(encoding="utf-8")).get("elapsed_s")
            idx.elapsed_s = float(el) if el is not None else None
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            idx.elapsed_s = None
    return idx


def _occurs(alias_key: str, text_key: str) -> bool:
    return re.search(r"(?<!\w)" + re.escape(alias_key) + r"(?!\w)", text_key) is not None


def classify(change: Any, idx: DocumentIndex, normalize: Callable[[str], str], *,
             text: Optional[str] = None) -> Optional[str]:
    """The reason ``change`` reaches the document of ``idx``, or None (module doc)."""
    alias = normalize(str(change.surface))
    mid = str(change.master_id) if change.master_id is not None else None
    snapped = idx.snaps.get(alias) or set()
    if (snapped if mid is None else mid in snapped):
        return EVIDENCE
    if any(a == alias and (mid is None or m == mid) for a, m in idx.embedded):
        return EVIDENCE
    if any(a == alias and (mid is None or not m or m == mid) for a, m in idx.stoplisted):
        return EVIDENCE
    if alias in idx.candidates:
        return CANDIDATE_PRESENT
    if text is not None and change.change in _ADDITIVE and alias and _occurs(alias, normalize(text)):
        return TEXT_OCCURRENCE
    return None


def load_diff(path: Any) -> Any:
    """The interface's :class:`MasterDiff` from ``path``; refuses anything else."""
    from kgspin_interface.master_diff import MasterDiff
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise MasterDiffInputError(f"--diff {path}: cannot be read ({exc})") from None
    try:
        return MasterDiff.model_validate_json(raw)
    except Exception as exc:  # pydantic ValidationError, UnknownFormatVersion
        raise MasterDiffInputError(f"--diff {path}: not the interface's MasterDiff "
                                   f"(contract drift or a malformed diff): {exc}") from None


def affected_documents(changes: Any, extracts: Any, *, assume_from: Optional[str] = None,
                       narrow: Optional[Mapping[str, Any]] = None,
                       normalize: Optional[Callable[[str], str]] = None) -> MasterDiffResult:
    """The published seam (module doc). ``changes``: a ``MasterDiff`` (or a path to one);
    ``extracts``: a directory of stored extracts, or an iterable of ledger paths;
    ``narrow``: ``{"text_root": DIR, "max_documents": N}`` turns on ``text_occurrence``
    (a text is ``<text_root>/<stem>.txt``); refused past ``max_documents`` in scope."""
    from kgspin_interface.master_diff import AffectedDocument, MasterDiffImpact

    diff = changes if hasattr(changes, "diff_id") else load_diff(changes)
    norm = normalize or _engine_normalize()
    paths = list(iter_ledgers(extracts)) if not isinstance(extracts, (list, tuple)) else \
        [Path(p) for p in extracts]
    text_root = Path(narrow["text_root"]) if narrow else None
    ceiling = int((narrow or {}).get("max_documents", 500))
    by_change: Dict[str, Dict[str, Any]] = {
        c.change_id: {"change": c.change, "surface": c.surface, "master_id": c.master_id,
                      "documents": {}, "count": 0} for c in diff.changes}
    documents: List[Any] = []
    report_docs: List[Dict[str, Any]] = []
    mismatch: List[Dict[str, Any]] = []
    unrecorded: List[str] = []
    assumed: List[str] = []
    key_exceptions: Dict[str, List[str]] = {}
    replay: List[str] = []
    slot_s = 0.0
    no_elapsed = 0
    in_scope = 0
    scanned = 0
    for path in paths:
        idx = index_ledger(path, norm)
        scanned += 1
        if idx.key_exceptions:
            key_exceptions[idx.doc] = list(idx.key_exceptions)
        extracted_with = idx.master_version
        was_assumed = False
        if extracted_with is None:
            if assume_from is None:
                unrecorded.append(idx.doc)
                continue
            extracted_with, was_assumed = str(assume_from), True
        if extracted_with != diff.from_snapshot:
            mismatch.append({"doc_id": idx.doc, "extracted_with": extracted_with,
                             **({ASSUMED_FROM: True} if was_assumed else {})})
            continue
        in_scope += 1
        text = None
        if text_root is not None:
            if in_scope > ceiling:
                raise MasterDiffInputError(
                    f"--narrow: more than the declared ceiling of {ceiling} document(s) in scope; "
                    f"narrowing reads every in-scope text, so it refuses rather than scan a corpus")
            tp = text_root / f"{idx.stem}.txt"
            text = tp.read_text(encoding="utf-8") if tp.is_file() else None
        reasons: Dict[str, str] = {}
        for c in diff.changes:
            why = classify(c, idx, norm, text=text)
            if why is not None:
                reasons[c.change_id] = why
        if not reasons:
            continue
        action = "re_extract" if TEXT_OCCURRENCE in reasons.values() else "re_resolve"
        documents.append(AffectedDocument(doc_id=idx.doc, extracted_with=extracted_with,
                                          change_ids=tuple(sorted(reasons)), action=action))
        best = min(reasons.values(), key=lambda r: _RANK[r])
        report_docs.append({"doc_id": idx.doc, "stem": idx.stem, "class": best, "action": action,
                            "changes": {cid: reasons[cid] for cid in sorted(reasons)},
                            **({ASSUMED_FROM: str(assume_from)} if was_assumed else {}),
                            "evidence_pointer": idx.ledger})
        if was_assumed:
            assumed.append(idx.doc)
        for cid, why in reasons.items():
            by_change[cid]["documents"][idx.doc] = why
            by_change[cid]["count"] += 1
        replay.append(idx.stem)
        if idx.elapsed_s is None:
            no_elapsed += 1
        else:
            slot_s += idx.elapsed_s
    impact = MasterDiffImpact(diff_id=diff.diff_id, documents=tuple(documents),
                              documents_without_master_version=tuple(sorted(set(unrecorded))),
                              documents_scanned=scanned)
    by_class = {k: 0 for k in REASON_CLASSES}
    for d in report_docs:
        by_class[d["class"]] += 1
    by_class[VERSION_MISMATCH] = len(mismatch)
    by_class[MASTER_VERSION_UNRECORDED] = len(unrecorded)
    by_class[ASSUMED_FROM] = len(assumed)
    by_kind: Dict[str, int] = {}
    for c in diff.changes:
        by_kind[c.change] = by_kind.get(c.change, 0) + by_change[c.change_id]["count"]
    report = {
        "schema": REPORT_SCHEMA,
        "diff_id": diff.diff_id, "from_snapshot": diff.from_snapshot,
        "to_snapshot": diff.to_snapshot, "domain": diff.domain,
        "join": "ledger header master_version == diff.from_snapshot (R88a)",
        "documents": sorted(report_docs, key=lambda d: d["doc_id"]),
        "changes": {cid: {**v, "documents": dict(sorted(v["documents"].items()))}
                    for cid, v in sorted(by_change.items())},
        VERSION_MISMATCH: sorted(mismatch, key=lambda d: d["doc_id"]),
        MASTER_VERSION_UNRECORDED: sorted(set(unrecorded)),
        ASSUMED_FROM: {"id": assume_from, "documents": sorted(assumed)} if assume_from else None,
        "narrow": ({"text_root": str(text_root), "max_documents": ceiling} if narrow else None),
        "object_key_exceptions": key_exceptions,
        "totals": {
            "documents_scanned": scanned, "documents_in_scope": in_scope,
            "affected_documents": len(documents),
            "by_class": by_class, "by_change_kind": dict(sorted(by_kind.items())),
            "by_action": {a: sum(1 for d in documents if d.action == a)
                          for a in ("re_resolve", "re_extract")},
        },
        "cost": {"replay_documents": len(replay),
                 "replay_slot_s_from_extracts": round(slot_s, 2),
                 "documents_without_elapsed_s": no_elapsed,
                 "per_change": {cid: v["count"] for cid, v in sorted(by_change.items())}},
    }
    return MasterDiffResult(impact=impact, report=report, replay=replay)
