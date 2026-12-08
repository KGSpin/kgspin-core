"""ORACLE TYPING at the pre-typing boundary.

Design: score each leg of the stool
with the other legs held at oracle values. A relation lever can only be judged
on a credited edge, a credited edge needs typed endpoints, and on tech the
deterministic typing produced none — so the relation rounds deadlocked behind
typing. ``resume_from_state(..., oracle_typing=...)`` re-enters a run at the
``pretyping`` boundary with the entity verdicts SUPPLIED (from gold, or from an
agentic extraction) instead of re-executing typing for them; everything after
typing (seating, formation, sieve, admission) runs unchanged under the bundle
handed in.

THE FILE (schema :data:`ORACLE_TYPING_SCHEMA` :data:`ORACLE_TYPING_VERSION`)::

    {"schema": "kgspin.oracle_typing", "version": "1.0.0",
     "source": "<free text: gold-of-record sha, agentic run id, ...>",   # optional
     "unlisted": "deterministic" | "abstain",                          # optional
     "documents": {
        "<doc id>": [{"surface": "Geant4", "type": "COMMERCIAL_OFFERING",
                      "aliases": ["Geant4-MT"]},
                     {"span": [120, 128], "type": "COMPANY"}],
        "<doc id>": {"doc_digest": "<sha of the text>", "entities": [...]}}}

* the doc id is the export's ``identity.doc.doc`` (the runner's ``--doc``);
  a document the file does not name falls back to normal typing — recorded,
  never refused (MUST-FAIL (b): the oracle never touches another document);
* ``doc_digest``, when given, must equal the export's ``identity.doc.doc_digest``
  or the resume is REFUSED by name (an oracle written for other text);
* every ``type`` must be a type of the bundle's ontology or the resume is
  REFUSED by name;
* ``unlisted`` says what happens to a candidate no oracle entity names:
  ``deterministic`` (default) types it as the run would; ``abstain`` holds it
  UNKNOWN, so the oracle IS the document's whole typing.

THE RULE. An oracle entity's written forms are its surface (or, span-only, the
text at its span) and its aliases, compared under the one mention tokenizer
(``_mention_projection.form_key``). Then:

* every CANDIDATE whose surface (or an alias it carries) is one of those forms,
  or that holds the entity's given span, is TYPED with the oracle's type;
* an entity no candidate carries is BORN as a candidate at every word-bounded
  occurrence of its forms inside a sentence the detectors scan, except an
  occurrence inside (or partly over) another candidate's mention — a recorded
  span, or any written occurrence of that candidate's forms (the nested
  name rule; a known name is its mention wherever it is written) — and
  except one overlapping an occurrence already born; one candidate per
  (normalized surface, section),
  the identity rule ``detect_entities`` uses;
* an entity found nowhere emits ``oracle_entity_unplaced`` and nothing else.

An oracle verdict is ``Verdict(typed, <T>, reason="oracle_typing",
locked=True)`` with a one-type distribution of mass 1.0, and the candidate
carries ``typed_by: oracle``. ``observe_type`` and ``re_observe`` skip it (no
pooling, no quorum, no seat prior settles it); a LOCKED verdict is also what
every seat reads (``_seat_verdict``: declared identity outranks a re-read). NO
MARKER is cast: the oracle is not a detector and casts no vote. Mention
projection then places a typed matched candidate wherever its surface
is written, exactly as it places a deterministically typed one.

Statistical note: a gain measured under oracle typing is an UPPER BOUND
on what the relation lever delivers with deterministic typing, not an estimate
of it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.algebra.ledger import event
from kgspin_core.algebra.markers import MarkerArray
from kgspin_core.algebra.objects import TypedObject
from kgspin_core.algebra.observation import STATE_TYPED, STATE_UNKNOWN, Verdict
from kgspin_core.execution._anchor_bind import UNIT_MASKED

# ``ORACLE`` / ``DETERMINISTIC`` (the two ``typed_by`` values) are module
# constants, not exported names: a bare one-word string in ``__all__`` reads as
# a vocabulary entry to the domain-gazetteer lint.
__all__ = [
    "ORACLE_TYPING_SCHEMA", "ORACLE_TYPING_VERSION", "TYPED_BY",
    "ORACLE_REASON", "UNLISTED_REASON", "ORACLE_TYPING_MECHANISM", "ORACLE_UNPLACED_MECHANISM",
    "UNLISTED_MODES", "OracleTyping", "OracleTypingError", "load_oracle_typing", "held",
    "apply_oracle_typing",
]

ORACLE_TYPING_SCHEMA = "kgspin.oracle_typing"
ORACLE_TYPING_VERSION = "1.0.0"
#: the candidate attribute naming who typed it, and its two values
TYPED_BY = "typed_by"
ORACLE = "oracle"
DETERMINISTIC = "deterministic"
#: the verdict reasons an oracle sets
ORACLE_REASON = "oracle_typing"
UNLISTED_REASON = "oracle_unlisted"
#: the mechanisms an oracle resume emits (``capabilities/mechanisms.py``)
ORACLE_TYPING_MECHANISM = "oracle_typing"
ORACLE_UNPLACED_MECHANISM = "oracle_entity_unplaced"
UNLISTED_MODES = (DETERMINISTIC, "abstain")
#: the step name the resume-time events are recorded under (no flow step runs it)
_STEP = "resume_from_state"


class OracleTypingError(RuntimeError):
    """An oracle file that cannot be applied faithfully: refused, by name."""


@dataclass(frozen=True)
class OracleTyping:
    """A loaded, validated oracle file."""

    documents: Mapping[str, Mapping[str, Any]]   # doc id -> {"doc_digest", "entities"}
    unlisted: str
    source: Optional[str]
    sha256: str
    path: Optional[str]

    def header(self) -> Dict[str, Any]:
        return {"schema": ORACLE_TYPING_SCHEMA, "version": ORACLE_TYPING_VERSION,
                "sha256": self.sha256, "path": self.path, "source": self.source,
                "unlisted": self.unlisted, "documents": len(self.documents)}


def held(obj: Any) -> bool:
    """Is this candidate's verdict held by an oracle (typing steps skip it)?"""
    return (getattr(obj, "attributes", None) or {}).get(TYPED_BY) == ORACLE


# ------------------------------------------------------------------ the file

def _entity(doc_id: str, i: int, raw: Any) -> Dict[str, Any]:
    where = f"oracle document {doc_id!r} entity #{i}"
    if not isinstance(raw, Mapping):
        raise OracleTypingError(f"{where} is not an object")
    unknown = set(raw) - {"surface", "span", "type", "aliases"}
    if unknown:
        raise OracleTypingError(f"{where} carries unknown key(s) {sorted(unknown)}")
    type_name = raw.get("type")
    if not isinstance(type_name, str) or not type_name:
        raise OracleTypingError(f"{where} has no type")
    surface = raw.get("surface")
    span = raw.get("span")
    if surface is None and span is None:
        raise OracleTypingError(f"{where} names neither a surface nor a span")
    if surface is not None and (not isinstance(surface, str) or not surface.strip()):
        raise OracleTypingError(f"{where}: surface must be a non-empty string")
    if span is not None:
        if (not isinstance(span, (list, tuple)) or len(span) != 2
                or not all(isinstance(x, int) and not isinstance(x, bool) for x in span)
                or not 0 <= span[0] < span[1]):
            raise OracleTypingError(f"{where}: span must be [start, end] with 0 <= start < end")
        span = (int(span[0]), int(span[1]))
    aliases = raw.get("aliases") or []
    if not isinstance(aliases, list) or not all(isinstance(a, str) and a.strip() for a in aliases):
        raise OracleTypingError(f"{where}: aliases must be a list of non-empty strings")
    return {"surface": surface, "span": span, "type": type_name, "aliases": list(aliases)}


def load_oracle_typing(src: Any) -> OracleTyping:
    """Read and validate an oracle file (a path, or the parsed mapping).

    The ``sha256`` stamped into the ledger is over the CANONICAL JSON (sorted
    keys, no whitespace), so the same verdicts carry the same sha however the
    file was formatted."""
    path = None
    if isinstance(src, (str, Path)):
        path = str(src)
        try:
            data = json.loads(Path(src).read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise OracleTypingError(f"oracle typing file {path!r} is unreadable: {exc}") from None
    else:
        data = src
    if not isinstance(data, Mapping):
        raise OracleTypingError("an oracle typing file is a JSON object")
    if data.get("schema") != ORACLE_TYPING_SCHEMA:
        raise OracleTypingError(
            f"not an oracle typing file: schema {data.get('schema')!r} (expected "
            f"{ORACLE_TYPING_SCHEMA!r})")
    version = str(data.get("version", ""))
    if version.split(".")[0] != ORACLE_TYPING_VERSION.split(".")[0]:
        raise OracleTypingError(
            f"oracle typing version {version!r} is not readable by {ORACLE_TYPING_VERSION!r} "
            f"(major version differs)")
    unlisted = data.get("unlisted", DETERMINISTIC)
    if unlisted not in UNLISTED_MODES:
        raise OracleTypingError(f"oracle 'unlisted' must be one of {list(UNLISTED_MODES)}, "
                                f"got {unlisted!r}")
    raw_docs = data.get("documents")
    if not isinstance(raw_docs, Mapping) or not raw_docs:
        raise OracleTypingError("an oracle typing file names at least one document under 'documents'")
    documents: Dict[str, Dict[str, Any]] = {}
    for doc_id, body in raw_docs.items():
        if not isinstance(doc_id, str) or not doc_id:
            raise OracleTypingError(f"oracle document id {doc_id!r} is not a non-empty string")
        digest = None
        if isinstance(body, Mapping):
            digest = body.get("doc_digest")
            entities = body.get("entities")
        else:
            entities = body
        if not isinstance(entities, list):
            raise OracleTypingError(f"oracle document {doc_id!r}: entities must be a list")
        documents[doc_id] = {"doc_digest": digest,
                             "entities": [_entity(doc_id, i, e) for i, e in enumerate(entities)]}
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return OracleTyping(documents=documents, unlisted=unlisted,
                        source=data.get("source"), path=path,
                        sha256=hashlib.sha256(canonical.encode("utf-8")).hexdigest())


# ------------------------------------------------------------------ applying it

def _oracle_verdict(type_name: str) -> Verdict:
    return Verdict(state=STATE_TYPED, type_name=type_name, reason=ORACLE_REASON,
                   dominance=None, dominance_test="none", active_families=(ORACLE,),
                   distribution=((type_name, 1.0),), universe=((type_name, 1.0),),
                   locked=True)


def _unlisted_verdict() -> Verdict:
    return Verdict(state=STATE_UNKNOWN, type_name="", reason=UNLISTED_REASON,
                   dominance=None, dominance_test="none", active_families=(),
                   distribution=(), universe=(), locked=True)


def _spans_of(obj: TypedObject) -> List[Tuple[int, int]]:
    out = [tuple(s) for s in (obj.attributes.get("all_spans") or ()) if s]
    span = obj.attributes.get("span")
    if span:
        out.append(tuple(span))
    return [(int(a), int(b)) for a, b in out]


class _Occurrences:
    """Word-bounded occurrences of a written form under the mention tokenizer,
    indexed by first token so a document of 10^5 tokens answers each form fast."""

    def __init__(self, text: str) -> None:
        from kgspin_core.execution._mention_projection import tokens
        self.toks = tokens(text)
        self.norms = [t[2] for t in self.toks]
        self.first: Dict[str, List[int]] = {}
        for i, norm in enumerate(self.norms):
            self.first.setdefault(norm, []).append(i)

    def of(self, key: Tuple[str, ...]) -> List[Tuple[int, int]]:
        if not key:
            return []
        n = len(key)
        return [(self.toks[i][0], self.toks[i + n - 1][1]) for i in self.first.get(key[0], ())
                if tuple(self.norms[i:i + n]) == key]


def _overlaps(a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def _find_document(oracle: OracleTyping, doc_ident: Mapping[str, Any]) -> Optional[str]:
    doc_id = str(doc_ident.get("doc") or "")
    if doc_id in oracle.documents:
        return doc_id
    folded = [k for k in oracle.documents if k.casefold() == doc_id.casefold()]
    return folded[0] if doc_id and len(folded) == 1 else None


def apply_oracle_typing(state: Any, oracle: OracleTyping, *, doc_identity: Mapping[str, Any],
                        type_names: Sequence[str]) -> Dict[str, Any]:
    """Apply the oracle to a rehydrated PRE-TYPING state, in place.

    Returns the ledger header block: ``typing_source`` (``oracle`` when this
    document is in the file, else ``deterministic``) and the counts."""
    from kgspin_core.execution import _mention_projection as MP
    from kgspin_core.flow.spine_bindings import _normalize

    header: Dict[str, Any] = {"oracle_typing": oracle.header()}
    key = _find_document(oracle, doc_identity)
    if key is None:
        state.emit(event(_STEP, ORACLE_TYPING_MECHANISM, "no_op",
                         f"document {doc_identity.get('doc')!r} is not in the oracle file "
                         f"({len(oracle.documents)} document(s)); typing runs deterministically",
                         reason_code="document_not_in_oracle", oracle_sha256=oracle.sha256))
        return {**header, "typing_source": DETERMINISTIC}
    entry = oracle.documents[key]
    if entry["doc_digest"] and entry["doc_digest"] != doc_identity.get("doc_digest"):
        raise OracleTypingError(
            f"refusing the oracle for document {key!r}: it was written for text "
            f"{entry['doc_digest']!r} and the state's document is "
            f"{doc_identity.get('doc_digest')!r}")
    known = set(type_names)
    bad = sorted({e["type"] for e in entry["entities"] if e["type"] not in known})
    if bad:
        raise OracleTypingError(
            f"refusing the oracle for document {key!r}: type(s) {bad} are not in the bundle's "
            f"ontology ({len(known)} types)")

    layout = state.one("layout_document") if state.has("layout_document") else None
    text = str((layout or {}).get("text") or "")
    # A sentence a unit MASKED is outside the unit -- no birth there
    sentences = [s for s in ((layout or {}).get("sentences") or ())
                 if not s.get("before_start_signal") and not s.get(UNIT_MASKED)]
    starts = [int(s["start"]) for s in sentences]
    occurrences = _Occurrences(text)
    candidates: List[TypedObject] = list(state.get("entity_candidate"))
    by_form: Dict[Tuple[str, ...], List[TypedObject]] = {}
    by_span: Dict[Tuple[int, int], List[TypedObject]] = {}
    # a candidate's mentions: its recorded spans AND every written occurrence
    # of its forms (any known name is reachable wherever written)
    mentions: set = set()
    for obj in candidates:
        for form in [obj.attributes.get("surface") or ""] + list(obj.attributes.get("aliases") or ()):
            key_ = MP.form_key(str(form))
            by_form.setdefault(key_, []).append(obj)
            mentions.update(occurrences.of(key_))
        for sp in _spans_of(obj):
            by_span.setdefault(sp, []).append(obj)
            mentions.add(sp)
    recorded = sorted(mentions)

    claimed: Dict[str, str] = {}          # object_id -> type
    placed_born: List[Tuple[int, int]] = []
    born: List[TypedObject] = []
    counts = {"entities": len(entry["entities"]), "matched_entities": 0, "born_entities": 0,
              "unplaced_entities": 0, "candidates_typed": 0, "candidates_born": 0,
              "conflicts": 0, "nested_skipped": 0}
    for i, ent in enumerate(entry["entities"]):
        span = ent["span"]
        if span is not None and span[1] > len(text):
            raise OracleTypingError(
                f"refusing the oracle for document {key!r}: entity #{i} span {list(span)} lies "
                f"outside the document text ({len(text)} chars)")
        surface = ent["surface"] if ent["surface"] is not None else text[span[0]:span[1]]
        label = f"#{i}:{surface}"
        forms = []
        for f in [surface] + ent["aliases"]:
            k = MP.form_key(f)
            if k and k not in forms:
                forms.append(k)
        matched: List[TypedObject] = []
        for k in forms:
            matched.extend(o for o in by_form.get(k, ()) if o not in matched)
        if span is not None:
            matched.extend(o for o in by_span.get(span, ()) if o not in matched)
        if matched:
            counts["matched_entities"] += 1
            for obj in matched:
                prior = claimed.get(obj.object_id)
                if prior is not None and prior != ent["type"]:
                    counts["conflicts"] += 1
                    state.emit(event(_STEP, ORACLE_TYPING_MECHANISM, "refused",
                                     f"{obj.attributes.get('surface')!r} is already oracle-typed "
                                     f"{prior}; oracle entity {label!r} ({ent['type']}) does not "
                                     f"retype it (first claim in file order wins)",
                                     object_id=obj.object_id, reason_code="conflicting_oracle_type",
                                     held_type=prior, refused_type=ent["type"]))
                    continue
                if prior is None:
                    claimed[obj.object_id] = ent["type"]
                    counts["candidates_typed"] += 1
                    obj.verdict = _oracle_verdict(ent["type"])
                    obj.attributes = dict(obj.attributes, **{TYPED_BY: ORACLE, "oracle_entity": label})
            continue
        # BIRTH: every word-bounded occurrence in a scanned sentence, outside
        # every recorded mention and every occurrence already born
        occ: List[Tuple[int, int]] = []
        wanted = ([span] if span is not None else []) + [o for k in forms for o in occurrences.of(k)]
        for sp in wanted:
            if sp in occ:
                continue
            if any(_overlaps(sp, r) for r in recorded) or any(_overlaps(sp, r) for r in placed_born):
                counts["nested_skipped"] += 1
                continue
            sent = MP.sentence_of(starts, sentences, sp[0]) if starts else None
            if sent is None:
                continue
            occ.append(sp)
        if not occ:
            counts["unplaced_entities"] += 1
            state.emit(event(_STEP, ORACLE_UNPLACED_MECHANISM, "refused",
                             f"oracle entity {label!r} ({ent['type']}): no candidate carries "
                             f"its forms and none is written, un-nested, in a scanned sentence",
                             reason_code="not_found_in_text", oracle_entity=label,
                             surface=surface, type_name=ent["type"]))
            continue
        counts["born_entities"] += 1
        groups: Dict[Tuple[str, str], List[Tuple[int, int]]] = {}
        for sp in sorted(occ):
            sent = MP.sentence_of(starts, sentences, sp[0])
            groups.setdefault((_normalize(surface), str(sent.get("section_id") or "default")),
                              []).append(sp)
        for (norm, section), spans in groups.items():
            oid = f"{section}:{norm}"
            if oid in state.objects:
                # same identity as a candidate the forms did not reach: type it
                obj = state.objects[oid]
                if oid not in claimed:
                    claimed[oid] = ent["type"]
                    counts["candidates_typed"] += 1
                    obj.verdict = _oracle_verdict(ent["type"])
                    obj.attributes = dict(obj.attributes, **{TYPED_BY: ORACLE, "oracle_entity": label})
                continue
            obj = TypedObject(object_id=oid, markers=MarkerArray(), attributes={
                "surface": surface, "span": spans[0], "section_id": section,
                "mentions": len(spans), "all_spans": list(spans),
                TYPED_BY: ORACLE, "oracle_entity": label, "oracle_born": True})
            obj.verdict = _oracle_verdict(ent["type"])
            state.register(obj)
            born.append(obj)
            claimed[oid] = ent["type"]
            placed_born.extend(spans)
            counts["candidates_born"] += 1
    if born:
        state.wire.setdefault("entity_candidate", []).extend(born)
    unlisted_held = 0
    if oracle.unlisted == "abstain":
        for obj in candidates:
            if obj.object_id not in claimed:
                obj.verdict = _unlisted_verdict()
                obj.attributes = dict(obj.attributes, **{TYPED_BY: ORACLE})
                unlisted_held += 1
    counts["unlisted_held_unknown"] = unlisted_held
    state.emit(event(_STEP, ORACLE_TYPING_MECHANISM, "applied",
                     f"oracle {oracle.sha256[:12]} typed {counts['candidates_typed']} candidate(s) "
                     f"and birthed {counts['candidates_born']} for {counts['entities']} oracle "
                     f"entit(ies) ({counts['unplaced_entities']} unplaced); unlisted candidates: "
                     f"{oracle.unlisted}; typing stages skip every oracle-held candidate",
                     reason_code="oracle_applied", oracle_sha256=oracle.sha256,
                     oracle_document=key, unlisted=oracle.unlisted, **counts))
    return {**header, "typing_source": ORACLE, "oracle_document": key, **counts}
