"""APPLY A BUNDLE CHANGE TO ONE DOCUMENT BY REPLAY.

``apply(bundle, cached, flow=...)`` produces the graph the document would get from
a full extraction under ``bundle``, re-executing as little as the change allows:

1. the per-document CACHE (:class:`CachedDocument`) holds the base run's state
   exports — the CUTS (``post_entity_model``, ``pretyping``, ``post_relation_model``),
   each keyed by ``(engine, document, digest of the bundle fields read before it)``
   (:mod:`kgspin_core.replay.cache`) — and, optionally, the base bundle, the base
   graph and the relation-model memo;
2. the LATEST cut whose key still holds under ``bundle`` is resumed from (every
   field the change touches is read at or after it). A replay resuming before a
   relation-model step is served the recorded model windows
   (:mod:`kgspin_core.replay.relation_memo`): a window whose input the change did
   not alter is not re-scored;
3. no cut holding, the document is RE-RUN in full from the text the cut carries;
4. the SURFACE PRE-FILTER: when every changed field is a surface list (keywords,
   anchors, cues, stoplists, negation, self-references, suppressions) and none of
   the changed surfaces is written in the document, the base graph is returned
   unchanged — nothing in the change can match this text;
6. ``master=`` (R55/R67): the candidate's MASTER — ``{"version": <snapshot id>,
   "stoplist": {"path", "sha256"}}``. Each export records the master it was computed under
   (``services.master``); a cut taken after the FIRST MASTER READER of the flow (the first step
   whose capability declares ``master_stoplist``) is keyed by that master and holds only for the
   same one. A MASTER DELTA (candidate != recorded, or nothing recorded) therefore resumes only
   from a cut at or before the first master reader; none being there, the document re-runs in
   full with the entity-model and relation-model memos bound (the light heavy job of R67). The
   decision carries ``master_delta``, ``first_master_step``, the memo hits/misses and the
   comparison gate's ``frame`` (:func:`kgspin_core.provenance.compare_provenance`).
5. ``text=`` (cut 0): a TEXT EDIT. No state cut holds for a
   different text, so the flow runs in full on the new text with the CHUNK-LEVEL
   entity-model memo (:mod:`kgspin_core.replay.entity_memo`) and the relation-model memo
   bound: every chunk's full key is recomputed and served only on an exact match, so
   the models run only on the chunks the edit touched and every document-level step
   re-runs. The result is the full re-extraction's (``text_delta``).

The decision is DETERMINISTIC and recorded on the result (``decision``): the
deltas, the steps they touch (the field -> step map), the cut each rule chose and
whether the two rules agreed. Domain-agnostic: no vocabulary; surfaces are the
bundle's own.
"""
from __future__ import annotations

import gzip
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.replay import cache as _cache
from kgspin_core.replay import fields as F
from kgspin_core.replay.relation_memo import RELATION_MODEL_MEMO, RelationModelMemo

__all__ = ["CachedDocument", "ReplayResult", "ReplayError", "apply", "full_run",
           "load_cached_document", "SURFACE_FIELDS", "comparable_graph", "TEXT_DELTA"]

#: The surface-list fields: matched against the document's text, so a change to
#: one can act only where a changed surface is written (schema-form patterns).
SURFACE_FIELDS: Tuple[str, ...] = (
    "ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.keywords",
    "ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.anchors",
    "ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.stoplist",
    "ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.negation",
    "relationships.<REL_NAME>.anchors",
    "relationships.<REL_NAME>.cues.tokens",
    "relationships.<REL_NAME>.negation",
    "protagonist.self_reference",
    "ontology.suppress",
)

REPLAY = "replay"
RERUN_FULL = "rerun:full"
PREFILTER_UNCHANGED = "prefilter_unchanged"
UNCHANGED = "unchanged"
#: cut 0: a text edit replayed through the chunk-level memo
TEXT_DELTA = "text_delta"


class ReplayError(RuntimeError):
    """A replay that cannot be performed faithfully (refused, never approximated)."""


@dataclass
class CachedDocument:
    """One document's stage cache."""

    #: boundary name -> state export (a mapping, or a path to the .json.gz)
    exports: Dict[str, Any]
    #: the compiled bundle the cuts were taken under (for the deltas / pre-filter)
    base_bundle: Optional[Mapping[str, Any]] = None
    #: the base run's graph (``flow.state_export.graph_of``), for the pre-filter
    base_graph: Optional[Mapping[str, Any]] = None

    def export(self, name: str) -> Dict[str, Any]:
        doc = self.exports[name]
        if isinstance(doc, (str, Path)):
            with gzip.open(doc, "rb") as fh:
                doc = json.loads(fh.read())
            self.exports[name] = doc
        return doc

    def text(self) -> str:
        for name in self.exports:
            wire = self.export(name).get("wire") or {}
            doc = wire.get("document")
            if isinstance(doc, list) and doc and isinstance(doc[0], str):
                return doc[0]
        raise ReplayError("no cut carries the document text")


@dataclass
class ReplayResult:
    graph: Dict[str, Any]
    mode: str
    cut: Optional[str]
    decision: Dict[str, Any]
    state: Any = None
    timing: Dict[str, float] = field(default_factory=dict)


def load_cached_document(directory: Path, stem: str, *, base_bundle: Optional[Mapping[str, Any]] = None,
                         base_graph: Optional[Mapping[str, Any]] = None) -> CachedDocument:
    """The cuts written by ``run_v63_extract`` for ``stem``: ``<stem>-state.<boundary>.json.gz``
    (several cuts) or ``<stem>-state.json.gz`` (one; its boundary read from inside)."""
    directory = Path(directory)
    exports: Dict[str, Any] = {}
    for path in sorted(directory.glob(f"{stem}-state.*.json.gz")):
        exports[path.name[len(stem) + len("-state."):-len(".json.gz")]] = path
    single = directory / f"{stem}-state.json.gz"
    if single.exists() and not exports:
        with gzip.open(single, "rb") as fh:
            doc = json.loads(fh.read())
        exports[(doc.get("boundary") or {}).get("name") or "post_typing"] = doc
    if not exports:
        raise ReplayError(f"no state export for {stem!r} under {directory}")
    return CachedDocument(exports=exports, base_bundle=base_bundle, base_graph=base_graph)


# ------------------------------------------------------------------ the pre-filter

def _element_key(v: Any) -> str:
    return json.dumps(v, sort_keys=True, ensure_ascii=False, default=repr)


def changed_surfaces(base: Mapping[str, Any], new: Mapping[str, Any],
                     delta_list: Sequence[F.Delta]) -> Optional[List[str]]:
    """The surfaces a change adds, removes or re-weights — ``None`` when any delta is
    not a surface-list change (then the pre-filter does not apply)."""
    if not delta_list:
        return None
    a, b = F.yaml_leaves(base), F.yaml_leaves(new)
    surface_patterns = [p.split(".") for p in SURFACE_FIELDS]
    out: set = set()
    for d in delta_list:
        if d.kind != F.VALUE:
            return None
        if not any(F.related(p, d.segments) and len(d.segments) >= len(p) for p in surface_patterns):
            return None
        old, new_v = a.get(d.path), b.get(d.path)
        olds = old if isinstance(old, list) else ([] if old is None else [old])
        news = new_v if isinstance(new_v, list) else ([] if new_v is None else [new_v])
        ok, nk = {_element_key(x): x for x in olds}, {_element_key(x): x for x in news}
        for k in set(ok) ^ set(nk):
            element = ok.get(k, nk.get(k))
            if not isinstance(element, str):
                # a structured entry (a `ref` to a list file, a lemma, a legal form) matches text its own strings do
                # not spell, so its change can act where none of them is written: the pre-filter does not apply
                return None
            if element.strip():
                out.add(element)
    return sorted(out)


_WS = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s]")


def surfaces_in_text(surfaces: Iterable[str], text: str) -> List[str]:
    """The surfaces written in ``text`` — case-folded, whitespace-normalised, and
    tried with punctuation removed too (a conservative superset of every matcher)."""
    low = _WS.sub(" ", text.casefold())
    bare = _WS.sub(" ", _PUNCT.sub(" ", low))
    found = []
    for s in surfaces:
        f = _WS.sub(" ", s.casefold()).strip()
        g = _WS.sub(" ", _PUNCT.sub(" ", f)).strip()
        if (f and f in low) or (g and g in bare) or (g and g in low):
            found.append(s)
    return found


# ------------------------------------------------------------------ runs

def _calibrator(bundle: Any) -> Any:
    """Exactly the entrypoint's (``scripts/spec/run_v63_extract.py``)."""
    from kgspin_core.algebra import Calibrator
    weights = {name: spec.evidence_weights for name, spec in bundle.ontology.items()
               if spec.evidence_weights is not None}
    type_paths = {name: spec.key_path for name, spec in bundle.ontology.items()}
    return Calibrator(weights, type_paths=type_paths)


def _bindings(bindings: Any) -> Any:
    if bindings is not None:
        return bindings
    from kgspin_core.flow.bindings import ALGEBRA_BINDINGS
    from kgspin_core.flow.spine_bindings import SPINE_BINDINGS
    return ALGEBRA_BINDINGS.extend(SPINE_BINDINGS)


def full_run(text: str, bundle_data: Mapping[str, Any], flow: Any, *,
             services: Optional[Mapping[str, Any]] = None, bindings: Any = None,
             log_level: Any = None, checkpoint: Any = None) -> Any:
    """A full extraction of ``text`` under ``bundle_data`` — the entrypoint's
    service set (``bundle``, ``calibrator``, the caller's ``genre`` / ``master_data``
    / ``main_entity`` …). Returns the final FlowState."""
    from kgspin_core.flow.executor import Executor
    from kgspin_core.flow.native_bundle import NativeBundle

    bundle = NativeBundle(bundle_data)
    svc = {"master_data": {}, **dict(services or {}), "bundle": bundle,
           "calibrator": _calibrator(bundle)}
    return Executor(_bindings(bindings)).run(
        flow, text, ontology=bundle.ontology.eligibility, services=svc, log_level=log_level,
        **({"checkpoint": checkpoint} if checkpoint is not None else {}))


def _memo_of(cached: CachedDocument) -> Optional[RelationModelMemo]:
    best: Optional[Mapping[str, Any]] = None
    for name in cached.exports:
        rmo = cached.export(name).get("relation_model_outputs")
        if rmo and (best is None or len(rmo.get("entries") or {}) > len(best.get("entries") or {})):
            best = rmo
    return RelationModelMemo.from_json(best) if best is not None else None


def _entity_memo_of(cached: CachedDocument) -> Optional[Any]:
    from kgspin_core.replay.entity_memo import EntityModelMemo
    best: Optional[Mapping[str, Any]] = None
    for name in cached.exports:
        emo = cached.export(name).get("entity_model_outputs")
        if emo and (best is None or len(emo.get("entries") or {}) > len(best.get("entries") or {})):
            best = emo
    return EntityModelMemo.from_json(best) if best is not None else None


def _text_delta(bundle_data: Mapping[str, Any], cached: CachedDocument, text: str, *, flow: Any,
                services: Optional[Mapping[str, Any]], bindings: Any, log_level: Any,
                t0: float) -> ReplayResult:
    """Cut 0 — the new text, run in full with both model memos bound.

    The ENTITY memo is keyed by the full (engine, genre, flow fields, component, model input,
    chunk sha) tuple, so it is safe across engines by construction (a different engine misses
    every chunk). The RELATION memo's window key carries no engine, so it is served only when
    the cache was written by THIS engine — else it is left unbound and the model runs."""
    import hashlib

    from kgspin_core.flow.state_export import engine_identity, graph_of
    from kgspin_core.replay.entity_memo import ENTITY_MODEL_MEMO, EntityModelMemo

    here = engine_identity()["engine_src_digest"]
    first = cached.export(next(iter(cached.exports)))
    written_by = ((first.get("identity") or {}).get("engine") or {}).get("engine_src_digest")
    plain = (first.get("services") or {}).get("plain") or {}
    svc: Dict[str, Any] = {**plain, **dict(services or {})}
    ememo = _entity_memo_of(cached) or EntityModelMemo()
    svc[ENTITY_MODEL_MEMO] = ememo
    rmemo = _memo_of(cached) if written_by == here else None
    if rmemo is not None:
        svc[RELATION_MODEL_MEMO] = rmemo
    decision: Dict[str, Any] = {
        "flow": getattr(flow, "name", None),
        "rule": "a text edit: the flow runs in full on the new text; each chunk's full memo "
                "key is recomputed and a chunk is served only on an exact match",
        "text_sha256_base": hashlib.sha256(cached.text().encode("utf-8")).hexdigest(),
        "text_sha256_new": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "cache_engine_matches": written_by == here,
    }
    t1 = time.perf_counter()
    state = full_run(text, bundle_data, flow, services=svc, bindings=bindings, log_level=log_level)
    decision["entity_model_memo"] = {"hits": ememo.hits, "misses": ememo.misses,
                                     "calls": len(ememo.asked)}
    decision["relation_model_memo"] = ({"hits": rmemo.hits, "misses": rmemo.misses}
                                       if rmemo is not None else
                                       {"bound": False, "why": "cache written by another engine"})
    return ReplayResult(graph_of(state), TEXT_DELTA, None, decision, state=state,
                        timing={"run_s": time.perf_counter() - t1,
                                "total_s": time.perf_counter() - t0})


def _master_services(master: Optional[Mapping[str, Any]],
                     services: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The run services a candidate master names: ``master_version`` and the loaded,
    hash-verified ``master_stoplist`` (read by path and sha256, never carried).

    R90 / D-3: a stoplist goes through the SAME intake the extraction script runs
    (``_master_stoplist.check_intake``) against the master records the replay binds
    (``services["master_data"]``), the pack document's own fields (``master["pack"]``,
    a path, optional) and the master manifest (``master["snapshot"]``, a path, optional):
    a replay refuses what an extraction refuses, and accepts what it accepts
    (``already_applied_by_pack`` / ``already_applied_by_snapshot``, verified)."""
    if master is None:
        return {}
    from kgspin_core.execution import _master_stoplist as MSL
    from kgspin_core.provenance.master_version import (MasterVersionRefused, load_master_snapshot,
                                                       master_version_refusal)
    out: Dict[str, Any] = {}
    version = master.get("version")
    if version:
        problem = master_version_refusal(version)
        if problem is not None:
            raise ReplayError(str(MasterVersionRefused("master_version_invalid", f"{version!r}: {problem}")))
        out["master_version"] = str(version)
    sl = master.get("stoplist")
    if sl:
        from kgspin_core.flow.spine_bindings import _normalize
        try:
            stoplist = MSL.load_stoplist(sl["path"], sl["sha256"])
            pack_meta = MSL.pack_meta_of(master["pack"]) if master.get("pack") else {}
            snapshot = load_master_snapshot(master["snapshot"]) if master.get("snapshot") else None
            stoplist = MSL.check_intake(stoplist, pack_meta, (services or {}).get("master_data") or {},
                                        snapshot, _normalize,
                                        master_version=out.get("master_version"))
        except (MSL.MasterStoplistRefused, MasterVersionRefused) as exc:
            raise ReplayError(f"refusing the candidate master: {exc}") from None
        out[MSL.SERVICE_KEY] = stoplist
    return out


def _recorded_master(cached: CachedDocument) -> Optional[Dict[str, Any]]:
    """The master the cache was computed under (``services.master``), or None when the
    exports predate the master axis (UNRECORDED)."""
    for name in cached.exports:
        rec = (cached.export(name).get("services") or {}).get("master")
        if isinstance(rec, Mapping):
            return {"version": rec.get("version"), "stoplist_sha256": rec.get("stoplist_sha256")}
        return None
    return None


def _digest_of(value: Any) -> str:
    import hashlib
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, default=repr,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _gate(cached: CachedDocument, bundle_data: Mapping[str, Any], flow: Any, here: str,
          recorded: Optional[Mapping[str, Any]], candidate: Mapping[str, Any],
          frame: Optional[str]) -> Dict[str, Any]:
    """The comparison gate over the base cache and the candidate.

    The four axes as replay knows them: the engine that wrote the cache vs this one, the
    base vs candidate bundle (unverified when the cache holds no base bundle), the flow,
    and the master version. With ``frame`` given the gate REFUSES a difference the frame
    does not declare; without, the frame is derived from what differs and recorded."""
    from kgspin_core.flow.state_export import _flow_identity
    from kgspin_core.provenance.compare import compare_provenance
    first = cached.export(next(iter(cached.exports)))
    flow_now = _flow_identity(flow)
    ident = first.get("identity") or {}
    flow_then = ident.get("flow") or {}
    base_bundle = _digest_of(cached.base_bundle) if cached.base_bundle is not None else None
    a = {"code_sha": (ident.get("engine") or {}).get("engine_src_digest"),
         "bundle_version": base_bundle or "unverified",
         "pipeline_version": f"{flow_then.get('name')}@{flow_then.get('version')}",
         "master_version": (recorded or {}).get("version")}
    b = {"code_sha": here,
         "bundle_version": _digest_of(bundle_data) if base_bundle else "unverified",
         "pipeline_version": f"{flow_now.get('name')}@{flow_now.get('version')}",
         "master_version": candidate.get("version")}
    if frame is None:
        diff = compare_provenance(a, b, "drift")["differing_axes"]
        frame = "same" if not diff else f"axis:{diff[0]}" if len(diff) == 1 else "drift"
    result = compare_provenance(a, b, frame)
    if not result["comparable"]:
        raise ReplayError(f"comparison gate refused the replay: {result['refusal']}")
    return result


def apply(bundle_data: Mapping[str, Any], cached: CachedDocument, *, flow: Any,
          services: Optional[Mapping[str, Any]] = None, field_map: Optional[Mapping[str, Any]] = None,
          bindings: Any = None, log_level: Any = None, prefilter: bool = True,
          text: Optional[str] = None, master: Optional[Mapping[str, Any]] = None,
          frame: Optional[str] = None) -> ReplayResult:
    """The graph ``bundle_data`` gives this document, by the cheapest faithful route.

    ``text``: the document's NEW text, when it was edited. A text that differs
    from the cache's is a ``text_delta`` replay (module doc, rule 5); the same text is no
    edit and the bundle rules apply.

    ``master``: the candidate's master, ``{"version": <snapshot id> | None,
    "stoplist": {"path", "sha256"} | None}`` (module doc, rule 6); ``frame``: the comparison
    frame the caller declares (``axis:master_version`` for a master round), checked by the
    gate before anything runs."""
    from kgspin_core.flow.native_bundle import NativeBundle
    from kgspin_core.flow.state_export import engine_identity, graph_of, resume_from_state

    t0 = time.perf_counter()
    if master is not None:
        services = {**dict(services or {}), **_master_services(master, services)}
    if text is not None and text != cached.text():
        return _text_delta(bundle_data, cached, text, flow=flow, services=services,
                           bindings=bindings, log_level=log_level, t0=t0)
    fmap = field_map if field_map is not None else F.load_field_step_map()
    steps = [s.capability.name for s in flow.steps]
    decision: Dict[str, Any] = {"flow": getattr(flow, "name", None)}
    here = engine_identity()["engine_src_digest"]
    # Rule 6: the master the candidate runs under, against the cache's
    candidate_master = _cache.master_identity(services)
    recorded_master = _recorded_master(cached)
    reader = _cache.master_reader_index(steps)
    decision["first_master_step"] = None if reader is None else steps[reader]
    master_delta = None
    _unversioned = {"version": None, "stoplist_sha256": None}
    # an unrecorded cache under a candidate with no master is no master change (nothing to
    # apply); its cuts after the first reader are still refused below (unrecorded key)
    if recorded_master != candidate_master and not (recorded_master is None
                                                    and candidate_master == _unversioned):
        master_delta = {"from": recorded_master, "to": candidate_master,
                        "recorded": recorded_master is not None}
    decision["master_delta"] = master_delta
    decision["comparison"] = _gate(cached, bundle_data, flow, here, recorded_master,
                                   candidate_master, frame)
    decision["frame"] = decision["comparison"]["frame"]
    delta_list: Optional[List[F.Delta]] = None
    expected: Optional[str] = None
    if cached.base_bundle is not None:
        delta_list = F.deltas(cached.base_bundle, bundle_data)
        touched = F.touched_steps(delta_list, fmap)
        first = F.earliest_index(touched, steps)
        decision["deltas"] = [{"path": d.path, "kind": d.kind} for d in delta_list]
        decision["touched_steps"] = sorted(touched)
        decision["earliest_step"] = (None if first is None else steps[first])
        if master_delta is not None and reader is not None:
            # a master delta touches the first master reader (and everything after it)
            first = reader if first is None else min(first, reader)
        if not delta_list and master_delta is None:
            if cached.base_graph is not None:
                decision["rule"] = "no field differs from the base bundle"
                return ReplayResult(dict(cached.base_graph), UNCHANGED, None, decision,
                                    timing={"total_s": time.perf_counter() - t0})
        if first is not None:
            idx = {n: int(cached.export(n)["boundary"]["step_index"]) for n in cached.exports}
            usable = sorted((i, n) for n, i in idx.items() if i <= first)
            expected = usable[-1][1] if usable else RERUN_FULL
        else:
            expected = max(cached.exports, key=lambda n: int(cached.export(n)["boundary"]["step_index"]))
        decision["cut_by_deltas"] = expected
        if prefilter and cached.base_graph is not None and master_delta is None:
            surfaces = changed_surfaces(cached.base_bundle, bundle_data, delta_list)
            if surfaces is not None:
                written = surfaces_in_text(surfaces, cached.text())
                decision["prefilter"] = {"surfaces": surfaces, "written_in_document": written}
                if not written:
                    decision["rule"] = "no changed surface is written in this document"
                    return ReplayResult(dict(cached.base_graph), PREFILTER_UNCHANGED, None, decision,
                                        timing={"total_s": time.perf_counter() - t0})
    # THE CUT: the latest one whose key holds under `bundle_data` (and its master)
    checks = []
    chosen: Optional[str] = None
    for name in sorted(cached.exports, key=lambda n: -int(cached.export(n)["boundary"]["step_index"])):
        doc = cached.export(name)
        key = (doc.get("identity") or {}).get("cut_key") or {}
        at = int(doc["boundary"]["step_index"])
        now = _cache.upstream_digest(bundle_data, steps, at, fmap)["bundle_upstream_digest"]
        # a cut after the first master read holds only for the master it recorded
        # (an unrecorded master is usable only before that step)
        master_ok = (reader is None or at <= reader
                     or (key.get("master") is not None and key.get("master") == candidate_master))
        ok = (key.get("engine_src_digest") == here
              and key.get("bundle_upstream_digest") == now
              and key.get("field_step_map_digest") == _cache._map_digest(fmap)
              and master_ok)
        checks.append({"cut": name, "step_index": at, "holds": ok,
                       "engine_ok": key.get("engine_src_digest") == here,
                       "upstream_ok": key.get("bundle_upstream_digest") == now,
                       "master_ok": master_ok})
        if ok:
            chosen = name
            break
    decision["cut_checks"] = checks
    decision["cut_by_key"] = chosen or RERUN_FULL
    if expected is not None:
        decision["rules_agree"] = (expected == decision["cut_by_key"])
    bundle = NativeBundle(bundle_data)
    t1 = time.perf_counter()
    if chosen is None:
        text = cached.text()
        plain = {}
        for name in cached.exports:
            plain = (cached.export(name).get("services") or {}).get("plain") or {}
            break
        svc = {**plain, **dict(services or {})}
        ememo = rmemo = None
        if master_delta is not None:
            # R67: a master delta re-runs from the text with BOTH model memos bound, so only
            # the windows the change touched re-score (the relation memo only when this
            # engine wrote it: its window key carries no engine)
            from kgspin_core.replay.entity_memo import ENTITY_MODEL_MEMO, EntityModelMemo
            first_doc = cached.export(next(iter(cached.exports)))
            written_by = ((first_doc.get("identity") or {}).get("engine") or {}).get("engine_src_digest")
            ememo = _entity_memo_of(cached) or EntityModelMemo()
            svc[ENTITY_MODEL_MEMO] = ememo
            rmemo = _memo_of(cached) if written_by == here else None
            if rmemo is not None:
                svc[RELATION_MODEL_MEMO] = rmemo
        state = full_run(text, bundle_data, flow, services=svc,
                         bindings=bindings, log_level=log_level)
        mode, cut = RERUN_FULL, None
        if ememo is not None:
            decision["entity_model_memo"] = {"hits": ememo.hits, "misses": ememo.misses,
                                             "calls": len(ememo.asked)}
            decision["relation_model_memo"] = ({"hits": rmemo.hits, "misses": rmemo.misses}
                                               if rmemo is not None else
                                               {"bound": False, "why": "cache written by another engine"})
    else:
        svc = dict(services or {})
        svc.setdefault("master_data", {})
        memo = _memo_of(cached)
        if memo is not None:
            svc[RELATION_MODEL_MEMO] = memo
        state = resume_from_state(cached.export(chosen), bundle, flow, services=svc,
                                  bindings=_bindings(bindings), log_level=log_level)
        mode, cut = f"{REPLAY}@{chosen}", chosen
        if memo is not None:
            decision["relation_model_memo"] = {"hits": memo.hits, "misses": memo.misses}
    return ReplayResult(graph_of(state), mode, cut, decision, state=state,
                        timing={"run_s": time.perf_counter() - t1, "total_s": time.perf_counter() - t0})


def comparable_graph(graph: Mapping[str, Any]) -> Dict[str, List[str]]:
    """A graph as two SORTED lists of canonical JSON records — edges and entities —
    — every field, rule provenance and spans included."""
    def clean(rec: Mapping[str, Any]) -> str:
        return json.dumps(json.loads(json.dumps(rec, default=repr)), sort_keys=True,
                          ensure_ascii=False)
    return {"relationships": sorted(clean(r) for r in graph.get("relationships") or ()),
            "admitted_entities": sorted(clean(e) for e in graph.get("admitted_entities") or ())}
