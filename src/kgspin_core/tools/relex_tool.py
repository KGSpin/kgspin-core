"""Relex tool: zero-shot relation extraction with a GLiNER relex checkpoint, behind the relation-model boundary.

It answers the same call as the GLiREL tool (``predict_relations_batch(windows, relation_labels, threshold,
top_k)``) and returns the same records (``head_text``, ``tail_text``, ``head_type``, ``tail_type``, ``label``,
``score``), so the proposer that calls it, ``_relation_model_propose``, and every step after it keep their shape.

How the checkpoint treats the spans it is given (read from gliner 0.2.30, ``UniEncoderSpanRelexGLiNER.inference``):

* the candidates' spans are passed as ``input_spans``, character offsets, one list per window. Each candidate is
  placed by its OWN recorded offsets into the window (``entities[i]["spans"]``, window-relative, end exclusive);
  only a candidate that carries no offsets is placed by searching the window for its surface;
* a supplied span is a DECODE-TIME MASK, not a forced entity: the model still selects entity spans by its own
  score (``entity_threshold``), and the mask removes everything outside the supplied set. A supplied span the model
  does not itself detect is therefore dropped, with every relation that would have used it;
* a span whose ends do not fall on the model's word boundaries is dropped before the model runs;
* there is no per-pair cap: one pair can come back under several relation labels.

No drop is silent: each window's supplied-but-unaligned and supplied-but-undetected spans are recorded through
``record_suppression`` (mechanism ``relation_model_span_dropped``), one item per span. The constants the model ran
at are recorded once (``relation_model_score_threshold``).
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from kgspin_core.surface.parser_facts import as_read

logger = logging.getLogger(__name__)

#: the checkpoint's word splitter (gliner 0.2.30 ``WhitespaceTokenSplitter``): a supplied span survives only when
#: both its ends fall on one of these words' boundaries
_WORD = re.compile(r"\w+(?:[-_]\w+)*|\S")

REASON_SPAN_OFF_WORD_BOUNDARY = "span_off_word_boundary"
#: the candidate could not be placed in the window at all (no recorded offset inside it, and its surface
#: is not written there) - distinct from a placed span whose ends are off the model's word boundaries
REASON_SPAN_NOT_LOCATED = "span_not_located"
REASON_SPAN_NOT_DETECTED = "span_not_detected_by_model"
REASON_BELOW_THRESHOLD = "below_model_threshold_or_top_k"


def _word_bounds(text: str) -> Tuple[set, set]:
    words = [(m.start(), m.end()) for m in _WORD.finditer(text)]
    return {a for a, _ in words}, {b for _, b in words}


def _offset_spans(text: str, entity: Dict[str, Any]) -> Optional[List[Tuple[int, int]]]:
    """The candidate's own recorded spans inside the window (window-relative, end exclusive), or ``None``
    when the caller passed no offsets. A span outside the window or empty is not the candidate's in this window and
    is skipped. The offsets are the candidate's record, not a search, so a re-cased or normalized surface ("Sundane
    Ab" for "SUNDANE AB") is placed where it is written."""
    raw = entity.get("spans")
    if raw is None:
        return None
    out: List[Tuple[int, int]] = []
    for sp in raw:
        try:
            a, b = int(sp[0]), int(sp[1])
        except (TypeError, ValueError, IndexError):
            continue
        if 0 <= a < b <= len(text) and (a, b) not in out:
            out.append((a, b))
    return out


def _surface_spans(text: str, surface: str) -> List[Tuple[int, int]]:
    """Every word-bounded occurrence of ``surface`` in ``text`` (character offsets, end exclusive)."""
    if not surface:
        return []
    out = []
    for m in re.finditer(re.escape(surface), text):
        a, b = m.start(), m.end()
        before = text[a - 1] if a > 0 else " "
        after = text[b] if b < len(text) else " "
        if (before.isalnum() and surface[0].isalnum()) or (after.isalnum() and surface[-1].isalnum()):
            continue
        out.append((a, b))
    return out


class RelexTool:
    """A GLiNER relex checkpoint as the engine's relation model (lazy-loaded)."""

    def __init__(self, model_name: str, revision: Optional[str] = None, *, entity_threshold: float = 0.3,
                 relation_threshold: Optional[float] = None, labels_per_pair: Optional[int] = None,
                 entity_labels: Sequence[str] = (), device: Optional[str] = None):
        self.model_name = model_name
        self.revision = revision
        self.entity_threshold = float(entity_threshold)
        #: ``None`` = the threshold the caller passes (the step's knob)
        self.relation_threshold = None if relation_threshold is None else float(relation_threshold)
        #: ``None`` = the caller's ``top_k`` (the GLiREL contract: 1 per pair, 3 under per_anchor_predicate)
        self.labels_per_pair = None if labels_per_pair is None else int(labels_per_pair)
        self.entity_labels = tuple(entity_labels)
        self.device = device
        self._model = None
        from .gliner_tool import inference_backend
        self.backend = inference_backend()
        self.effective_backend: Optional[str] = None

    @property
    def is_available(self) -> bool:
        try:
            from gliner import GLiNER  # noqa: F401
            return True
        except ImportError:
            return False

    def _load_model(self):
        if self._model is None:
            from gliner import GLiNER

            from kgspin_core.tools.model_loading import check_before_build, load_offline_first, offline_now

            def _load():
                # cached: read the cache only; never build a model that brings its own code
                check_before_build(self.model_name, self.revision)
                return GLiNER.from_pretrained(self.model_name, revision=self.revision,
                                              local_files_only=offline_now())
            self._model = load_offline_first(self.model_name, _load, kind="relex", revision=self.revision)
            self._model.eval()
            self.effective_backend = "torch-cpu"
            if self.backend == "torch-mps" and self.device is None:
                import torch
                if torch.backends.mps.is_available():
                    self._model = self._model.to("mps")
                    self.effective_backend = "torch-mps"
            elif self.device:
                self._model = self._model.to(self.device)
            logger.info("relex model loaded: %s @ %s", self.model_name, self.revision)
        return self._model

    def _entity_labels(self, windows: List[Dict[str, Any]]) -> List[str]:
        """The labels the model detects entities under: the configured set, else the windows' presented types."""
        if self.entity_labels:
            return list(self.entity_labels)
        seen: List[str] = []
        for w in windows:
            for e in w.get("entities") or ():
                t = str(e.get("entity_type") or "ENTITY")
                if t not in seen:
                    seen.append(t)
        return seen

    def predict_relations_batch(self, windows: List[Dict[str, Any]], relation_labels: List[str],
                                threshold: float = 0.3, top_k: int = 1) -> List[List[Dict[str, Any]]]:
        """One result list per window, aligned 1:1, in the GLiREL tool's record shape."""
        if not windows or not relation_labels:
            return []
        from kgspin_core.surface.refusal import record_suppression

        rel_threshold = self.relation_threshold if self.relation_threshold is not None else float(threshold)
        per_pair = self.labels_per_pair if self.labels_per_pair is not None else int(top_k)
        record_suppression(
            "relation_model_score_threshold",
            "the relex relation model withholds entity spans under its entity threshold and relations under its "
            "relation threshold inside the model; they are not visible to the engine, so the record carries the "
            "constants only",
            [{"rule": "tools.relex_tool.predict_relations_batch", "model": self.model_name,
              "revision": self.revision, "entity_threshold": self.entity_threshold,
              "relation_threshold": rel_threshold, "labels_per_pair": per_pair,
              "reason_code": REASON_BELOW_THRESHOLD, "items_enumerable": False}],
            dedupe=True)
        ent_labels = self._entity_labels(windows)
        out: List[List[Dict[str, Any]]] = []
        model = None
        for w in windows:
            text = str(w.get("text") or "")
            entities = list(w.get("entities") or ())
            if len(entities) < 2 or not text:
                out.append([])
                continue
            starts, ends = _word_bounds(text)
            spans: List[Dict[str, int]] = []
            owner: Dict[Tuple[int, int], Dict[str, Any]] = {}
            dropped: List[Dict[str, Any]] = []
            for e in entities:
                surface = str(e.get("text") or "")
                # the candidate's own offsets place it; the surface search is the fallback for a caller
                # that passes none (or none inside this window)
                occ = _offset_spans(text, e) or _surface_spans(text, surface)
                if not occ:
                    dropped.append({"surface": surface, "reason_code": REASON_SPAN_NOT_LOCATED,
                                    "span": None, "sent_idx": w.get("sent_idx")})
                    continue
                for a, b in occ:
                    if a in starts and b in ends:
                        if (a, b) not in owner:
                            spans.append({"start": a, "end": b})
                            owner[(a, b)] = e
                    else:
                        dropped.append({"surface": surface, "reason_code": REASON_SPAN_OFF_WORD_BOUNDARY,
                                        "span": [a, b], "sent_idx": w.get("sent_idx")})
            if len(spans) < 2:
                self._record_drops(dropped)
                out.append([])
                continue
            if model is None:
                model = self._load_model()
            ents, rels = model.inference(texts=[as_read(text)], labels=ent_labels,
                                         relations=list(relation_labels),
                                         threshold=self.entity_threshold, relation_threshold=rel_threshold,
                                         input_spans=[spans], return_relations=True, flat_ner=False)
            detected = {(int(x.get("start")), int(x.get("end"))) for x in (ents[0] if ents else ())}
            for (a, b), e in owner.items():
                if (a, b) not in detected:
                    dropped.append({"surface": str(e.get("text") or ""), "reason_code": REASON_SPAN_NOT_DETECTED,
                                    "span": [a, b], "sent_idx": w.get("sent_idx")})
            self._record_drops(dropped)
            out.append(self._records(rels[0] if rels else (), owner, per_pair))
        return out

    @staticmethod
    def _record_drops(dropped: List[Dict[str, Any]]) -> None:
        if not dropped:
            return
        from kgspin_core.surface.refusal import record_suppression
        record_suppression(
            "relation_model_span_dropped",
            "a candidate span offered to the relex relation model did not reach it (it could not be placed in the "
            "window, or its ends are off the model's word boundaries) or the model did not detect it above its "
            "entity threshold; no relation can use it",
            dropped)

    @staticmethod
    def _records(rels: Sequence[Dict[str, Any]], owner: Dict[Tuple[int, int], Dict[str, Any]],
                 per_pair: int) -> List[Dict[str, Any]]:
        """Relex relations as the GLiREL tool's records, at most ``per_pair`` labels per (head, tail) by score."""
        by_pair: Dict[Tuple[Tuple[int, int], Tuple[int, int]], List[Dict[str, Any]]] = {}
        for r in rels:
            h, t = r.get("head") or {}, r.get("tail") or {}
            hk = (int(h.get("start", -1)), int(h.get("end", -1)))
            tk = (int(t.get("start", -1)), int(t.get("end", -1)))
            he, te = owner.get(hk), owner.get(tk)
            by_pair.setdefault((hk, tk), []).append({
                "head_text": he["text"] if he else str(h.get("text") or ""),
                "tail_text": te["text"] if te else str(t.get("text") or ""),
                "head_type": he.get("entity_type", "ENTITY") if he else "ENTITY",
                "tail_type": te.get("entity_type", "ENTITY") if te else "ENTITY",
                "label": r.get("relation", ""),
                "score": float(r.get("score", 0.0)),
            })
        results: List[Dict[str, Any]] = []
        for key in sorted(by_pair):
            ranked = sorted(by_pair[key], key=lambda x: (-x["score"], str(x["label"])))
            results.extend(ranked[:max(1, per_pair)])
        return results


_RELEX_TOOLS: Dict[Tuple[Any, ...], RelexTool] = {}


def get_relex_tool(model_name: str, revision: Optional[str] = None, *, entity_threshold: float = 0.3,
                   relation_threshold: Optional[float] = None, labels_per_pair: Optional[int] = None,
                   entity_labels: Sequence[str] = ()) -> RelexTool:
    """The process-wide relex tool for one configuration. The loaded model is shared across configurations of the
    same checkpoint (a threshold sweep never reloads it)."""
    key = (model_name, revision, float(entity_threshold), relation_threshold, labels_per_pair, tuple(entity_labels))
    if key not in _RELEX_TOOLS:
        tool = RelexTool(model_name, revision, entity_threshold=entity_threshold,
                         relation_threshold=relation_threshold, labels_per_pair=labels_per_pair,
                         entity_labels=entity_labels)
        same = next((t for (m, r, *_), t in _RELEX_TOOLS.items() if (m, r) == (model_name, revision)
                     and t._model is not None), None)
        if same is not None:
            tool._model, tool.effective_backend = same._model, same.effective_backend
        _RELEX_TOOLS[key] = tool
    return _RELEX_TOOLS[key]
