"""GLiNER-based entity discovery for the fan-out pipeline.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

from kgspin_core.surface.parser_facts import as_read, as_written
from ..detection_errors import DetectionErrorKind, record_degradation



# === THE MODEL'S WINDOW IS A LIMIT, NEVER A SILENT CUT =======================
#
# GLiNER reads at most ``config.max_len`` WORDS of an input — words as ITS OWN
# splitter counts them — and truncates the rest with a library ``UserWarning``
# that no ledger sees. The discovery path fed it whole chunks (many sentences),
# so on a 10-K everything past the first ~384 words of a chunk was never read:
# a brand the model scores 0.85 at sentence level was never proposed, and the
# ledger said nothing. Every input over the limit is now cut into overlapping
# windows of the model's own limit, measured with the model's own splitter;
# each window OWNS the hits that START in its own stretch, so the fragment a
# cut leaves at a window's edge is always the neighbour's whole hit, never a
# second candidate. Nothing here is a tuned number: the limit is the model's,
# and the overlap only has to be longer than a name.

#: The ledger code a caller stamps when any input was windowed.
GLINER_WINDOWED = "gliner_window_over_model_limit"


def _window_bounds(model: Any, text: str) -> List[tuple]:
    """``[(char_start, char_end, own_from, own_to)]`` for ``text`` under ``model``.

    One entry — the whole text, owning every start — when it fits the model's
    limit (or the limit cannot be read). Otherwise windows of ``max_len`` words
    stepping ``max_len - max_len // 8``; window ``k`` owns hit starts in
    ``[own_from, own_to)``, the partition point being the first word the next
    window also reads.
    """
    limit = int(getattr(getattr(model, "config", None), "max_len", 0) or 0)
    splitter = getattr(getattr(model, "data_processor", None), "words_splitter", None)
    if limit <= 0 or splitter is None:
        return [(0, len(text), 0, len(text) + 1)]
    words = [(int(a), int(b)) for _tok, a, b in splitter(text)]
    if len(words) <= limit:
        return [(0, len(text), 0, len(text) + 1)]
    step = limit - max(1, limit // 8)
    out: List[tuple] = []
    i = 0
    own_from = 0
    while True:
        j = min(i + limit, len(words))
        last = j == len(words)
        own_to = len(text) + 1 if last else words[i + step][0]
        out.append((words[i][0], words[j - 1][1] if not last else len(text), own_from, own_to))
        if last:
            break
        own_from = own_to
        i += step
    return out


def _merge_windows(bounds: List[tuple], per_window: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Shift each window's hits to text offsets; keep the ones it owns."""
    merged: List[Dict[str, Any]] = []
    windowed = len(bounds) > 1
    for k, ((a, _b, own_from, own_to), hits) in enumerate(zip(bounds, per_window)):
        for ent in hits or ():
            ent = dict(ent)
            if windowed:
                ent["gliner_window"] = k
            # This loop once reused `k`, the WINDOW index of
            # the enclosing enumerate, so every hit after a window's first carried
            # gliner_window='char_end' and detect_entities' int() of it discarded
            # the whole chunk — on 53 of one filing's 81 chunks.
            for key in ("start", "end", "char_start", "char_end"):
                if ent.get(key) is not None:
                    ent[key] = int(ent[key]) + a
            start = ent.get("char_start", ent.get("start"))
            if start is None or own_from <= int(start) < own_to:
                merged.append(ent)
    return merged


_WINDOW_STATS: "contextvars.ContextVar[Optional[Dict[str, int]]]" = contextvars.ContextVar(
    "gliner_window_stats", default=None)


@contextlib.contextmanager
def bind_window_stats(stats: Dict[str, int]):
    """Count, into ``stats``, how every GLiNER call in this block read its inputs
    (``inputs`` / ``over_limit`` / ``windows``) — the step ledgers it.
    Bound like ``detection_errors.bind_ledger``, so no call signature changes."""
    token = _WINDOW_STATS.set(stats)
    try:
        yield stats
    finally:
        _WINDOW_STATS.reset(token)


def _note_windows(stats: Optional[Dict[str, int]], bounds: List[tuple]) -> None:
    stats = stats if stats is not None else _WINDOW_STATS.get()
    if stats is None:
        return
    stats["inputs"] = stats.get("inputs", 0) + 1
    if len(bounds) > 1:
        stats["over_limit"] = stats.get("over_limit", 0) + 1
        stats["windows"] = stats.get("windows", 0) + len(bounds)


def _get_gliner_tool():
    """The tool of the model the running step names (``models.gliner``)."""
    from ...provenance.models_ran import named_model
    from ...tools.gliner_tool import get_gliner_tool
    model = named_model(DETECTOR)
    return get_gliner_tool(model.name, model.revision)


#: This detector's family name, as a step's ``models:`` map writes it.
DETECTOR = "gliner"


def note_model(tool: Any = None, *, from_saved_record: bool = False) -> None:
    """Record, on the run bound now (if any), that the running step's model answered."""
    from ...provenance import models_ran
    if models_ran.recording():
        models_ran.note(models_ran.DETECTOR, models_ran.named_model(DETECTOR), library="gliner",
                        device=getattr(tool, "effective_backend", None), from_saved_record=from_saved_record)


#: The hard-coded default score threshold (census #44). Declared at its current value as a
#: constant, not a knob: making it tunable is out of scope.
GLINER_DEFAULT_THRESHOLD = 0.4


def _record_threshold(threshold: float) -> None:
    """Census #44: GLiNER withholds every hit scoring under ``threshold``
    INSIDE the model, so the engine never sees one to enumerate. The suppression record
    states the constant the model ran at (one item per distinct value), with no hit items."""
    from kgspin_core.surface.refusal import record_suppression
    record_suppression(
        "gliner_score_threshold",
        "GLiNER withholds hits scoring under its threshold inside the model; the withheld "
        "hits are not visible to the engine, so the record carries the constant only",
        [{"rule": "execution.ner.gliner.threshold", "value_used": float(threshold),
          "default": GLINER_DEFAULT_THRESHOLD, "reason_code": "below_model_threshold",
          "items_enumerable": False}],
        dedupe=True)


def _gliner_extract_entities(
    sentence_text: str,
    labels: List[str],
    threshold: float = GLINER_DEFAULT_THRESHOLD,
    stats: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Extract entities from a sentence using GLiNER.

    ``stats`` (optional) counts inputs / inputs over the model's limit /
    windows read so the calling step can ledger them.

    Returns entity dicts in the same format as _greedy_extract_entities():
    {"text", "start", "end"} plus "gliner_type" and "gliner_confidence".

    ``labels`` is
    now REQUIRED. GLiNER is zero-shot and a hardcoded fallback list silently
    masks misconfigured bundles. Callers MUST derive labels from the
    bundle's entity_types (via slug_fan_out's strict-mode block).
    """
    if not labels:
        raise ValueError(
            "_gliner_extract_entities: labels is required and non-empty. "
            "Derive labels from the bundle's entity_types."
        )
    tool = _get_gliner_tool()
    if tool is None:
        # B5 (M2): was a bare ``return []``. An unavailable GLiNER tool is the
        # deep tier losing its only producer; WS-A measured the payload as
        # byte-identical to a healthy run.
        logger.warning(
            "[FANOUT-GLINER] GLiNER tool unavailable — detection produced []"
        )
        record_degradation(
            kind=DetectionErrorKind.MODEL_LOAD,
            stage="gliner_tool_unavailable",
            detail="GLiNER tool could not be constructed; detection returned []",
        )
        return []
    _record_threshold(threshold)
    try:
        # An input over the model's limit is read in windows.
        model = tool._load_model() if hasattr(tool, "_load_model") else None
        bounds = _window_bounds(model, as_read(sentence_text)) if sentence_text else [(0, 0, 0, 1)]
        _note_windows(stats, bounds)
        if len(bounds) == 1:
            raw = tool.detect_entities(sentence_text, labels=labels, threshold=threshold)
        else:
            raw = _merge_windows(bounds, [
                tool.detect_entities(sentence_text[a:b], labels=labels, threshold=threshold)
                for a, b, _f, _t in bounds])
    except Exception as e:
        # B5 (M2): was DEBUG-only — a level production does not enable, so a
        # model raising on every sentence was invisible.
        logger.warning("[FANOUT-GLINER] Detection failed: %s", e)
        record_degradation(
            kind=DetectionErrorKind.MODEL_PREDICT,
            stage="gliner_detect_entities",
            exc=e,
            detail="GLiNER predict raised; sentence contributed []",
        )
        return []
    note_model(tool)
    results = []
    for ent in raw:
        results.append({
            "text": ent["text"],
            "start": ent["char_start"],
            "end": ent["char_end"],
            "gliner_type": ent["entity_type"],
            "gliner_confidence": ent["confidence"],
            "discovery_mode": "gliner",
            **({"gliner_window": ent["gliner_window"]} if "gliner_window" in ent else {}),
        })
    return results


def _gliner_extract_entities_batch(
    sentence_texts: List[str],
    labels: List[str],
    threshold: float = GLINER_DEFAULT_THRESHOLD,
    batch_size: int = 8,
    stats: Optional[Dict[str, int]] = None,
) -> List[List[Dict[str, Any]]]:
    """Batched sibling of :func:`_gliner_extract_entities`.

    ONE model call for many sentences instead of one call per sentence.
    Approved 2026-09-01 (option A) as a STRUCTURAL restoration: measured
    output-INVARIANT on 300- and 600-sentence JNJ samples (405 distinct
    entities either way), so this changes latency and nothing else.

    ``batch_size=8`` is MEASURED, not assumed: on 500 JNJ sentences, 8 runs in
    15.0-16.5s against 17.5-19.0s at 16, 19.1s at 4 and 21.2s at 64, with an
    identical 318 distinct entities at every size. Bigger batches lose to
    padding waste -- a 10-K's sentence lengths vary enormously, and a batch is
    padded to its longest member.

    Returns one result list per input, positionally aligned, so a caller can
    swap the loop for this call without re-deriving which sentence a detection
    came from. Degradation is reported exactly as the per-sentence path reports
    it, and falls back to empty lists rather than a short list — a caller
    zipping results against sentences must never silently misalign.
    """
    if not labels:
        raise ValueError(
            "_gliner_extract_entities_batch: labels is required and non-empty."
        )
    if not sentence_texts:
        return []
    tool = _get_gliner_tool()
    if tool is None:
        logger.warning("[FANOUT-GLINER] GLiNER tool unavailable — detection produced []")
        record_degradation(
            kind=DetectionErrorKind.MODEL_LOAD,
            stage="gliner_tool_unavailable",
            detail="GLiNER tool could not be constructed; batch returned []",
        )
        return [[] for _ in sentence_texts]
    _record_threshold(threshold)
    try:
        model = tool._load_model()
        # Every input over the model's limit is expanded into its
        # windows; the batch runs over the windows and each input's hits are
        # merged back from its own windows below, so alignment is unchanged.
        reads = [as_read(t) for t in sentence_texts]
        bounds_per = [_window_bounds(model, t) if t else [(0, 0, 0, 1)]
                      for t in reads]
        for bounds in bounds_per:
            _note_windows(stats, bounds)
        flat = [t[a:b] if len(bounds) > 1 else t
                for t, bounds in zip(reads, bounds_per)
                for a, b, _f, _o in bounds]
        raw_flat = model.batch_predict_entities(
            flat, list(labels), threshold=threshold,
            batch_size=batch_size,
        )
        raw_batches = None
        if raw_flat is not None and len(raw_flat) == len(flat):
            raw_batches, at = [], 0
            for bounds in bounds_per:
                chunk_ = list(raw_flat[at:at + len(bounds)])
                at += len(bounds)
                raw_batches.append(chunk_[0] if len(bounds) == 1
                                   else _merge_windows(bounds, chunk_))
        else:
            raw_batches = list(raw_flat or [])
    except Exception as e:
        logger.warning("[FANOUT-GLINER] Batch detection failed: %s", e)
        record_degradation(
            kind=DetectionErrorKind.MODEL_PREDICT,
            stage="gliner_batch_predict_entities",
            exc=e,
            detail="GLiNER batch predict raised; batch contributed []",
        )
        return [[] for _ in sentence_texts]
    note_model(tool)

    out: List[List[Dict[str, Any]]] = []
    for source, raw in zip(sentence_texts, raw_batches):
        mapped = []
        for ent in raw or ():
            # The batch API returns the library's own key names ("start"/"end"/
            # "label"/"score"), where tool.detect_entities remaps them. Read
            # both so this path yields the SAME dict shape as its per-sentence
            # sibling -- a caller must not be able to tell them apart.
            mapped.append({
                "text": as_written(source, ent.get("char_start", ent.get("start")),
                                   ent.get("char_end", ent.get("end")), ent.get("text")),
                "start": ent.get("char_start", ent.get("start")),
                "end": ent.get("char_end", ent.get("end")),
                "gliner_type": ent.get("entity_type", ent.get("label")),
                "gliner_confidence": ent.get("confidence", ent.get("score")),
                "discovery_mode": "gliner",
                **({"gliner_window": ent["gliner_window"]} if "gliner_window" in ent else {}),
            })
        out.append(mapped)
    if len(out) != len(sentence_texts):
        # Alignment is the contract. A short batch is a defect, not a shortfall
        # to absorb silently.
        #
        # This was the LAST silent
        # path in this function. Its two siblings above — tool unavailable, and
        # predict raising — have recorded a degradation since 8db25b5, but this
        # one returned empty lists with only a log line. The consequence is the
        # exact mis-typing 8db25b5 was written to end: the binding then emits
        # ``model_detection no_op`` "GLiNER contributed 0 marker(s)", which is
        # what a document with genuinely no entities also produces.
        #
        # It needs its OWN signal rather than leaning on the per-cell placement
        # check, because on this path the model DID load and IS placed — the
        # placement check correctly stays quiet, and would keep the failure
        # invisible if this were the only guard.
        logger.warning(
            "[FANOUT-GLINER] batch returned %d results for %d inputs; refusing "
            "to misalign", len(out), len(sentence_texts),
        )
        record_degradation(
            kind=DetectionErrorKind.MODEL_PREDICT,
            stage="gliner_batch_misaligned",
            detail=(
                f"GLiNER batch returned {len(out)} result list(s) for "
                f"{len(sentence_texts)} input sentence(s); the batch was discarded "
                f"rather than misaligned, so this step contributed [] for every "
                f"sentence. The model loaded and ran — a placement check cannot "
                f"see this"
            ),
        )
        return [[] for _ in sentence_texts]
    return out
