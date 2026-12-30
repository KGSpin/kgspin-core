"""Model-NER entity discovery: every DECLARED ``ner`` model, in process.

The module singleton (a hardcoded model
load that logged a warning and returned no hits when it failed) is gone. The models are the ones the step names, pinned,
loaded by :mod:`kgspin_core.execution.ner_models`; a failed load raises.
"""

from __future__ import annotations

import contextlib
import contextvars
import logging
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.capabilities.vocabularies import NER_SPAN_MERGE_RULES

logger = logging.getLogger(__name__)


#: `evidence_model_ner.span_merge` (flow knob): the MECHANICAL rule GROUPING overlapping hits of DIFFERENT declared models
#: before `merge` (§1) arbitrates the typing — grouping only, never a span rewrite.
#: Inert with one `ner` model — spaCy never
#: emits two overlapping entities from one doc.
SPAN_MERGE_RULES = NER_SPAN_MERGE_RULES
DEFAULT_SPAN_MERGE = "exact_or_containment_longest"

#: The dropped-label vote (per pair): while a sink is bound, every label a named model puts
#: on a text — MAPPED or DROPPED — is appended to it as ``{text_index, start, end, text, label, model, target}``
#: (``target`` = the label's declared parent, or ``drop``), offsets relative to that text. Read by the producers
#: that carry the spans to the label votes (`spine_bindings._cast_label_votes`). Unbound (every run that declares
#: no label-vote weight), nothing is recorded and every hit is the one it always was.
_LABEL_SINK: contextvars.ContextVar = contextvars.ContextVar("ner_label_sink", default=None)


@contextlib.contextmanager
def collect_label_spans() -> Iterator[List[Dict[str, Any]]]:
    """Bind a fresh label sink for the calls made inside the block; yields the list it fills."""
    sink: List[Dict[str, Any]] = []
    token = _LABEL_SINK.set(sink)
    try:
        yield sink
    finally:
        _LABEL_SINK.reset(token)


def _relates(rule: str, a: Tuple[int, int], b: Tuple[int, int]) -> bool:
    if rule.startswith("exact_or_containment"):
        return (a[0] <= b[0] and b[1] <= a[1]) or (b[0] <= a[0] and a[1] <= b[1])
    if rule.startswith("any_overlap"):
        return a[0] < b[1] and b[0] < a[1]
    return a == b


def _merge_model_hits(hits: List[Tuple[int, Dict[str, Any]]], rule: str,
                      merge: str) -> List[Dict[str, Any]]:
    """GROUP overlapping hits of different models (``rule``), then apply ``merge``.

    GROUP ONLY: every member KEEPS ITS OWN SPAN. A
    group is never a span rewrite — a short hit contained in a longer one is not lifted
    onto the container, so vote attribution excludes a sub-span vote exactly as it
    does for one model (a second model's one-token hit inside another model's longer
    span casts nothing there).
    ``vote`` keeps every member; ``priority`` keeps only the earliest-declared model's
    member(s) of a group (later models fill spans no earlier model touched). The rule's
    ``_longest`` / ``_first`` suffix names the group's REPRESENTATIVE span, recorded as
    ``group_span`` — provenance, never the span a vote is cast on. ``hits`` is
    ``[(model_rank, hit)]``."""
    if rule not in SPAN_MERGE_RULES:
        raise ValueError(f"span_merge {rule!r} is not one of {list(SPAN_MERGE_RULES)}")
    n = len(hits)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if hits[i][0] != hits[j][0] and _relates(
                    rule, (hits[i][1]["start"], hits[i][1]["end"]),
                    (hits[j][1]["start"], hits[j][1]["end"])):
                parent[find(i)] = find(j)
    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    out: List[Tuple[Tuple[int, int, int], Dict[str, Any]]] = []
    for members in groups.values():
        if rule.endswith("_first"):
            lead = min(members, key=lambda i: (hits[i][0], -(hits[i][1]["end"] - hits[i][1]["start"])))
        else:
            lead = min(members, key=lambda i: (-(hits[i][1]["end"] - hits[i][1]["start"]), hits[i][0]))
        keep = members
        if merge == "priority":
            top = min(hits[i][0] for i in members)
            keep = [i for i in members if hits[i][0] == top]
        for i in keep:
            rank, hit = hits[i]
            h = dict(hit)
            if len(members) > 1:
                h["span_group"] = sorted({hits[k][1]["ner_model"] for k in members})
                h["group_span"] = [hits[lead][1]["start"], hits[lead][1]["end"]]
            out.append(((h["start"], -h["end"], rank), h))
    out.sort(key=lambda r: r[0])
    return [h for _k, h in out]


def _spacy_extract_entities(
    sentence_text: str,
    label_map: Optional[Mapping[str, str]] = None,
    *,
    span_merge: str = DEFAULT_SPAN_MERGE,
) -> List[Dict[str, Any]]:
    """Extract entities from a sentence using spaCy NER as primary discovery.

    Returns entity dicts in the same format as _greedy_extract_entities():
    {"text", "start", "end"} plus "spacy_type".

    The spaCy label→type mapping is bundle-driven (the SSOT,
    ``bundle.ontology.label_projection``, via
    :func:`kgspin_core.execution.spacy_label_aliases.build_spacy_label_plan`).
    The hardcoded ``_SPACY_FANOUT_TYPE_MAP`` (which routed ``WORK_OF_ART →
    PRODUCT``) is gone. A spaCy label the bundle does not declare is dropped —
    so ``WORK_OF_ART`` no longer surfaces unless a bundle opts in. ``label_map``
    is ``{spaCy label: canonical TYPE_ID}``; an empty/None map drops every
    label (no in-code default).

    A label's value may instead be its DISTRIBUTION,
    ``((TYPE_ID, prior), …)`` (``SpacyLabelPlan.label_map``). The hit then
    carries ``spacy_distribution`` beside ``spacy_type`` (its first type), and
    the casting site casts one vote per type
    (:func:`kgspin_core.execution.spacy_label_aliases.spacy_votes`). A plain
    ``TYPE_ID`` value produces exactly the dict it always has.
    """
    return _spacy_extract_batch([sentence_text], label_map, span_merge=span_merge)[0]


def _spacy_extract_batch(
    texts: Sequence[str],
    label_map: Optional[Mapping[str, str]] = None,
    *,
    span_merge: str = DEFAULT_SPAN_MERGE,
    batch_sentences: int = 1,
) -> List[List[Dict[str, Any]]]:
    """:func:`_spacy_extract_entities` over many texts, one hit list per text.

    Every ``ner`` model of the run's
    named set (:mod:`kgspin_core.execution.ner_models`, bound for each step)
    is called in process, the same way: a model label reaches a PARENT through
    the bundle's ``label_map`` (``drop`` = dropped), and the parent
    reaches its type(s) through ``label_map`` here (the projection, keyed by
    parent). With one model the hits are exactly the ones it always produced;
    with several, overlapping hits of different models are GROUPED by
    ``span_merge`` (each keeps its own span) and the set's ``merge`` decides
    whose votes count.
    ``batch_sentences > 1`` feeds the model through ``nlp.pipe`` — throughput
    only (asserted output-invariant).
    """
    from .._diagnostic_logger import emit as _diag_emit, is_enabled as _diag_on
    from ..ner_models import active_model_set, ner_pipeline
    label_map = label_map or {}
    model_set = active_model_set()
    models = model_set.ner_models
    multi = len(models) > 1
    per_text: List[List[Tuple[int, Dict[str, Any]]]] = [[] for _ in texts]
    for rank, entry in enumerate(models):
        nlp = ner_pipeline(entry)
        docs: List[Any] = []
        if batch_sentences > 1:
            try:
                docs = list(nlp.pipe(list(texts), batch_size=int(batch_sentences)))
            except Exception as e:  # noqa: BLE001 - as the per-text path below
                from kgspin_core.surface.refusal import record_swallow
                record_swallow('execution.ner.spacy._spacy_extract_batch', e)
                logger.debug("[FANOUT-SPACY] NLP pipe failed: %s", e)
                docs = []
        if not docs:
            for t in texts:
                try:
                    docs.append(nlp(t))
                except Exception as e:  # noqa: BLE001
                    from kgspin_core.surface.refusal import record_swallow
                    record_swallow('execution.ner.spacy._spacy_extract_entities', e)
                    logger.debug("[FANOUT-SPACY] NLP failed: %s", e)
                    docs.append(None)
        for i, doc in enumerate(docs):
            if doc is None:
                continue
            for ent in doc.ents:
                hit = _hit(entry, ent, label_map, multi, _diag_on, _diag_emit, text_index=i,
                           written=texts[i][ent.start_char:ent.end_char])
                if hit is not None:
                    per_text[i].append((rank, hit))
    if not multi:
        return [[h for _r, h in hits] for hits in per_text]
    return [_merge_model_hits(hits, span_merge, model_set.merge) for hits in per_text]


def _hit(entry: Any, ent: Any, label_map: Mapping[str, Any], multi: bool,
         _diag_on: Any, _diag_emit: Any, *, written: str, text_index: Optional[int] = None
         ) -> Optional[Dict[str, Any]]:
    """One model entity as a hit, or None (its label dropped or unprojected). ``written``: the entity as the text
    writes it (the model reads one form of an apostrophe)."""
    parent = entry.parent_of(ent.label_)
    if ent.label_ not in entry.label_map:
        from kgspin_core.provenance.models_ran import note_unmapped_label
        note_unmapped_label(entry.ref, ent.label_)
    _sink = _LABEL_SINK.get()
    if _sink is not None:
        _sink.append({"text_index": text_index, "start": int(ent.start_char), "end": int(ent.end_char),
                      "text": written, "label": ent.label_, "model": entry.name,
                      "target": "drop" if parent is None else parent})
    mapped_type = label_map.get(parent) if parent is not None else None
    distribution = None
    if isinstance(mapped_type, tuple):
        distribution, mapped_type = mapped_type, mapped_type[0][0]
    model_extra = {"ner_model": entry.name} if multi else {}
    if mapped_type is None:
        if _diag_on():
            _diag_emit(
                surface="A_spacy_ner",
                event="reject",
                span_text=written,
                ner_tag=ent.label_,
                type_in=ent.label_,
                type_out=None,
                reason_code="spacy_label_unmapped",
                reason_message=(
                    f"spaCy label '{ent.label_}' not declared in bundle.ontology.label_projection"
                    if parent is not None or ent.label_ not in entry.label_map else
                    f"model label '{ent.label_}' of {entry.ref} dropped by the bundle's label_map"),
                char_offset=[ent.start_char, ent.end_char],
                extra={"offset_basis": "sentence", **model_extra},
            )
        # The diagnostic above is OFF by default, so a
        # dropped hit was silent. One item per dropped hit, offsets sentence-relative.
        from kgspin_core.surface.refusal import record_suppression
        record_suppression(
            "spacy_label_drop",
            "a spaCy hit whose label the bundle maps to nothing (or a declared label_map drops) "
            "is discarded at the wrapper",
            [{"surface": written, "span": [int(ent.start_char), int(ent.end_char)],
              "span_basis": "sentence", "text_index": text_index, "label": ent.label_,
              "model": entry.name,
              "rule": ("ontology.label_projection" if parent is not None else "ner_models.label_map"),
              "reason_code": "spacy_label_unmapped"}])
        return None
    if _diag_on():
        _diag_emit(
            surface="A_spacy_ner",
            event="accept",
            span_text=written,
            ner_tag=ent.label_,
            type_in=ent.label_,
            type_out=mapped_type,
            char_offset=[ent.start_char, ent.end_char],
            extra={"offset_basis": "sentence", **model_extra,
                   **({"subtype_prior": [list(p) for p in distribution]}
                      if distribution else {})},
        )
    hit = {
        "text": written,
        "start": ent.start_char,
        "end": ent.end_char,
        "spacy_type": mapped_type,
        "discovery_mode": "spacy",
    }
    if distribution:
        hit["spacy_distribution"] = distribution
        hit["spacy_label"] = ent.label_
    if multi:
        hit["ner_model"] = entry.name
        hit["ner_label"] = ent.label_
    return hit
