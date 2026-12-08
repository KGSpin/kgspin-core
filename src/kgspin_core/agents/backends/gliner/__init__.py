"""GLiNER-based local NER backend — no LLM calls.

extracted from the legacy ``backends.py`` god-file.
Imports from ``.._base`` only; vendor-private helpers live in
``._helpers``.
"""

from __future__ import annotations

import json
from typing import Optional

from .._base import (
    BackendResult,
    BaseModelBackend,
    register_backend,
)
from ._helpers import (
    _attach_aliases,
    _build_gliner_coreference_map,
    _deduplicate_entities,
    _detect_domain_from_prompt,
    _extract_main_entity_hint_from_prompt,
    _extract_text_from_prompt,
    _find_entity_by_hint,
    _format_gliner_result,
    _select_main_entity,
)


@register_backend("gliner")
class GLiNERBackend(BaseModelBackend):
    """GLiNER-based local NER backend — no LLM calls.

    Runs entity extraction using GLiNER (308M params, zero-shot NER),
    then applies rule-based alias resolution and template coreference.
    Returns JSON matching the EXTRACTION_PROMPT response schema so
    HModuleAgent._parse_response() can consume it transparently.
    """

    def __init__(self, model: str = None, domain: str = "",
                 labels: list = None, negative_labels: set = None,
                 threshold: float = 0.50,
                 dotless_abbreviations: frozenset = frozenset(),
                 dotted_abbreviations: frozenset = frozenset(),
                 bundle=None):
        try:
            from ....tools.gliner_tool import get_gliner_tool
        except ImportError:
            raise ImportError(
                "GLiNER backend requires 'gliner' package. "
                "Install with: pip install gliner"
            )

        self._tool = get_gliner_tool(model_name=model or "urchade/gliner_medium-v2.1")
        self.model = model or "gliner_medium-v2.1"
        # Core is domain-agnostic — there is NO
        # built-in domain. The default is the domain-NEUTRAL empty sentinel
        # ("" == "no domain"), never a concrete domain like "financial".
        # Callers (the application / bundle) inject a concrete domain via
        # ``domain=`` if needed; in core this label only feeds
        # ``get_self_reference``, which ignores it (bundle tokens win).
        self.domain = domain
        # GLiNER
        # is zero-shot — the label vocabulary IS the schema contract.
        # Either explicit `labels=...` (test/agent paths) or a `bundle`
        # to derive from (production CLI / state_dump paths). Construction
        # with neither raises ValueError — no silent fallback to the
        # legacy ``["PERSON", "ORGANIZATION", ...]`` hardcoded list.
        # The canonical→alias
        # map decouples the zero-shot label TEXT from the type id. When a
        # bundle is supplied the backend queries GLiNER with type ids PLUS
        # declared alias texts and folds hits back to the canonical id
        # (max-over-aliases) in complete(). Empty map ⇒ legacy behavior.
        self._gliner_alias_map: dict = {}
        self._alias_labels: list = []
        if labels:
            self._labels = list(labels)
        elif bundle is not None:
            # MAP: the label vocabulary is the
            # artifact's DECLARED types — the CHILDREN of
            # `ontology.children_by_parent` (a parent is a family, never a
            # label) plus every type a relationship seat declares. The legacy
            # `entity_parent_types` / `relationship_constraints` reads are gone.
            from ....execution.gliner_label_aliases import build_gliner_label_plan
            derived = _declared_entity_types(bundle)
            if not derived:
                raise ValueError(
                    "GLiNERBackend: the bundle declares no entity types "
                    "(ontology.children_by_parent / relationships.<p> seat "
                    "types). Cannot derive the GLiNER label vocabulary; pass "
                    "`labels=...` explicitly."
                )
            _plan = build_gliner_label_plan(bundle, derived)
            # Pass 1 = base type ids (legacy behavior); the alias labels drive
            # the strictly-additive second pass in complete().
            self._labels = list(_plan.base_labels)
            self._alias_labels = list(_plan.alias_labels)
            self._gliner_alias_map = dict(_plan.label_to_type)
        else:
            raise ValueError(
                "GLiNERBackend requires either explicit `labels=...` or "
                "a `bundle` to derive labels from; got neither. The "
                "bundle is the single source of truth for the entity-"
                "type schema."
            )
        self._negative_labels = negative_labels or set()
        # Configurable GLiNER threshold (raised from 0.40 to 0.50 default)
        self._threshold = threshold
        # Bundle-sourced abbreviation sets for the per-sentence pre-split
        # below. Resolved by the caller from bundle.identity.linguistic_pack.vocabulary.dotless_abbreviations /
        # bundle.identity.linguistic_pack.vocabulary.dotted_abbreviations (passed via create_backend kwargs);
        # empty ⇒ no abbreviation masking in the GLiNER window pre-split.
        self._dotless_abbreviations = frozenset(dotless_abbreviations)
        self._dotted_abbreviations = frozenset(dotted_abbreviations)

    def complete(
        self,
        prompt: str,
        *,
        system_prompt: Optional[str] = None,  # noqa: ARG002  # protocol-conformance
        max_tokens: Optional[int] = None,  # noqa: ARG002  # protocol-conformance
        cache_key: Optional[str] = None,
        cached_prefix: Optional[str] = None,
        temperature: float | None = None,
        model: Optional[str] = None,
    ) -> BackendResult:
        # GLiNERBackend accepts max_tokens for
        # Protocol conformance but does not use it — GLiNER is a
        # discriminative NER model, not a generative LM.
        # cache_key / cached_prefix / temperature
        # also Protocol-conformance-only (GLiNER is stateless).
        # 5.2: `model` per-call override accepted but ignored —
        # GLiNER is a local NER model, not vendor-API governed by
        # the vendor alias registry. The instance's `self.model` (GLiNER
        # weights identifier) stays load-bearing.
        del cache_key, cached_prefix, temperature, model
        # Extract the document text from the prompt template
        text = _extract_text_from_prompt(prompt)
        if not text:
            return BackendResult(text="{}", tokens_used=0, model=self.model)

        # Pre-split text into sentences for GLiNER token window alignment.
        # GLiNER has a ~384 sub-word token window. Without splitting, chunks of
        # ~3000 chars (~450 sub-word tokens) are silently truncated.
        # ARCH: INTENTIONAL_BOUND — 150 is the
        # sentence-splitter token window for GLiNER input alignment,
        # NOT an LLM output cap. Do NOT remove under an "unbound
        # max_tokens" sweep.
        from ....utils.text import split_sentences
        sentences = split_sentences(
            text,
            max_tokens=150,
            dotless_abbreviations=self._dotless_abbreviations,
            dotted_abbreviations=self._dotted_abbreviations,
        )

        # 1. Run GLiNER per sentence, track cumulative char offset.
        # VP Refinement: cumulative tracking, NOT text.find() on every sentence —
        # avoids the "Duplicate Match" bug where identical sentences (e.g., repeated
        # headers in 10-K filings) cause find() to return wrong positions.
        # This offset correctness is critical for "Deep Linking".
        from ....models.lineage import ExtractionContext
        all_entities = []
        cumulative_offset = 0
        for sent in sentences:
            raw = self._tool.detect_entities(
                sent, labels=self._labels, threshold=self._threshold
            )
            # Strictly-additive
            # two-pass union. The base pass above is byte-identical to legacy;
            # a second alias-only pass surfaces drug names the type-id labels
            # miss, canonical-mapped and added only on spans the base pass did
            # not already claim (base wins). No-op when no aliases declared.
            if self._alias_labels:
                alias_raw = self._tool.detect_entities(
                    sent, labels=self._alias_labels, threshold=self._threshold
                )
                base_spans = {
                    (e.get("char_start"), e.get("char_end")) for e in raw
                }
                for ent in alias_raw:
                    span = (ent.get("char_start"), ent.get("char_end"))
                    if span in base_spans:
                        continue
                    label = ent.get("entity_type")
                    if isinstance(label, str):
                        ent["entity_type"] = self._gliner_alias_map.get(
                            label.casefold(), label
                        )
                    raw.append(ent)
            # Locate sentence in original text starting from cumulative position
            sent_start = text.find(sent, cumulative_offset)
            if sent_start == -1:
                sent_start = cumulative_offset  # fallback: use tracked position
            # Compute sentence hash for extraction provenance
            sent_hash = ExtractionContext.compute_sentence_hash(sent)
            # Correct char offsets to be relative to full text
            for ent in raw:
                ent["char_start"] = ent.get("char_start", 0) + sent_start
                ent["char_end"] = ent.get("char_end", 0) + sent_start
                # Attach ExtractionContext metadata
                ent_char_start = ent["char_start"]
                ent_char_end = ent["char_end"]
                ent["extraction_context"] = ExtractionContext(
                    trigger="gliner_ner",
                    trigger_label=ent.get("entity_type", ent.get("label", "")),
                    trigger_confidence=ent.get("confidence", ent.get("score", 0.0)),
                    char_start=ent_char_start,
                    char_end=ent_char_end,
                    sentence_hash=sent_hash,
                    at_sentence_start=(ent.get("char_start", 0) - sent_start <= 2),
                    at_sentence_end=(ent_char_end >= sent_start + len(sent) - 2),
                    token_before=ExtractionContext.extract_adjacent_token(
                        text, ent_char_start, ent_char_end, "before"),
                    token_after=ExtractionContext.extract_adjacent_token(
                        text, ent_char_start, ent_char_end, "after"),
                ).to_dict()
            all_entities.extend(raw)
            # Advance cumulative offset past this sentence
            cumulative_offset = sent_start + len(sent)

        # Filter out entities classified into negative (decoy) labels.
        # gliner_tool.detect_entities normalizes the upstream "label" field
        # to "entity_type"; using "label" here was a silent no-op.
        if self._negative_labels:
            all_entities = [
                e for e in all_entities
                if e.get("entity_type", "") not in self._negative_labels
            ]

        # 2. Deduplicate entities (same text, keep highest confidence)
        deduped = _deduplicate_entities(all_entities)

        # 3. Find aliases via string/acronym matching
        _attach_aliases(deduped, text)

        # 4. Use main_entity_hint as hard constraint when available.
        # VP Fix: _select_main_entity() heuristic can pick "SEC" or residual
        # FASB references instead of the actual company. When the caller provides
        # a hint (authoritative from CLI), use it directly.
        hint = _extract_main_entity_hint_from_prompt(prompt)
        if hint:
            main = _find_entity_by_hint(deduped, hint)
            if main is None:
                # Hint entity not detected by GLiNER — create synthetic entry
                main = {
                    "text": hint,
                    "entity_type": "ORGANIZATION",
                    "confidence": 0.95,
                    "char_start": 0,
                    "char_end": 0,
                    "aliases": [],
                    "count": text.lower().count(hint.lower()),
                }
        else:
            main = _select_main_entity(deduped, text)

        # 5. Detect domain from prompt and build coreference map
        domain = _detect_domain_from_prompt(prompt) or self.domain
        coref = _build_gliner_coreference_map(
            main["text"] if main else None, domain
        )

        # 6. Format as the JSON the HModuleAgent expects
        result_json = _format_gliner_result(main, deduped, coref)

        return BackendResult(
            text=json.dumps(result_json),
            tokens_used=0,
            model=self.model,
        )


def _declared_entity_types(bundle) -> list:
    """The artifact's declared entity types (MAP of the legacy derivation)."""
    types: set = set()
    try:
        families = bundle.ontology.children_by_parent or {}
        seats = {p: rel.anchor_scan for p, rel in bundle.relationships.items()}
    # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
    except Exception:  # noqa: BLE001 - a bundle without an ontology declares none
        families, seats = {}, {}
    for children in families.values():
        types.update(str(c) for c in (children or ()))
    for spec in seats.values():
        if isinstance(spec, dict):
            for seat in ("source", "target"):
                types.update(str(t) for t in (spec.get(seat) or ()))
    return sorted(t for t in types if t)
