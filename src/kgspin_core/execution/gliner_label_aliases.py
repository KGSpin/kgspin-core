"""GLiNER zero-shot label aliases.

The F1 forensics on a clinical bundle (finding 2) pinned the failure: the
rapid typer's zero-shot GLiNER labels are
derived VERBATIM from bundle type ids, and ``COMMERCIAL_OFFERING`` is a poor
zero-shot label for an obscure drug name (``dronedarone`` → COMPANY 0.50 or
missed entirely), while the type id itself cannot change — it is the
world-graph join key shared with the financial spine.

This module decouples the zero-shot label TEXT from the type ID. A bundle
declares::

    gliner_label_aliases:
      COMMERCIAL_OFFERING: ["drug", "medication", "pharmaceutical product"]

GLiNER is then queried with the verbatim type ids PLUS the alias texts, and
every alias hit is mapped back to its canonical TYPE_ID before any downstream
consumer sees it. A bundle that declares NO aliases produces a query-label
list identical to the legacy ``list(entity_types)`` — the no-alias = no-change
pin (T4 financial parity).

TWO-PASS UNION (the strictly-additive guarantee). GLiNER is a competitive
decoder: appending alias label texts to the canonical-id label set in a
SINGLE ``predict_entities`` call shifts the argmax for EVERY span and can
*remove* a hit the canonical labels alone produced (measured: ``isavuconazole``
typed COMPANY under the 4 type ids vanishes entirely once "drug"/"medication"
are appended). That is a true-positive regression the vp-ds amendment forbids.
So a bundle with aliases runs TWO passes and unions them:

  * **base pass** — the canonical type ids ALONE. Byte-identical to the
    no-alias behavior, so every entity the legacy path surfaced survives.
  * **alias pass** — the alias texts ALONE, hits mapped to their canonical
    TYPE_ID. Surfaces drug names the type-id label misses (``dronedarone``).
  * **merge — base wins per span.** A span the base pass already typed keeps
    its base verdict (the canonical labels are the authoritative contract);
    an alias hit is added only when its span does not overlap a base hit.

This makes aliases STRICTLY ADDITIVE: ``base ⊆ result`` always. A no-alias
bundle has an empty alias-label set, so only the base pass runs — the
``predict_entities`` call is byte-identical to the legacy single-call path
(the financial-parity pin).

Fold rule (vp-eng MINOR amendment, asserted mathematically in unit tests):

* **span level — max-over-aliases.** Within the alias pass, when the same
  (start, end) span scores under more than one alias of the same canonical
  type, the folded confidence is ``max`` over those per-alias scores: it
  equals one of the model's own calibrated outputs, stays in [0, 1] by
  construction, and is never additive across overlapping aliases. (``max``
  rather than a noisy-OR or sum: GLiNER per-label scores are NOT independent
  evidence — aliases are paraphrases of one hypothesis, so combining them
  multiplicatively or additively would manufacture confidence from
  rephrasing. The strongest paraphrase IS the model's belief.)
* **vote level — canonical-id mapping.** Observations entering the existing
  superposition voting are label-mapped to the canonical TYPE_ID first, so
  the voting machinery itself is untouched; same-type votes keep flowing
  through ``consolidate_signals``'s agreement-discounted mean, which is
  bounded by the max vote (mean ≤ max — never additive).

Loud-failure discipline (Tenet 1 — no silent fallbacks): alias declarations
that reference unknown type ids, are empty, or collide (one label text
claiming two different canonical types, or shadowing a different type's id)
raise ``ValueError`` at plan construction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

__all__ = [
    "GlinerLabelPlan",
    "build_gliner_label_plan",
    "build_alias_label_map",
    "fold_alias_hits",
    "merge_two_pass_hits",
    "map_alias_observations",
]


@dataclass(frozen=True)
class GlinerLabelPlan:
    """The label vocabulary for one bundle's GLiNER queries.

    ``base_labels`` — the canonical entity-type ids (GLiNER pass 1; identical
    to the legacy verbatim label list).
    ``alias_labels`` — the alias texts only (GLiNER pass 2). Empty for a
    no-alias bundle, in which case only the base pass runs.
    ``query_labels`` — ``base_labels + alias_labels`` (retained for callers
    that want one combined list / for back-compat).
    ``label_to_type`` — casefolded alias text → canonical TYPE_ID.
    """

    base_labels: Tuple[str, ...] = ()
    alias_labels: Tuple[str, ...] = ()
    query_labels: Tuple[str, ...] = ()
    label_to_type: Mapping[str, str] = field(default_factory=dict)


def build_alias_label_map(bundle: Any) -> Dict[str, str]:
    """Read ``bundle.gliner_label_aliases`` into a casefolded label→type map.

    Validates internal consistency only (collisions); type-id membership is
    validated by :func:`build_gliner_label_plan` at the query-construction
    sites, where the entity-type vocabulary is in hand.
    """
    # Served by `NativeBundle.gliner_label_aliases` from the
    # v6.3.13 artifact's top-level key (absent -> {}), and by kgspin-interface's
    # `Bundle.gliner_label_aliases` for a consumer's bundle — so this is a
    # DIRECT read, the cutover's shape for a served key.
    raw = bundle.gliner_label_aliases or {}
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"gliner_label_aliases must be a mapping of TYPE_ID -> [label "
            f"texts]; got {type(raw).__name__}"
        )
    label_to_type: Dict[str, str] = {}
    for type_id, aliases in raw.items():
        type_id = str(type_id).strip()
        if not type_id:
            raise ValueError("gliner_label_aliases: empty TYPE_ID key")
        if isinstance(aliases, str):
            aliases = [aliases]
        if not isinstance(aliases, (list, tuple)) or not aliases:
            raise ValueError(
                f"gliner_label_aliases[{type_id!r}] must be a non-empty "
                f"list of label texts; got {aliases!r}"
            )
        for alias in aliases:
            alias = str(alias).strip()
            if not alias:
                raise ValueError(
                    f"gliner_label_aliases[{type_id!r}] contains an empty "
                    f"alias text"
                )
            key = alias.casefold()
            prior = label_to_type.get(key)
            if prior is not None and prior != type_id:
                raise ValueError(
                    f"gliner_label_aliases: alias text {alias!r} is claimed "
                    f"by both {prior!r} and {type_id!r} — alias texts must "
                    f"map to exactly one canonical type"
                )
            if key == type_id.casefold():
                # An alias equal to its own type id is a harmless no-op.
                continue
            label_to_type[key] = type_id
    return label_to_type


def build_gliner_label_plan(
    bundle: Any,
    entity_types: Sequence[str],
) -> GlinerLabelPlan:
    """Build the GLiNER query-label plan for one bundle.

    ``entity_types`` is the legacy verbatim label list (the bundle's
    entity-type vocabulary, via ``_get_entity_types_from_bundle``). Alias
    texts are APPENDED to it — the canonical ids stay queryable, so surfaces
    that already type correctly under the raw id (pembrolizumab →
    COMMERCIAL_OFFERING) keep their existing behavior and aliases can only
    add or strengthen hits, never remove them.
    """
    label_to_type = build_alias_label_map(bundle)
    base = [str(t) for t in entity_types]
    if not label_to_type:
        return GlinerLabelPlan(
            base_labels=tuple(base),
            alias_labels=(),
            query_labels=tuple(base),
            label_to_type={},
        )

    known = {t.casefold(): t for t in base}
    for key, type_id in label_to_type.items():
        if type_id not in base:
            raise ValueError(
                f"gliner_label_aliases declares aliases for {type_id!r}, "
                f"which is not in the bundle's entity-type vocabulary "
                f"{sorted(base)} — the TYPE_ID is the world-graph join key "
                f"and must be a declared entity type"
            )
        shadowed = known.get(key)
        if shadowed is not None and shadowed != type_id:
            raise ValueError(
                f"gliner_label_aliases: alias text {key!r} for {type_id!r} "
                f"shadows the distinct entity type {shadowed!r}"
            )

    alias_labels: List[str] = []
    seen = set(known)
    # Second read site of the same key — see build_alias_label_map.
    for type_id_raw, aliases in (bundle.gliner_label_aliases or {}).items():
        alias_list = [aliases] if isinstance(aliases, str) else aliases
        for alias in alias_list:
            alias = str(alias).strip()
            key = alias.casefold()
            if key in seen or key not in label_to_type:
                continue
            seen.add(key)
            alias_labels.append(alias)
    return GlinerLabelPlan(
        base_labels=tuple(base),
        alias_labels=tuple(alias_labels),
        query_labels=tuple(base) + tuple(alias_labels),
        label_to_type=label_to_type,
    )


def fold_alias_hits(
    hits: List[Dict[str, Any]],
    label_to_type: Mapping[str, str],
    *,
    type_key: str = "gliner_type",
    confidence_key: str = "gliner_confidence",
    start_key: str = "start",
    end_key: str = "end",
) -> List[Dict[str, Any]]:
    """Span-level max-over-aliases fold for GLiNER hit dicts.

    Maps each hit's label through ``label_to_type`` (identity for canonical
    ids and unaliased labels), then collapses hits sharing the same
    ``(start, end, canonical_type)`` to the single highest-confidence one.
    The original winning label text is preserved on ``gliner_query_label``
    for lineage when it differs from the canonical id. With an empty map
    the input list is returned unchanged (same objects — no-alias parity).
    """
    if not label_to_type:
        return hits
    best: Dict[Tuple[Any, Any, Any], Dict[str, Any]] = {}
    order: List[Tuple[Any, Any, Any]] = []
    for hit in hits:
        label = hit.get(type_key)
        mapped: Optional[str] = label
        if isinstance(label, str):
            mapped = label_to_type.get(label.casefold(), label)
        key = (hit.get(start_key), hit.get(end_key), mapped)
        confidence = hit.get(confidence_key) or 0.0
        current = best.get(key)
        if current is None:
            folded = dict(hit)
            if mapped != label:
                folded[type_key] = mapped
                folded["gliner_query_label"] = label
            best[key] = folded
            order.append(key)
        elif confidence > (current.get(confidence_key) or 0.0):
            current[confidence_key] = confidence
            if mapped != label:
                current["gliner_query_label"] = label
    return [best[k] for k in order]


def merge_two_pass_hits(
    base_hits: List[Dict[str, Any]],
    alias_hits: List[Dict[str, Any]],
    label_to_type: Mapping[str, str],
    *,
    type_key: str = "gliner_type",
    confidence_key: str = "gliner_confidence",
    start_key: str = "start",
    end_key: str = "end",
) -> List[Dict[str, Any]]:
    """Union a base-label pass with an alias-label pass — base wins per span.

    The strictly-additive guarantee: every base hit is kept verbatim (the
    canonical type ids are authoritative), and an alias hit is appended ONLY
    when its ``(start, end)`` span does not coincide with a base hit. Alias
    hits are first canonical-mapped and span-folded (max-over-aliases) via
    :func:`fold_alias_hits`. With an empty ``label_to_type`` (no aliases) the
    base list is returned unchanged — the no-alias = no-change path.
    """
    if not label_to_type:
        return base_hits
    folded_alias = fold_alias_hits(
        alias_hits, label_to_type,
        type_key=type_key, confidence_key=confidence_key,
        start_key=start_key, end_key=end_key,
    )
    base_spans = {(h.get(start_key), h.get(end_key)) for h in base_hits}
    out = list(base_hits)
    for hit in folded_alias:
        if (hit.get(start_key), hit.get(end_key)) in base_spans:
            continue  # base wins on span conflict
        out.append(hit)
    return out


def map_alias_observations(
    observations: Sequence[Tuple[str, float]],
    label_to_type: Mapping[str, str],
) -> List[Tuple[str, float]]:
    """Vote-level canonical-id mapping for ``(type_name, confidence)`` votes.

    Pure label mapping — the existing superposition consolidation
    (``consolidate_signals``'s agreement-discounted mean) handles pooling,
    so the folded score is bounded by the max vote and never additive.
    With an empty map the input is returned as-is.
    """
    if not label_to_type:
        return list(observations)
    mapped: List[Tuple[str, float]] = []
    for type_name, confidence in observations:
        canonical = type_name
        if isinstance(type_name, str):
            canonical = label_to_type.get(type_name.casefold(), type_name)
        mapped.append((canonical, confidence))
    return mapped
