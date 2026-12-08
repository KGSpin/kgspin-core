"""Graph-aware extraction contracts.

This module defines the handoff dataclasses and utility-gate types that let
a caller render extraction **graph-stateful**: given a base KG, a hub
registry, a bundle's linking prompt, and a source-ref, the extractor will
prefer linking over invention, label cross-hub relations as bridges, and
apply a utility gate that caps low-signal enrichment.

Public surface (also re-exported from `kgspin_core.execution.extractor`):

  - HubEntry           — hub-registry row, shape mirrors admin /registry/hubs.
  - SourceRef          — provenance handle for an article/filing.
  - ExtractionContext  — per-extraction handoff carrying base_kg + registry.
  - UtilityGate        — Protocol for commit-decisions on candidate edges.
  - HybridUtilityGate  — default gate implementing the approved commit formula.
  - HubRelevanceCounter— process-local, lock-guarded frequency counter.

Backward compat is MANDATORY: when `extraction_context=None`, the extractor
does not touch any of this machinery.

Naming note (import convention): this module's
`ExtractionContext` collides in name with
`kgspin_core.models.lineage.ExtractionContext` (token-level provenance).
They live in different modules; prefer module-level aliased imports
(`from kgspin_core.execution import graph_aware as ga; ga.ExtractionContext(...)`)
when both types appear in the same file.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

__all__ = [
    "HubEntry",
    "SourceRef",
    "ExtractionContext",
    "UtilityGate",
    "HybridUtilityGate",
    "HubRelevanceCounter",
    "hub_relevance_counter",
    "DEFAULT_TOP_N_HUBS",
]

DEFAULT_TOP_N_HUBS: int = 20


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


#: Reserved hub-row keys — everything else in an admin `/registry/hubs` row is
#: a registry IDENTIFIER and lands in :attr:`HubEntry.identifiers` verbatim.
_HUB_RESERVED_KEYS: frozenset[str] = frozenset({
    "canonical_name", "aliases", "entity_type", "source_bundles", "domain",
})


@dataclass(frozen=True)
class HubEntry:
    """A single hub row from the admin `/registry/hubs` endpoint.

    Field names mirror the admin JSON verbatim so deserialization is trivial.
    Sequence-valued fields (`aliases`,
    `source_bundles`) are tuples so the dataclass stays hashable and frozen.

    This
    dataclass used to declare ``ticker: str | None`` and ``cik: str | None``
    as FIRST-CLASS fields. A securities ticker and an SEC Central Index Key
    are one regulator's identifier scheme, and giving them dataclass slots
    made every consumer's hub row carry two empty finance columns while a
    clinical consumer's NCT id or a research consumer's ORCID had nowhere to
    go at all. They are two entries in :attr:`identifiers` now — a generic
    ``{scheme: value}`` map — so the engine carries identifier schemes it has
    never heard of, which is the point.
    """

    canonical_name: str
    aliases: tuple[str, ...]
    entity_type: str
    source_bundles: tuple[str, ...]
    domain: str
    #: Registry identifiers, ``{scheme: value}``, sorted for hashability and
    #: determinism. Stored as a tuple of pairs because the dataclass is frozen
    #: and hashable and a Mapping is neither.
    identifiers: tuple[tuple[str, str], ...] = ()

    @property
    def identifier_map(self) -> dict[str, str]:
        """The identifiers as a plain ``{scheme: value}`` dict."""
        return dict(self.identifiers)

    @classmethod
    def from_json(cls, payload: Mapping[str, Any]) -> "HubEntry":
        """Build a HubEntry from a single admin JSON row.

        Coerces list-shaped `aliases` / `source_bundles` to tuples. Every
        non-reserved scalar key becomes an entry in ``identifiers`` — so a
        row carrying ``ticker``/``cik`` and a row carrying ``nct``/``orcid``
        are handled by the same code, as required.
        """
        identifiers = tuple(sorted(
            (str(k), str(v))
            for k, v in payload.items()
            if k not in _HUB_RESERVED_KEYS
            and v is not None
            and not isinstance(v, (list, tuple, dict, set))
        ))
        return cls(
            canonical_name=str(payload["canonical_name"]),
            aliases=tuple(payload.get("aliases") or ()),
            entity_type=str(payload["entity_type"]),
            source_bundles=tuple(payload.get("source_bundles") or ()),
            domain=str(payload["domain"]),
            identifiers=identifiers,
        )


@dataclass(frozen=True)
class SourceRef:
    """Provenance handle for a single extracted article / filing."""

    kind: str         # e.g. "news_article", "filing", "press_release"
    origin: str       # e.g. "reuters", "sec.gov"
    article_id: str   # stable identifier
    fetched_at: str   # ISO 8601 UTC — caller sorts by this for determinism


@dataclass(frozen=True)
class ExtractionContext:
    """Per-extraction graph-aware handoff.

    The pinned 4-field shape is `(base_kg, hub_registry,
    cross_hub_linking_prompt, source_ref)`. Two optional fields are added in
    Wave I, both justified by VP-Eng conditions:

    - `cross_hub_relations` (D1) — the bundle's cross-hub relation catalog.
      When empty, bridge labeling falls back to "any hub-hub relation is a
      bridge". Populated by the caller from the Wave-H bundle YAML until
      kgspin-interface exposes `relation_kind` on `RelationshipPattern`
      natively.

    - `fuzzy_link_max_edit_distance` (D7) — Levenshtein threshold for fuzzy
      entity-link candidates. Default 2 preserves the v1 behavior;
      per-call tuning lets news-financial and news-healthcare dial in
      different sensitivities.

    Byte-compatibility: constructing with only the 4 pinned fields produces
    defaults that reproduce pre-deviation behavior.
    """

    base_kg: Mapping[str, Any]
    hub_registry: tuple[HubEntry, ...]
    # Renamed from ``intel_linking_prompt``. It sits beside
    # ``cross_hub_relations`` below and names
    # the same concept those relations do; the old name said "intel", which
    # described neither the input nor the output.
    cross_hub_linking_prompt: str | None
    source_ref: SourceRef | None
    cross_hub_relations: frozenset[str] = frozenset()
    fuzzy_link_max_edit_distance: int = 2


# ---------------------------------------------------------------------------
# Utility gate
# ---------------------------------------------------------------------------


@runtime_checkable
class UtilityGate(Protocol):
    """Commit-decision protocol for candidate relationship edges.

    Implementations decide, per edge, whether it should enter the final
    `ExtractionResult`. `emitted_so_far` is the in-order tail of already-
    committed edges so the gate can enforce budgets.
    """

    def should_commit(
        self,
        edge: Mapping[str, Any],
        base_kg: Mapping[str, Any],
        emitted_so_far: Sequence[Mapping[str, Any]],
    ) -> bool: ...


class HybridUtilityGate:
    """Default gate — the approved commit formula.

    - Cross-hub bridges always commit (`gain = 1.0`), regardless of budget.
    - Enrichment edges commit iff `gain > 0` AND cumulative enrichment count
      < `max_enrichment_edges`.

    `gain` for an enrichment edge degrades linearly with the current degree
    of its hub endpoint:

        gain = max(0, 1 - current_hub_degree / hub_degree_cap)

    An enrichment edge at a hub already at `hub_degree_cap` neighbors
    contributes `gain = 0` and is rejected.
    """

    def __init__(
        self,
        *,
        max_enrichment_edges: int = 50,
        hub_degree_cap: int = 200,
    ) -> None:
        if max_enrichment_edges < 0:
            raise ValueError("max_enrichment_edges must be non-negative")
        if hub_degree_cap <= 0:
            raise ValueError("hub_degree_cap must be positive")
        self.max_enrichment_edges = max_enrichment_edges
        self.hub_degree_cap = hub_degree_cap

    def current_hub_degree(
        self,
        edge: Mapping[str, Any],
        base_kg: Mapping[str, Any],
    ) -> int:
        """Count edges in `base_kg.relationships` adjacent to this edge's hub
        endpoint. "Hub endpoint" = whichever of (subject, object) carries a
        `hub_ref`. If both are hubs, the edge is a bridge and this function
        is not called in the commit path.
        """
        hub_id: str | None = None
        subject_hub = (edge.get("subject_hub_ref") or {}).get("canonical_name")
        object_hub = (edge.get("object_hub_ref") or {}).get("canonical_name")
        hub_id = subject_hub or object_hub
        if not hub_id:
            return 0
        rels = base_kg.get("relationships") or []
        count = 0
        for rel in rels:
            subj = rel.get("subject")
            obj = rel.get("object")
            # Accept either string IDs or nested dicts with canonical_name.
            subj_name = subj.get("canonical_name") if isinstance(subj, Mapping) else subj
            obj_name = obj.get("canonical_name") if isinstance(obj, Mapping) else obj
            if subj_name == hub_id or obj_name == hub_id:
                count += 1
        return count

    def gain(
        self,
        edge: Mapping[str, Any],
        base_kg: Mapping[str, Any],
    ) -> float:
        if edge.get("is_cross_hub_bridge"):
            return 1.0
        degree = self.current_hub_degree(edge, base_kg)
        return max(0.0, 1.0 - degree / self.hub_degree_cap)

    def should_commit(
        self,
        edge: Mapping[str, Any],
        base_kg: Mapping[str, Any],
        emitted_so_far: Sequence[Mapping[str, Any]],
    ) -> bool:
        if edge.get("is_cross_hub_bridge"):
            return True
        if self.gain(edge, base_kg) <= 0.0:
            return False
        enrichment_so_far = sum(
            1 for e in emitted_so_far if not e.get("is_cross_hub_bridge")
        )
        return enrichment_so_far < self.max_enrichment_edges


# ---------------------------------------------------------------------------
# Hub-relevance counter (process-local, lock-guarded)
# ---------------------------------------------------------------------------


class HubRelevanceCounter:
    """Process-local frequency counter for hub-relevance ranking.

    Thread-safe within a single process (guarded by `threading.Lock`).
    Not shared across `ProcessPoolExecutor` workers — each worker starts
    fresh. A later version could share it (Redis or
    a dedicated relevance service).

    v1 ranking function: a simple count, bumped every time the hub tagger
    tags an entity with a given hub's `canonical_name`. Top-N for LLM
    prompt injection is `most_common(N)`.
    """

    def __init__(self) -> None:
        self._counter: Counter[str] = Counter()
        self._lock = threading.Lock()

    def bump(self, canonical_name: str, count: int = 1) -> None:
        with self._lock:
            self._counter[canonical_name] += count

    def top_n(self, n: int = DEFAULT_TOP_N_HUBS) -> list[tuple[str, int]]:
        """Return the top-N most-relevant hubs as (canonical_name, count)
        pairs, sorted by count descending. Ties broken by insertion order
        (Python's Counter / dict insertion-order guarantee)."""
        with self._lock:
            return self._counter.most_common(n)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return dict(self._counter)

    def reset(self) -> None:
        """Clear all counts. Intended for test isolation; production code
        should not call this."""
        with self._lock:
            self._counter.clear()


# Module-level singleton. Callers can still instantiate their own for
# tests / sandboxes, but the default-import path uses this shared instance.
hub_relevance_counter = HubRelevanceCounter()
