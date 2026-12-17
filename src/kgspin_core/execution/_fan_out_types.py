"""Configuration dataclasses + lightweight types for the Emergent
extraction pipeline (Strategy D).

The legacy scorer's configs and results (``FanOutConfig``, ``ScoringConfig`` and its
``fan_out_*`` bundle reads, ``FanOutPassConfig/Result``, ``ScoredTriple``,
``AnchorDiagnostic``, ``ExtractionIntegrityError``, ``_bundle_extra_blocklist``)
are REMOVED with the orphaned ``_score_triples`` / ``_fan_out_slugs`` path; the
fan-out caps live on the flow policy (``birth_slugs.policy.top_k``,
``bind_relationships.policy.confidence_floor``).

This is a leaf module — no dependencies on other execution modules
beyond .types.SieveCandidate.

NOTE: ``SlugCandidate`` (below) is the legacy registry-keyed
slug record. The cross-phase coalescence invariant uses ``SlugSpan``
(see ``_slug_span.py``) as the universal entity-attached slug record.
``SlugCandidate`` is due to retire; until
then it remains the model the legacy in-fan-out coalescer
(``slugs/merger.py:_coalesce_overlapping_slugs``) operates on.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional




@dataclass
class AnchorScannerConfig:
    """Configuration for the Anchor Scanner."""
    recall_bias_multiplier: float = 0.8
    min_similarity: float = 0.30


@dataclass
class AnchorHit:
    """A matched relationship anchor in the document."""
    sentence_text: str
    sentence_index: int
    chunk_id: str
    predicate: str
    similarity: float
    threshold_used: float
    anchor_span: str
    match_source: str  # which scan produced the hit: "keyword" (token or
                       # phrase) or "keyword_affix" (a joined cue)
    char_offset: int = 0
    confidence: float = 0.0
    anchor_start: int = 0  # Start char of anchor within sentence (M-86-2)
    anchor_end: int = 0    # End char of anchor within sentence (M-86-2)
    section_id: str = "default"
    section_title: str = ""
    #: Trigger-token provenance. ``anchor_span`` is CASE-FOLDED and,
    #: worse, carries two different provenances depending on which branch
    #: matched: the single-token branch put the DOCUMENT's token there
    #: (lower-cased off ``text_lower``), the phrase branch put the BUNDLE's
    #: keyword there (lower-cased off ``kw_lower``). One field, two meanings,
    #: both folded, so a reader could not tell which they had — and joining it
    #: back to the bundle vocabulary worked only by luck of case.
    #:
    #: ``anchor_span`` is left exactly as it was: three sites match on it
    #: (``slug_fan_out``'s phrase compare, the phrase dedup, ``triple_scorer``)
    #: and changing it would move behaviour for a reporting fix. These two
    #: carry the provenances instead, verbatim and unfolded.
    #:
    #: ``declared_token`` — the bundle's own spelling ("CEO"). The ENTRY
    #: IDENTITY: it is what joins to the vocabulary and what EA-1 aggregates by.
    #: ``matched_surface`` — the document's spelling at the match ("CEO", "ceo",
    #: "Ceo"). The EVIDENCE: what was actually on the page.
    #:
    #: Neither is recoverable from the other, which is the whole argument for
    #: carrying both.
    declared_token: str = ""
    matched_surface: str = ""
    #: Set by the relationship negation bind (``spine_bindings._negation_bind``) when a declared negation cue binds
    #: this hit. Read by every consumer that asks "was this anchor negated?", never inferred from ``confidence``:
    #: ``confidence`` is the entry's declared ``signal_strength``, and 0.0 is a legal value of it.
    negated: bool = False


@dataclass
class SlugCandidate:
    """A lightweight entity candidate discovered during fan-out.

    Replaces QuantumSlug for the production path — no dependency on
    research quantum_models. Carries enough info for scoring and
    SieveCandidate conversion.
    """
    raw_text: str
    char_offset: Optional[int] = None
    sentence_index: int = 0
    section_id: str = "default"
    type_scores: Dict[str, float] = field(default_factory=dict)
    relationship_count: int = 0
    relationships: List[str] = field(default_factory=list)
    is_proper_noun: bool = True
    provenance_type: str = "lexical"  # "lexical" or "synthetic_coreference"
    camelcase_proper_noun: bool = False
    allcaps_proper_noun: bool = False
    spacy_confirmed: Optional[bool] = None
    spacy_ner_type: Optional[str] = None
    recall_tier: str = "CORE"
    anchor_signal: Optional[str] = None
    # The type-resolution provenance the collapse rule produced for this slug
    # (``_score_entity_type`` signals, incl. ``typing_source:vote:<TYPE>@<score>`` entries
    # when a typing_sources bundle is active). Retained so an UNATTACHED-MENTION record can carry
    # the affirmation that justified retyping — OPTIONAL: a baseline extraction (no typing_sources)
    # leaves this empty and the emitted record carries no provenance. Transient scoring detail,
    # never serialized on its own; a new field with an empty default is byte-neutral.
    type_signals: List[str] = field(default_factory=list)

    @property
    def normalized_text(self) -> str:
        return self.raw_text.lower().strip()


