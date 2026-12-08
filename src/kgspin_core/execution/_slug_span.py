"""SlugSpan dataclass — spatial primitive for the cross-phase coalescence
invariant, plus a nested audit trail of `SlugCandidate` records that were
considered for the span.

Per the Slug-Collection-Per-Entity Invariant and the
entity-model composition decision: every entity
carries a `slug_bag: List[SlugSpan]`; each SlugSpan records one
character-range claim and the candidates that produced it.

Composition lifecycle:
    many SlugCandidate records → coalescer + tie-break selects winner →
    winner becomes a SlugSpan; losers are preserved on
    `SlugSpan.candidates` so the full audit trail survives the merge.

Field roles:
    - SPATIAL primitives (consumed by the cross-phase coalescer):
        text, char_offset, char_len, sentence_index, source_phase,
        ner_signal, type_confidence
    - AUDIT TRAIL (inert from the coalescer's perspective; emitted only
      when `provenance_verbosity="full"` at output projection):
        candidates
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List

if TYPE_CHECKING:
    from kgspin_core.execution._fan_out_types import SlugCandidate


@dataclass(frozen=False)
class SlugSpan:
    """A character-range claim attached to an entity's slug_bag.

    Spatial primitive. The cross-phase coalescer consults only
    `text`, `char_offset`, `char_len`, `ner_signal`, and `type_confidence`.
    `candidates` is an audit trail and is inert from the coalescer's
    perspective — it carries every SlugCandidate considered for this
    span (winner first, then losers in the order they were considered),
    and is emitted at output projection only when the caller passes
    `verbosity="full"` to `to_dict()` / `to_json()`.

    Attributes:
        text: The exact text span as it appears in the document.
        char_offset: Document-absolute character offset where the span
            starts. Combined with char_len, defines the half-open
            interval [char_offset, char_offset + char_len) used for
            overlap detection.
        char_len: Length of the span in characters.
        sentence_index: Which sentence this span lives in (used to scope
            within-sentence overlap detection in legacy callers).
        source_phase: Diagnostic tag for which phase appended this span.
            One of: "ner_merge", "fan_out", "painter",
            "main_entity_declaration", "superposition_collapse".
        ner_signal: True if the span has an NER provider signal
            (spacy_confirmed or provenance_type matches spacy*/gliner*).
            Used by `_pick_slug_winner` priority 2.
        type_confidence: Max of the slug's type_scores. Used by
            `_pick_slug_winner` priority 3 (threshold 0.05).
        candidates: Full audit trail of SlugCandidate records that were
            considered for this span. Default empty (e.g., spans
            constructed outside the fan-out tie-break path). Order:
            winner first, then losers sorted by descending tie-break
            rank.
    """

    text: str
    char_offset: int
    char_len: int
    sentence_index: int = 0
    source_phase: str = ""
    ner_signal: bool = False
    type_confidence: float = 0.0
    candidates: List["SlugCandidate"] = field(default_factory=list)

    @property
    def char_end(self) -> int:
        return self.char_offset + self.char_len

    def overlaps(self, other: "SlugSpan") -> bool:
        return (
            self.char_offset < other.char_end
            and other.char_offset < self.char_end
            and self.char_len > 0
            and other.char_len > 0
        )


__all__ = ["SlugSpan"]
