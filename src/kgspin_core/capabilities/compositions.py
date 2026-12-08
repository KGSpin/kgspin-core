"""R9 -- mechanism COMPOSITIONS as registry-declared capability defaults.

R9 (semantic-cleanup 2026-08-29):

    Mechanism COMPOSITIONS moved out of the pack are registry-declared
    capability defaults: the similarity feature's ignore-set (function_words +
    the legal-form ref, ``corporate_legal_forms``) and the cross-chunk carry mechanism's
    barred-set (office_titles + class_nouns + anaphora_tokens refs).  Flows may
    override; the pack never stores a composition.

Both are declarable; the gap this module previously recorded as blocked is
resolved.

**similarity ignore-set.**  Both refs resolve against the ratified en-linguistic
v6 instance (``word_classes/function_words``,
``vocabulary/corporate_legal_forms``).

**cross-chunk barred-set.**  R9 as first written composed it from
``office_titles + class_nouns + anaphora_tokens``.  Two of those three stopped
existing the same day: ``class_nouns`` was removed entirely
(all 16 tokens; "re-enter via DOMAIN type stoplists on demonstrated leakage"),
and ``anaphora_tokens`` was emptied.  The registry refused to guess the residue.
**The resolution:** the barred-set is the ``office_titles`` ref ONLY -- "the set
grows via demonstrated leakage, never pre-seeded."  That is what is declared
below, and the rule is quoted at the declaration so the single-ref set does not
later read like an implementation shortcut.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Tuple

__all__ = [
    "Composition",
    "COMPOSITIONS",
    "CROSS_CHUNK_BARRED_SET",
    "BlockedCompositionError",
    "resolve_composition",
]


class BlockedCompositionError(RuntimeError):
    """Raised when a composition the design left unresolvable is consulted."""


@dataclass(frozen=True)
class Composition:
    """A registry-declared default set of pack-list references.

    ``refs`` are A3 URIs (``<artifact>/<path...>/<list>``), resolved by the
    compiler, which holds the full artifact set (A13).  The registry declares
    WHICH lists compose the default; it never holds their contents -- that is
    the whole point of moving compositions out of the pack rather than copying
    them into the engine.
    """

    name: str
    owner: str
    refs: Tuple[str, ...]
    provenance: str
    blocked_reason: str = ""

    @property
    def blocked(self) -> bool:
        return bool(self.blocked_reason)


CROSS_CHUNK_BARRED_SET = Composition(
    name="cross_chunk_barred_set",
    owner="cross_chunk_carry",
    refs=("linguistic/vocabulary/office_titles",),
    provenance=(
        "R9 as amended: 'barred-set = office_titles "
        "ref ONLY (class_nouns removed entirely, anaphora empty - the "
        "set grows via demonstrated leakage, never pre-seeded).'  The single ref "
        "is the rule, not a shortcut: R9's other two lists no longer exist, and "
        "the rule declines to pre-seed replacements."
    ),
)

COMPOSITIONS: Mapping[str, Composition] = {
    CROSS_CHUNK_BARRED_SET.name: CROSS_CHUNK_BARRED_SET,
}


def resolve_composition(name: str) -> Composition:
    """Return a declared composition, refusing loudly on a blocked one."""
    try:
        composition = COMPOSITIONS[name]
    except KeyError:
        raise ValueError(
            f"unknown composition {name!r}; the registry declares "
            f"{sorted(COMPOSITIONS)} (R9)"
        ) from None
    if composition.blocked:
        raise BlockedCompositionError(
            f"composition {name!r} is BLOCKED and has no registry default: "
            f"{composition.blocked_reason}"
        )
    return composition
