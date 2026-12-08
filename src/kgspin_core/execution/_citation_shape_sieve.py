"""Lever 4 (citation half) — the ``X et al`` relationship-endpoint shape sieve
(adopted from a consumer's schema proposal).

**SCOPE NOTE — this lever is not bundle-only.** The original plan routed
lever 4 wholly to the bundle ("the lever that already exists and already
works"). The proposal's
§4 gap table then established, against the real code, that the citation half
is NOT reachable from any bundle content:

* ``models/type_registry.py::is_stoplisted`` matches whole surfaces
  compositionally and needs every non-covered word to be filler; an author
  surname never is, so ``Ye et al`` is unreachable from ``entity_stoplist``
  by any entry;
* ``span_shape_filter`` needs ≥ 12 tokens and a citation endpoint is 3.

A shape needs a shape mechanism. This module is ~40 lines, gated OFF, and
wired into the same shared seam as levers 1–3; shipping the schema key
without it would have made ``citation_shape_sieve`` carried-but-inert config,
which is the failure class this repo has paid for repeatedly.

Diagnosis sizing: ``R2_CITATION`` is 12/640 (1.9 %), 0 sole-failure, and the
lowest-risk lever in §4.1 — a closed shape with "no recall exposure worth the
name". It is also **arXiv-scoped**: 0 hits on EDGAR.

CONFIG — ``entity_constraints.precision_pass.citation_shape_sieve``
-------------------------------------------------------------------
``enabled``            bool, default False (⇒ byte-identical parity)
``reject_pattern``     list[str] — regular expressions; a relationship endpoint
                       matching ANY of them is refused. The proposal's value is
                       ``\\bet\\s+al\\b\\.?``. **A bare string stays legal**
                       (the v6.3.2 spelling): schema v6.3.3 widens the field to a
                       list and core normalises both, so a mechanism never learns
                       that a field has two shapes.
                       EMPTY (or absent) with the lever ARMED is announced as
                       ``lexicon_empty`` — see :mod:`._precision_levers`.
``observed_surfaces``  list[str] — FIXTURES, not a shipping list. The proposal
                       says so explicitly, so core does not treat them as a
                       reject list; they are available to tests via
                       :func:`observed_surfaces` and nothing else reads them.

An uncompilable ``reject_pattern`` raises :class:`CitationPatternError` rather
than silently disarming the lever.
"""

from __future__ import annotations



# ---------------------------------------------------------------------------
# CONFIG HOME — MOVED (row F1).
#
# The legacy home was ``entity_constraints.precision_pass.<block>``, a LEGACY
# legacy-bundle key path. On the v6.3 flow engine ``NativeBundle.__getattr__``
# RAISES, so that read took its ``{}`` default on every native run: this lever —
# built, measured and reviewed on 2026-08-08 — was inert on the engine we ship,
# silently, for a month. The read is now PER PREDICATE, off
# ``relationships.<REL>.precision``, and the legacy read is DELETED rather than
# kept as a fallback. Two homes answering on different paths is exactly what
# made a working lever look like one nobody had turned on.
#
# `predicate=None` reads an unarmed block, which is what a caller with no
# predicate in hand must get: this is an EDGE lever, and an edge always has one.
# ---------------------------------------------------------------------------
import re
from dataclasses import dataclass
from typing import Any, Optional, Tuple

from ._native_precision import edge_precision_block as _precision_block

#: C0b candidate-trace reason code for a citation-shape refusal.
CITATION_SHAPE_REASON = "citation_shape"

#: The block name inside ``entity_constraints.precision_pass``.
BLOCK = "citation_shape_sieve"


class CitationPatternError(ValueError):
    """``reject_pattern`` is not a compilable regular expression."""


@dataclass(frozen=True)
class CitationShapePolicy:
    """The compiled, immutable form of the bundle's lever-4 citation block."""

    enabled: bool = False
    #: Compiled patterns, in the order the domain declared them. A tuple rather
    #: than one pattern since schema v6.3.3: a citation shape is not one shape
    #: (``et al``, ``ibid``, a bracketed numeric cite), and one regex holding
    #: three alternations is a field a domain cannot add to without rewriting.
    patterns: Tuple[Any, ...] = ()
    observed_surfaces: Tuple[str, ...] = ()

    @property
    def pattern(self) -> Optional[Any]:
        """The FIRST compiled pattern, for callers that predate the list.

        Kept because ``policy.pattern is None`` was the disarmed test and the
        list form must answer it identically; new code reads ``patterns``.
        """
        return self.patterns[0] if self.patterns else None


def citation_shape_sieve_enabled(bundle: Any, predicate: Optional[str] = None) -> bool:
    """The lever-4 citation gate — absent ⇒ OFF ⇒ byte-identical parity."""
    return bool(_precision_block(bundle, predicate, "citation_shape_sieve").get("enabled", False))


def policy_from_bundle(bundle: Any, predicate: Optional[str] = None) -> CitationShapePolicy:
    """Build the lever-4 citation policy from the bundle block."""
    block = dict(_precision_block(bundle, predicate, "citation_shape_sieve"))
    if not isinstance(block, dict):
        block = {}

    # BOTH SPELLINGS, normalised here. v6.3.2 declared one string; v6.3.3
    # declares a list. The mechanism below sees a tuple either way, because a
    # mechanism that knows a field has two shapes is a mechanism that will one
    # day handle one of them and not the other.
    raw = block.get("reject_pattern")
    raw_list = [raw] if isinstance(raw, (str, bytes)) else list(raw or ())
    patterns = []
    for entry in raw_list:
        if not str(entry).strip():
            continue
        try:
            patterns.append(re.compile(str(entry), re.IGNORECASE))
        except re.error as exc:
            raise CitationPatternError(
                "relationships.<REL>.precision.citation_shape_sieve."
                f"reject_pattern is not a compilable regular expression "
                f"({entry!r}): {exc}"
            ) from exc

    surfaces = tuple(
        str(item) for item in (block.get("observed_surfaces") or ()) if str(item)
    )
    return CitationShapePolicy(
        enabled=bool(block.get("enabled", False)),
        patterns=tuple(patterns),
        observed_surfaces=surfaces,
    )


def is_citation_shape(surface: str, policy: CitationShapePolicy) -> bool:
    """Does this endpoint surface carry ANY configured citation shape?"""
    if not policy.patterns or not surface:
        return False
    return any(p.search(surface) for p in policy.patterns)


def matched_pattern(surface: str, policy: CitationShapePolicy) -> Optional[str]:
    """The SOURCE of the first pattern this surface matches, for the ledger.

    Contract 1.3's ``value_used`` must name what the lever actually read, and
    "the citation sieve refused it" is not that. With a list of patterns the
    distinction stops being cosmetic: which of them fired is the difference
    between a working rule and one that is over-broad.
    """
    for p in policy.patterns:
        if surface and p.search(surface):
            return p.pattern
    return None


def admit_relationship(
    *,
    subject_text: str,
    object_text: str,
    policy: CitationShapePolicy,
) -> bool:
    """False when either endpoint is a citation shape.

    Endpoint-scoped like lever 2, and for the same reason: a citation surface
    may well be a legitimate mention in the document; it is not a legitimate
    endpoint of an extracted fact.
    """
    if not policy.enabled or not policy.patterns:
        return True
    return not (
        is_citation_shape(subject_text, policy)
        or is_citation_shape(object_text, policy)
    )


def observed_surfaces(policy: CitationShapePolicy) -> Tuple[str, ...]:
    """The bundle's fixture surfaces — deliberately NOT a reject list.

    Exposed so a test can assert the configured ``reject_pattern`` actually
    covers the shapes the bundle observed, which is the only use the proposal
    sanctions for them.
    """
    return policy.observed_surfaces


__all__ = [
    "BLOCK",
    "CITATION_SHAPE_REASON",
    "CitationPatternError",
    "CitationShapePolicy",
    "admit_relationship",
    "citation_shape_sieve_enabled",
    "is_citation_shape",
    "matched_pattern",
    "observed_surfaces",
    "policy_from_bundle",
]
