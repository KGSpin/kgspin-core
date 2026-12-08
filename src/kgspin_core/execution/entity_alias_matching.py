"""Canonical surface→entity matching, shared by extraction and the gate.

This module is the **single source of truth** for the question "does this
surface string name a known canonical entity in a {alias → (canonical,
type)} lookup?". It exists so that two callers answer that question with
*byte-identical* logic:

1. :func:`kgspin_core.execution.seed_resolver.apply_seed_lock` — the
   post-extraction seed-alias-collapse pass. This is the primary
   extraction entity-identity path.
2. :func:`kgspin_core.execution.disjointness_gate.validate_examples_disjoint`
   — the example∩eval=∅ lint gate (clean-seed program part 4).

The gate's whole value rests on it "seeing" entities the way extraction
sees them (VP-Eng: *"entity-matching parity — or the gate is theater"*).
Factoring the matcher here gives **parity by construction**: both callers
import and invoke the same function, so they cannot drift. The parity
contract-test suite (``tests/test_disjointness_gate_parity.py``) pins this.

Matching semantics (mirrors the historical ``apply_seed_lock`` inline
block exactly):

* case-insensitive — the lookup is keyed by ``alias.lower()`` (see
  :func:`seed_resolver.build_alias_lookup`); the query is ``lower().strip()``.
* a leading ``"the "`` is stripped when the raw key misses, so
  ``"the Americas"`` resolves via ``"americas"``.

Surface-form *normalization* for eval-set comparison is the disjointness
gate's concern and conforms to the manifest normalizer
(:mod:`eval_disjointness_normalize`), NOT to this module — see that
module's note on why the two normalizers differ. This module owns only
the exact-alias lookup decision shared with the extraction seed-lock.

Stdlib-only on purpose: the CLI lint command imports this without paying
for spaCy / sentence-transformers.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

# Type of a build_alias_lookup() result: lowercased-alias → (canonical, type).
AliasLookup = Dict[str, Tuple[str, str]]


def match_entity_to_alias_set(
    text: str,
    alias_lookup: AliasLookup,
    *,
    leading_determiners: frozenset,
) -> Optional[Tuple[str, str]]:
    """Resolve ``text`` to ``(canonical_name, entity_type)`` if it names a
    canonical entity (or alias) in ``alias_lookup``; else ``None``.

    This is the EXACT decision the extraction seed-lock pass makes per
    entity. ``apply_seed_lock`` calls this; the disjointness gate calls
    this. Do not inline a copy — parity depends on the single definition.

    Args:
        text: A surface string (entity span, keyword, stoplist token, …).
        alias_lookup: Output of ``seed_resolver.build_alias_lookup`` —
            keys are ``alias.lower()``, values ``(canonical_name, type)``.

    Returns:
        ``(canonical_name, entity_type)`` on a hit, else ``None``.
    """
    if not text:
        return None
    key = text.lower().strip()
    # Strip a leading determiner when the raw key misses ("the Americas" -> "americas"). The determiners are the
    # pack's ``definite_determiners`` block, read whole by the caller (vocabulary review R12, rule 3;
    # a measurement change of the disjointness lint): "our X" / "its X" now resolve too.
    if key not in alias_lookup:
        first, _, rest = key.partition(" ")
        if rest.strip() and first in leading_determiners:
            key = rest.strip()
    if key in alias_lookup:
        return alias_lookup[key]
    return None
