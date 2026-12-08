"""Manifest-conforming surface normalization for the disjointness gate.

The eval-entity-set manifest (produced by the consumer that builds the eval set) declares
its matching normalizer
— a ``normalize`` + ``core_form`` policy. The disjointness gate compares
bundle surfaces against the eval set, so it MUST build its comparison keys
with the *same* normalization the manifest entries were built with.
Otherwise the gate keys differently than the manifest and a leak the
manifest would catch slips through (under-catch).

This module is THE implementation of that contract; callers outside core call this
function rather than keeping a copy. The import surface is documented in
``docs/contracts/legal-forms-import-surface.md``, and
``tests/execution/test_disjointness_gate_normalizer_parity.py`` pins the exact,
named divergence the legal-forms matcher introduces against an older copy.

Two normalized forms per surface string (manifest's "match on EITHER"
rule):

* ``normalize(s)`` — NFKD accent-fold, lowercase, strip punctuation,
  collapse whitespace. ``"Apple Inc."`` and ``"apple inc"`` → ``"apple inc"``.
* ``core_form(s, legal_forms)`` — ``normalize`` of ``s`` without its trailing legal
  designation, read from the compiled ``corporate_legal_forms`` block through the one
  matcher. ``"Apple Inc."`` and ``"Apple"`` both → ``"apple"``.

NOTE: this is DELIBERATELY distinct from extraction's
``_variant_entity_coalescence.normalize_surface`` (which maps ``&`` → "and"
and keeps internal punctuation). The gate conforms to the *manifest*
normalizer for eval-set comparison; the extraction alias matcher
(``match_entity_to_alias_set``) is layered on top as an additional,
never-subtractive net, so the gate's coverage is a superset of the
manifest's and cannot under-catch relative to it.
"""

from __future__ import annotations

import re
import unicodedata
import json
from pathlib import Path
from typing import Any, Mapping, Set, Tuple, Union

from kgspin_core.surface.legal_forms import BLOCK, LegalForms, PackBlockMissing, PackShapeRefusal
#: The pattern-block reader, public beside the legal-form and cue-word reads
from kgspin_core.surface.patterns import PatternBlock, PatternBlockRefusal, matches

#: The public surface (docs/contracts/legal-forms-import-surface.md). ``PackShapeRefusal`` is the refusal every
#: ``*_from_compiled`` raises on an artifact it refuses (importable from here).
__all__ = ["normalize", "core_form", "surface_keys", "legal_forms_from_compiled", "cue_words_from_compiled",
           "pack_block_from_compiled", "PackBlockMissing", "PackShapeRefusal", "PatternBlock",
           "PatternBlockRefusal", "matches"]

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_WS_RE = re.compile(r"\s+")


def normalize(s: str) -> str:
    """Lowercase, unicode-fold (NFKD + drop combining), strip punctuation,
    collapse whitespace."""
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower()
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def core_form(s: str, legal_forms: LegalForms) -> str:
    """:func:`normalize` of ``s`` without its trailing legal designation.

    The designation is the longest trailing run of forms of
    the compiled ``corporate_legal_forms`` block, found on the RAW tokens through the one matcher
    (:class:`~kgspin_core.surface.legal_forms.LegalForms`, its one key: letters and digits, case-folded)
    — and at least one token is kept, as before. A word that is not an
    enabled legal form (a company cue word, or a word in no block) is never stripped. ``legal_forms`` is required:
    there is no literal and no empty fallback."""
    if not isinstance(legal_forms, LegalForms):
        raise TypeError("core_form: legal_forms must be a LegalForms; build it with "
                        "legal_forms_from_compiled")
    norm = normalize(s)
    if not norm:
        return ""
    raw = unicodedata.normalize("NFC", s).split()
    start = legal_forms.designation_at_end(raw)
    kept = normalize(" ".join(raw[:max(start, 1)]))
    return kept or norm


def surface_keys(s: str, legal_forms: LegalForms) -> Set[str]:
    """All normalized keys a surface string matches on (normalize + core_form)."""
    keys: Set[str] = set()
    n = normalize(s)
    if n:
        keys.add(n)
    c = core_form(s, legal_forms)
    if c:
        keys.add(c)
    return keys


def _parsed(compiled: Union[Mapping[str, Any], str, Path]) -> Mapping[str, Any]:
    """A parsed artifact. A missing path raises ``FileNotFoundError``, a non-JSON file ``json.JSONDecodeError``
    (a ``ValueError``), and a document that is not a JSON object ``TypeError``: those are not refusals of a
    readable artifact, so they are not :class:`PackShapeRefusal`."""
    if not isinstance(compiled, Mapping):
        compiled = json.loads(Path(compiled).read_text(encoding="utf-8"))
    if not isinstance(compiled, Mapping):
        raise TypeError(f"compiled artifact must be a JSON object, got {type(compiled).__name__}")
    return compiled


def legal_forms_from_compiled(compiled: Union[Mapping[str, Any], str, Path]) -> LegalForms:
    """The :class:`LegalForms` of a COMPILED artifact (the declared field ``list_fields.corporate_legal_forms``),
    for callers outside a flow run (the disjointness gate's CLI and other consumers). ``compiled`` is the parsed
    artifact or a path to its ``bundle.json``. Every load refusal applies (``flow/list_fields.read_declared_lists``,
    ``PackShapeRefusal``: the retired pack shape, a malformed entry …); the field absent is refused by name
    (``[m]``). A declared list with nothing enabled reads empty."""
    from kgspin_core.flow.list_fields import ListFieldMissing, read_declared_lists
    read = read_declared_lists(_parsed(compiled))
    if read.legal_forms is None:
        raise ListFieldMissing(BLOCK, "legal_forms_from_compiled")
    return read.legal_forms


def cue_words_from_compiled(compiled: Union[Mapping[str, Any], str, Path]) -> Tuple[str, ...]:
    """RETIRED with the pack shape: ``company_cue_words`` is not a list field (no read site in core),
    so no compiled bundle at schema >= 6.3.47 carries it. Kept as a named refusal so a consumer that still calls it
    learns why, instead of failing on an import."""
    from kgspin_core.surface.legal_forms import CUE_BLOCK
    _parsed(compiled)
    raise PackShapeRefusal(f"[i] {CUE_BLOCK}: a retired list: no compiled bundle at schema >= 6.3.47 "
                           f"carries it, and core reads no cue-word list; this API has nothing to return")


def pack_block_from_compiled(compiled: Union[Mapping[str, Any], str, Path], block: str, *,
                             reader: str) -> Tuple[str, ...]:
    """A words field of a COMPILED artifact (``list_fields.<field>``), whole, in entry order, for a caller outside a
    flow run (the gate and other consumers). One read, so no caller parses the artifact itself.

    ``reader`` names the caller in every refusal. Refusals: every ``read_declared_lists`` refusal (the retired pack
    shape and the rest); the field absent or empty (:class:`PackBlockMissing`, ``[m]``); a field with its own read
    (``corporate_legal_forms``, the pattern fields) or one that is not a words list (``[c]``). Never an empty
    tuple."""
    from kgspin_core.flow.list_fields import ListFieldsView, read_declared_lists
    from kgspin_core.surface.patterns import PATTERN_BLOCKS
    own = {BLOCK: "legal_forms_from_compiled", **{p: "PatternBlock.from_pack" for p in PATTERN_BLOCKS}}
    if block in own:
        raise PackShapeRefusal(f"[c] {block} (read by {reader}): a field with its own read; use {own[block]}")
    read = read_declared_lists(_parsed(compiled))
    if block in read.structured:
        raise PackShapeRefusal(f"[c] {block} (read by {reader}): a map or single field, not a list of words; it is "
                               f"read by its own reader, never flattened")
    values = tuple(str(v) for v in ListFieldsView(read).named_words(block) if str(v).strip())
    if not values:
        raise PackBlockMissing(f"[m] {block} (read by {reader}): list field absent or empty in list_fields; the "
                               f"reader reads it whole and never as empty")
    return values
