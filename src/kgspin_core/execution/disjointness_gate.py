"""``validate_examples_disjoint`` — the example∩eval=∅ enforcement gate.

Clean-seed program **part 4 of 4**. Enforces, as an automated invariant,
that a bundle's training-signal and rule/config surfaces never name an
entity from the held-out evaluation set:

    {entities named in pos/neg examples}
      ∪ {hardcoded keyword/gazetteer/stoplist/blocklist tokens}
    ∩ EVAL_ENTITY_SET = ∅

Contamination silently re-enters (it grew across financial bundle
versions; automated tuning can re-inject it via mutations), so the rule must be
an enforced gate, not a reviewer's judgement call.

Design commitments (from the sprint contract):

* **Domain-agnostic / entity-set-parameterized.** The gate hardcodes NO
  company. It takes the eval set as input (same schema as a domain seed
  file: ``{"entities": [{"name", "type", "aliases"}]}``) and works
  unchanged for financial now and clinical later. Core does NOT ship an
  eval set — the primary homes are blueprint CI and the tuning pre-score
  check, parameterized by the manifest.

* **Entity-matching parity — or the gate is theater** (VP-Eng). The gate
  judges "is this surface string an eval entity?" with the *same*
  primitives extraction uses to bind a surface to a canonical entity:
  :func:`entity_alias_matching.match_entity_to_alias_set` (the literal
  function ``apply_seed_lock`` calls) plus extraction's
  ``normalize_surface`` variant normalizer. No bespoke regex matcher.
  The parity contract-test suite pins this.

* **Field classification (the crux).** EXAMPLE/TRAINING fields (pos/neg
  examples, semantic prose, orchestration prompts) AND RULE/CONFIG
  fields (keywords, stoplists, blocklists, surface token lists) are BOTH
  checked. Generic linguistic anchors (verbs/connectors, model maps,
  dependency patterns, file paths) are exempt by *not being in the
  entity-bearing field registry* — only the registry is walked, so
  config noise can't produce false offenders. Real-but-*disjoint*
  entities in examples ("Mara Quillon", "General Motors") are allowed; the
  gate flags only the surfaces that intersect the eval set.

The result is structured so callers (CLI lint, tuning pre-score) can
fail-loud with the exact ``{field, token, matched-eval-entity}`` list.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Collection, Dict, List, Tuple, Union

from .entity_alias_matching import AliasLookup, match_entity_to_alias_set
from .eval_disjointness_normalize import core_form, normalize, surface_keys
from kgspin_core.surface.legal_forms import LegalForms

# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

#: Field classes per the sprint contract.
FIELD_CLASS_EXAMPLE = "example"          # pos/neg examples, prose, prompts
FIELD_CLASS_RULE_CONFIG = "rule_config"  # keywords, stoplists, blocklists, …

#: How a token was matched to an eval entity (auditability).
MATCH_EXACT_ALIAS = "exact_alias"   # whole token == eval alias (== seed-lock)
MATCH_NORMALIZED = "normalized"     # whole token, manifest normalize()-equal
MATCH_CORE_FORM = "core_form"       # whole token, manifest core_form()-equal (suffix-stripped)
MATCH_CONTAINED = "contained"       # eval surface found within free text


@dataclass(frozen=True)
class Offender:
    """One example∩eval intersection: a leak the gate caught."""

    field_path: str            # e.g. "types.ORG.COMPANY.positive_examples[0]"
    field_class: str           # FIELD_CLASS_EXAMPLE | FIELD_CLASS_RULE_CONFIG
    token: str                 # the offending surface string
    matched_eval_entity: str   # canonical eval entity it intersects
    eval_entity_type: str      # that entity's type
    match_tier: str            # MATCH_* — how it matched

    def __str__(self) -> str:  # pragma: no cover - trivial formatting
        return (
            f"{self.field_path} [{self.field_class}]: "
            f"{self.token!r} → eval entity {self.matched_eval_entity!r} "
            f"({self.eval_entity_type}, via {self.match_tier})"
        )


@dataclass(frozen=True)
class DisjointnessResult:
    """Outcome of :func:`validate_examples_disjoint`."""

    is_disjoint: bool
    offenders: List[Offender] = field(default_factory=list)
    stats: Dict[str, int] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return self.is_disjoint


# ---------------------------------------------------------------------------
# Eval-set + bundle loading (parameterized; nothing baked into core)
# ---------------------------------------------------------------------------

EvalSetInput = Union[str, Path, Dict[str, Any]]
BundleInput = Union[str, Path, Dict[str, Any]]


#: The bundle key carrying the cross-hub linking prompt. Renamed from
#: ``intel_linking_prompt`` by a rename micro-wave.
#: Declared as a constant so the read site and the contract test cannot drift.
CROSS_HUB_LINKING_PROMPT_KEY = "cross_hub_linking_prompt"
#: Pre-rename spelling. Read by nothing; kept for detection only.
LEGACY_LINKING_PROMPT_KEY = "intel_linking_prompt"

def _alias_lookup_from_eval_dict(eval_dict: Dict[str, Any]) -> AliasLookup:
    """Build a ``{alias.lower(): (canonical, type)}`` lookup from a parsed
    eval-entity-set dict (same schema as a domain seed file).

    Mirrors ``seed_resolver.build_alias_lookup`` exactly so the eval set
    is indexed the way extraction indexes seeds — including
    canonical-name self-keying and first-wins alias-collision handling.
    """
    lookup: AliasLookup = {}
    for spec in eval_dict.get("entities", []):
        name = spec.get("name", "")
        entity_type = spec.get("type", "ENTITY")
        if not name:
            continue
        lookup[name.lower()] = (name, entity_type)
        for alias in spec.get("aliases", []) or []:
            alias_key = alias.lower()
            if alias_key not in lookup:
                lookup[alias_key] = (name, entity_type)
    return lookup


def load_eval_entity_set(eval_set: EvalSetInput) -> AliasLookup:
    """Coerce an eval-set input to an alias lookup.

    Accepts: a path to ``eval-entity-set.json``; an already-parsed dict
    with an ``"entities"`` list; or an already-built ``AliasLookup``
    (``{str: (str, str)}``) which is returned as-is.
    """
    if isinstance(eval_set, (str, Path)):
        with open(eval_set, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return _alias_lookup_from_eval_dict(data)
    if isinstance(eval_set, dict):
        if "entities" in eval_set:
            return _alias_lookup_from_eval_dict(eval_set)
        # Assume it is already an AliasLookup (values are 2-tuples).
        return dict(eval_set)
    raise TypeError(f"unsupported eval_set input: {type(eval_set)!r}")


def _load_bundle(bundle: BundleInput) -> Dict[str, Any]:
    """Coerce a bundle input (YAML/JSON path or dict) to the source dict.

    The gate operates on the *authored* bundle structure (where
    contamination is written), so YAML source and the equivalent dict are
    both first-class. JSON (compiled) is accepted too.
    """
    if isinstance(bundle, dict):
        return bundle
    if isinstance(bundle, (str, Path)):
        path = Path(bundle)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml  # function-local: keeps importers light

            return yaml.safe_load(text) or {}
        return json.loads(text)
    raise TypeError(f"unsupported bundle input: {type(bundle)!r}")


# ---------------------------------------------------------------------------
# Free-text scanning (conforms to the manifest normalizer)
# ---------------------------------------------------------------------------


def _build_eval_index(alias_lookup: AliasLookup, legal_forms: LegalForms) -> Dict[str, Tuple[str, str]]:
    """Build the manifest-conforming key index for the eval set.

    For every eval surface (canonical name + each alias, all present as
    keys in ``alias_lookup``) compute its ``surface_keys`` (manifest
    ``normalize`` + ``core_form``) and map each key → (canonical, type).
    This is the *same* key construction the manifest entries were built
    with, so the gate cannot key differently than the manifest (the
    under-catch the parity blocker guards against).
    """
    index: Dict[str, Tuple[str, str]] = {}
    for raw_key, value in alias_lookup.items():
        for key in sorted(surface_keys(raw_key, legal_forms)):
            index.setdefault(key, value)
    return index


def _build_search_index(
    eval_index: Dict[str, Tuple[str, str]],
) -> List[Tuple[str, re.Pattern[str], Tuple[str, str]]]:
    """Compile word-boundary patterns for every manifest eval key.

    Each entry is ``(key, compiled_pattern, (canonical, type))``. Keys are
    manifest ``normalize`` / ``core_form`` outputs, so free-text
    containment uses the identical normalization as the eval index.
    Longest key first so the most specific match wins during de-dup.
    """
    entries: List[Tuple[str, re.Pattern[str], Tuple[str, str]]] = []
    for key in sorted(eval_index, key=len, reverse=True):
        pattern = re.compile(r"\b" + re.escape(key) + r"\b")
        entries.append((key, pattern, eval_index[key]))
    return entries


def _scan_free_text(
    text: str,
    field_path: str,
    search_index: List[Tuple[str, re.Pattern[str], Tuple[str, str]]],
) -> List[Offender]:
    """Find eval keys occurring as word-bounded substrings of ``text`` (an
    example sentence, prose, or prompt).

    Normalizes ``text`` with the manifest ``normalize`` before searching,
    so the example side is keyed exactly as the eval side. De-dups so a
    sentence naming one eval entity yields one offender (longest matched
    key), not one per alias/form.
    """
    norm_text = normalize(text)
    if not norm_text:
        return []
    by_canonical: Dict[str, Offender] = {}
    for key, pattern, (canonical, etype) in search_index:
        if pattern.search(norm_text):
            # Longest key wins (search_index is longest-first), so a later
            # shorter form for the same canonical does not replace it.
            if canonical not in by_canonical:
                by_canonical[canonical] = Offender(
                    field_path=field_path,
                    field_class=FIELD_CLASS_EXAMPLE,
                    token=key,
                    matched_eval_entity=canonical,
                    eval_entity_type=etype,
                    match_tier=MATCH_CONTAINED,
                )
    return list(by_canonical.values())


def _check_rule_token(
    token: str,
    field_path: str,
    alias_lookup: AliasLookup,
    eval_index: Dict[str, Tuple[str, str]],
    search_index: List[Tuple[str, re.Pattern[str], Tuple[str, str]]],
    legal_forms: LegalForms,
    leading_determiners: frozenset,
) -> List[Offender]:
    """Check a single RULE/CONFIG token (a keyword, stoplist, or blocklist
    entry) against the eval set.

    Tiers, most-authoritative first:
      1. exact alias — ``match_entity_to_alias_set`` (parity with the
         extraction seed-lock path; additional net, never subtractive).
      2. manifest normalize — whole-token ``normalize`` key hits the index.
      3. manifest core_form — whole-token suffix-stripped key hits the
         index (so a rule token "Apple" hits eval "Apple Inc.").
      4. contained — a multi-word rule entry embedding an eval surface.
    """
    if not token or not token.strip():
        return []

    exact = match_entity_to_alias_set(token, alias_lookup, leading_determiners=leading_determiners)
    if exact is not None:
        canonical, etype = exact
        return [Offender(field_path, FIELD_CLASS_RULE_CONFIG, token,
                         canonical, etype, MATCH_EXACT_ALIAS)]

    norm_key = normalize(token)
    if norm_key in eval_index:
        canonical, etype = eval_index[norm_key]
        return [Offender(field_path, FIELD_CLASS_RULE_CONFIG, token,
                         canonical, etype, MATCH_NORMALIZED)]

    core_key = core_form(token, legal_forms)
    if core_key in eval_index:
        canonical, etype = eval_index[core_key]
        return [Offender(field_path, FIELD_CLASS_RULE_CONFIG, token,
                         canonical, etype, MATCH_CORE_FORM)]

    # Multi-word rule entry (e.g. a gazetteer phrase) embedding a surface.
    contained = _scan_free_text(token, field_path, search_index)
    # Re-stamp class as rule_config (the scanner stamps example).
    return [Offender(o.field_path, FIELD_CLASS_RULE_CONFIG, token,
                     o.matched_eval_entity, o.eval_entity_type, MATCH_CONTAINED)
            for o in contained]


# ---------------------------------------------------------------------------
# Field registry — what the gate walks (whitelist; everything else exempt)
# ---------------------------------------------------------------------------

# Free-text EXAMPLE/TRAINING fields on an entity-subtype block.
_SUBTYPE_EXAMPLE_FIELDS = ("positive_examples", "negative_examples",
                           "semantic_definition")
# RULE/CONFIG token-list fields on an entity-subtype block.
_SUBTYPE_RULE_FIELDS = ("keywords", "stoplist", "blocklist")
# Free-text EXAMPLE fields on a relationship-pattern block.
_REL_EXAMPLE_FIELDS = ("positive_examples", "negative_examples",
                       "semantic_definition", "equivalents")
# Top-level RULE/CONFIG token-list fields.
_TOPLEVEL_RULE_LISTS = ("entity_stoplist", "cross_chunk_subject_blocklist",
                        "self_reference_tokens")


def _iter_strings(value: Any) -> List[str]:
    """Flatten a field value into the list of leaf strings it carries."""
    out: List[str] = []
    if isinstance(value, str):
        out.append(value)
    elif isinstance(value, list):
        for item in value:
            out.extend(_iter_strings(item))
    elif isinstance(value, dict):
        for item in value.values():
            out.extend(_iter_strings(item))
    return out


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def validate_examples_disjoint(
    bundle: BundleInput,
    eval_entity_set: EvalSetInput,
    *,
    legal_forms: LegalForms,
    leading_determiners: Collection[str],
) -> DisjointnessResult:
    """Check that ``bundle``'s examples + rule/config tokens are disjoint
    from ``eval_entity_set``.

    Args:
        bundle: A source bundle — YAML/JSON path or the parsed dict.
        eval_entity_set: The held-out eval entity set — a path to
            ``eval-entity-set.json``, a parsed ``{"entities": [...]}``
            dict, or a prebuilt alias lookup. Core ships none; callers
            (blueprint CI, tuning tools) parameterize it from the manifest.
        legal_forms: The compiled ``corporate_legal_forms`` block, parsed
            — build it with
            :func:`kgspin_core.execution.eval_disjointness_normalize.legal_forms_from_compiled`.
            Required — the authored bundle carries no inlined pack, and the
            gate never falls back to a literal or an empty list.
        leading_determiners: The compiled ``definite_determiners`` block, read whole (vocabulary review R12):
            build it with ``eval_disjointness_normalize.pack_block_from_compiled(compiled,
            "definite_determiners", reader=...)``. Required, never empty; the exact-alias tier strips one of
            these from the front of a token that misses.

    Returns:
        :class:`DisjointnessResult` — ``is_disjoint`` plus the structured
        offender list and scan stats. An empty eval set trivially passes.
    """
    if not isinstance(legal_forms, LegalForms):
        raise TypeError("validate_examples_disjoint: legal_forms must be a LegalForms; build it "
                        "from the compiled artifact with eval_disjointness_normalize.legal_forms_from_compiled")
    if isinstance(leading_determiners, (str, bytes)) or not leading_determiners or not all(
            isinstance(w, str) and w.strip() for w in leading_determiners):
        raise TypeError("validate_examples_disjoint: leading_determiners must be the compiled definite_determiners "
                        "block (a non-empty collection of strings); build it with "
                        "eval_disjointness_normalize.pack_block_from_compiled")
    determiners = frozenset(w.strip().lower() for w in leading_determiners)
    alias_lookup = load_eval_entity_set(eval_entity_set)
    bundle_dict = _load_bundle(bundle)

    offenders: List[Offender] = []
    stats = {
        "eval_entities": len({v[0] for v in alias_lookup.values()}),
        "eval_aliases": len(alias_lookup),
        "example_fields_scanned": 0,
        "rule_fields_scanned": 0,
    }

    if not alias_lookup:
        return DisjointnessResult(is_disjoint=True, offenders=[], stats=stats)

    eval_index = _build_eval_index(alias_lookup, legal_forms)
    search_index = _build_search_index(eval_index)

    def scan_example(value: Any, path: str) -> None:
        for idx, s in enumerate(_iter_strings(value)):
            stats["example_fields_scanned"] += 1
            loc = f"{path}[{idx}]" if isinstance(value, list) else path
            offenders.extend(_scan_free_text(s, loc, search_index))

    def scan_rule(value: Any, path: str) -> None:
        for idx, s in enumerate(_iter_strings(value)):
            stats["rule_fields_scanned"] += 1
            loc = f"{path}[{idx}]" if isinstance(value, (list, dict)) else path
            offenders.extend(_check_rule_token(
                s, loc, alias_lookup, eval_index, search_index, legal_forms, determiners))

    # --- entity types -> subtypes ------------------------------------------
    types_block = bundle_dict.get("types", {})
    if isinstance(types_block, dict):
        for type_name, type_def in types_block.items():
            if not isinstance(type_def, dict):
                continue
            for sub_name, sub_def in (type_def.get("subtypes", {}) or {}).items():
                if not isinstance(sub_def, dict):
                    continue
                base = f"types.{type_name}.{sub_name}"
                for fld in _SUBTYPE_EXAMPLE_FIELDS:
                    if fld in sub_def:
                        scan_example(sub_def[fld], f"{base}.{fld}")
                for fld in _SUBTYPE_RULE_FIELDS:
                    if fld in sub_def:
                        scan_rule(sub_def[fld], f"{base}.{fld}")

    # --- relationship patterns ---------------------------------------------
    rel_patterns = bundle_dict.get("relationship_patterns", [])
    if isinstance(rel_patterns, list):
        for i, rel in enumerate(rel_patterns):
            if not isinstance(rel, dict):
                continue
            rname = rel.get("name", str(i))
            base = f"relationship_patterns.{rname}"
            for fld in _REL_EXAMPLE_FIELDS:
                if fld in rel:
                    scan_example(rel[fld], f"{base}.{fld}")
            anchor = rel.get("anchor_keywords", {})
            if isinstance(anchor, dict) and "keywords" in anchor:
                scan_rule(anchor["keywords"], f"{base}.anchor_keywords.keywords")

    # --- top-level rule/config lists ---------------------------------------
    for fld in _TOPLEVEL_RULE_LISTS:
        if fld in bundle_dict:
            scan_rule(bundle_dict[fld], fld)
    if isinstance(bundle_dict.get("class_anchors"), dict):
        scan_rule(bundle_dict["class_anchors"], "class_anchors")

    # --- orchestration prompts + intel-linking prompt (free text) ----------
    # Rename micro-wave: `intel_linking_prompt` ->
    # `cross_hub_linking_prompt`. Clean break — the old key is not read.
    if CROSS_HUB_LINKING_PROMPT_KEY in bundle_dict:
        scan_example(
            bundle_dict[CROSS_HUB_LINKING_PROMPT_KEY],
            CROSS_HUB_LINKING_PROMPT_KEY,
        )
    orch = bundle_dict.get("orchestration", {})
    if isinstance(orch, dict):
        prompts = orch.get("prompts", {})
        if isinstance(prompts, dict):
            for pname, pval in prompts.items():
                if isinstance(pval, str):
                    scan_example(pval, f"orchestration.prompts.{pname}")

    stats["offenders"] = len(offenders)
    return DisjointnessResult(
        is_disjoint=(len(offenders) == 0),
        offenders=offenders,
        stats=stats,
    )
