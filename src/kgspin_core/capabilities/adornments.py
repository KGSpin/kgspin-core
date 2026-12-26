"""R8 -- the anchor object: sugar defaults, the discriminated union, and
EFFECTIVE-adornment rendering.

Authorities, in precedence order:

  1. the v6.3 anchor-object spec -- the construct, the union, and (since the
     F7 closure of 2026-08-29) the DECLARED ADORNMENT DEFAULTS table.
  2. the v6.3.1 domain-bundle schema's spaCy-tier reference -- "LEGAL
     ADORNMENTS BY SUGAR (authority: anchor-object spec)", which is where the
     per-``use`` legal VALUE SETS are enumerated.

C8 asks the registry for DEFAULTS, not only legal values, and asks the
conformance tooling to render EFFECTIVE adornments (literal + inherited) for any
entry.  F7 supplied the eight that were previously admitted-with-no-default:

    anchors/case · keywords/case · stoplist/case · self_reference/case -> insensitive
    keywords/match      -> word_boundary
    self_reference/match -> whole_surface
    negation/position   -> preceding
    negation/window     -> 3 tokens

The sharpest of those, in the blueprint's words: "a negation cue with no
window has no defined reach, and 'formerly' three tokens away from an anchor
either kills a relationship or does not depending on a number nobody has written
down."  It is written down here.

The union is DISCRIMINATED by ``use:``.  "Invalid combinations fail compile, not
review" -- so :func:`validate_entry` is a compile-time check, and the admitted
attribute sets and per-use value sets below are the whole of it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Tuple

__all__ = [
    "USES",
    "SUGARS",
    "SugarSpec",
    "UseSpec",
    "MATCH_MODES",
    "ASSERT_POSITIONS",
    "NEGATION_POSITIONS",
    "SURFACES",
    "RESERVED_SURFACES",
    "CASE_MODES",
    "ROLES",
    "REFERENTS",
    "normalize_entry",
    "effective_adornments",
    "validate_entry",
    "lint_key",
    "AnchorEntryError",
]


class AnchorEntryError(ValueError):
    """An anchor-object entry that the discriminated union rejects."""


# ---------------------------------------------------------------------------
# Attribute value vocabularies
# ---------------------------------------------------------------------------

#: SPEC s1/s3 -- where an ASSERTING token sits relative to what it adorns.
ASSERT_POSITIONS: Tuple[str, ...] = ("leading", "trailing", "adjacent")

#: A NEGATION cue's position relative to the anchor match it modifies.  A
#: different vocabulary from the assert one, and deliberately so: "preceding"
#: and "leading" are not the same relation, and collapsing them into one enum
#: would let ``{use: negate, position: adjacent}`` compile into nothing.
NEGATION_POSITIONS: Tuple[str, ...] = ("preceding", "following")

#: SPEC s1 -- what the EMITTED token does with the match.  ``strip`` "consumes
#: the matched token AND its separators with boundary collapse", which is why
#: '"NVIDIA ."' is unrepresentable: a bug class, not a choice.
SURFACES: Tuple[str, ...] = ("keep", "strip", "replace")

#: SPEC s1: "``replace`` reserved (ref into canonicalization) -- not drafted."
RESERVED_SURFACES: Mapping[str, str] = {
    "replace": (
        "reserved in anchor-object.SPEC-v6.3.md s1 ('ref into canonicalization') "
        "and explicitly NOT DRAFTED.  No behaviour exists to bind."
    ),
}

ROLES: Tuple[str, ...] = ("delimiter",)

REFERENTS: Tuple[str, ...] = ("protagonist",)

MATCH_MODES: Mapping[str, str] = {
    "word_boundary": "Match on token boundaries.",
    "whole_surface": "Match the candidate's whole surface.",
    "last_word": (
        "Match the last word (or words) of the candidate's name, the word that says what kind of thing it names.  "
        "A type's stoplist only: the name cannot take THAT type and may take another."
    ),
    "compositional": (
        "Match as a component of a larger surface -- DEMOTES the veto to "
        "outvotable evidence rather than killing the candidate."
    ),
    "exact": (
        "Exact-surface match.  An entry adorned ``match: exact`` IS the old "
        "descriptor_blocklist ('Common Stock' stays visible as what it is)."
    ),
}

CASE_MODES: Mapping[str, str] = {
    "sensitive": "Capitalization counts.",
    "insensitive": "Capitalization is ignored.",
    "positional": (
        "Capitalization counts EXCEPT where English forces it (sentence-start, "
        "headers).  The genericized-name class: lowercase mid-sentence "
        "suppresses as generic, capitalized becomes a WEAK candidate the pool "
        "adjudicates.  Spec calls the mechanics a code-round EXPERIMENT -- 'a "
        "MAY, not a promise'."
    ),
}


# ---------------------------------------------------------------------------
# The discriminated union
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UseSpec:
    """One arm of the ``use:`` union: what it admits, and with which values."""

    use: str
    meaning: str
    admits: Tuple[str, ...]
    emits: str
    #: adornment -> its legal value set for THIS arm.  Per-use rather than
    #: global because the ratified sets genuinely differ: ``suppress`` matches on
    #: ``whole_surface`` and ``assert`` does not.
    values: Mapping[str, Tuple[str, ...]] = field(default_factory=dict)

    def legal(self, adornment: str) -> Tuple[str, ...]:
        return self.values.get(adornment, ())


_ANCHOR_MATCH = ("word_boundary", "exact", "compositional")
_SUPPRESS_MATCH = ("whole_surface", "last_word", "compositional", "exact")
_ALL_CASE = tuple(CASE_MODES)

USES: Mapping[str, UseSpec] = {
    "assert": UseSpec(
        use="assert",
        meaning="Emits a type-assertion marker; the type is the referencing position.",
        # `birth` -- an occurrence of the entry's
        # token that no candidate covers births a candidate from the capitalised run adjacent to it, on the side
        # `position` names; `birth_max_tokens` bounds the run (1..6, default 4). Default false: nothing is born.
        admits=("position", "surface", "role", "match", "case", "birth", "birth_max_tokens"),
        emits="evidence_marker (family: anchor); entity_candidate under birth: true",
        values={
            "position": ASSERT_POSITIONS,
            "surface": SURFACES,
            "role": ROLES,
            "match": _ANCHOR_MATCH,
            "case": _ALL_CASE,
            "birth": (True, False),
        },
    ),
    "capture": UseSpec(
        use="capture",
        meaning="Anchors candidate capture (the keyword walk).",
        admits=("require_proper_modifier", "capture_patterns", "match", "case"),
        emits="entity_candidate + evidence_marker (family: keyword)",
        values={"match": _ANCHOR_MATCH, "case": _ALL_CASE},
    ),
    "suppress": UseSpec(
        use="suppress",
        meaning="Emits a veto / suppression-evidence marker.",
        # `zero_determiner` refines `case: positional` -- a capitalised
        # mid-sentence occurrence escapes the entry only when no pack determiner precedes it (the legacy
        # `zero_determiner_sieve`). Default false; refused without `case: positional`.
        admits=("match", "case", "zero_determiner"),
        emits="evidence_marker (family: anchor, negative)",
        values={"match": _SUPPRESS_MATCH, "case": _ALL_CASE, "zero_determiner": (True, False)},
    ),
    "resolve": UseSpec(
        use="resolve",
        meaning="The mention resolves to a referent -- no new entity is born.",
        admits=("referent", "match", "case"),
        emits="mention-on-referent",
        # The ratified set declares self_reference/match's DEFAULT (whole_surface,
        # F7) but never enumerates the arm's legal set, so the union is admitted
        # here rather than a partition being invented.  Divergence ledger D-5.
        values={"referent": REFERENTS, "match": tuple(m for m in MATCH_MODES if m != "last_word"), "case": _ALL_CASE},
    ),
    "negate": UseSpec(
        use="negate",
        meaning=(
            "A negation cue BOUND to the anchor match it modifies.  Never a "
            "standalone phrase -- 'formerly' preceding an anchor, not 'formerly "
            "served as'."
        ),
        admits=("position", "window"),
        emits="negation of the marker its anchor emitted",
        values={"position": NEGATION_POSITIONS},
    ),
    "ignore_in_similarity": UseSpec(
        use="ignore_in_similarity",
        meaning="Excluded from overlap comparison.",
        admits=(),
        emits="nothing (a filter on the similarity feature)",
        values={},
    ),
    "match_expansion": UseSpec(
        use="match_expansion",
        meaning="Match-time surface variants (mutations).",
        admits=("rule",),
        emits="nothing (expands the match set)",
        values={},
    ),
}


@dataclass(frozen=True)
class SugarSpec:
    """A familiar field name plus the adornments it means (R8: the DEFAULTS)."""

    field: str
    defaults: Mapping[str, Any]
    provenance: str = ""

    @property
    def use(self) -> str:
        return self.defaults["use"]


_F7 = "F7 closure, 2026-08-29 (anchor-object SPEC, 'Declared adornment DEFAULTS')."
_SPEC = "anchor-object.SPEC-v6.3.md, 'The sugar' table."

SUGARS: Mapping[str, SugarSpec] = {
    "anchors": SugarSpec(
        field="anchors",
        defaults={"use": "assert", "match": "word_boundary", "case": "insensitive"},
        provenance=f"{_SPEC} case default: {_F7}",
    ),
    "keywords": SugarSpec(
        field="keywords",
        defaults={"use": "capture", "match": "word_boundary", "case": "insensitive"},
        provenance=f"{_SPEC} match and case defaults: {_F7}",
    ),
    "stoplist": SugarSpec(
        field="stoplist",
        defaults={"use": "suppress", "match": "whole_surface", "case": "insensitive"},
        provenance=(
            f"{_SPEC} case default: {_F7}  Absorbs descriptor_blocklist (R4): an "
            f"entry adorned ``match: exact`` IS the old blocklist.  MIGRATION "
            f"RULE A17 -- a legacy stoplist entry surviving lean-start migration "
            f"must carry an EXPLICIT match:, so no entry relies on either era's "
            f"default across the boundary."
        ),
    ),
    "self_reference": SugarSpec(
        field="self_reference",
        defaults={
            "use": "resolve",
            "referent": "protagonist",
            "match": "whole_surface",
            "case": "insensitive",
        },
        provenance=f"{_SPEC} match and case defaults: {_F7}",
    ),
    "negation": SugarSpec(
        field="negation",
        defaults={"use": "negate", "position": "preceding", "window": 3},
        provenance=(
            "domain-bundle.SCHEMA-v6.3.1.yaml spaCy-tier reference "
            "('negation (use=negate)'); both defaults: " + _F7
        ),
    ),
    "similarity_ignore": SugarSpec(
        field="similarity_ignore",
        defaults={"use": "ignore_in_similarity"},
        provenance=_SPEC,
    ),
    "mutations": SugarSpec(
        field="mutations",
        defaults={"use": "match_expansion"},
        provenance=_SPEC,
    ),
}


# ---------------------------------------------------------------------------
# C8 -- effective adornments (literal + inherited defaults)
# ---------------------------------------------------------------------------


def normalize_entry(entry: Any) -> Dict[str, Any]:
    """Apply the bare-string sugar: ``"Foo" == {tokens: "Foo"}``.

    Declared in the domain dictionary's entry-construct reference.  Normalising
    here means every downstream check sees one shape, so a bare string cannot
    quietly skip validation by not being a mapping.
    """
    if isinstance(entry, str):
        return {"tokens": entry}
    if isinstance(entry, Mapping):
        return dict(entry)
    raise AnchorEntryError(
        f"a token-list entry is a bare string or a mapping, got "
        f"{type(entry).__name__}"
    )


def effective_adornments(sugar_field: str, entry: Any) -> Dict[str, Any]:
    """Render the EFFECTIVE adornments of one entry under one sugar field.

    This is the function C8 asks the conformance tooling to have: "render
    EFFECTIVE adornments (literal + inherited defaults) for any entry".  Literal
    wins; absent adornments inherit the sugar's declared default; nothing is
    invented for an adornment the sugar declares no default for.

    ``tokens`` is carried through unchanged -- it is the entry's content, not an
    adornment -- so a caller can render an entry and diff it against the source.
    """
    if sugar_field not in SUGARS:
        raise AnchorEntryError(
            f"unknown sugar field {sugar_field!r}; the registry declares "
            f"{sorted(SUGARS)} (R8)"
        )
    sugar = SUGARS[sugar_field]
    effective: Dict[str, Any] = dict(sugar.defaults)
    effective.update(normalize_entry(entry))
    return effective


def validate_entry(sugar_field: str, entry: Any) -> Dict[str, Any]:
    """Validate one anchor-object entry, returning its effective adornments.

    "Invalid combinations fail compile, not review" -- so every rejection below
    is a compile error, and each says which rule rejected it.
    """
    effective = effective_adornments(sugar_field, entry)

    use = effective.get("use")
    if use not in USES:
        raise AnchorEntryError(
            f"{sugar_field}: unknown use {use!r}; the union arms are "
            f"{sorted(USES)} (anchor-object SPEC, discriminated union)"
        )
    spec = USES[use]

    for key in effective:
        if key in ("tokens", "use"):
            continue
        if key not in spec.admits:
            raise AnchorEntryError(
                f"{sugar_field}: adornment {key!r} is not admitted by "
                f"use: {use} (admits {list(spec.admits)}).  The union is "
                f"discriminated by use:; an invalid combination fails compile."
            )

    surface = effective.get("surface")
    if surface is not None and surface in RESERVED_SURFACES:
        raise AnchorEntryError(
            f"{sugar_field}: surface: {surface!r} is RESERVED -- "
            f"{RESERVED_SURFACES[surface]}"
        )

    for key, value in effective.items():
        legal = spec.legal(key)
        if not legal or value is None:
            continue
        if value not in legal:
            raise AnchorEntryError(
                f"{sugar_field}: {key}: {value!r} is not legal under use: {use}; "
                f"legal values are {list(legal)}"
            )

    if effective.get("zero_determiner") and effective.get("case") != "positional":
        raise AnchorEntryError(
            f"{sugar_field}: zero_determiner: true refines case: positional (a capitalised mid-sentence "
            f"occurrence escapes only with no determiner before it); under case: "
            f"{effective.get('case')!r} it would read nothing."
        )

    if effective.get("match") == "last_word" and effective.get("case") == "positional":
        raise AnchorEntryError(
            f"{sugar_field}: match: last_word reads the word inside a name, where capitals say nothing of its use; "
            f"case: positional has no meaning there (use insensitive or sensitive)."
        )

    if effective.get("birth") and effective.get("position") not in ("leading", "trailing"):
        raise AnchorEntryError(
            f"{sugar_field}: birth: true reads the run on the side `position` names (trailing: the run before the "
            f"anchor; leading: the run after it); position: {effective.get('position')!r} names no side."
        )
    max_tokens = effective.get("birth_max_tokens")
    if max_tokens is not None:
        if not effective.get("birth"):
            raise AnchorEntryError(
                f"{sugar_field}: birth_max_tokens bounds the run birth: true reads; without birth: true it reads "
                f"nothing."
            )
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 1 <= max_tokens <= 6:
            raise AnchorEntryError(
                f"{sugar_field}: birth_max_tokens: {max_tokens!r} must be an integer 1..6."
            )

    window = effective.get("window")
    if window is not None:
        if isinstance(window, bool) or not isinstance(window, int) or window < 1:
            raise AnchorEntryError(
                f"{sugar_field}: window: {window!r} must be a positive integer "
                f"count of tokens -- a cue with no defined reach either kills a "
                f"relationship or does not, depending on nothing (F7)."
            )

    return effective


# ---------------------------------------------------------------------------
# A7 -- the single-effective-set lint key
# ---------------------------------------------------------------------------

#: A7 RULED: "dedup key = (normalized token, use)".  Identical adornments under
#: one key are a DUPLICATE (error); the same key with DIFFERING adornments is a
#: CONFLICT (warning requiring explicit acknowledgment) -- "two rules for one
#: token in one effective set must be intentional".
DEDUP_KEY_FIELDS: Tuple[str, ...] = ("normalized_token", "use")

LINT_DUPLICATE = "duplicate"
LINT_CONFLICT = "conflict"


def lint_key(normalized_token: str, use: str) -> Tuple[str, str]:
    if use not in USES:
        raise AnchorEntryError(
            f"unknown use {use!r} in lint key; arms are {sorted(USES)}"
        )
    return (normalized_token, use)
