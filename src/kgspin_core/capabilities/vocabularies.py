"""R6 -- named vocabularies for the enum-valued fields the schemas delegate here.

Four rosters, each with its authority:

  * protection rules            -- pipeline schema, observation policy
  * extraction_hints            -- domain schema (A5: "provisional ... registry supersedes")
  * spaCy parent vocabulary     -- F11: the closed parent key domain
  * threshold names             -- pipeline schema, threshold_hierarchy
  * section SHAPE CLASSES       -- C6, as split:
                                   the engine owns SHAPES, genre instances own
                                   section NAMES.

TWO STATES, and the difference is recorded rather than smoothed over:

  RATIFIED    quoted from a decision record (protection rules, extraction_hints, the
              spaCy parent vocabulary, the section shape classes).
  PROVISIONAL read off a schema EXAMPLE because no decision closes the set.  Still
              ENFORCED -- R6's job is that a typo fails -- but the ledger knows
              the roster grows by a recorded decision, not by a caller adding a name.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Tuple

__all__ = [
    "PROTECTION_RULES",
    "EXTRACTION_HINT_FLAGS",
    "EXTRACTION_HINT_VALUES",
    "THRESHOLD_NAMES",
    "THRESHOLD_NAMES_ARE_PROVISIONAL",
    "SECTION_SHAPE_CLASSES",
    "is_shape_class",
    "validate_section_shape",
    "ABSTENTION_VERDICTS",
    "RETIRED_ABSTENTION_VERDICTS",
    "DOMINANCE_TESTS",
    "SCORING_SCOPES",
    "SPACY_PARENT_VOCABULARY",
    "is_spacy_parent",
    "ANCHOR_BIND_KINDS",
    "ANCHOR_BIND_SEATS",
    "ANCHOR_BIND_FLAGS",
    "ANCHOR_BIND_PARSED_KINDS",
    "BindKindSpec",
    "is_bind_kind",
    "assert_bind_kind",
    "BIND_KIND_PROTAGONIST",
    "BIND_KIND_COLON_LIST",
    "BIND_KIND_ENUMERATION",
    "BIND_KIND_AFTER_ANCHOR",
    "BIND_KIND_BEFORE_ANCHOR",
    "ANCHOR_BIND_KINDS_PENDING_SCHEMA",
    "OUTPUT_SCHEMA_REASON_CODES",
    "OUTPUT_SCHEMA_VIOLATIONS",
    "OUTPUT_SCHEMA_REPAIRED",
    "OUTPUT_SCHEMA_NONCOMPLIANT",
    "OUTPUT_SCHEMA_REPAIR_CALL_FAILED",
    "REPLY_NOT_A_JSON_OBJECT",
    "REPLY_KEYS_MISSING",
]

# ---------------------------------------------------------------------------
# Observation-policy vocabularies (pipeline schema, observation_step)
# ---------------------------------------------------------------------------

#: "Verdict-protection rules (policy properties, never mechanism privileges)."
PROTECTION_RULES: Mapping[str, str] = {
    "identity_confirmed_entropy_lock": (
        "A verdict whose identity is confirmed is locked against entropy-driven "
        "revision.  A POLICY property of the observation, not a privilege held "
        "by whichever mechanism confirmed the identity."
    ),
}

#: "Verdicts available on failure.  NONE does not exist (entityhood verdicts
#: belong to admission)."
ABSTENTION_VERDICTS: Tuple[str, ...] = ("UNKNOWN", "AMBIGUOUS")

#: MODEL s7 lists NONE among the kills.  Named here so the compiler can explain
#: the rejection instead of emitting a bare enum miss.
RETIRED_ABSTENTION_VERDICTS: Mapping[str, str] = {
    "NONE": (
        "killed in MODEL s7 and restated in the pipeline schema: entityhood "
        "verdicts belong to ADMISSION, not to typing observation.  A flow that "
        "wants 'this is not an entity' declares it at admit."
    ),
}

#: "The conflict test between the top candidates."
DOMINANCE_TESTS: Tuple[str, ...] = ("ratio", "share")

# ---------------------------------------------------------------------------
# Flow-level vocabularies
# ---------------------------------------------------------------------------

#: pipeline schema, scoring_scope.  "birth_seeded ... a declared performance
#: truncation, not a semantics change."
SCORING_SCOPES: Tuple[str, ...] = ("full_vocab", "birth_seeded")

# ---------------------------------------------------------------------------
# The closed spaCy parent vocabulary (F11, 2026-08-29)
# ---------------------------------------------------------------------------

#: The ontology's parent tier is "SPACY TYPES ONLY - the CLOSED vocabulary",
#: and its KEY DOMAIN is this list.  Enumerated by F11 and copied here
#: verbatim from the amended domain dictionary, which names the authority:
#: "the pinned spaCy model's label set; the registry re-exports it".
#:
#: WHAT THIS IS NOT.  It is a VOCABULARY -- which strings are legal parent keys
#: -- and emphatically not a label->type MAP.  The spaCy
#: label->type mapping is BUNDLE-declared and banned from engine code, and this
#: repo already carries that rule with a pin test behind it
#: (the WS-A a4 label-projection pin).  The two do not collide:
#: The bundle governs what a label MEANS for a domain; F11 governs which labels
#: EXIST.  ``test_r6_spacy_vocabulary_is_a_vocabulary_not_a_map`` keeps it that
#: way structurally.
#:
#: AMENDED for declared NER models. The STATIC
#: parent tier is the en_core_web_sm labels plus the reserved ``OTHER`` and
#: nothing else: core names no parent that belongs to one domain's model. A
#: parent beyond these is DERIVED, never written here: it is a label a declared
#: ``ner`` model REGISTERS (its ``labels``) and its bundle's ``label_map``
#: targets (``execution.ner_models.declared_model_parents``). So a clinical model
#: brings its own parents when a bundle declares it, and an engine with no such
#: model admits none of them.
#: blueprint's registry (`references/ner_models.yaml::parent_vocabulary`, base
#: plus reserved) must hold the identical static set;
#: `tests/capabilities/test_parent_vocabulary_parity_20261021.py`.
SPACY_PARENT_VOCABULARY: Tuple[str, ...] = (
    "PERSON", "ORG", "PRODUCT", "GPE", "LOC", "NORP", "FAC", "EVENT", "LAW",
    "WORK_OF_ART", "DATE", "TIME", "MONEY", "QUANTITY", "PERCENT", "CARDINAL",
    "ORDINAL", "LANGUAGE",
    # the reserved parent no NER model can produce
    "OTHER",
)

#: The reserved top-level parent (§3). No model label may target it, its
#: label_projection row is always empty, and every sub-type under it declares a
#: non-NER typing mechanism (anchors, a structured field, an ent/rel rule, or
#: ``agentic_only``) — compile refuses otherwise.
OTHER_PARENT = "OTHER"

#: `evidence_model_ner.span_merge`: the
#: MECHANICAL rule GROUPING overlapping hits of DIFFERENT declared `ner` models —
#: which overlaps group (exact / containment / any overlap) and which member's span
#: is the group's recorded representative (the longest, or the first-declared
#: model's). GROUP ONLY: every member keeps its own span.
#: A pipeline vocabulary, not a domain one;
#: `ner_models.merge` (vote | priority) arbitrates the typing.
NER_SPAN_MERGE_RULES: Tuple[str, ...] = (
    "exact_longest", "exact_or_containment_longest", "exact_or_containment_first",
    "any_overlap_longest", "any_overlap_first",
)
#: `ner_models.merge` (schema 6.3.29): the SEMANTIC precedence on an overlap
NER_MERGE_MODES: Tuple[str, ...] = ("vote", "priority")


def is_spacy_parent(label: str) -> bool:
    """Whether ``label`` is a legal ontology parent.

    "Arbitrary parents (e.g. HUMAN) are a compile error" -- and until F11 that
    sentence was enforced against a list a gate module had written down for
    itself.  It is enforced against the registry now.
    """
    return label in SPACY_PARENT_VOCABULARY


# ---------------------------------------------------------------------------
# Domain-facing vocabularies the domain schema delegates to the registry
# ---------------------------------------------------------------------------

#: A5 EDIT: "the three known extraction_hints flags + enabled|disabled
#: enumerated inline as provisional authority; registry supersedes."  This IS
#: the supersession, so the three are no longer provisional -- the A5 edit names
#: exactly three and the registry now holds them.
EXTRACTION_HINT_FLAGS: Mapping[str, str] = {
    "subject_coreference": "Resolve a relationship's subject through coreference.",
    "object_coreference_to_main": "Resolve an object mention to the protagonist.",
    "allow_parent_type": (
        "Admit a candidate typed only at the shared spaCy parent rather than at "
        "a domain type."
    ),
}

EXTRACTION_HINT_VALUES: Tuple[str, ...] = ("enabled", "disabled")

#: pipeline schema, threshold_hierarchy example:
#: ``[per_rel_floor, family_threshold, global_confidence]``.
#: PROVISIONAL: the schema gives these as an EXAMPLE chain, and no decision closes
#: the set.  None of the eight ratified flows declares a threshold_hierarchy, so
#: nothing in the ratified set exercises this roster -- see the divergence
#: ledger entry D-4.
THRESHOLD_NAMES: Tuple[str, ...] = (
    "per_rel_floor",
    "family_threshold",
    "global_confidence",
    # The first STEP-LOCAL threshold (Phase B, 2026-09-01): the L-module's
    # NLI-rescue floor. A flow that chooses a value must name it in its
    # threshold_hierarchy (schema rule); the ratified flows choose none.
    "nli_rescore_threshold",
    # Re-test E5 (2026-09-02): the H-module's per-anchor GLiREL score floor.
    "anchor_threshold",
    # Tuning round 1 (2026-09-02): the H-module's per-typed-pair floor.
    "pair_threshold",
)
THRESHOLD_NAMES_ARE_PROVISIONAL = True

#: C6 crossing, as settled:
#:
#:   "engine-recognizable SHAPE CLASSES (signature_block-the-shape etc.) are
#:    engine capability and STAY in the registry; the section-NAME roster and
#:    any filing-format jargon move out — genre instances (which live in
#:    the application) own names, validated against the engine shape enum at
#:    compile per C6. No lint exemption."
#:
#: So this is a roster of SHAPES the engine can structurally recognize, not a
#: roster of section NAMES. The distinction is the whole point: a shape is a
#: fact about document layout that holds for any domain ("a block of
#: ``Key: Value`` lines"); a name is a fact about one genre's conventions
#: ("Item 7A"), and naming conventions belong to the genre instance.
#:
#: PROVENANCE. Every entry is a shape this repo ALREADY recognizes structurally,
#: in a module that says so in its own docstring — not a list assembled to fill
#: an enum. The layout-normalization family (``signature_blocks``,
#: ``metadata_kv_blocks``, ``table_to_sentences``) describes itself as "purely
#: STRUCTURAL ... layout → text normalization only ... generic, domain-blind",
#: which is exactly the property that makes a shape engine-ownable.
SECTION_SHAPE_CLASSES: Mapping[str, str] = {
    "prose": (
        "Running text. The default shape; no normalization pass is engaged."
    ),
    "signature_block": (
        "Execution/signature shapes — an attribution mark, a name and an office, "
        "with no dependency clause to walk. Recognized by "
        "execution/signature_blocks.py, which emits a parseable synthetic "
        "sentence per signatory and assigns no types itself."
    ),
    "key_value_block": (
        "Structured ``Key: Value`` metadata lines whose entities are never "
        "co-located with a relationship anchor. Recognized by "
        "execution/metadata_kv_blocks.py."
    ),
    "table": (
        "Tabular rows. Recognized by execution/table_to_sentences.py, which "
        "inserts one synthetic sentence per row at the table's own document "
        "position."
    ),
    "list": (
        "Enumerated items, normalized by the document parser's list-to-sentence "
        "pass."
    ),
    "heading_index": (
        "A table of contents or heading index — navigational structure whose "
        "surfaces are document furniture rather than entities."
    ),
    "image_region": (
        "A non-text region requiring image-to-text recovery before any "
        "extraction can reach it."
    ),
}


def is_shape_class(name: str) -> bool:
    return name in SECTION_SHAPE_CLASSES


def validate_section_shape(section_name: str, shape: str) -> str:
    """Validate ONE genre-declared section against the engine's shape enum.

    ``section_name`` is NOT validated against anything in this repo, and that is
    the point of the split: names are the genre instance's to choose, and a core
    roster of them would be this engine holding one domain's filing conventions.
    The SHAPE is engine capability, so an unknown shape fails compile.
    """
    if shape not in SECTION_SHAPE_CLASSES:
        raise ValueError(
            f"section {section_name!r} declares shape {shape!r}, which this "
            f"engine cannot recognize; declared shape classes are "
            f"{sorted(SECTION_SHAPE_CLASSES)}. "
            f"Section NAMES are the genre instance's to choose; "
            f"shapes are the engine's to recognize."
        )
    return shape


# ---------------------------------------------------------------------------
# Anchor-bind kinds
# ---------------------------------------------------------------------------
#
# ``relationships.<REL>.anchors[].bind`` names, per SEAT, the SYNTACTIC
# CONSTRUCTION an edge must stand on before this anchor entry may form it. The
# vocabulary lives HERE, with the other enum-valued fields the schemas delegate
# to the registry, for the reason R6 gives and for one more that is specific to
# this field:
#
#   THE ENGINE MUST CARRY NO DOMAIN CONTENT (kickoff BLOCKER-2). A `bind` entry
#   is authored beside a domain's tokens, and the temptation is to let the
#   mechanism learn one of them. Declaring the CLOSED KIND SET here, as data,
#   and having ``execution/_anchor_bind.py`` read it, is what makes the port a
#   MECHANISM: nothing in the walker knows a predicate name, a type name, a
#   trigger token or a line of any filing. What it knows is a dependency label,
#   which is a fact about English grammar in spaCy's vocabulary — the same class
#   as ``and`` in ``_object_enumeration`` and ``honorifics`` in the pack.
#
# WHY THE WALK PATTERN LIVES BESIDE THE NAME. The pattern dicts below are the
# LEGACY ``subject_patterns`` / ``object_patterns`` shape, verbatim, and they
# are fed unchanged to ``execution/stitcher.walk_anchor_subject`` /
# ``walk_anchor_object`` — the legacy anchor-head dep-walk, CONSUMED rather than
# forked (the same guardrail ``relationship_dep_matcher`` states in its own
# docstring). Keeping the pattern next to the kind name is what stops a second,
# drifting translation table appearing wherever the walk is called.
#
# THE THREE STRUCTURAL KINDS (``protagonist``, ``colon_list``, ``enumeration``)
# carry NO pattern and need NO parse: they are decided from the registrant, the
# document's own layout and the candidate occurrence index respectively. A bind
# that names only structural kinds never loads a parser, which is why the
# regression control (no ``bind`` anywhere) cannot move a byte OR a second.


@dataclass(frozen=True)
class BindKindSpec:
    """One construction a ``bind`` seat may require."""

    name: str
    #: Which seats may declare it — EXACTLY as ``bind_contract:`` in schema
    #: v6.3.6 lists them, seat by seat, and no wider. Core being more permissive
    #: than the contract would accept an artifact blueprint's validator refuses,
    #: which makes "is this a legal kind" depend on which repo you asked. The
    #: two ``nsubj``-shaped kinds are one seat each for that reason:
    #: ``nsubj_via_head_verb`` fills the SUBJECT seat and ``nsubj`` fills the
    #: OBJECT seat (the object-first case), and the inversion is expressed
    #: by which KIND you name, not by naming one kind on either seat.
    #: ``tests/flow/test_anchor_bind_port_20260910`` re-reads the contract from
    #: the schema archive and fails if these tables drift from it.
    seats: Tuple[str, ...]
    summary: str
    #: ``subject_patterns`` / ``object_patterns`` entry handed to the legacy
    #: walker, or ``None`` for a structural kind that needs no parse.
    pattern: Optional[Mapping[str, str]] = None
    #: Which legacy walk consumes ``pattern``: ``subject`` =
    #: ``stitcher.walk_anchor_subject``, ``object`` = ``walk_anchor_object``.
    walk: Optional[str] = None


def _bind_kind(name: str, seats: Tuple[str, ...], summary: str,
               pattern: Optional[Mapping[str, str]] = None,
               walk: Optional[str] = None) -> BindKindSpec:
    return BindKindSpec(name=name, seats=seats, summary=summary,
                        pattern=pattern, walk=walk)


#: The seats a ``bind`` block may key.
ANCHOR_BIND_SEATS: Tuple[str, ...] = ("subject", "object")

#: The non-seat keys a ``bind`` block may carry, and the type each must be.
ANCHOR_BIND_FLAGS: Mapping[str, type] = {"role_types": bool}

#: The CLOSED kind vocabulary. An unrecognised kind is a REFUSAL at bundle
#: load, never a coercion and never a silent skip: a bind that armed nothing
#: would form every edge the unconstrained anchor forms, which is the 76%-spray
#: result the constraint exists to remove — a failure wearing the costume of
#: recall.
ANCHOR_BIND_KINDS: Mapping[str, BindKindSpec] = {
    spec.name: spec
    for spec in (
        _bind_kind(
            "nsubj_via_head_verb", ("subject",),
            "Climb from the anchor to its governing verb and take that verb's "
            "nominal subject. LEGACY: subject_patterns[{dep: "
            "nsubj_via_head_verb}], bounded by stitcher.MAX_HEAD_WALK_HOPS.",
            pattern={"dep": "nsubj_via_head_verb"}, walk="subject",
        ),
        _bind_kind(
            "appos_left", ("subject",),
            "An appositive standing to the LEFT of the anchor. LEGACY: "
            "subject_patterns[{dep: appos, position: left}].",
            pattern={"dep": "appos", "position": "left"}, walk="subject",
        ),
        _bind_kind(
            "protagonist", ("subject",),
            "The registrant takes the seat. STRUCTURAL — no parse. The seat's "
            "declared types must still fit the registrant's settled verdict.",
        ),
        _bind_kind(
            "prep_of", ("object",),
            "The object of a genitive preposition governed by the anchor. "
            "LEGACY: object_patterns[{dep: prep, prep_token: of, child_dep: "
            "pobj}].",
            pattern={"dep": "prep", "prep_token": "of", "child_dep": "pobj"},
            walk="object",
        ),
        _bind_kind(
            "appos_right", ("object",),
            "An appositive standing to the RIGHT of the anchor. LEGACY: "
            "object_patterns[{dep: appos, position: right}].",
            pattern={"dep": "appos", "position": "right"}, walk="object",
        ),
        _bind_kind(
            "nsubj", ("object",),
            "The nominal subject of the anchor's governing verb, filling the "
            "OBJECT seat: the object-first construction, where "
            "the offering is the grammatical subject and the offerer is the "
            "possessive ('X is the Company's line of …'). Same walk as "
            "nsubj_via_head_verb; the SEAT is what differs, and that is the "
            "bind's declaration.",
            pattern={"dep": "nsubj_via_head_verb"}, walk="subject",
        ),
        _bind_kind(
            "dobj", ("object",),
            "The object seat is the DIRECT OBJECT of the verb the anchor match "
            "heads — 'Our CPUs for server platforms currently include the EPYC "
            "Series processors'. LEGACY: object_patterns[{dep: dobj}], the walk "
            "`stitcher.walk_anchor_object` already performs through its generic "
            "child-dep branch. The "
            "`include(s)` coordinated construction is 26 of the 92 CORRECT "
            "legacy `offers` edges on the five-filing bed and NO existing kind "
            "expressed it — `colon_list` refuses (no colon) and `enumeration` "
            "alone is the unconstrained rule, which sprayed 53 edges where the "
            "shipping rule forms 18.",
            pattern={"dep": "dobj"}, walk="object",
        ),
        _bind_kind(
            "colon_list", ("object",),
            "The anchor sentence ends in a colon and the objects stand in the "
            "layout rows that follow it, bounded by the capability's accepted "
            "colon_list_max_rows constant. STRUCTURAL — decided from the "
            "document's own list markers, no parse and no vocabulary.",
        ),
        # C5: the child standing to the RIGHT of its anchor — "<parent>'s
        # subsidiary <child>", "<parent>'s principal subsidiary is <child>".
        # The two seats of that construction are the unconstrained rule's two
        # seats MIRRORED, so they are declared as a pair. PENDING the schema:
        # see ANCHOR_BIND_KINDS_PENDING_SCHEMA below.
        _bind_kind(
            "after_anchor", ("subject",),
            "The subject seat is the FIRST candidate after the anchor settled in "
            "the subject types — the child written after its anchor. STRUCTURAL "
            "— no parse. The unconstrained object rule, on the subject seat.",
        ),
        _bind_kind(
            "before_anchor", ("object",),
            "The object seat is the RIGHTMOST candidate before the anchor settled "
            "in the object types, or the registrant when a declared "
            "self-reference stands before the anchor and no such candidate does "
            "(the self-reference rule, before the anchor). STRUCTURAL — no parse. The "
            "unconstrained subject rule, on the object seat.",
        ),
        _bind_kind(
            "enumeration", ("object",),
            "The coordinated list the seated object opens, one edge per "
            "constituent. STRUCTURAL — the occurrence-gap walk in "
            "execution/_object_enumeration.py, whose separators are the "
            "predicate's own formation.enumeration policy.",
        ),
    )
}

# The three STRUCTURAL kind names, exported as constants so no consumer spells
# one. BLOCKER-2 of this sprint's kickoff: the ported mechanism must carry no
# kind-name literal — the closed vocabulary is read from this declaration. The
# mechanism has to BRANCH on which structural producer a bind names (a row set
# and a coordinated list are different walks), and branching means naming; what
# it must not do is hold a second, private copy of the name. These are that one
# copy, and they sit beside the specs they name so a rename moves both.
BIND_KIND_PROTAGONIST = "protagonist"
BIND_KIND_COLON_LIST = "colon_list"
BIND_KIND_ENUMERATION = "enumeration"
#: C5 — the mirrored-seat pair (see the specs above).
BIND_KIND_AFTER_ANCHOR = "after_anchor"
BIND_KIND_BEFORE_ANCHOR = "before_anchor"

#: Kinds core accepts AHEAD of blueprint's ``bind_contract`` (the schema owns
#: the vocabulary; core mirrors it). Declared here, by name, so the drift test
#: can tell a ruled-and-pending kind from an accidental widening, and so the
#: entry is REMOVED the day the schema carries it (the drift test then fails
#: on the stale entry). Item C5.
ANCHOR_BIND_KINDS_PENDING_SCHEMA: Tuple[str, ...] = (
    BIND_KIND_AFTER_ANCHOR, BIND_KIND_BEFORE_ANCHOR,
)

for _name in (BIND_KIND_PROTAGONIST, BIND_KIND_COLON_LIST, BIND_KIND_ENUMERATION,
              BIND_KIND_AFTER_ANCHOR, BIND_KIND_BEFORE_ANCHOR):
    if _name not in ANCHOR_BIND_KINDS:          # pragma: no cover - import-time guard
        raise ValueError(
            f"{_name!r} is exported as a structural bind kind but is not in "
            f"ANCHOR_BIND_KINDS. The constant and the spec are one declaration; "
            f"a rename that moved only one of them would leave a consumer "
            f"branching on a kind the vocabulary no longer accepts."
        )
del _name

#: Kinds needing a dependency parse. Derived, never restated: a second list
#: could disagree with the specs above, and the thing it would get wrong is
#: exactly the one that matters — whether the regression control loads a parser.
ANCHOR_BIND_PARSED_KINDS: Tuple[str, ...] = tuple(
    sorted(name for name, spec in ANCHOR_BIND_KINDS.items() if spec.pattern)
)


def is_bind_kind(name: str) -> bool:
    return name in ANCHOR_BIND_KINDS


def assert_bind_kind(seat: str, name: str) -> str:
    """Validate one declared kind against the closed vocabulary AND its seat."""
    spec = ANCHOR_BIND_KINDS.get(name)
    if spec is None:
        raise ValueError(
            f"unknown anchor bind kind {name!r} for the {seat} seat; the "
            f"registry declares {sorted(ANCHOR_BIND_KINDS)} (R6). An "
            f"unrecognised kind cannot be skipped: the anchor would then form "
            f"every edge it forms unconstrained, which is the spray the bind "
            f"exists to remove."
        )
    if seat not in spec.seats:
        raise ValueError(
            f"anchor bind kind {name!r} is not legal for the {seat} seat "
            f"(legal seats: {list(spec.seats)})"
        )
    return name


# ---------------------------------------------------------------------------
# The agentic output-schema refusal / repair seam
# ---------------------------------------------------------------------------
#
# The reason codes are a
# closed, registry-declared vocabulary, not ad-hoc strings. Domain-agnostic:
# they name the SHAPE of a model reply against the output structure the prompt
# stated, never a type, predicate or model. Ledgered by the ``output_schema_repair``
# mechanism; the template toggle is ``schema_repair``.

#: A violation: the reply is not one JSON object (no parseable top-level mapping).
REPLY_NOT_A_JSON_OBJECT = "reply_not_a_json_object"
#: A violation: the reply is one JSON object, but a required top-level key of the
#: stated structure is absent (or not a list where the structure shows a list).
REPLY_KEYS_MISSING = "reply_keys_missing"
#: The outcome: the ONE repair attempt returned a compliant reply, which is used.
OUTPUT_SCHEMA_REPAIRED = "output_schema_repaired"
#: The outcome: the repair reply is still non-compliant — a REFUSAL; the reply with
#: fewer missing keys (the first on a tie) is parsed as it came, and the payload says so.
OUTPUT_SCHEMA_NONCOMPLIANT = "output_schema_noncompliant"
#: The outcome: the repair call itself failed (a provider error); the first reply stands.
OUTPUT_SCHEMA_REPAIR_CALL_FAILED = "output_schema_repair_call_failed"

#: The two violation codes (what was wrong with a reply).
OUTPUT_SCHEMA_VIOLATIONS: Tuple[str, ...] = (REPLY_NOT_A_JSON_OBJECT, REPLY_KEYS_MISSING)

#: The closed roster: every reason code the ``output_schema_repair`` mechanism emits.
OUTPUT_SCHEMA_REASON_CODES: Mapping[str, str] = {
    REPLY_NOT_A_JSON_OBJECT: "the reply carries no parseable top-level JSON object",
    REPLY_KEYS_MISSING: "a required top-level key of the stated output structure is absent or not a list",
    OUTPUT_SCHEMA_REPAIRED: "the one repair attempt returned a compliant reply, which is used",
    OUTPUT_SCHEMA_NONCOMPLIANT: "the repair reply is still non-compliant: refused, the better reply parsed as it came",
    OUTPUT_SCHEMA_REPAIR_CALL_FAILED: "the repair call failed; the first reply is parsed as it came",
}
