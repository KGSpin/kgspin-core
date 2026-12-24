"""R1-R3 -- THE ENGINE CAPABILITY REGISTRY.

A4: "the ENGINE CAPABILITY REGISTRY is the FIRST code-round deliverable ... Until
it exists, registry-dependent checks are declared-pending".  This module ends
that pending state: it is the machine-readable authority the five schema
delegations point at.

  R1  capability names + I/O contracts (consumes/emits WITH CARDINALITY).
      "Ordering validity derives ONLY from these contracts."
  R2  per-capability knob namespaces, types, enums.  "A typo'd knob fails compile."
  R3  which capabilities implement the observation / re-entry / admission
      contracts.  "policy: on a non-observation step is a compile error (the M3
      enforcement point)."

READING vs QUOTATION.  Every capability carries a ``provenance`` string.  Where
the ratified set states a contract, provenance quotes it.  Where the contract is
an engineering reading of the flows, provenance says "READING:" and the
divergence ledger carries the entry.  Nothing here is silently invented.

WHY THE TABLE IS CLOSED.  A step naming a capability that is not in this table
is a compile error, and so is a data kind that is not in
:mod:`kgspin_core.capabilities.data_kinds`.  An open table would make the
ordering rule vacuous the first time someone added a step.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Mapping, Tuple

from kgspin_core.capabilities._types import (
    Capability,
    Cardinality,
    ContractKind,
    EngineConstant,
    KnobSpec,
    KnobType,
    Port,
    as_mapping,
)
from kgspin_core.capabilities.evidence_families import DETECTOR_FAMILIES
from kgspin_core.capabilities.sieves import SIEVE_NAMES
from kgspin_core.capabilities.span_completion_fns import (
    DEFAULT_SPAN_COMPLETION_FN, SPAN_COMPLETION_FN_NAMES)
from kgspin_core.capabilities.mechanisms import MECHANISMS  # noqa: F401
from kgspin_core.capabilities.leashes import (
    MIN_INDEPENDENT_SOURCES_FLOOR,
    MONOTONE_MODES,
    RETRACTION_MODES,
)

__all__ = [
    "CAPABILITIES",
    "UNIVERSAL_ENTRY_KEYS",
    "get",
    "has",
    "capabilities_implementing",
    "UnknownCapabilityError",
    "STATE_EXPORT_BOUNDARIES",
    "PRETYPING_VOTE_CAPABILITIES",
    "RELATION_MODEL_CAPABILITIES",
    "ENTITY_MODEL_CAPABILITIES",
    "MODEL_CAPABILITIES",
]

_ONE = Cardinality.EXACTLY_ONE
_MANY = Cardinality.ONE_OR_MORE
_OPT_MANY = Cardinality.ZERO_OR_MORE


class UnknownCapabilityError(KeyError):
    """A flow named a step this registry does not declare."""


#: Entry keys legal on ANY step, independent of capability.  Everything else on
#: a step entry must be a knob the capability declares (R2).
UNIVERSAL_ENTRY_KEYS: frozenset = frozenset({"step", "tags"})


def _engine_constant(name: str, value, *, reason: str,
                     provenance: str) -> EngineConstant:
    """An accepted engine constant. ``reason`` is mandatory — see EngineConstant."""
    return EngineConstant(name=name, value=value, reason=reason,
                          provenance=provenance)


def _knob(
    name: str,
    type_: KnobType,
    description: str,
    provenance: str,
    **kw,
) -> KnobSpec:
    return KnobSpec(
        name=name, type=type_, description=description, provenance=provenance, **kw
    )


#: THE PER-FEATURE ABLATION KNOBS
#: (the feature-wireup contract §2). Default = ON = today's main; the
#: declared OFF reproduces the behaviour before the feature landed. One factory
#: per knob because a feature that acts at several steps is declared on each of
#: them under the SAME name (the contract's namespace names the feature, not a
#: capability: see ``capabilities/feature_knobs.py`` for the mapping).
_FEATURE_PROVENANCE = ("Feature-wireup contract §2: 'every merged feature has a declared ON/OFF "
                       "knob, default ON, and a declared OFF that reproduces the behaviour before it landed'.")


def _span_attributed_votes_knob() -> KnobSpec:
    return _knob(
        "span_attributed_votes", KnobType.BOOLEAN,
        "Span-attributed votes (contract `typing.span_attributed_votes`). "
        "true: a detector vote placed on a candidate's mention COUNTS only when "
        "cast on that candidate's own name-core span (else excluded "
        "span_mismatch / compound_to_lead). false: every vote placed on the "
        "mention counts there, as before span attribution.",
        provenance=_FEATURE_PROVENANCE + " Feature: span-attributed votes (vote attribution and "
        "state export).", default=True, has_default=True)


#: PIPELINE concerns of the declared NER
#: models are flow-stage knobs, never bundle fields. A flow cannot NAME a model —
#: only shape how the artifact's declared ones run. Defaults reproduce today.
_NER_MODELS_PROVENANCE = ("READING: a pipeline concern of the declared NER models is a flow-stage "
                          "knob, never a bundle field.")


def _ner_model_knobs() -> List[KnobSpec]:
    from kgspin_core.capabilities.vocabularies import NER_SPAN_MERGE_RULES

    return [
        _knob("span_merge", KnobType.ENUM,
              "The MECHANICAL rule GROUPING overlapping hits of DIFFERENT declared "
              "`ner` models before the artifact's `ner_models.merge` arbitrates the "
              "typing: which overlaps group (exact / containment / any overlap) and "
              "which member's span is the group's recorded representative (the "
              "longest, or the first-declared model's). Group only: every member keeps "
              "its own span, so span attribution excludes a sub-span vote as for one "
              "model. Inert with one `ner` model.",
              provenance=_NER_MODELS_PROVENANCE, members=NER_SPAN_MERGE_RULES,
              default="exact_or_containment_longest", has_default=True),
        _knob("batch_sentences", KnobType.INTEGER,
              "Sentences fed to each declared model per `nlp.pipe` batch. Throughput "
              "only: output-invariant (asserted). 1 = one call per sentence, as before.",
              provenance=_NER_MODELS_PROVENANCE, minimum=1, default=1, has_default=True),
        _knob("max_resident_models", KnobType.INTEGER,
              "Memory budget per worker: the most distinct declared models (syntax + "
              "ner) this step may hold loaded. An effective set above it is REFUSED "
              "(model_detection refused, reason max_resident_models), never trimmed. "
              "Default sized from the T5 RSS measurement (dev-report D5).",
              provenance=_NER_MODELS_PROVENANCE, minimum=1, default=2, has_default=True),
    ]


def _mention_index_knob() -> KnobSpec:
    return _knob(
        "mention_index", KnobType.BOOLEAN,
        "Positional mention index (contract `identity_snap.mention_index`). "
        "true: identity by OVERLAP — overlapping detections are one object (name "
        "core, maker split) and votes / model hits / claimed runs attach by "
        "position. false: string identity (normalized surface and section), as "
        "before the mention index; span-attributed votes then have no positional placement "
        "to attribute and are inert.",
        provenance=_FEATURE_PROVENANCE + " Feature: the positional mention "
        "index.", default=True, has_default=True)


_TABLE: Tuple[Capability, ...] = (
    # -- preprocessing ------------------------------------------------------
    Capability(
        name="preprocess_layout",
        summary="Normalise document layout; the domain's section toggles apply here.",
        consumes=(Port("document", _ONE),),
        emits=(Port("layout_document", _ONE),),
        knobs=as_mapping([
            _knob(
                "signature_blocks",
                KnobType.ENUM,
                "off (current): signature blocks are ordinary text. sentences: "
                "one synthetic 'holds the position' clause is inserted after "
                "each recognised /s/ block (legacy signature_to_sentences), so "
                "a signature-block executive can be seated by the anchor scan.",
                provenance=(
                    "Legacy "
                    "execution/signature_blocks.normalize_signature_blocks."
                ),
                members=("off", "sentences"),
                default="off",
                has_default=True,
            ),
            _knob(
                "file_types",
                KnobType.MAP,
                "Per-file-type mapping of ordered preprocess specs.",
                provenance=(
                    "B8 RULED + EDIT: 'preprocess capabilities take knobs like "
                    "any step; per-file-type mapping = file_types: knob on the "
                    "step; ordered preprocess steps replace the array.'"
                ),
            ),
        ]),
        mechanisms=("section_scoping", "layout_normalization",
                    # D0: genre section-class dispatch
                    "section_dispatch",
                    # the list fields the flow reads (the run header)
                    "list_field_header",
                    # F13: WHICH genre this run used — name, identity.version,
                    # digest, sections. Emitted on every run, genre or none: a
                    # signal that appears only when something is present cannot
                    # confirm its absence. Also the record that arms F5's
                    # signature-block render from the genre's own declaration.
                    "genre_identity"),
        provenance=(
            "fan_out_balanced.FLOW.yaml: 'preprocess_layout  # sections "
            "toggles from the domain apply here'.  First step of all eight flows."
        ),
    ),
    Capability(
        name="chunk_text",
        mechanisms=("chunk_boundary", "declared_input",),
        summary="Split the layout document into bounded, overlapping chunks.",
        consumes=(Port("layout_document", _ONE),),
        emits=(Port("chunk", _MANY),),
        knobs=as_mapping([
            _knob(
                "max_chars",
                KnobType.INTEGER,
                "Maximum characters per chunk.",
                provenance="Declared by all five chunking flows (4000 / 12000).",
                minimum=1,
            ),
            _knob(
                "overlap",
                KnobType.INTEGER,
                "Characters of overlap between adjacent chunks.",
                provenance="Declared by all five chunking flows (200 / 400).",
                minimum=0,
            ),
            _knob(
                "boundary_rule",
                KnobType.ENUM,
                "How chunk boundaries are chosen. content_defined ("
                "the default): "
                "candidate cuts are block ends (paragraph, list block, table "
                "run, layout region), and a candidate is a cut where a hash of "
                "the last bytes of the block it closes says so, so every "
                "boundary is a function of local content and an edit far away "
                "moves none; a list "
                "block over max_chars repeats its header in every piece as "
                "context. greedy: the pre-CDC packer (sentences packed from "
                "the region start to max_chars), byte-identical to the engine "
                "before content-defined chunking when selected — the same chunks and the same "
                "ledger rows; the declared rollback.",
                provenance=("Content-defined chunking, accepted conditionally: content_defined stays "
                            "default unless "
                            "the re-tune's round-0 holdout recall falls below "
                            "greedy's by more than noise."),
                members=("content_defined", "greedy"),
                default="content_defined",
                has_default=True,
            ),
            _knob(
                "min_chars",
                KnobType.INTEGER,
                "content_defined only: a chunk under min_chars merges with the "
                "next chunk of its layout region when the two fit in "
                "max_chars; the hash cut targets (min_chars + max_chars) / 2 "
                "characters per chunk. Must be below max_chars; a flow that "
                "writes a max_chars at or under this default and no min_chars "
                "runs at half its max_chars, ledgered.",
                provenance=("Chunking plan: ~2,000 / ~4,000, "
                            "schema-declared, not registry-hidden."),
                minimum=1,
                default=2000,
                has_default=True,
            ),
        ]),
        engine_constants=as_mapping([
            _engine_constant(
                "cdc_hash_bytes", 128,
                reason=(
                    "A HASH WINDOW, not a lever: the last bytes of the block a "
                    "candidate cut closes, which decide it (content_defined). "
                    "Wide enough that two blocks rarely share a window; read "
                    "on the closing side only, so an edit to the block after "
                    "a cut does not flip it (measured 95.7 % vs 87.9 % untouched "
                    "chunks kept on the named filings' footer strip)."
                ),
                provenance=("Chunking plan: '64 bytes either side of "
                            "the cut', an example; the closing-side 128-byte window "
                            "is the measured choice (design-cdc.md §2)."),
            ),
            _engine_constant(
                "colon_list_max_rows", 32,
                reason=(
                    "A PARSER GUARD, not a lever: "
                    "the formation guard's colon-list bound, read here because a "
                    "content-defined list block is the same list. A "
                    "table's `$` / `(` cells pass the row test; without the bound "
                    "one corpus 'list' ran 1,379 rows."
                ),
                provenance="LEGACY-DOSSIER s2a (4): _COLON_LIST_MAX_ROWS = 32.",
            ),
        ]),
        provenance="R1 names chunk_text among the discovery/agentic additions.",
    ),
    # -- rel-first opening --------------------------------------------------
    Capability(
        name="scan_relationship_signals",
        mechanisms=(
            "keyword_capture", "window_scoping",
            "section_scoping",
            # F3 PIPELINE half (the fan-out confidence floor is an algorithmic
            # constant on the step) and F8 (window_tokens, the legacy token
            # budget, declared by the flow instead of held in the engine).
            "confidence_floor_gate", "policy_cap",
            # relationship negation binds at hit birth, here
            "negation_bind",
         "declared_input",),
        summary="Locate relationship signals in text before any entity exists.",
        consumes=(Port("layout_document", _ONE),),
        emits=(Port("rel_signal", _OPT_MANY), Port("anchor_window", _OPT_MANY)),
        knobs=as_mapping([
            _knob(
                "fan_window",
                KnobType.INTEGER,
                "Fan-out window scoping: +/- this many sentences around each "
                "anchor sentence form the anchor's window; birth_slugs, "
                "evidence_model_ner and bind_relationships then operate ONLY "
                "inside anchor windows (each sentence processed once; declared "
                "self-reference surfaces and the protagonist surface stay "
                "whole-document, regex only). 0 = the anchor sentence only "
                "(legacy fan-out at its defaults). ABSENT = no windows: the "
                "whole-document sweep, byte-identical to every run before "
                "2026-09-02. No registry default on purpose.",
                provenance=(
                    "RETEST-DESIGN-20260902 E1; LEGACY-DOSSIER s1a (window "
                    "formula |dsent|*100 <= 50 => anchor sentence only). Schema: "
                    "relationship_signal_step.fan_window."
                ),
                minimum=0,
            ),
            _knob(
                "endpoint_types_as",
                KnobType.ENUM,
                "How the anchor's declared subject/object types reach the "
                "window: filter = only candidates whose SETTLED verdict is one "
                "of the expected types may seat (legacy); mass = the expected "
                "types are read against the endpoint-universe MASS (v6.3 "
                "Option-B, the current binder). ABSENT = filter when "
                "fan_window is set, mass otherwise (schema). Travels on the "
                "anchor_window records; bind_relationships applies it.",
                provenance=(
                    "pipeline schema relationship_signal_step.endpoint_types_as "
                    "and RETEST-DESIGN N1 (Option B as a lever)."
                ),
                members=("filter", "mass"),
            ),
        ]),
        # NO POLICY TABLE. `window_tokens` and `sentence_size_estimate` were
        # RETIRED and `confidence_floor` MOVED to `bind_relationships.policy` by
        # the 2026-09-07 decisions (F8-WINDOW-DEFAULT, F3-FLOOR-PLACEMENT).
        # All three were kept declared for ONE transitional window so a
        # flow written before the change still compiled, and announced as inert on every run.
        # kgspin-blueprint landed the change (499f1f0): no flow of record and no
        # retest cell declares any of them. The declarations are DELETED here
        # (M2-1) — a migration notice kept past its window is itself a
        # declared-and-inert field, which is the class this programme removes.
        provenance=(
            "fan_out_* flows, tagged [rel_scan].  The rel-first family's opening "
            "move; 'Rel-first extraction' (identity.description)."
        ),
    ),
    Capability(
        name="birth_slugs",
        mechanisms=(
            "keyword_capture", "window_scoping",
            # R10 completion: census #13 and #14, suppression records
            "short_surface_drop", "slug_fragment_in_name",
            # F8: the per-role candidate cap, applied here because this is
            # where the pool is created and a cap applied later would already
            # have paid for the candidates it discards.
            "policy_cap",
         "declared_input",),
        summary="Birth untyped slug candidates from the whole document.",
        consumes=(Port("layout_document", _ONE), Port("anchor_window", _OPT_MANY)),
        emits=(Port("slug_candidate", _OPT_MANY),),
        # The `policy:` BLOCK is declared as a KNOB as well as as a policy
        # table, exactly as `observe_type` declares its. Both declarations are
        # needed and they say different things:
        #
        #   * `policy=` below is the TABLE the compiler validates the authored
        #     block against, entry by entry (`_compile_step_policy`), and it is
        #     what `policy_value()` reads;
        #   * this KNOB is what says the step ACCEPTS a `policy:` block at all.
        #
        # Only the second reaches the capability export
        # (the export projects `cap.knobs` and not `cap.policy`), and
        # blueprint judges its experimental cells
        # HERMETICALLY against that export. So a capability that took a policy
        # block without declaring this knob exported `knobs: []` while every
        # flow of record wrote `birth_slugs.policy.max_candidates_per_role` — which reads, correctly and
        # uselessly, as UNDECLARED_KNOB; blueprint's tests fail on exactly that.
        #
        # NOT required, and that is the difference from `observe_type`'s: an
        # observation step MUST carry its policy inline, and an absent block
        # here runs nothing and is an exact identity (AC-6 arm C).
        #
        # The compiler already skips this knob when validating the entry
        # (`compiler.py`, `key == "policy" and capability.takes_step_policy`),
        # so declaring it changes NO engine behaviour — it changes what the
        # export tells a consumer.
        knobs=as_mapping([
            _knob(
                "policy",
                KnobType.BLOCK,
                "The step's policy block, INLINE. Its entries are the "
                "capability's declared policy table, not free-form.",
                provenance=(
                    "The three fan_out flows write `birth_slugs.policy.max_candidates_per_role`. "
                    "NO `contracts.validate_*` exists for this block and none "
                    "is invented: it is validated ENTRY BY ENTRY against the "
                    "capability's own policy table by "
                    "`flow.compiler._compile_step_policy`, which is R2's rule "
                    "for knobs applied to policy — a typo'd entry fails "
                    "compile. `observe_type` names "
                    "`validate_observation_policy` here because its block "
                    "collapses into a single validated dataclass; this one "
                    "does not."
                ),
            ),
        ]),
        policy=as_mapping([
            _knob(
                "max_candidates_per_role",
                KnobType.INTEGER,
                "Cap on slug candidates born per anchor window (per ROLE in "
                "the legacy fan-out's vocabulary). The cut is ledgered with "
                "the policy_key and the value, so a run says what it dropped "
                "rather than only what it kept.",
                provenance=(
                    "SPEC-feature-parity-v632 F8; legacy "
                    "FanOutConfig.max_candidates_per_role = 50. Never tuned "
                    "(runbooks BASELINE_FAILURE 04-27) because it was an "
                    "engine literal a flow could not reach."
                ),
                minimum=1,
            ),
            _knob(
                "top_k",
                KnobType.INTEGER,
                "Cap on the whole-document candidate pool this step emits, "
                "after the per-window cap. ABSENT = no cap. The published "
                "fan_out flows leave it out: the names written most often are "
                "kept, so on a long document it drops the names written once "
                "or twice, which most relationships are about.",
                provenance="SPEC F8; legacy ScoringConfig.top_k = 50.",
                minimum=1,
            ),
            _knob(
                "top_k_scope",
                KnobType.ENUM,
                "WHICH pool top_k ranks. document = the whole-document pool "
                "(ranked by mention count). window = one pool per anchor "
                "window, ranked by mention count inside the window; a mention "
                "survives when a window holding its sentence kept its surface. "
                "ABSENT = document, byte-identical. window without anchor "
                "windows on the wire (no fan_window) fails the run; declared "
                "without top_k it cuts nothing and the run says so.",
                provenance=(
                    "Fan-out restore, scope 1: "
                    "RC-3 (the whole-document top_k: 50 kept 'form'/'september' "
                    "and cut every officer, 0/77). Legacy ScoringConfig.top_k "
                    "sliced a per-anchor scored list."
                ),
                members=("document", "window"),
            ),
        ]),
        provenance=(
            "fan_out_balanced: 'birth_slugs  # whole-doc text in; untyped slug "
            "candidates out'.  READING NOTE: rel_signal is deliberately NOT "
            "declared an input, because the flow comment says whole-doc TEXT in. "
            "The rel-first ORDER of scan-then-birth is therefore an authoring "
            "choice in these flows, not a consequence of the contracts; "
            "rel_signal becomes load-bearing at bind_relationships, which does "
            "require it.  See divergence ledger D-3."
        ),
    ),
    Capability(
        name="coalesce_slugs",
        mechanisms=(
            "identity_coalescence",
            # The maker split on the fan-out family's candidates (flow-family
            # parity).
            "mention_cluster",
         "declared_input",
            # The embedded-master claim, before
            # the maker split; it reads the layout text and casts the host's vote
            "embedded_master",
            # The stoplist at the head + maker-split reads
            "master_stoplist",),
        summary="Coalesce slug candidates into entity candidates under one identity rule.",
        consumes=(Port("slug_candidate", _MANY), Port("layout_document", _ONE),
                  # The embedded-master claim honours the anchor windows birth_slugs honours
                  Port("anchor_window", _OPT_MANY)),
        emits=(Port("entity_candidate", _OPT_MANY),),
        mutates=("evidence_markers",),
        knobs=as_mapping([
            _knob(
                "identity",
                KnobType.ENUM,
                "The identity under which two slugs are the same candidate.",
                provenance=(
                    "pipeline schema knob example ('identity: "
                    "normalized_surface_and_section  # on coalesce_slugs') and "
                    "all three fan_out flows.  PROVISIONAL ROSTER: one member is "
                    "all the ratified set evidences; the enum is still enforced "
                    "so a typo fails (R2)."
                ),
                members=("normalized_surface_and_section",),
                members_are_provisional=True,
                required=True,
            ),
        ]),
        provenance="fan_out_* flows.",
    ),
    # -- ent-first opening --------------------------------------------------
    Capability(
        name="detect_entities",
        mechanisms=("model_detection", "self_reference_registration", "window_scoping", "section_scoping", "declared_input", "gliner_labels", "birth_refused",
            # R10 completion: census #13 (short surface) and the model
            # wrappers' records #42-#44 (also accepted from any step: RUN_WIDE_MECHANISMS)
            "short_surface_drop", "spacy_label_drop", "gliner_label_plan", "gliner_score_threshold",
            # Identity by overlap
            "mention_index", "mention_cluster",
            # The embedded-master claim
            "embedded_master",
            # The stoplist at the head + decoration reads
            "master_stoplist",
            # The shared declared-name search at
            # birth-time resolution, on a flow that runs no evidence_anchors
            "protagonist_declaration",
            # Vote attribution: a
            # vote counts only on the span it was cast on
            "vote_attribution",
            # A positioned
            # `birth: true` anchor entry is a producer here, before the clusters resolve
            "anchor_producer",),
        summary="Detect entity candidates in chunks with the named model families.",
        consumes=(Port("chunk", _MANY), Port("layout_document", _ONE)),
        emits=(Port("entity_candidate", _OPT_MANY), Port("entity_window", _OPT_MANY)),
        mutates=("evidence_markers",),
        knobs=as_mapping([
            _knob(
                "components",
                KnobType.LIST_OF_ENUM,
                "Evidence families that detect here; each is its own family.",
                provenance=(
                    "discovery_* flows ([spacy] / [spacy, gliner]).  Members are "
                    "the R4 detector families."
                ),
                members=DETECTOR_FAMILIES,
                required=True,
            ),
            _knob(
                "entity_window",
                KnobType.INTEGER,
                "The ent-first mirror of fan_window: for EACH recorded mention "
                "of a detected candidate, the relationship steps (trigger, "
                "L-module, H-module) may examine only sentences within +/- this "
                "many of it; the union of all mention windows is the scored set "
                "(each sentence once); orphans stay (entity_scope governs "
                "admission). Emits triage_ratio. Needs span_inventory=all to see "
                "every mention. ABSENT = whole-document scoring, byte-identical. "
                "No registry default on purpose.",
                provenance="RETEST E7; schema detection_step.entity_window.",
                minimum=0,
            ),
            _knob(
                "self_reference_birth",
                KnobType.BOOLEAN,
                "Birth the bundle's declared self-reference surfaces ('we', "
                "'our', 'the Company') on the ent-first spine exactly as "
                "birth_slugs does on fan-out: whole-document regex, case-"
                "insensitive, spans per span_inventory, no evidence marker (the "
                "resolution site binds them to the protagonist). Default false "
                "= current (spaCy never emits them).",
                provenance=(
                    "E3b: the legacy discovery rule's "
                    "coref map keyed on protagonist.self_reference; the v6.3 fan-out "
                    "birth_slugs self-reference sweep (2026-08-31)."
                ),
                default=False, has_default=True,
            ),
            _knob(
                "birth_components",
                KnobType.LIST_OF_ENUM,
                "Which of the declared components BIRTH candidates; the others "
                "contribute evidence markers to candidates already born (a "
                "typer). ABSENT = every declared component births (current). "
                "Legacy: discovery_deep = GLiNER birth per chunk; rapid/"
                "balanced = spaCy birth; GLiNER-as-typer everywhere else.",
                provenance=(
                    "RETEST-DESIGN-20260902 E4; LEGACY-DOSSIER s2c. Per-token "
                    "vote reconciliation (reconcile_deep_entity_types) maps to "
                    "marker pooling under the flow's declared aggregation."
                ),
                members=DETECTOR_FAMILIES,
            ),
            _knob(
                "span_inventory",
                KnobType.ENUM,
                "Which occurrences of a detected surface are recorded as spans: "
                "first_per_chunk (one span per surface per chunk — the "
                "Phase A/B measured behaviour and the documented default, "
                "byte-identical to the control) or all (every occurrence, as "
                "fan-out birth records — the complete inventory every "
                "sentence-window mechanism reads). Schema: "
                "detection_step.span_inventory.",
                provenance=(
                    "Phase B (ARCHITECTURAL "
                    "fix, Phase C headline lever): the family's span inventory "
                    "must be complete for GLiREL windows, the sentence-scope "
                    "L-module and the anchor binder to see the registrant. "
                    "Declared as a knob so the attribution pair can run on one "
                    "engine; the ratified flows carry no value and keep the "
                    "measured behaviour until a flow file says otherwise."
                ),
                members=("first_per_chunk", "all"),
                default="first_per_chunk",
                has_default=True,
            ),
            _mention_index_knob(),
            _span_attributed_votes_knob(),
        ]),
        provenance=(
            "R1 names detect_entities among the discovery additions.  It emits "
            "markers as well as candidates because MODEL s4 rules that 'birth "
            "labels are ordinary first markers' -- a detection type is evidence, "
            "not a verdict."
        ),
    ),
    # -- evidence -----------------------------------------------------------
    Capability(
        name="evidence_keywords",
        mechanisms=(
            "keyword_capture",
        ),
        summary="Emit keyword-walk capture evidence over the candidates.",
        # ``layout_document`` was
        # declared a REQUIRED input here and the handler has never read it: a
        # depth-8 fixpoint walk of ``spine_bindings.evidence_keywords`` finds
        # ``entity_candidate`` and nothing else. The bug names two possible
        # readings and says core must decide which. THE DECLARATION IS STALE,
        # and the decision is substantive rather than clerical: F10 is the row
        # that would have needed the layout, and it does not -- the keyword walk
        # matches ``ontology.<T>.keywords`` against the CANDIDATE SURFACE, which
        # is what makes each hit one claim about one candidate. Matching against
        # the running text would emit a marker for every occurrence of a token
        # anywhere, and quorum counts families: the same authored list would
        # then look like independent corroboration of itself. So the port is
        # DROPPED, not the read added.
        #
        # The appositive reach RE-READS it, as
        # C7 did for register_doc_aliases: an APPOSITIVE headed by a declared
        # keyword (`<name>, a new <...> architecture, ...`) is read off the
        # layout text beside the candidate's own recorded span — still one
        # claim about one candidate, never a sweep of the running text — so
        # the port returns OPTIONAL: a flow with no layout walks the surface
        # exactly as before.
        consumes=(Port("entity_candidate", _MANY),
                  Port("layout_document", Cardinality.ZERO_OR_ONE),),
        emits=(),
        mutates=("evidence_markers",),
        provenance=(
            "All six deterministic flows.  Family: keyword (R4).  Port set "
            "corrected 2026-09-07: layout_document was declared "
            "required and never read; re-declared OPTIONAL 2026-10-10 "
            "(the appositive reach)."
        ),
    ),
    Capability(
        name="evidence_model_ner",
        mechanisms=(
            "model_detection", "window_scoping",
         "declared_input", "gliner_labels",
            # R10 completion: census #13 at the model-NER birth gate and the
            # model wrappers' records #42-#44
            "short_surface_drop", "spacy_label_drop", "gliner_label_plan", "gliner_score_threshold",
            # Model hits attach to the candidate mention they overlap
            "mention_index",
            # ... and count only when cast on its name-core span
            "vote_attribution",),
        summary="Emit model-NER evidence over the candidates.",
        consumes=(Port("entity_candidate", _MANY), Port("layout_document", _ONE),
                  Port("anchor_window", _OPT_MANY)),
        # OPTIONAL: `birth_components` puts model births on it, and a run cut into its names its pieces.
        emits=(Port("entity_candidate", _OPT_MANY),),
        mutates=("evidence_markers",),
        knobs=as_mapping([
            _knob(
                "components",
                KnobType.LIST_OF_ENUM,
                "Evidence families contributing here; each is its own family.",
                provenance=(
                    "fan_out_balanced: 'components: [spacy, gliner]  # each its "
                    "own family; evidence semantics only'."
                ),
                members=DETECTOR_FAMILIES,
                required=True,
            ),
            _knob(
                "birth_components",
                KnobType.LIST_OF_ENUM,
                "Which of the declared components may BIRTH a candidate from a "
                "hit whose surface no slug candidate carries, inside the anchor "
                "windows only. ABSENT = none: evidence only, byte-identical "
                "(the fan-out contract since 2026-08-28). A born hit passes the "
                "detector instance-shape gate discovery's births pass (a "
                "number, a function word or a bare common noun births "
                "nothing). Must be a subset of components; declared without "
                "anchor windows on the wire (no fan_window) it fails the run. "
                "With fan_window declared, a document with zero anchors births "
                "nothing and says so (window_scoping no_op, fan_window_empty; "
                "zero anchors).",
                provenance=(
                    "Fan-out restore, scope 2 — the E4 "
                    "'GLiNER as birth' design (detect_entities.birth_components) "
                    "on the fan-out spine; it fixes a root cause (a GLiNER hit was "
                    "dropped unless its surface was already a slug candidate)."
                ),
                members=DETECTOR_FAMILIES,
            ),
            _mention_index_knob(),
            _span_attributed_votes_knob(),
            *_ner_model_knobs(),
        ]),
        provenance=(
            "fan_out_* flows.  The rel-first counterpart of detect_entities: the "
            "candidates already exist, so the models contribute EVIDENCE only "
            "('evidence semantics only')."
        ),
    ),
    Capability(
        name="evidence_anchors",
        mechanisms=(
            # `negation_bind` moved to scan_relationship_signals (relationship negation binds at hit birth)
            "anchor_assert", "suppression", "capitalization",
            # On a flow with no detect_entities (fan-out) the anchor producer's proposals are
            # placed here by position; on every flow the one-vote-per-entry rule drops a duplicate here
            "anchor_producer",
            "surface_strip", "capture_delimiter",
            # `position: adjacent` adjudicated against the document's
            # LAYOUT, and the NEAR MISS that used to be silent on both outcomes.
            "anchor_adjacency",
            # A `role: delimiter` entry MARKS its type rather than
            # voting on it. Declared here because the claim is made here — the
            # observation that honours it declares the same mechanism, and both
            # sites emit, because a claim made and a claim honoured are two
            # decisions and only one of them is visible in the verdict.
            # resolve-outranks-suppress is evaluated HERE, where suppression is
            # evaluated -- P07 asserts the ORDER for a surface, and the order
            # only exists at the site that consults both.
            "use_precedence",
            # ...and a surface that resolves is slugged to the protagonist here
            # rather than becoming its own entity.
            "self_reference_registration",
            # The 2(c)/2(d) noise classes: a surface made
            # entirely of what the artifact declares about OTHER surfaces.
            "name_token_gate",
            # HOW a surface met a declared deictic — exactly, or with
            # a leading determiner elided under the artifact's own pack block.
            "self_reference_match",
            # A type-level negation cue bound to the type's anchor match,
            # negating the marker that anchor emitted.
            "type_negation",
            # How the run's declared protagonist was resolved — a
            # matched candidate, a placeholder, or none declared. Once per run.
            "protagonist_resolution",
            # A declared
            # protagonist WRITTEN in the text, which no detector proposed, is
            # born as a candidate here — and every guard that refused one.
            "protagonist_declaration",
        ),
        summary="Emit anchor assertions and vetoes, including negation-cue binding.",
        # ``rel_signal`` was undeclared
        # and is read. The flow comment says so in as many words -- "includes
        # negation-cue binding" -- and negation binds a cue to a REL ANCHOR
        # HIT, so the input is the capability's contract, not an internal.
        # OPTIONAL: a flow with no rel scan still runs this step, and the
        # handler emits ``negation_bind no_op``.
        consumes=(Port("entity_candidate", _MANY), Port("layout_document", _ONE),
                  Port("rel_signal", _OPT_MANY)),
        # The protagonist PLACEHOLDER, when no candidate is the
        # declared protagonist. Optional: a run whose protagonist matched a
        # candidate (or declared none) emits nothing here. Also the candidate
        # born on a declared name written in the text, and the self-reference
        # mention candidates that attest a placeholder (protagonist_declaration).
        emits=(Port("entity_candidate", _OPT_MANY),),
        mutates=("evidence_markers",),
        provenance=(
            "All six deterministic flows.  fan_out_balanced: 'evidence_anchors  "
            "# includes negation-cue binding'.  Family: anchor (R4)."
        ),
    ),
    Capability(
        name="enrich_relation_model",
        # ``endpoint_type_binding`` was EMITTED and not
        # declared, and R10 turns that into a ContractBreach that killed
        # fan_out_deep on 10 of 14 pinned filings after 137-479 s of GLiREL.
        #
        # OPTION 1 of the bug, and the reason it is the honest one: this step
        # DOES adjudicate endpoint typing. ``_seat_universe`` (shared with
        # ``extract_relationships_trigger``) excludes hard-vetoed candidates
        # from the seat universe -- "a vetoed candidate is not an
        # endpoint-universe member" -- which is an endpoint-type decision
        # stated as one, and ``_relation_model_propose``'s ``typed_only`` /
        # ``seat_check`` arms refuse a proposal whose endpoint carries no mass
        # for the declared seat. Option 2 (mark under a mechanism the caller
        # declares) would have made the SAME decision wear two names depending
        # on which step reached the helper, and a probe asserting on
        # ``endpoint_type_binding`` would then miss half its population --
        # which is the measurement failure R10 exists to prevent.
        #
        # Why it fired on some documents and not others: the refused branches
        # are document-dependent (no hard veto on the wire, no refusal, no
        # event), so JNJ and the three demo documents completed while AAPL,
        # AMZN, GOOG/GOOGL, GS, JPM, MSFT, NVDA and two held-out filings breached.
        mechanisms=("relation_model_enrichment", "endpoint_type_binding",
                    # Census #73, GLiREL's internal threshold / top_k
                    "glirel_score_threshold",
                    # The SHARED
                    # proposer `_relation_model_propose` ledgers its protagonist_role
                    # orientation (read-key instrumentation) — declared on both
                    # steps that reach it, so one decision wears one name.
                    "endpoint_direction",
                    # D1 — the H-module proposal is a rel FIXED POINT and casts
                    # the seat prior over both endpoints before the seat test.
                    "seat_prior",
                    # The same class a second time: a change taught the
                    # SHARED proposer `_relation_model_propose` to refuse a nested mention
                    # and a list co-member pair under `rel_endpoint_binding`, and
                    # `_co_member_gap` to report a missing parser under it. Only
                    # `extract_relationships_hmodule` declared that name, so every
                    # fan_out_deep run that reached one of those branches died in
                    # ContractBreach (10 of 10 gold runs). Option 1
                    # again, for the reason above: it IS an endpoint-binding
                    # decision, and one decision must wear one name whichever step
                    # reaches the helper.
                    "rel_endpoint_binding",
                    # Same helper, latent until a flow puts `entity_window` on the
                    # wire before this step (the port is declared below).
                    "window_scoping",
                    # List co-members (amended): the
                    # shared proposer puts a list co-member pair ON THE WIRE tagged
                    # `co_member` undecided (`co_member_provisional`); `re_observe`
                    # decides it, `admit` refuses one still undecided.
                    "co_member_pairs"),
        summary="Enrich with relation-model proposals over existing candidates.",
        # ``entity_window``, ``rel_signal`` and ``relationship_candidate``
        # were undeclared and are read. All three are OPTIONAL -- the enrichment
        # runs on a flow that declares no windows, no anchor scan and no prior
        # proposals -- but declaring them is what puts the corresponding edges
        # in the derived data-flow graph. Their absence was reported there as
        # IN_CODE_NOT_DECLARED dark flow.
        consumes=(Port("entity_candidate", _MANY), Port("layout_document", _ONE),
                  Port("entity_window", _OPT_MANY), Port("rel_signal", _OPT_MANY),
                  Port("relationship_candidate", _OPT_MANY)),
        emits=(Port("relationship_candidate", _OPT_MANY),),
        provenance=(
            "fan_out_deep ('full model evidence plus GLiREL enrichment'); named "
            "by R1 among the additions."
        ),
    ),
    Capability(
        name="register_doc_aliases",
        mechanisms=(
            "doc_alias_registration", "doc_alias_resolution",
            "self_reference_registration", "use_precedence",
            "provenance_dedupe",
        ),
        summary="Register document-scoped short forms of established entities.",
        # Same finding as evidence_keywords, same disposition. Doc aliases are established
        # by one candidate SURFACE heading or suffix-stripping to another; the
        # registry is built from this document's candidates and discarded with
        # the run. There is no layout question in that, and the depth-8 walk
        # agrees: ``entity_candidate`` only.
        consumes=(Port("entity_candidate", _MANY),
                  # C7: a
                  # DEFINED TERM — `<name> ("<short>")` — is read off the
                  # layout text beside a recorded span. Optional: a flow with
                  # no layout registers the surface arms exactly as before.
                  Port("layout_document", Cardinality.ZERO_OR_ONE),),
        emits=(Port("doc_alias", _OPT_MANY),),
        mutates=("evidence_markers",),
        knobs=as_mapping([
            _knob(
                "self_reference_key",
                KnobType.BOOLEAN,
                "Run the self-reference check by normalised key after every "
                "alias arm: a candidate whose whole key is a key of the "
                "registrant's declared names, their legal-form-stripped forms, "
                "the bundle's self-reference tokens or the registrant's "
                "captured aliases resolves onto the registrant. The flow arms "
                "the mechanism; the bundle's declarations feed it. Default "
                "false = the step without the check, byte-identical to before "
                "the check landed.",
                provenance=(
                    "READING: mastering after extraction, per type, and self-reference by "
                    "normalised key; armed by "
                    "the flow (code-placement review: "
                    "'pipeline chooses the mechanism, "
                    "bundle arms it')."
                ),
                default=False, has_default=True,
            ),
        ]),
        provenance=(
            "All six deterministic flows: 'register_doc_aliases  # "
            "established-entity short forms (R4)'.  The dynamic half of "
            "anchor-object SPEC s4: '(the \"X\") both asserts corporate-body on "
            "the preceding name and registers X as a self-ref for THAT document "
            "only.'"
        ),
    ),
    # -- candidate cleaning (SPEC-feature-parity-v632 F4) -------------------
    Capability(
        name="clean_candidates",
        mechanisms=("candidate_sieve", "declared_input",
                    # A surface the ARTIFACT declares is exempt from the
                    # generic SHAPE rules, and says so.
                    "sieve_exemption",),
        summary="Run the declared surface-cleaning sieves over the candidates.",
        # WHY THIS IS A PIPELINE CAPABILITY AND NOT DOMAIN FIELDS (SPEC §D
        # judgement 3). The legacy `SieveRegistry` was LIVE in the v1.3 rubric
        # and has no v6.3 capability at all, so every one of its surface rules
        # -- a leading determiner, a lowercase name, a sentence-initial
        # function word -- was simply not run on the engine we ship. Those
        # rules vary with neither the corpus template nor the domain: "a
        # candidate that is only the word `the`" is wrong in finance, in
        # medicine and in law alike. Under the placement rule that makes them
        # ALGORITHMIC, so WHICH sieves run is the flow's declaration and the
        # per-type `stoplist` they consult stays the domain's.
        #
        # It MUTATES rather than emits: a sieve records its refusal on the
        # candidate and `admit` adjudicates, exactly as the suppression grades
        # do. A step that dropped candidates off the wire itself would put a
        # surface rule ahead of every piece of evidence the document later
        # supplies about the same surface, and would hide the decision from
        # the step whose job the decision is (MODEL s4).
        consumes=(
            Port("entity_candidate", _MANY),
            # ZERO_OR_ONE, and the cardinality is the honest answer to the stale-port
            # question. Exactly one sieve (`sentence_initial_function_word`)
            # needs to know where sentences begin; the other four are pure
            # surface shape. Declaring the layout REQUIRED would repeat the
            # defect that bug found -- a contract nobody keeps -- and declaring
            # it not at all would hide a real read. Optional says both true
            # things: this capability may read it, and a flow that runs only
            # the shape sieves does not need it.
            Port("layout_document", Cardinality.ZERO_OR_ONE),
        ),
        emits=(),
        # NO `mutates`. `sieve_verdicts` is a per-run RECORD on the candidate,
        # not a declared channel — see the note in data_kinds. The handler
        # returns no emission, so the executor's contract check has nothing to
        # verify it against either; what makes the write findable is the
        # `candidate_sieve` event, which every refusal carries.
        # The `policy:` BLOCK is declared as a KNOB as well as as a policy
        # table, exactly as `observe_type` declares its. Both declarations are
        # needed and they say different things:
        #
        #   * `policy=` below is the TABLE the compiler validates the authored
        #     block against, entry by entry (`_compile_step_policy`), and it is
        #     what `policy_value()` reads;
        #   * this KNOB is what says the step ACCEPTS a `policy:` block at all.
        #
        # Only the second reaches the capability export
        # (the export projects `cap.knobs` and not `cap.policy`), and
        # blueprint judges its experimental cells
        # HERMETICALLY against that export. So a capability that took a policy
        # block without declaring this knob exported `knobs: []` while every
        # flow of record wrote `clean_candidates.policy.sieves` — which reads, correctly and
        # uselessly, as UNDECLARED_KNOB; blueprint's tests fail on exactly that.
        #
        # NOT required, and that is the difference from `observe_type`'s: an
        # observation step MUST carry its policy inline, and an absent block
        # here runs nothing and is an exact identity (AC-6 arm C).
        #
        # The compiler already skips this knob when validating the entry
        # (`compiler.py`, `key == "policy" and capability.takes_step_policy`),
        # so declaring it changes NO engine behaviour — it changes what the
        # export tells a consumer.
        knobs=as_mapping([
            _knob(
                "policy",
                KnobType.BLOCK,
                "The step's policy block, INLINE. Its entries are the "
                "capability's declared policy table, not free-form.",
                provenance=(
                    "Every one of the six deterministic flows writes `clean_candidates.policy.sieves` (the five-sieve roster); the corpus-yield census records it firing on 69 of 69 runs. "
                    "NO `contracts.validate_*` exists for this block and none "
                    "is invented: it is validated ENTRY BY ENTRY against the "
                    "capability's own policy table by "
                    "`flow.compiler._compile_step_policy`, which is R2's rule "
                    "for knobs applied to policy — a typo'd entry fails "
                    "compile. `observe_type` names "
                    "`validate_observation_policy` here because its block "
                    "collapses into a single validated dataclass; this one "
                    "does not."
                ),
            ),
        ]),
        policy=as_mapping([
            _knob(
                "sieves",
                KnobType.LIST_OF_ENUM,
                "The ordered sieve roster this step runs. Each name is a "
                "surface rule re-homed from the legacy SieveRegistry; a "
                "candidate refused by one is recorded with that sieve's reason "
                "code and is not judged by the rest. An ABSENT policy block "
                "runs nothing and is an exact identity -- which is what makes "
                "adding the step to a flow safe before the roster is chosen.",
                provenance=(
                    "SPEC-feature-parity-v632 F4: 'a clean_candidates step in "
                    "the ratified flows with policy.sieves: [zero_determiner, "
                    "span_shape, lowercase_filter_e, ...]'. Roster read off "
                    "execution/cleaning_sieve.py, which is where these rules "
                    "have lived, unreachable from any v6.3 flow, since the "
                    "migration."
                ),
                members=SIEVE_NAMES,
                members_are_provisional=True,
            ),
        ]),
        provenance=(
            "SPEC-feature-parity-v632 F4. NOT in any flow of "
            "record at the time of writing: the companion blueprint sprint "
            "adds the step to the ratified flows. Registered here first so the "
            "flow that adds it compiles, and so the completeness matrix can "
            "see a capability rather than a gap."
        ),
    ),
    # -- the algebra --------------------------------------------------------
    Capability(
        name="observe_type",
        mechanisms=(
            "quorum_gate", "dominance_test", "protection_lock",
            "k_truncation", "provenance_dedupe", "abstention",
            "type_promotion",
         "aggregation_policy",
         "declared_input",
         # D6. The substitution happens
         # inside the calibrator THIS step drives, so the event is this step's
         # even though the number is the pack's.
         "family_normalization",
         # B1: the cells
         # the calibrator this step drives multiplied into mass.
         "evidence_weight_applied",
         # dropped-label vote (per pair): the label votes reach every candidate the collapse reads
         "label_vote",),
        summary="Collapse marker arrays into a type verdict under an inline policy.",
        consumes=(
            Port(
                "entity_candidate", _MANY,
                "The candidates, carrying the marker arrays this collapses.",
                requires_attributes=("evidence_markers",),
            ),
            Port(
                "children_by_parent", _ONE,
                "K-9: which domain types are eligible children of the "
                "candidate's asserted parent family.  Changes no verdict; it is "
                "what lets the pool report that a zero-evidence child was "
                "CONSIDERED rather than merely absent (probe P02).",
            ),
            Port(
                "layout_document", Cardinality.ZERO_OR_ONE,
                "The dropped-label vote reads the document "
                "text beside each recorded mention to test its declared "
                "decorations; read only when the artifact declares a "
                "`model_label_drop` row."
            ),
        ),
        emits=(),
        mutates=("type_verdict",),
        knobs=as_mapping([
            _knob(
                "policy",
                KnobType.BLOCK,
                "The observation policy, INLINE (no presets).",
                provenance=(
                    "pipeline schema, observation_step: 'Carries its POLICY "
                    "INLINE (no presets -- these files are small; verbosity is "
                    "the documentation).'  Validated by "
                    "capabilities.contracts.validate_observation_policy."
                ),
                required=True,
            ),
            _knob(
                "components",
                KnobType.LIST_OF_ENUM,
                "External evidence contributors at this step (registry ids).",
                provenance=(
                    "pipeline schema, observation_step components: 'EVIDENCE "
                    "SEMANTICS ONLY -- no override mode exists.'  None of the "
                    "eight ratified flows declares it on observe_type."
                ),
                members=DETECTOR_FAMILIES,
            ),
        ]),
        contracts=frozenset({ContractKind.OBSERVATION}),
        requires_flow_fields=("scoring_scope",),
        provenance=(
            "All six deterministic flows, tagged [typing].  Calibration is "
            "applied HERE ('raw marker scores map through per-type "
            "evidence_weights').  The children_by_parent input was added by "
            "K-9, Option A: 'promotion is typing "
            "arithmetic and belongs at observation'."
        ),
    ),
    Capability(
        name="identity_snap",
        mechanisms=(
            # row D: the null-hypothesis prior
            "null_prior",
            "master_data_match",
            # Mention projection: typing has settled
            # here in all six flows, so a typed object's forms are placed at
            # every occurrence as projected mentions before any relation stage.
            "mention_projection",
            # The stoplist's view at the snap
            "master_stoplist",
        ),
        summary="Snap candidates to master data (evidence, never a retype); project typed objects' mentions to every occurrence.",
        consumes=(
            Port(
                "entity_candidate", _MANY, "",
                requires_attributes=("type_verdict",),
            ),
            Port("layout_document", _ONE),
        ),
        emits=(),
        mutates=("evidence_markers",),
        knobs=as_mapping([
            _knob(
                "project_mentions",
                KnobType.BOOLEAN,
                "Mention projection. true: every word-bounded "
                "occurrence of a TYPED object's canonical surface or doc-alias "
                "form is placed as a projected mention of it (no typing vote), "
                "so the relation stage sees the object in every sentence that "
                "writes it; forms shared with another object, never detected "
                "as written, or not proper-noun shaped, and occurrences nested "
                "in another mention or unshaped as written, are refused in the "
                "ledger (length never refuses by itself). false: candidates are placed only where "
                "a detector fired (the behaviour before mention projection).",
                provenance=(
                    "Design: one global position space per "
                    "document, any known entity reachable at every position it "
                    "appears; plan: "
                    "'Default ON behind a declared flow knob'."
                ),
                default=True,
                has_default=True,
            ),
        ]),
        provenance=(
            "All six deterministic flows: 'identity_snap  # master data; emits "
            "evidence, never retypes'.  MODEL s4: 'NO FINALIZER CLASS -- every "
            "mechanism (master data included) emits evidence adjudicated by "
            "thresholds.'  Family: master_data (R4)."
        ),
    ),
    Capability(
        name="re_observe",
        mechanisms=(
            # Its own leashes...
            "monotone_gate", "marker_retraction", "reinforcement_floor",
            "re_entry_fixed_point",
            # ...plus the OBSERVATION's gates, because re-entry IS "the declared
            # second observation" and rescores through the same pool.  Declaring
            # only the leashes was an under-declaration, and the executor's R10
            # check is what found it.
            "quorum_gate", "dominance_test", "k_truncation",
            "provenance_dedupe",
            "protection_lock", "type_promotion", "abstention",
         "aggregation_policy",
         "declared_input",
         # D6, and for the reason the comment above gives about the gates: the
         # same calibrator, so a family first substituted for HERE gets its one
         # line here.
         "family_normalization",
         "evidence_weight_applied",
         # List co-members, as amended:
         # the collapse decides the co-member edges still on the wire and
         # undecided, and only REMOVES (`co_member_retracted`, why
         # unsettled_type | mixed_type | unlisted_type | cell_refuse |
         # outside_seat_types | list_id_absent_in_export | inverse_direction;
         # or `co_member_kept`, why cell_cross, the edge staying where it is).
         "co_member_pairs",),
        summary="The declared second observation -- the bounded monotone collapse pass.",
        consumes=(
            Port(
                "entity_candidate", _MANY,
                "The candidates, carrying both the marker arrays and the "
                "verdicts this second observation rescores.",
                requires_attributes=("evidence_markers", "type_verdict"),
            ),
            Port("children_by_parent", _ONE),
            # Co-members on the wire: the
            # collapse reads the co-member edges ON THE WIRE and removes the ones
            # the settled-type cell refuses, rewriting the bucket IN PLACE
            # (`FlowState.replace`, the filter shape `sieve_relationships` uses).
            # OPTIONAL: a flow whose re_observe follows no relationship producer
            # still compiles. It is NOT emitted — the collapse only removes, so
            # re_observe is no producer of the kind and adds no wire edge to
            # `admit` (an earlier edge to it is gone).
            Port("relationship_candidate", _OPT_MANY,
                 "co-member edges (tagged `co_member`, undecided) the collapse "
                 "decides; refused ones are removed in place"),
        ),
        emits=(),
        mutates=("type_verdict",),
        knobs=as_mapping([
            _knob(
                "passes",
                KnobType.INTEGER,
                "Bounded pass count.  Never a fixpoint loop.",
                provenance="pipeline schema re_entry_step; all six flows declare 1.",
                minimum=1,
                required=True,
            ),
            _knob(
                "monotone",
                KnobType.ENUM,
                "The monotonicity leash.",
                provenance=(
                    "A8 RULED + EDIT: strictly_improving replaces up_family_only."
                ),
                members=MONOTONE_MODES,
                required=True,
            ),
            _knob(
                "retraction",
                KnobType.ENUM,
                "What a verdict flip invalidates.",
                provenance="pipeline schema re_entry_step; all six flows declare derived_markers.",
                members=RETRACTION_MODES,
                required=True,
            ),
            _knob(
                "min_independent_sources",
                KnobType.INTEGER,
                "Cross-object reinforcement floor (anti-self-reinforcement).",
                provenance=(
                    "A11 RULED + EDIT: 'integer >= 2 (the floor is normative)'.  "
                    "A flow may raise it; nothing may lower it."
                ),
                minimum=MIN_INDEPENDENT_SOURCES_FLOOR,
                required=True,
            ),
        ]),
        contracts=frozenset({ContractKind.RE_ENTRY}),
        provenance="All six deterministic flows: 're_observe  # the collapse second pass'.",
    ),
    Capability(
        name="admit",
        mechanisms=(
            "graduation_gate", "entityhood_veto",
            "endpoint_bound_on_mass", "provenance_dedupe",
            "edge_unseated", "predicate_exclusion",
            # D4 and D7. Both adjudicate at
            # EMISSION and for the same reason: this is where the engine makes
            # its claim, and a check at each of the nine producers is a check
            # the tenth producer escapes.
            "rel_confidence_floor", "rel_evidence_source", "rel_evidence_collapse",
            # what evidence-by-evidence judging would decide, recorded and never applied
            "shadow_governance", "shadow_contrast_kill", "shadow_worth", "shadow_independence",
            "endpoint_untyped", "provenance_invariant",
            # A declared contradictor lowers a relationship's confidence at admission
            "seat_choice",
            # A negated relationship anchor (bound at hit birth) refuses every producer's edge on the pair it governs
            "negation_bind",
            # One record per admitted entity: its identity key, its mentions and the sources of its counted votes;
            # two admitted entities on one identity key are refused as an engine defect
            "identity_record",
            # EXPERIMENTAL: the relationship fields each admitted edge's stating sentence states, and the mentions
            # record when the bundle switches it on; neither decides an edge
            "relationship_fields", "mentions_record",
            # The caller's
            # evidence_policy over a verdict-carrying edge the D7 evidence check fails.
            "evidence_policy",
            # The run-level count of emitted quotes placed
            # in the input text (mapped / unmapped / multiple).
            "evidence_offsets",
            # Replay phase 1: one admitting event per admitted edge
            # (rule provenance + spans), plus the run summary.
            "edge_admission",
            # One run summary of the endpoint provenance stamped on
            # every admitted edge (a position or a declared basis per seat).
            "endpoint_provenance",
            # A possessive fixed-point edge whose endpoint did not
            # settle inside its seat types is refused where the verdict is
            # final, on both flows alike.
            "possessive_fixed_point",
            # List co-typing: a member that did not settle in its seat.
            "sibling_vote",
            # The PERSON-seat screen: an endpoint in a
            # person-family seat with no written form shaped like a name.
            "name_token_gate",
            # SPEC-feature-parity-v632: F3 (the per-type confidence floor
            # judged at graduation, floor and score both in the event) and F1's
            # ENTITY side (span completion and its malformed refusal on the
            # candidate surface, ordered before anything that judges it).
            "confidence_floor_gate", "precision_lever",
            # Impact batch 3 item 5: a list member's maker is the name inside its span.
            "list_maker",
            # Impact batch 3.5 item 2 (interim): no seat takes an identity
            # the doc-alias rule refused as ambiguous.
            "identity_refused",
            # Typing read at the seat (one record per edge and seat).
            "seat_verdict",
            # Co-members on the wire: a
            # co-member edge still tagged undecided (no re_observe after its
            # proposer) is refused here, why `undecided_at_end_of_flow`,
            # closed_at `admit` — replacing the executor end-of-flow closer.
            "co_member_pairs",
            # Formation landing 2026-09-25 (elements S, K1; BR-6): structural-token
            # endpoints; a model proposal's agent licensed by its clause.
            "structural_token_endpoint", "clause_licence",
            # F11:
            # the declared relation_kind stamped on every edge the anchor
            # binder did not already stamp — every other producer's.
            "relation_kind_stamp",
            # Direction: an
            # undirected edge written once in canonical order; and a
            # model proposal reversing a WRITTEN nominal's direction is refused
            # under the trigger's own mechanism (`nominal_seating`).
            "relation_direction", "nominal_seating",
         "declared_input",),
        summary="Consume verdicts; apply graduation rules; entityhood vetoes land here.",
        consumes=(
            # NO type_verdict requirement, and that is load-bearing: the agentic
            # family runs no observation, so its candidates carry no verdict.
            # Under the amendment this is expressed by the ABSENCE of an
            # attribute requirement rather than by a 0..n port.
            Port("entity_candidate", _MANY),
            Port("relationship_candidate", _OPT_MANY),
            # The seat reads
            # (element T, `_admission_seat_reads`) take eligibility
            # through `bindings._eligibility` -> `state.one("children_by_parent")`
            # whenever the flow has an observation step; undeclared since
            # 37679aaae. OPTIONAL, as on `bind_relationships` and
            # `promote_types_from_relationships`: the read is
            # conditional, and the agentic family -- no observation step --
            # never makes it. Declaring it REQUIRED would make the executor
            # demand an ontology from every agentic caller (executor
            # `needs_ontology`), which no agentic admit uses.
            Port("children_by_parent", _OPT_MANY),
            # Same sprint, found by the reach guard
            # (`test_admit_declares_children_by_parent_20261007`): seven gates
            # in admit's reach read the layout, every one behind
            # `state.has("layout_document")`. ZERO_OR_ONE, as on
            # `clean_candidates` / `register_doc_aliases`.
            Port("layout_document", Cardinality.ZERO_OR_ONE),
            # The relationship anchor hits, read for the negation the scan bound on them (`_negated_edges`).
            # OPTIONAL: a flow with no relationship scan has none, and the rule then reads nothing.
            Port("rel_signal", _OPT_MANY),
        ),
        emits=(
            Port("admitted_entity", _OPT_MANY),
            Port("admitted_relationship", _OPT_MANY),
        ),
        knobs=as_mapping([
            _knob(
                "graduation",
                KnobType.BLOCK,
                "Graduation rules.",
                provenance=(
                    "pipeline schema admission_step; all eight flows declare "
                    "{min_rel_support: N}.  Validated by "
                    "capabilities.contracts.validate_graduation."
                ),
                required=True,
            ),
            _knob(
                "entity_scope",
                KnobType.ENUM,
                "all_typed (default = the v6.3 behaviour, byte-identical): every "
                "candidate that clears graduation is admitted. rel_participants "
                "(legacy fan-out, 'zero orphans by construction'): only entities "
                "SEATED IN AN ADMITTED RELATIONSHIP are admitted — a candidate "
                "that cleared the floor but whose every edge lost its other "
                "endpoint is dropped, with an event.",
                provenance=(
                    "pipeline schema admission_step.entity_scope: "
                    "'Default all_typed'. RETEST-DESIGN E2; "
                    "LEGACY-DOSSIER s1 step 12."
                ),
                members=("all_typed", "rel_participants"),
                default="all_typed",
                has_default=True,
            ),
            # `zero_support_admission` and `zero_support_mention_floor` are RETIRED
            # with the zero-support arm.
            _knob(
                "span_completion_fn",
                KnobType.ENUM,
                "The completion function span completion runs when a type arms it "
                "(ontology.<T>.span_completion stays the master gate: unarmed, no "
                "function runs). extend (default; outputs unchanged, the ledger gains fn): the rightward "
                "three-phase walk with the sibling boundary. identity: the "
                "located span is kept as given, for producers whose span is an "
                "adjudicated reading (the agentic flows). Roster: "
                "capabilities.span_completion_fns.",
                provenance=(
                    "READING: "
                    "the bundle arms, the pipeline chooses the function. "
                    "Residual: unclaimed tails widened a model-located "
                    "COMPANY over a product name the model never emitted."
                ),
                members=SPAN_COMPLETION_FN_NAMES,
                default=DEFAULT_SPAN_COMPLETION_FN,
                has_default=True,
            ),
        ]),
        contracts=frozenset({ContractKind.ADMISSION}),
        provenance=(
            "All eight flows.  type_verdict is OPTIONAL (0..n) and that is "
            "load-bearing: the agentic family runs no observe_type at all -- "
            "'agentic is a black box; no typing machinery' -- so its types "
            "arrive on the candidate from enforce_schema's vocabulary filter.  "
            "Requiring verdicts here would make the two ratified agentic flows "
            "uncompilable."
        ),
    ),
    Capability(
        name="suppressed_entity_registry",
        mechanisms=(
            "suppression_registration",
        ),
        summary="End-of-flow (surface, type) suppression.",
        consumes=(Port("admitted_entity", _MANY),),
        emits=(Port("suppression_record", _OPT_MANY),),
        provenance=(
            "Final step of all eight flows: 'suppressed_entity_registry  # "
            "end-of-flow (surface,type) suppression -- PRD'."
        ),
    ),
    # -- rel binding --------------------------------------------------------
    Capability(
        name="claim_spans",
        # `endpoint_type_binding` because this step draws its candidate scope
        # through `_seat_universe`, which announces every hard-vetoed candidate
        # it excludes. That exclusion is a GATE and R10 binds it to whichever
        # capability runs it — a step that silently narrowed its own scope is
        # exactly the shape the roster exists to forbid.
        mechanisms=("offers_span_claim", "endpoint_type_binding",
         # D1. The seat prior lives in
         # REL FORMATION and is cast at every fixed point, so every
         # capability that establishes one declares it — a family
         # reachable from one step is a family dead on the others.
         "seat_prior",
         # The possessive fixed point BIRTHS its possessed member
         # here on fan-out, before the observation, like the span claim.
         "possessive_fixed_point",
         # A claimed run overlapping a candidate is ITS mention
         "mention_index",
         # The mention_index knob set OFF says so
         "declared_input",
        ),
        summary=("AMENDMENT-7: score each sentence against a predicate's "
                 "declared cues, CLAIM the ones that reach the threshold, and "
                 "birth the proper-noun members inside them — BEFORE the "
                 "observation, so every member is typed by every family."),
        # The candidates as they stand BEFORE observation — that is the point
        # of the composition. No `requires_attributes`: this step reads the
        # surface and the span, which `entity_candidate`'s own ATTRIBUTE
        # OBLIGATIONS already guarantee for every producer of the kind, and
        # requiring them here would order this step after a writer that does
        # not exist.
        consumes=(Port("layout_document", _ONE),
                  Port("entity_candidate", _MANY),),
        # A BIRTH SEAM and a claim producer. Both declared: an emission the
        # contract does not name is a ContractBreach, which is the check working.
        emits=(Port("span_claim", _OPT_MANY),
               Port("entity_candidate", _OPT_MANY),),
        mutates=("evidence_markers",),
        knobs=as_mapping([_mention_index_knob()]),
        provenance=(
            "AMENDMENT-7, on the measured composition defect: "
            "the claim and the birth shipped inside `bind_relationships`, "
            "which runs AFTER `observe_type`, so a born member was born after "
            "the only pass that could type it and settled UNKNOWN — all 31 on "
            "the measured bed. The rel-first description is 'the span is "
            "identified FIRST, then the ents are discovered and TYPED', and "
            "that is an ORDER, so it is a step."
        ),
    ),
    Capability(
        name="bind_relationships",
        parses=True,
        mechanisms=(
            # what evidence-by-evidence judging would decide on an edge the licensing lever refused
            "shadow_governance", "shadow_contrast_kill", "shadow_worth",
            # Under the collapse order this step only SEATS; what it no longer makes is ledgered
            "collapse_order",
            # The embedded-master formation
            "embedded_master",
            # `excludes_tie_break` removed:
            # declared here, emitted nowhere; the tie-break is admit's predicate_exclusion.
            "rel_endpoint_binding",
            # Census #75 via the fan-out bind arm's coordinated members
            "coordinated_subject_type",
            "negation_bind", "anchor_participant_exclusion",
            "endpoint_type_binding", "endpoint_direction", "window_scoping",
            "seat_prior",
            # Seats the possessive fixed point's claims on fan-out.
            "possessive_fixed_point",
            # F7 (C7): `relationships.<REL>.formation.enumeration`
            # is a PRODUCER — a coordinated object list makes one edge per
            # constituent. Its own mechanism, because the yield of a producer
            # that is folded into `rel_endpoint_binding` cannot be measured.
            "relationship_formation",
            # SPEC-feature-parity-v632: F1 edge side (the three edge levers),
            # F11 (relation_kind stamped on THIS binder's edges; `admit` stamps
            # every other producer's) and F8 (the
            # fan-out caps this binder applies from its step policy). F6's
            # self-loop refusal and F9's endpoint-type refusal keep the
            # mechanisms they already had, with a `reason_code` input, because
            # the spec names REASONS for those two, not new mechanisms.
            "precision_lever", "relation_kind_stamp", "policy_cap",
            # F3's PIPELINE half moved here from scan_relationship_signals
            # (2026-09-07): the legacy floor gated SCORED TRIPLES.
            "confidence_floor_gate",
            # The REL-FIRST mode. A
            # sentence whose declared cues reach the threshold CLAIMS the span
            # for a predicate, and the object seats are then every typed
            # offering inside it. Its own mechanism and not a `reason_code` on
            # `rel_endpoint_binding`, for the reason `relationship_formation`
            # is its own: the yield of a second PRODUCER folded into the
            # binder's event cannot be measured, and the confirmation sprint's
            # primary hypothesis is exactly that yield.
            "offers_span_claim",
            # Flow-family parity:
            # `anchors[].bind` (the bind verdict, the role vote
            # and list-member birth it arms, the enumeration fan-out) and
            # `compound_formation` (formed here from the split the
            # fan-out `coalesce_slugs` records).
            "anchor_bind", "role_vote", "list_member_birth", "enumeration_fan_out",
            "compound_formation",
            # The list expected-type vote
            # on fan-out — every recognised list unit is indexed and voted here too.
            "list_unit", "sibling_vote",
            # Dependency-first seating on
            # this family — the parse seats a bound hit's unconstrained seats and
            # the reading-order seats first; every parse-decided seat says why.
            "seat_basis",
            # The weighted seat choice, where the bundle arms it
            "seat_choice",
         "declared_input",),
        summary="Bind relationships against endpoint universes; CSP entropy-locked.",
        consumes=(
            Port(
                "entity_candidate", _MANY, "",
                requires_attributes=("type_verdict",),
            ),
            Port("rel_signal", _MANY),
            Port("anchor_window", _OPT_MANY),
            # Three inputs the handler reads and the export did not
            # declare. `layout_document` supplies the sentence offsets the
            # binder scopes every seat by; `children_by_parent` decides who
            # may receive an anchor's endpoint-typing claim -- the sharpest
            # case in the bug, because ontology eligibility reaching relation
            # binding is a modelling fact with consequences for what may bind,
            # and it was visible only by reading the handler; and
            # `relationship_candidate` is the dedupe seed that keeps a GLiREL
            # proposal and an anchor binding of the same claim from counting
            # twice.
            Port("layout_document", _ONE),
            Port("children_by_parent", _OPT_MANY),
            Port("relationship_candidate", _OPT_MANY),
        ),
        # NOT A BIRTH SEAM. AMENDMENT-3 briefly made it one; AMENDMENT-7 moved
        # the birth to `claim_spans`, where it runs BEFORE the observation, and
        # the port goes with it. Left declared it would be a promise this step
        # no longer keeps — and `test_c5_the_obligation_reaches_every_emitting_
        # capability` is the line that caught it, which is that pin working.
        emits=(Port("relationship_candidate", _OPT_MANY),),
        mutates=("evidence_markers",),
        # The `policy:` BLOCK is declared as a KNOB as well as as a policy
        # table, exactly as `observe_type` declares its. Both declarations are
        # needed and they say different things:
        #
        #   * `policy=` below is the TABLE the compiler validates the authored
        #     block against, entry by entry (`_compile_step_policy`), and it is
        #     what `policy_value()` reads;
        #   * this KNOB is what says the step ACCEPTS a `policy:` block at all.
        #
        # Only the second reaches the capability export
        # (the export projects `cap.knobs` and not `cap.policy`), and
        # blueprint judges its experimental cells
        # HERMETICALLY against that export. So a capability that took a policy
        # block without declaring this knob exported `knobs: []` while every
        # flow of record wrote `bind_relationships.policy.max_occurrences_per_role` — which reads, correctly and
        # uselessly, as UNDECLARED_KNOB; blueprint's tests fail on exactly that.
        #
        # NOT required, and that is the difference from `observe_type`'s: an
        # observation step MUST carry its policy inline, and an absent block
        # here runs nothing and is an exact identity (AC-6 arm C).
        #
        # The compiler already skips this knob when validating the entry
        # (`compiler.py`, `key == "policy" and capability.takes_step_policy`),
        # so declaring it changes NO engine behaviour — it changes what the
        # export tells a consumer.
        knobs=as_mapping([
            _knob(
                "dependency_first", KnobType.BOOLEAN,
                "Dependency-first seating on the FAN-OUT family (contract "
                "`seating.dependency_first`). true: the "
                "trigger rule's own picker seats a bound hit's unconstrained "
                "seats, and the seats the binder would otherwise fill by READING "
                "ORDER (identical seat types, the registrant not a side), by "
                "dependency role first — a written role holding no eligible "
                "candidate leaves the seat EMPTY; position stands only where the "
                "parse is silent. false: positional seating (the behaviour "
                "before dependency-first seating on this family).",
                provenance=_FEATURE_PROVENANCE + " Feature: dependency-first seating ("
                "fan-out follows discovery).",
                default=True, has_default=True),
            _knob(
                "policy",
                KnobType.BLOCK,
                "The step's policy block, INLINE. Its entries are the "
                "capability's declared policy table, not free-form.",
                provenance=(
                    "The three fan_out flows write `bind_relationships.policy.max_occurrences_per_role`. NOT named in the original finding, which listed `clean_candidates` and `birth_slugs`; added because it is the same defect at the same seam — the export said `knobs: []` while every fan_out flow of record wrote the block — and leaving it would have left blueprint's hermetic judge red on a third capability for the reason the other two were fixed. "
                    "NO `contracts.validate_*` exists for this block and none "
                    "is invented: it is validated ENTRY BY ENTRY against the "
                    "capability's own policy table by "
                    "`flow.compiler._compile_step_policy`, which is R2's rule "
                    "for knobs applied to policy — a typo'd entry fails "
                    "compile. `observe_type` names "
                    "`validate_observation_policy` here because its block "
                    "collapses into a single validated dataclass; this one "
                    "does not."
                ),
            ),
        ]),
        policy=as_mapping([
            _knob(
                "confidence_floor",
                KnobType.FLOAT,
                "F3, PIPELINE half, AT ITS LEGACY SEAM. A scored triple below "
                "this floor is not emitted. This is where legacy's "
                "`ScoringConfig.confidence_floor` acted — on a SCORED TRIPLE "
                "in the fan-out binder — and the number means here what it "
                "meant there.\n\n"
                "The DOMAIN-varying floor is the per-type "
                "`ontology.<T>.confidence_floor` at `admit`. Two different "
                "values, one home each (SPEC §D judgement 1).\n\n"
                "WHAT THE QUANTITY ACTUALLY IS ON THIS ENGINE, AND WHY 0.50 "
                "IS NOT ITS SCALE (F3-FLOOR-QUANTITY, "
                "2026-09-07). `rel[\"confidence\"]` here is the ANCHOR's "
                "`signal_strength`, carried onto the triple unchanged — the "
                "v6.3 spine computes no combinatorial triple score, because the "
                "CSP binder replaced the legacy triple scorer. On the shipped "
                "artifact every anchor scores 0.3, so a floor of 0.50 refuses "
                "EVERY edge of EVERY predicate, which is how `holds_position_at` "
                "was found unreachable end to end. Legacy's 0.50 was calibrated "
                "against a scorer that is not on this engine.\n\n"
                "So: the floor is kept as an OPTIONAL policy with NO registry "
                "default (absent = no gate = byte-identical), the flows of "
                "record declare none, and F3's live half is the domain per-type "
                "floor at `admit`. A flow that declares a value here is judging "
                "anchor signal strength — pick the number against THAT scale, "
                "not against legacy's.\n\n"
                "IT JUDGES A NEW TRIPLE ONLY. The dedupe branch above raises an "
                "existing edge's confidence to the max of its assertions and "
                "never lowers it, so an edge that cleared the floor cannot fall "
                "back under it; re-judging there would refuse an edge on the "
                "strength of a weaker repetition of a claim that already "
                "passed.",
                provenance=(
                    "SPEC F8/F3; legacy ScoringConfig.confidence_floor = 0.50 "
                    "('configuration for combinatorial triple scoring'). "
                    "Placed here on 2026-09-07, on the finding that "
                    "the first placement (anchor hits, at the scan) gated a "
                    "different quantity."
                ),
                minimum=0.0, maximum=1.0,
            ),
            # `type_compat_dominant_ratio`, `promotion.top_k` and
            # `promotion.min_prior` are DELETED from this table. They were
            # declared here with legacy provenance and NOTHING in `src/` read
            # any of them — declared-and-inert, which is the class this
            # programme removes, sitting inside the sprint that removed it
            # elsewhere. Harmless today (an unread policy entry changes
            # nothing) and exactly the shape that lets a flow believe it set a
            # constraint. If a need appears they come back WITH A READER, which
            # is the F12 pattern: the derivation and the caller land together
            # or neither does.
            _knob(
                "max_occurrences_per_role",
                KnobType.INTEGER,
                "Cap on candidate OCCURRENCES considered for one seat inside an "
                "anchor's scope.\n\n"
                "R-1 (2026-09-07). This was spelled "
                "`max_candidates_per_role`, the same name as the cap on "
                "`birth_slugs` — and the two gate DIFFERENT POPULATIONS. "
                "`birth_slugs` caps candidates BORN per sentence, which is the "
                "quantity legacy's `FanOutConfig.max_candidates_per_role = 50` "
                "was calibrated against. This one caps OCCURRENCES of already-born "
                "candidates inside one anchor's window: a smaller and "
                "differently-shaped set, on which 50 means something else.\n\n"
                "One legacy constant, two seams, one name was the "
                "WINDOW-TOKENS-NAME-COLLISION defect a second time. The old "
                "spelling is REFUSED on this step — no dual read — so a flow "
                "written before the rename fails loudly rather than capping a "
                "population it did not mean to.\n\n"
                "ABSENT ⇒ no cap ⇒ byte-identical, as every policy entry.",
                provenance=(
                    "SPEC F8; RENAMED from `max_candidates_per_role` by the "
                    "2026-09-07 decision on `lifted-constants.md` row R-1 "
                    "(F3-FLOOR-QUANTITY-GENERALISED). The legacy constant "
                    "FanOutConfig.max_candidates_per_role = 50 remains the "
                    "provenance of the `birth_slugs` cap, which gates the "
                    "quantity it was calibrated against; this one does not."
                ),
                minimum=1,
            ),
        ]),
        # Flow-family parity: the
        # binder honours an anchor entry's `bind`, and `_bind_seats` walks a
        # colon-list row set under the same parser guard the trigger rule
        # declares. ONE value, declared on each capability that reads it.
        engine_constants=as_mapping([
            _engine_constant(
                "colon_list_max_rows", 32,
                reason=(
                    "A PARSER GUARD, not a lever — "
                    "the trigger rule's declaration, read here because the "
                    "fan-out binder now seats a bound colon-list row set with "
                    "the same `_bind_seats`. A list running past 32 "
                    "rows is a document the walk has lost the thread of."
                ),
                provenance="LEGACY-DOSSIER s2a (4): _COLON_LIST_MAX_ROWS = 32.",
            ),
        ]),
        provenance=(
            "fan_out_* flows: 'bind_relationships  # consumes endpoint "
            "universes; CSP entropy-locked'.  Requiring rel_signal is what makes "
            "this the REL-FIRST binder: it can only appear in a flow that "
            "scanned signals first, which is the contract expression of the "
            "family split."
        ),
    ),
    # -- edge-side precision, as its own capability -------------------------
    Capability(
        name="sieve_relationships",
        mechanisms=("precision_lever",
                    # what evidence-by-evidence judging would decide on an edge the licensing lever refused
                    "shadow_governance", "shadow_contrast_kill", "shadow_worth"),
        summary=("Run the edge-side precision sieves over the relationship "
                 "candidates on the wire; a refused candidate is removed."),
        consumes=(
            # REQUIRED (min 1) on purpose: it is what makes the position
            # provable rather than conventional. A sieve is only meaningful
            # after something has formed edges, and R1 says ordering validity
            # derives ONLY from these contracts — an optional port would let
            # the step compile at the top of a flow, where it would judge an
            # empty wire and report a clean run.
            Port("relationship_candidate", _MANY,
                 "the candidates formed by any earlier `extract_relationships_*` "
                 "or `bind_relationships` step"),
            # The levers judge SURFACES and SETTLED TYPES, which live on the
            # candidate objects and not on the edge dicts. Requiring
            # `type_verdict` is what forces the step after typing: the
            # generic-endpoint sieve's type-pair arm reads a settled verdict,
            # and a sieve placed before `observe_type` would read `None` for
            # every endpoint and quietly disarm that arm.
            Port("entity_candidate", _MANY, "",
                 requires_attributes=("type_verdict",)),
            # The licensing-cue lever's clause window needs the SENTENCE. A
            # candidate carries only its `evidence` prefix, so the full
            # sentence is recovered from the layout by that prefix.
            Port("layout_document", _ONE),
        ),
        emits=(Port("relationship_candidate", _OPT_MANY,
                    "the SURVIVORS. This step is a filter: it rewrites the "
                    "kind's bucket rather than appending to it, so the "
                    "emitted count is what `admit` goes on to read."),),
        provenance=(
            "READING: the edge-precision capability; "
            "no ratified artifact names this capability — it is the "
            "factoring of a judgement that an earlier design "
            "placed inside `bind_relationships`, where only the "
            "`fan_out` family could reach it. The measurement is one filing's "
            "ledger on `discovery_deep`+trigger: 111 "
            "`precision_lever` events, all of them the entity-side span "
            "completion at `admit`, ZERO edge-side, and `ai` admitted as an "
            "`offers` object while the artifact lists `ai` in that "
            "predicate's `generic_noun_lexicon`. The levers' CONFIG stays "
            "where F1 put it — `relationships.<REL>.precision`, per predicate, "
            "the DOMAIN's — so this capability declares no knobs and no "
            "policy: everything it does is armed by the artifact, and a flow "
            "composing it expresses only WHERE the judgement happens."
        ),
    ),
    Capability(
        name="extract_relationships_hmodule",
        parses=True,
        mechanisms=(
            "relation_model_enrichment", "rel_endpoint_binding",
            "endpoint_type_binding", "nli_entailment",
            "seat_prior",
            # Census #73, GLiREL's internal threshold / top_k
            "glirel_score_threshold",
            # `excludes_tie_break` removed
            "negation_bind",
         "window_scoping",
         # List co-members (`co_member_provisional`): the
         # co-member edge goes on the wire tagged undecided.
         "co_member_pairs",
         # Read-key instrumentation:
         # the proposer's protagonist_role orientation, which it always applied
         # silently, is ledgered — flipped (`applied`) or consulted (`no_op`).
         "endpoint_direction",),
        summary="H-Module relationship extraction: the heavy proposer over typed candidates.",
        consumes=(
            Port(
                "entity_candidate", _MANY, "",
                requires_attributes=("type_verdict",),
            ),
            Port("layout_document", _ONE),
            Port("entity_window", _OPT_MANY),
            # per_anchor_predicate needs the anchors; optional so the
            # per_typed_pair flows compile unchanged.
            Port("rel_signal", _OPT_MANY),
            # The handler reads what is already on the wire so a
            # proposal it repeats raises support instead of adding a second
            # edge. Undeclared, that dedupe edge was absent from the derived
            # graph while the code carried it.
            Port("relationship_candidate", _OPT_MANY),
        ),
        emits=(Port("relationship_candidate", _OPT_MANY),),
        mutates=("evidence_markers",),
        knobs=as_mapping([
            _knob(
                "mode",
                KnobType.ENUM,
                "per_typed_pair (current): GLiREL over every sentence holding "
                ">=2 typed candidates against every declared label. "
                "per_anchor_predicate (legacy fan_out_deep verifier): per "
                "anchor sentence, ONE label — the anchor's predicate — at "
                "anchor_threshold, top_k 3; needs rel_signal on the wire.",
                provenance=(
                    "RETEST-DESIGN-20260902 E5; LEGACY-DOSSIER s1b "
                    "(fan_out_unified DEEP_GLIREL_ANCHOR_AWARE, thr 0.5, top_k 3)."
                ),
                members=("per_typed_pair", "per_anchor_predicate"),
                default="per_typed_pair",
                has_default=True,
            ),
            _knob(
                "pair_threshold",
                KnobType.FLOAT,
                "GLiREL score floor under mode=per_typed_pair (tuning-round-1 "
                "T3 lever: the competes_with spray). Default = the tool default "
                "this mode always ran at.",
                provenance=(
                    "Exported for blueprint's threshold-sweep "
                    "cells; schema hmodule_step.pair_threshold."
                ),
                default=0.3, has_default=True, minimum=0.0, maximum=1.0,
            ),
            _knob(
                "anchor_threshold",
                KnobType.FLOAT,
                "GLiREL score floor under mode=per_anchor_predicate.",
                provenance="Legacy fan_out_deep verifier threshold 0.5.",
                default=0.5, has_default=True, minimum=0.0, maximum=1.0,
            ),
            _knob(
                "nli_verify",
                KnobType.BOOLEAN,
                "Verify each heavy proposal through a cross-encoder entailment "
                "check before it reaches the wire.",
                provenance=(
                    "Legacy discovery head NLI verification (discovery_nli_"
                    "enabled), bound as a declared knob on the Phase B "
                    "order 2026-09-01. Default OFF, as legacy production had it."
                ),
                default=False,
                has_default=True,
            ),
            _knob(
                "nli_entailment_min",
                KnobType.FLOAT,
                "Minimum entailment probability for a verified proposal.",
                provenance="Legacy bundle default nli_entailment_min = 0.50.",
                default=0.5, has_default=True, minimum=0.0, maximum=1.0,
            ),
        ]),
        provenance=(
            "discovery_deep, tagged [bind_relationships].  Named by R1 among the "
            "discovery additions.  ARCHITECTURAL fix 2026-09-01 (the "
            "discovery-rels-miswired divergence): the H-module is the "
            "System 2, the MODEL-BASED path — bound to the GLiREL pairwise "
            "proposer over typed candidates with seat types applied, emitting "
            "relationship_candidate BESIDE the trigger rule's under its own "
            "source.  (Sprint-fingerprint-removal-20260904: the L-module it "
            "once duplicated was the centroid scorer, dropped on measurement; "
            "discovery's producers are now the trigger rule and this one.)"
        ),
    ),
    Capability(
        name="extract_relationships_trigger",
        parses=True,
        mechanisms=(
            # Under the collapse order this step only SEATS; what it no longer makes is ledgered
            "collapse_order",
            # The embedded-master formation
            "embedded_master",
            "keyword_capture", "rel_endpoint_binding", "endpoint_type_binding",
            # Census #75, a coordinated subject member outside subject_types
            "coordinated_subject_type",
            # `negation_bind` removed: a negated anchor's edge is refused at admission, not here
            "seat_prior",
         "window_scoping",
            # The ported syntactic constraint and what it enables.
            "anchor_bind", "role_vote", "enumeration_fan_out",
            # formation.enumeration on the discovery trigger path.
            "enumeration_applied",
            # The members of one list pair with each other (co_member_pairs)
            "co_member_pairs",
            # List co-typing (item 4).
            "sibling_vote",
            # A list's category is never
            # its owner — the refused clause-subject candidate, by name.
            "list_owner",
            # Birth on a bound list block, and the seating
            # direction rule the delta's reversed acquisitions needed.
            "list_member_birth", "endpoint_direction",
            # item 2 (schema v6.3.15 sibling.applies_when):
            # every recognised list indexed as one object.
            "list_unit",
            # The ENT-FIRST mode. The
            # entities are typed first and the relationship is triangulated
            # from the pair of types that co-occur, opt-in per predicate.
            "type_signature",
            # The cue sum compared to `cues.threshold` on that seam.
            "cue_lever",
            # The possessive fixed point, ent-first: birth, prior and
            # seat in one step on the discovery path.
            "possessive_fixed_point",
            # Impact batch 3.5 item 1: a nominal trigger seats its
            # possessor / agent-marker phrase as agent, its pre-modifier or
            # of-phrase as patient.
            "nominal_seating",
            # Formation landing 2026-09-25 (elements K2, O; BR-6): the subject stands in
            # its clause; a possessor between subject and anchor takes the parent seat.
            "clause_licence", "possessor_parent",
            # Every seat's basis —
            # the parse role first, the protagonist into an empty seat, position last.
            "seat_basis",
            # The weighted seat choice, where the bundle arms it
            "seat_choice",
            # The anchor's typing vote on an untyped name (cast by the discover step,
            # which declares this step's mechanisms)
            "birth_anchor_vote",
            # A feature knob set OFF on this step
            # (dependency_first / seat_prior_on_bound_anchor) says so, once
            "declared_input",
            # schema 6.3.24:
            # the declared predicate formed lead -> remainder from a maker split
            "compound_formation",),
        summary="Discovery trigger rule: trigger keyword in a sentence; the dependency parse seats the subject and object, typed subject before / typed object after it where the parse is silent.",
        consumes=(
            Port(
                "entity_candidate", _MANY, "",
                requires_attributes=("type_verdict",),
            ),
            Port("layout_document", _ONE),
            Port("entity_window", _OPT_MANY),
            # Read for dedupe against what is already on the wire.
            Port("relationship_candidate", _OPT_MANY),
        ),
        # This step is now a SECOND birth seam. A member of a bound
        # list row that no detector born is synthesised here and put on the
        # wire, so the port is declared — an emission the contract did not name
        # is a ContractBreach, which is the check working.
        emits=(Port("relationship_candidate", _OPT_MANY),
               Port("entity_candidate", _OPT_MANY),),
        mutates=("evidence_markers",),
        knobs=as_mapping([
            _knob(
                "dependency_first", KnobType.BOOLEAN,
                "Dependency-first seating (contract "
                "`seating.dependency_first`). true: the trigger's verb frame "
                "seats subject and object by dependency role first, the "
                "protagonist fills an empty seat, position is the fallback. "
                "false: the previous seating order — rightmost typed subject "
                "before the trigger, first typed object after it (every seat "
                "basis `position:*`, fallback_reason `dependency_first_off`).",
                provenance=_FEATURE_PROVENANCE + " Feature: dependency-"
                "first seating.", default=True, has_default=True),
            _knob(
                "seat_prior_on_bound_anchor", KnobType.BOOLEAN,
                "Seat prior on a bound anchor (contract `seating.seat_prior_on_bound_anchor`). true: a "
                "held anchor `bind` casts the seat prior over both seats, as every "
                "other fixed point does. false: no seat prior on a bound anchor "
                "(the behaviour before this knob).",
                provenance=_FEATURE_PROVENANCE + " Feature: the seat prior on a "
                "bound anchor.", default=True, has_default=True),
            _knob(
                "colon_list_continuation",
                KnobType.BOOLEAN,
                "When the trigger sentence ends with a colon and holds no "
                "object, continue the object search onto the following list "
                "rows (cap 32 sentences).",
                provenance=(
                    "LEGACY-DOSSIER s2a (4): colon-list continuation, "
                    "_COLON_LIST_MAX_ROWS 32. Default OFF."
                ),
                default=False,
                has_default=True,
            ),
            _knob(
                "subject_synthesis_from_self_reference",
                KnobType.BOOLEAN,
                "When no typed subject precedes the trigger but a declared "
                "self-reference token does ('We offer', 'the Company sells'), "
                "the PROTAGONIST takes the subject seat (its settled type must "
                "fit the seat). Default false = current.",
                provenance=(
                    "E3b (in scope): legacy Lever 2 "
                    "(relationship_rule._selfref_before_trigger + _synth_entity)."
                ),
                default=False, has_default=True,
            ),
            _knob(
                "subject_specificity_gate",
                KnobType.BOOLEAN,
                "Legacy subject gate A/B/C in v6.3 terms: (A) a subject "
                "candidate carrying suppression markers is not admissible "
                "(descriptor / conceptual-noun guard); (B) a picked subject "
                "whose surface is a SEGMENT of the protagonist's name yields "
                "the seat to the protagonist; (C) a gate-rejected pick before "
                "the trigger with no admissible subject left seats the "
                "protagonist. Default false = current.",
                provenance=(
                    "E3b: legacy _subject_pool_guarded "
                    "+ specificity_rank main-entity preference + "
                    "_gate_rejected_before. PEAR: legacy ranked with the "
                    "TypeRegistry; v6.3 reads its own suppression markers and "
                    "the name-segment relation."
                ),
                default=False, has_default=True,
            ),
            _knob(
                "object_typing_by_role",
                KnobType.BOOLEAN,
                "When no candidate of the object type follows the trigger, the "
                "nearest candidate after it that is unsettled or carries any "
                "mass for the object type takes the object seat and receives "
                "an evidence marker for that type (typing by structural role). "
                "Default false = current.",
                provenance=(
                    "E3b: legacy T2 "
                    "_object_by_structural_role. PEAR: legacy synthesised the "
                    "NP from a dependency parse; v6.3 seats an existing "
                    "candidate and lets the observation settle the marker."
                ),
                default=False, has_default=True,
            ),
        ]),
        engine_constants=as_mapping([
            _engine_constant(
                "colon_list_max_rows", 32,
                reason=(
                    "A PARSER GUARD, not a lever. "
                    "It bounds how far the colon-list continuation may run "
                    "forward when a trigger sentence ends in ':' and holds no "
                    "object. Nobody tunes it: a list running past 32 rows is a "
                    "document the rule has lost the thread of, and the correct "
                    "answer at 32 and at 40 is the same answer. Declaring it as "
                    "flow policy would add a field every flow must carry an "
                    "opinion about in order to express no opinion.\n\n"
                    "It is DECLARED rather than left inline because F8's bar is "
                    "'no knob literal remains in engine code', and 'this one is "
                    "not a knob' is a JUDGEMENT — the same kind of judgement "
                    "that left three lifted constants gating quantities this "
                    "engine does not compute. Declared, it travels in the "
                    "capability export and a reviewer sees the whole accepted "
                    "set at once instead of finding them one grep at a time."
                ),
                provenance="LEGACY-DOSSIER s2a (4): _COLON_LIST_MAX_ROWS = 32.",
            ),
        ]),
        provenance=(
            "RETEST-DESIGN-20260902 E3; LEGACY-DOSSIER s2a: RelationshipRule."
            "evaluate — (1) a trigger keyword from relationships.<REL>.anchors must be "
            "in the sentence, (2) subject = rightmost typed entity of the "
            "constraint's subject type BEFORE the trigger, (3) object = first "
            "typed entity of the object type AFTER it. Declared as its own step "
            "beside the L-/H-module; source 'trigger'."
        ),
    ),
    Capability(
        name="promote_types_from_relationships",
        mechanisms=("type_promotion",),
        summary="Legacy post-pass: promote a base-typed endpoint to the seat's subtype, as evidence.",
        # `children_by_parent` was undeclared and is read -- it is
        # what decides whether a promotion is legal at all, so leaving it out
        # made the one input that BOUNDS this pass invisible in the contract.
        # This capability appears in no flow of record, which is why it is
        # absent from the blueprint matrix; the defect and the fix are the same
        # as the six rows that do appear.
        consumes=(
            Port("children_by_parent", _OPT_MANY),
            Port(
                "entity_candidate", _MANY, "",
                requires_attributes=("type_verdict",),
            ),
            Port("relationship_candidate", _OPT_MANY),
        ),
        emits=(),
        mutates=("evidence_markers",),
        provenance=(
            "RETEST-DESIGN-20260902 E6; LEGACY-DOSSIER s2d "
            "(_promote_types_from_relationships, fan-out, always). Declared "
            "step, default OFF (absent from every flow). v6.3 shape: the "
            "promotion is an EVIDENCE MARKER the next observation settles, "
            "never a retype; a conflict (two seats wanting different subtypes "
            "of one entity) is refused where legacy split the entity."
        ),
    ),
    Capability(
        name="restore_main_entity_hub",
        mechanisms=("graduation_gate",),
        summary="Legacy post-pass: guarantee the protagonist as an admitted node with its edges.",
        consumes=(
            Port("entity_candidate", _MANY),
            Port("admitted_entity", _OPT_MANY),
            Port("relationship_candidate", _OPT_MANY),
            # A node admitted here ships in document offsets — the
            # layout's inserted blocks are the map back
            Port("layout_document", Cardinality.ZERO_OR_ONE),
        ),
        emits=(
            Port("admitted_entity", _OPT_MANY),
            Port("admitted_relationship", _OPT_MANY),
        ),
        provenance=(
            "RETEST-DESIGN-20260902 E6; LEGACY-DOSSIER s1 step 16 "
            "(restore_main_entity_anchor). Declared step after admit, default "
            "OFF. Ports (1) self-reference snap is identity resolution in v6.3 "
            "(already done upstream) and (2) force the main entity in as a "
            "node with its bound edges and their endpoints. Port (3), the "
            "connectivity re-prune, is NOT here: it removes admitted items and "
            "the wire has no retraction primitive — kick-out."
        ),
    ),
    # -- agentic ------------------------------------------------------------
    Capability(
        name="select_prose",
        summary="Keep the sentences with a relationship signal or enough candidate mentions, plus context, "
                "read from another run's post_typing state export.",
        # Lock-free; the
        # export is a RUN SERVICE (prose_selection_source, a path whose sha256 is ledgered), never a
        # pipeline property. Refuses on a boundary, engine or layout-text mismatch.
        consumes=(Port("layout_document", _ONE),),
        emits=(Port("prose_selection", _OPT_MANY),),
        mechanisms=("prose_selection",),
        knobs=as_mapping([
            _knob("min_candidate_mentions", KnobType.INTEGER,
                  "A sentence is kept when at least this many candidate mentions (any candidate the "
                  "export holds, typed or not) start in it (or it carries a relationship signal).",
                  provenance="READING: both knobs are declared in the cell, none in code; "
                             "candidates, not typed (option C), renamed from "
                             "min_typed_mentions.",
                  minimum=1, required=True),
            _knob("context_sentences", KnobType.INTEGER,
                  "How many sentences on each side of a kept sentence are kept with it (clipped at the "
                  "document's edges).",
                  provenance="READING: both knobs are declared in the cell, none in code.",
                  minimum=0, required=True),
        ]),
        repeatable=False,
        provenance="READING: prose selection from another run's post_typing state export.",
    ),
    Capability(
        name="agentic_correct",
        summary="One LLM correction pass: drops (with reasons) and adds (with located evidence) against a "
                "prior extract of each chunk.",
        # The prior extract is a RUN SERVICE
        # (prior_extraction_source, a path read-only, sha256 pinned before and checked after); the output
        # is a correction record, never a mutated extract. NO provider/model knob.
        consumes=(Port("layout_document", _ONE),),
        emits=(Port("correction_record", _OPT_MANY),),
        mechanisms=("agentic_call", "agentic_correction", "evidence_validated"),
        knobs=as_mapping([
            _knob("template", KnobType.STRING,
                  "A shared prompt template BY ID that declares the correct task (agentic@4).",
                  provenance="READING: the correction pass's shared template.", required=True),
            _knob("task", KnobType.ENUM, "The template task: correct.",
                  provenance="READING: the correction pass's one task.",
                  members=("correct",), default="correct", has_default=True),
            _knob("toggles", KnobType.MAP,
                  "Overrides of the template's toggle defaults; prior_extraction must be true "
                  "(experiment flows only).",
                  provenance="READING: the correction pass's toggle overrides."),
        ]),
        repeatable=False,
        provenance="READING: one LLM correction pass against a prior extract.",
    ),
    Capability(
        name="agentic_extract",
        summary="One LLM extraction pass over the chunks, driven by a named template.",
        # The prompt windows are cut
        # from the LAYOUT DOCUMENT by the shared prompting chunker (exact
        # document substrings); the flow's `chunk` stream is optional and read
        # only to report how it differs from the windows.
        consumes=(Port("layout_document", _ONE), Port("chunk", _OPT_MANY),
                  Port("agentic_extraction", _OPT_MANY),
                  # Read only under chunk_source: selection
                  Port("prose_selection", _OPT_MANY)),
        emits=(Port("agentic_extraction", _OPT_MANY),),
        # The output-schema refusal / repair seam
        mechanisms=("agentic_call", "output_schema_repair", "declared_input",),
        knobs=as_mapping([
            # NO provider/model knob: the agentic LLM
            # is a RUNTIME decision — the run request, else the deployment
            # default — never a pipeline property. The ledger records what ran.
            _knob(
                "template",
                KnobType.STRING,
                "A shared prompt template BY ID (<id> or <id>@<version>, "
                "kgspin_core/prompting/templates), or -- during the transition "
                "window -- the name of a template declared inline in this "
                "file's prompts: block (its use is ledgered).",
                provenance=(
                    "agentic_flash (template: full_shot) and agentic_analyst "
                    "(entity_pass, then relationship_pass).  The compiler checks "
                    "the name resolves against prompts: or the template "
                    "library.  By-id reference to the shared "
                    "prompt template."
                ),
                required=True,
            ),
            _knob(
                "task",
                KnobType.ENUM,
                "Which task the shared template renders: extract (product "
                "extraction) or propose (a gold proposer).  The two render the "
                "same sections and differ only in toggle defaults.",
                provenance="READING: the shared prompt template's tasks.",
                members=("extract", "propose"),
                default="extract",
                has_default=True,
            ),
            _knob(
                "toggles",
                KnobType.MAP,
                "Overrides of the template's toggle defaults for this pass "
                "(kgspin_core.prompting.slots.TOGGLES: scope, include_examples, "
                "self_reference_mode, open_world, evidence_required, confidence, "
                "keep_entity_map, source_grounding, trust_boundary, "
                "chunk_max_chars, chunk_overlap).  Absent = the task's defaults.",
                provenance="READING: the shared prompt template's toggles.",
            ),
            _knob(
                "profile",
                KnobType.STRING,
                "A named toggle set of the shared template (its profiles: block), "
                "applied before this step's own toggles.  Absent = none for a "
                "template referenced by id; an INLINE template runs under "
                "main_inline (main a65a214a1's inline path, exactly).",
                provenance=("READING: the shared template's profiles; the consensus flow's "
                            "shots run main_inline."),
            ),
        ]),
        repeatable=True,
        provenance=(
            "Named by R1 among the agentic additions.  REPEATABLE: "
            "agentic_analyst runs it twice ('Staged LLM extraction: entity pass, "
            "then relationship pass'), and the second pass consumes the first's "
            "output -- hence the optional agentic_extraction input."
        ),
    ),
    Capability(
        name="agentic_consensus",
        summary=("N full agentic shots in parallel, a deterministic merge, a judge on the "
                 "disputed edges."),
        # Each shot is one complete
        # agentic_extract pass (the SAME prompt); the kept result is handed on
        # the agentic_extraction port, so enforce_schema and admit follow it
        # unchanged.
        consumes=(Port("layout_document", _ONE), Port("chunk", _OPT_MANY)),
        emits=(Port("agentic_extraction", _OPT_MANY),),
        mechanisms=("agentic_call", "output_schema_repair", "consensus_merge", "consensus_judge",
                    "declared_input",),
        knobs=as_mapping([
            # NO provider/model knob here either: a shot group
            # names a model SLOT, bound at run time.
            _knob(
                "template",
                KnobType.STRING,
                "The shared prompt template BY ID every shot renders (or, in the "
                "transition window, an inline prompts: name).  The judge renders "
                "the same template's grading task.",
                provenance="READING: N shots, then a judge.",
                required=True,
            ),
            _knob(
                "task",
                KnobType.ENUM,
                "The shots' extraction task.",
                provenance="READING: the shared prompt template's tasks.",
                members=("extract", "propose"),
                default="extract",
                has_default=True,
            ),
            _knob(
                "consensus",
                KnobType.MAP,
                "shot_groups: [{n, model_slot, profile?, toggles?}] (one or more); "
                "keep_if_agreement_at_least: k (1 <= k <= total shots); judge: "
                "{enabled, task: grade, model_slot, applies_to: disputed}; "
                "max_parallel.  A model_slot is a NAME bound at run time, never a "
                "model id.  Validated by kgspin_core.flow.consensus.parse_consensus.",
                provenance=("'Have the N in the pipeline yaml for this new "
                            "pipeline be configurable in yaml so we can always add deeper one "
                            "or support multiple later.'"),
                required=True,
            ),
        ]),
        provenance=(
            "READING: the consensus flow ("
            "the shots run the main_inline profile).  Registered as a "
            "ratified capability; the blueprint flow file is routed separately."
        ),
    ),
    Capability(
        name="enforce_schema",
        mechanisms=(
            "vocabulary_filter",
            # Evidence validation:
            # every kept relation's asserted evidence is validated (one event per
            # edge) and counted by status (one event per run).
            "evidence_validated",
            "evidence_validation_summary",
        ),
        summary="Vocabulary filter over raw agentic output -- the ONLY agentic guard.",
        consumes=(Port("agentic_extraction", _MANY),),
        emits=(
            Port("entity_candidate", _OPT_MANY),
            Port("relationship_candidate", _OPT_MANY),
        ),
        # The model's type is ONE settled claim from
        # source_id=agentic (raw_score = its confidence, else 1.0 uncalibrated),
        # attached as the candidate's only marker; no typing machinery beyond it.
        mutates=("evidence_markers",),
        provenance=(
            "Both agentic flows: 'enforce_schema  # vocabulary filter -- the ONLY "
            "guard (agentic is a black box; no typing machinery)'.  "
            "Named by R1 among the agentic additions."
        ),
    ),
    Capability(
        name="resolve_self_reference",
        # The shared declared-name search
        # (flow/protagonist.birth_declared) births an entity_candidate here too
        mechanisms=("self_reference_registration", "protagonist_resolution", "protagonist_declaration"),
        summary=(
            "Substitute the registrant's identity for the bundle's declared "
            "self-reference surfaces on candidates that arrived without a "
            "resolve step (the agentic spine)."
        ),
        consumes=(Port("entity_candidate", _MANY),),
        emits=(Port("entity_candidate", _OPT_MANY),),  # the protagonist placeholder
        mutates=("evidence_markers",),  # the placeholder's declaration marker
        provenance=(
            "READING: 'the "
            "Company' at degree 104 on the flash live run is the identity rule "
            "violated, not typing. The other spines resolve self-references in "
            "evidence_anchors / detect_entities; the agentic flows declare "
            "neither, so this minimal capability carries the same rule (a "
            "resolved mention IS the referent; admission never admits it "
            "separately) with no evidence emitted — except the "
            "protagonist PLACEHOLDER's declaration marker. Declared after enforce_schema."
        ),
    ),
)


def _collapse_order_capabilities(table: Tuple[Capability, ...]) -> Tuple[Capability, ...]:
    """The collapse order: the two
    PRE-COLLAPSE steps the collapse order adds. `discover_relationship_candidates` runs the relationship rules the
    trigger rule and the fan-out binder ran (same methods, new order), so it declares their mechanisms; its
    `dependency_first` knob is the binder's own (the bind context it reuses reads it); `colon_list_max_rows` is the
    same engine constant. `master_data_evidence` is `identity_snap`'s evidence half (D3)."""
    by = {c.name: c for c in table}
    trig, bind, snap = by["extract_relationships_trigger"], by["bind_relationships"], by["identity_snap"]
    # A phase-1 birth takes the keyword and type-anchor evidence at birth, through the
    # functions those two steps run, so the discover step declares their mechanisms too
    kw, anc = by["evidence_keywords"], by["evidence_anchors"]
    discover = Capability(
        name="discover_relationship_candidates",
        parses=True,
        mechanisms=tuple(sorted(set(trig.mechanisms) | set(bind.mechanisms) | {"collapse_order"}
                                | set(kw.mechanisms) | set(anc.mechanisms)
                                | (set(snap.mechanisms) - {"mention_projection"}))),
        summary=("Before the collapse: around each relationship anchor, the relationship's rules find the "
                 "candidates (bound list rows, cue-headed and unbound list units, possessives, the trigger "
                 "sentence's positional pair), birth the missing ones onto the wire and cast the relationship's "
                 "votes (seat_prior, role, the list's expected-type vote). Seats nothing."),
        # `children_by_parent` — the list vote's runner-up follows the collapse's within-family
        # rule, read from the same ontology map the collapse reads
        consumes=(Port("entity_candidate", _MANY), Port("layout_document", _ONE), Port("rel_signal", _OPT_MANY),
                  Port("children_by_parent", _OPT_MANY)),
        emits=(Port("entity_candidate", _OPT_MANY),),
        mutates=("evidence_markers",),
        knobs=as_mapping([bind.knobs["dependency_first"]]),
        engine_constants=as_mapping([trig.engine_constants["colon_list_max_rows"]]),
        provenance=("The collapse order: 'relationship anchors scanned first; around each anchor the "
                    "relationship's rules find the candidate entities and cast the relationship's own type vote "
                    "BEFORE the collapse'. Births reach the wire."),
    )
    master = Capability(
        name="master_data_evidence",
        mechanisms=tuple(m for m in snap.mechanisms if m != "mention_projection"),
        summary="Before the collapse: master data emits EVIDENCE (never a retype) — identity_snap's evidence half.",
        consumes=(Port("entity_candidate", _MANY),),
        emits=(),
        mutates=("evidence_markers",),
        provenance=("The collapse order, D3: identity_snap SPLIT — the master-data "
                    "evidence runs before observe_type; the mention projection (typed objects only) "
                    "stays in identity_snap after it."),
    )
    # ... and so does `claim_spans` (fan-out), whose span members are born after those two steps too. Its
    # possessive gate reads master data, as the discover step's does, and this step runs before the flow's
    # master-data step: when the marker is armed it snaps every candidate and every birth between its two passes,
    # through the same function (`master`'s mechanisms)
    _at_birth = set(kw.mechanisms) | set(anc.mechanisms) | (set(snap.mechanisms) - {"mention_projection"})
    table = tuple(replace(c, mechanisms=tuple(sorted(set(c.mechanisms) | _at_birth))) if c.name == "claim_spans"
                  else c for c in table)
    return table + (discover, master)


def _build() -> Mapping[str, Capability]:
    table: dict = {}
    for capability in _collapse_order_capabilities(_TABLE):
        if capability.name in table:
            raise ValueError(f"duplicate capability {capability.name!r}")
        table[capability.name] = capability
    return table


CAPABILITIES: Mapping[str, Capability] = _build()


#: D7 / D7' -- the STATE-EXPORT BOUNDARIES, declared here by the
#: registry fact that places each one, never by a step name, so a flow that
#: renames or reorders its steps moves the boundary with the capability:
#: ``name -> (relation, value, meaning)``; the boundary is the FIRST step of a
#: flow whose capability ``emits`` / ``mutates`` the value, and the export
#: holds the state as it stands BEFORE that step runs.
#:
#: * ``pretyping`` (D7')
#:   -- before the first step that settles a ``type_verdict`` (``observe_type``):
#:   detector markers with their ``cast_span``, candidate spans, clusters and
#:   variants, no settled verdict. A resume re-executes typing and everything
#:   after it, so a typing lever (cells, floors) reaches the edges.
#: * ``post_typing`` (D7) -- before the first step that emits a
#:   ``relationship_candidate``: typing settled; a resume re-executes seating,
#:   edge formation, the sieve, re-observation and admission.
#: Under the collapse order, the capabilities that cast TYPING VOTES under the calibrator before
#: the collapse (the list vote's leave-one-out shares pool the members' calibrated evidence; the seeding floor reads
#: calibrated mass). The ``pretyping`` boundary stands before the FIRST of them or of the steps that settle a verdict,
#: so a replay from ``pretyping`` re-runs them under the replayed calibrator and stays valid for EVERY evidence-weight
#: change. A flow without one (the agentic spine, a pre-amendment flow) keeps its boundary at ``observe_type``.
PRETYPING_VOTE_CAPABILITIES: Tuple[str, ...] = ("discover_relationship_candidates",)

STATE_EXPORT_BOUNDARIES: Mapping[str, Tuple[str, str, str]] = {
    "pretyping": ("mutates", "type_verdict",
                  "before the first step that settles a type verdict or casts a pre-collapse typing vote "
                  "(the collapse order)"),
    "post_typing": ("emits", "relationship_candidate",
                    "before the first step that emits a relationship candidate"),
    # Replay phase 1 (cut 2): AFTER the last step that runs a relation
    # model, so a replay from here never re-runs GLiREL. On discovery flows it
    # stands before the trigger (after `extract_relationships_hmodule`); on
    # fan_out_deep after `enrich_relation_model` (which precedes typing there).
    "post_relation_model": ("follows_last", "relation_model",
                            "after the last step that runs a relation model"),
    # Replay phase 1: AFTER the last step that runs an ENTITY model
    # (GLiNER / spaCy detection), so a change first read by evidence, alias or
    # relation-signal steps resumes without re-detecting.
    "post_entity_model": ("follows_last", "entity_model",
                          "after the last step that runs an entity model"),
}


#: Replay phase 1 — the capabilities that run a RELATION MODEL (GLiREL).
#: The ``post_relation_model`` boundary stands after the last of them in a flow,
#: and the relation-model memo (``kgspin_core.replay.relation_memo``) records
#: their model calls. A capability that starts calling a relation model must be
#: added here, or cut 2 would stand before it.
RELATION_MODEL_CAPABILITIES: Tuple[str, ...] = (
    "extract_relationships_hmodule", "enrich_relation_model")

#: Replay phase 1 — the capabilities that run an ENTITY model (GLiNER /
#: spaCy detection over chunks or sentences). ``post_entity_model`` stands after
#: the last of them.
ENTITY_MODEL_CAPABILITIES: Tuple[str, ...] = ("detect_entities", "evidence_model_ner")

#: ``follows_last`` boundary value -> the capabilities it follows.
MODEL_CAPABILITIES: Mapping[str, Tuple[str, ...]] = {
    "relation_model": RELATION_MODEL_CAPABILITIES,
    "entity_model": ENTITY_MODEL_CAPABILITIES,
}


def has(name: str) -> bool:
    return name in CAPABILITIES


def get(name: str) -> Capability:
    try:
        return CAPABILITIES[name]
    except KeyError:
        raise UnknownCapabilityError(
            f"unknown capability {name!r}; the registry declares "
            f"{sorted(CAPABILITIES)} (R1).  The table is CLOSED: a step naming "
            f"an undeclared capability cannot have its ordering checked."
        ) from None


def capabilities_implementing(contract: ContractKind) -> Tuple[str, ...]:
    """R3 -- which capabilities implement a given contract."""
    return tuple(
        sorted(name for name, cap in CAPABILITIES.items() if cap.implements(contract))
    )
