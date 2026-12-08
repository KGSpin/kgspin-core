"""Self-declarations for DYNAMIC bundle-config reads (wave-3 contract).

Why this module exists:
the bundle-flag read-site registry generator
(``scripts/contracts/generate_bundle_flag_registry.py``) is a static AST
scanner. A read site whose key is NOT a string literal (``getattr(bundle,
_key)`` in a loop, a helper that takes the key as a parameter) is invisible
to literal-tracking static analysis. A generator that silently misses such
reads recreates the false-confidence problem it exists to kill — so every
dynamic read site MUST self-declare here, and the generator FAILS when it
detects a dynamic read with no matching declaration (or a declaration that
matches no code — stale declarations rot too).

IMPORT-LIGHT CONTRACT: this module is loaded directly from file by the
generator script (``importlib.util.spec_from_file_location``) *outside* the
package context, and by the contract test. It must contain only constants —
no package imports, no relative imports, no side effects.

Two declaration kinds:

``BUNDLE_READ_HELPERS`` — functions/methods that read a bundle key passed
as a parameter. The helper's *internal* non-literal read is excused; in
exchange, every CALL SITE of the helper is scanned and a literal key
argument at ``key_arg_index`` becomes a registry read-site. A call site
passing a NON-literal key is itself a dynamic read and needs an entry in
``DECLARED_DYNAMIC_BUNDLE_READS``.

``DECLARED_DYNAMIC_BUNDLE_READS`` — sites that read bundle keys through a
variable (e.g. a literal key-list iterated in a loop). The declaration
names the exact closed set of keys the site can read; the generator emits
one registry entry per declared key. Keys here must stay in lock-step with
the code — the declaration sits next to the constant it describes precisely
so a sprint editing one edits both.
"""

# Helper functions whose call sites are bundle-config reads (the key is a
# parameter inside the helper and a literal at each call site). Keyed by the
# bare function/attribute name as it appears at the call site.
#
# EMPTY. The three seam helpers it
# declared (the unserved-key and consumer seams of execution/_consumer_bundle_
# reads.py, and the F16 stamping seam) are DELETED with every read that went
# through them. "No third state": a key the engine reads is a
# schema field SERVED by a ``NativeBundle`` accessor, or the read is gone. The
# mechanism stays for a future helper that reads a SERVED key by parameter.
BUNDLE_READ_HELPERS: dict = {}

# Dynamic (non-literal-key) bundle reads, each with its closed key set. Matched
# by (file, enclosing_function); the generator fails on any detected dynamic
# read without a matching declaration AND on any declaration that matches no
# detected site. EMPTY: the last one (`type_scorer._build_lexical_cue_sets`, the
# four `lexical_*` keys) is deleted with the module (records lexical_*.md).
DECLARED_DYNAMIC_BUNDLE_READS: tuple = ()

# `BASELINED_GHOST_READS` — the "unserved, baselined" state — is DELETED
# A defaulted
# read of a key no ``NativeBundle`` accessor serves now FAILS the contract gate
# with no exemption; every read the baseline tolerated was deleted with its
# intent record in docs/refactor/unserved-keys/ (INDEX.md) and the per-key
# outcome in COVERAGE.md.

# ---------------------------------------------------------------------------
# Pipeline-reachability ratchet baselines (guard against the partial-routing
# class: a seam built for one pipeline family and routed only onto it).
#
# The registry generator labels every read site with the production pipeline
# families ({fan_out, discovery}) it is reachable from, via a static
# call-graph walk from the family roots (see PIPELINE_FAMILY_ROOTS in the
# generator). The policy gate
# (tests/architecture/test_pipeline_reachability_contract.py) enforces:
#
#   * the two partial-routing canary keys carry a DISCOVERY-reachable read site;
#   * a key readable from ONE of {fan_out, discovery} is a FLOW_PARTIAL row in
#     the generated declared-vs-wired contract and needs a filed bug naming it
#     (the partial-routing shape: a seam built for one family and routed only onto it);
#   * the exact set of keys reachable from NO family equals
#     OFF_PATH_KEYS_BASELINE (consumed by non-pipeline entrypoints or
#     through indirection the static walk cannot see — value-passed
#     callables, reflection, @property; the documented bound);
#   * a stale entry (key now discovery-reachable, or gone) fails too.
#
# Baselined 2026-06-12 from the post-routing-fix HEAD. NOTE for triage: the
# fan_out-only set includes precision_pass flags the registry ACTIVE bundle
# enables (proper_noun_gate_enabled, anchor_phrase_scan_enabled,
# product_entity_only_emission_enabled, product_offers_role_binding_enabled,
# spacy_ner_gate) — candidate partial-routing siblings, flagged rather than
# silently accepted; they stay baselined until they are routed.
#
# ``domain_seed_file`` removed — the C1
# span-shape-filter keep-override (entity_detection/span_shape_filter.py)
# reads it to build the master-alias lookup, making it discovery-reachable
# for the first time (was fan_out-only via kg_orchestrator's seed-lock pass).
#
# THE RATCHET WAS ONE-SIDED, and that
# is how two more partial-routing instances got past it. It guarded fan_out-only and
# off-path keys but had NO discovery-only baseline, so a key that could be read
# on discovery and nowhere else was invisible to the gate:
#
#   * ``cross_chunk_adjacency_enabled`` — inline in ``extract()``; a fan-out
#     pipeline with the flag on emitted nothing, silently. Fixed by hoisting to
#     ``_apply_cross_chunk_adjacency`` and calling it from both families.
#   * ``gazetteer_confidence`` — the deterministic-offers Lever-1 force-typer
#     ran in ``discovery_unified`` only, so the ONE family currently emitting
#     ``offers`` edges was the family with no gazetteer. Fixed at the fan-out
#     typing seam in ``slug_fan_out``, and the whole lever has since been
#     DELETED (master data owns offering
#     identity). Kept as the worked example it is: the ratchet's asymmetry is
#     the finding, and it does not stop being one because this particular key
#     went away.
#
# The asymmetry was not a judgement call about which direction matters; the
# original sprint's two canaries both happened to be fan_out-only, and the gate
# generalized from them. FLOW_PARTIAL is symmetric for that reason. A gate that
# only catches the direction its first bug happened to point is a gate that will
# be surprised again.
# ---------------------------------------------------------------------------

# `DISCOVERY_ONLY_KEYS_BASELINE` and `FAN_OUT_ONLY_KEYS_BASELINE` STOOD HERE and
# are DELETED: an exemption table inside engine code is the pattern
# deleted with `BASELINED_GHOST_READS`. The fact they carried lives in the
# GENERATED contract now: `scripts/contracts/generate_declared_vs_wired.py`
# classes a key read on ONE production family and not the other (fan_out vs
# discovery) as `FLOW_PARTIAL`, lists its flows, and requires a
# `docs/backlog/bugs/BUG-*.md` whose title names the key — read from the bugs
# directory, never from a constant here. Missing bug: exit 2. The three keys the
# lists held are `relationships.<REL>.relation_kind`,
# `relationships.<REL>.self_loop` (fan_out only) and
# `relationships.<REL>.anchors_bind` (discovery only). The
# `relation_kind` case is closed (`admit` stamps every producer's edge);
# `self_loop` remains.

# ---------------------------------------------------------------------------
# Consumption annotations ("no more silently-inert artifacts").
#
# The reachability walk answers "can a pipeline family REACH a read site?" It
# cannot answer "does the read DO anything?" A key can be reachable yet inert:
# its read sites consume only a shallow projection of its value.
#
# The first entry here was ``entity_fingerprints`` — CARRIED (compiled,
# loaded, name-read) but NOT CONSUMED (never vector-scored on either rapid
# path). Removing the fingerprint artifact resolved that annotation the only
# way it could be resolved: the artifact is gone, so there is nothing left to
# carry. The annotation vehicle stays for the entries below.
#
# the registry generator stamps the named keys' entries and emits this block.
# Matched by key_path; an entry naming a key absent from the registry, or a
# status string the generator does not recognize, fails the gate.
# ---------------------------------------------------------------------------
CONSUMPTION_ANNOTATIONS = (
    # ---------------------------------------------------------------------
    # REMOVED (SPEC row F1).
    #
    # Four annotations described the sub-keys of
    # `entity_constraints.precision_pass.{span_completeness,
    # generic_endpoint_sieve, licensing_cue_windows, citation_shape_sieve}`,
    # which the static walk could not register individually (a second `.get`
    # hop). F1 DELETED those read sites: the precision levers now read
    # `ontology.<T>.span_completion` and `relationships.<REL>.precision` off the
    # native artifact, per predicate and per type.
    #
    # The annotations go with the reads rather than staying as documentation of
    # a home nothing uses. The generator enforces exactly that — "CONSUMPTION_
    # ANNOTATIONS names <key>, which is not a registry key — stale annotation,
    # remove it" — and it is the right rule: an annotation describing a read
    # that no longer exists is a note about the past filed as a note about the
    # code.
    # ---------------------------------------------------------------------
    # The two wave-3 registry
    # reachability OVERSTATEMENTS. The static walk's reachable_from answers
    # "where is the KEY READ reachable from"; it cannot see two semantic
    # asymmetries that make the resolution-map rubric test these on the wrong
    # family. These annotations record the asymmetry so the rubric does NOT
    # treat a both-families READ as a both-families EFFECT, nor a fan_out-only
    # CONFIG read as a fan_out-only GATE.
    # TWO ANNOTATIONS REMOVED,
    # both because the READ SITE they describe no longer exists:
    #
    #   * `...precision_pass.object_self_reference_binding_enabled` — read at
    #     `ResolutionEngine.__init__` (resolution_engine.py:97). `resolution_engine`
    #     was legacy-only and is deleted, so the key has no read site at all and
    #     is no longer a registry key. The annotation recorded an effect/read
    #     ASYMMETRY (read on both families, effect on discovery only); with the
    #     read gone there is no asymmetry left to record.
    #   * `...precision_pass.proper_noun_exemption_evidence_types` — read at
    #     `kg_orchestrator._fan_out_pass` (kg_orchestrator.py:2236), also deleted.
    #     `cleaning_sieve._earns_exemption` still takes the value as a PARAMETER,
    #     which is a different thing from reading it off a bundle: nothing now
    #     supplies it, so discovery AND fan_out both run the gate on the
    #     dataclass default. Recorded UNROUTED, not re-routed here — the open
    #     routing question is unchanged.

    # The ONE cost of adopting the nested
    # (block-shaped) precision-lever schema (schema proposal §3).
    #
    # The generator's taint tracker is INTRA-function and recognises exactly
    # one hop: EC = bundle.entity_constraints, PP = EC.get("precision_pass"),
    # then PP.get("<literal>"). A block schema needs a SECOND hop
    # (PP.get("span_completeness").get("enabled")), and the taint does not
    # survive it — so the registry records the BLOCK key and cannot record the
    # sub-keys. Every sub-key IS read, by a literal, at a discovery- and
    # fan_out-reachable site; the registry simply cannot see one hop deeper.
    #
    # This is a real coverage loss versus a flat schema and it is stated here
    # rather than discovered later. It is not a reason to reject the schema:
    # the flat alternative does not compile as authored content a consumer
    # has already shipped, and a second, drifting copy of the same keys is the
    # defect the proposal's §1 row 4 warned about.

    # The reason the "zero disconnected fields" claim
    # is narrower than it sounds.
    #
    # T1 wired 41 fields that had a live READ SITE and no compile-path writer.
    # For these three the read site fires and the value goes nowhere: it is
    # passed into ``slug_fan_out._fan_out_slugs`` as a parameter whose body
    # never references it (the signature carries an explicit ``# noqa: ARG001
    # inert-vs-load-bearing UNRESOLVED`` marker, so the repo has already
    # deferred the reconciliation and forbidden removal).
    #
    # Wiring them was still right — a field no bundle can reach is a defect
    # whether or not the far end is connected, and these three were BOTH
    # unreachable and unconsumed. But a green disposition contract sitting on
    # top of an unconsumed read is worse than no contract, because it launders
    # the exact tuning trap: a sweep perturbs the
    # knob, reads no delta, and now has a "wired" verdict to reassure it that the
    # null was real. This annotation is what stops that.
    #
    # Field-connectivity and consumption are different properties. The
    # stabilization checkpoint asserts the first; the second is a named open
    # residual.
    # THE THREE
    # `*_type_prior_weight` ANNOTATIONS REMOVED. All three read sites were
    # `fan_out_orchestrator.py:444-446`, and that module is deleted. Their
    # status was `read_but_not_consumed`: read, passed to
    # `slug_fan_out._fan_out_slugs`, whose body never referenced them. They are
    # now not read EITHER — the weakest possible state — so they leave the
    # registry rather than moving to a stronger-sounding status.
    # That residual does NOT close on this: "the reader was deleted" is not "the
    # supersession was reconciled". Reported UNROUTED.
)

# The closed set of status strings the generator accepts (typo guard).
CONSUMPTION_STATUSES = (
    "carried_not_consumed_on_rapid",
    "effect_discovery_only",
    "config_fan_out_only",
    "block_subkeys_not_statically_registered",
    # The read site fires and the value
    # reaches no consumer. Distinct from carried_not_consumed_on_rapid, which is
    # family-scoped — this one holds on every family.
    "read_but_not_consumed",
)

#: THE LEGACY WALK WAS ANSWERING FOR THE ENGINE, and this list is what that
#: cost, measured. NOT a baseline — a QUARANTINE, and the distinction is the
#: point of keeping it as a second name.
#:
#: `OFF_PATH_KEYS_BASELINE` below is a list of TOLERATED DEFECTS: two keys, each
#: argued for individually, each with a named cause and a condition for leaving.
#: The 51 keys here are not tolerated and have not been ruled on. They are
#: keys whose `reachable_from` answer was supplied ENTIRELY by a read site in
#: the legacy extractor path, and which the v6.3 flow closure does not reach.
#:
#: WHAT THE LEGACY-PATH DELETION REVEALED.
#: `PIPELINE_FAMILY_ROOTS` named, in the SAME `discovery` and `fan_out` family
#: lists, both the v6.3 flow handlers and the six legacy extractor entrypoints.
#: So `reachable_from: ["discovery"]` meant "reachable from the discovery
#: FAMILY" and could be satisfied by either — and for these 51 keys it was
#: satisfied only by the legacy one. Deleting the legacy roots did not break
#: their routing; it removed the second answer that was standing in for it.
#:
#: Worked example, checkable: `credibility_weights` read at
#: `execution/credibility.py:resolve_credibility` was `["discovery","fan_out"]`
#: at 8ec2aab and is `[]` now. `credibility.py` was NOT deleted. What was
#: deleted is every caller that reached it from a family root.
#:
#: SO THE HONEST STATEMENT IS: these keys were never demonstrably read by the
#: engine we ship, and the instrument could not say so while the legacy walk
#: was covering for it. Routing them onto the v6.3 spine, or retiring them, is
#: a decision of its own. This module routes none of them and retires none of them.
#:
#: The RATCHET still bites: a key that goes off-path from here on is in neither
#: list and fails the suite.
OFF_PATH_AFTER_LEGACY_DELETION: tuple[str, ...] = (
    # 51 KEYS DOWN TO FOUR, and the 47
    # that left were RESOLVED rather than dropped. The gate's staleness guard is
    # what forced the accounting: an entry naming a key with no off-path read
    # site fails the build, so the quarantine could not outlive the triage.
    #
    # Where the 47 went, by class:
    #
    #   * **RESTORED with a filed bug (30 read sites).** These
    #     are the legacy EDGE-MAKERS, not dead config.
    #     Their reads went through the (now deleted) unserved-key seam and their keys were
    #     baselined as ghosts above — a stronger statement than "off-path",
    #     because it names what must serve them and fails when it does.
    #   * **FOLDED with their branches.** The seam was genuinely unreachable, the
    #     read could only ever return its default, and both are gone. A key with
    #     no read site is not off-path; it is absent.
    #   * **SERVED.** A few were `NativeBundle` accessors all along and are now
    #     direct reads on the v6.3 closure.
    #
    # The distinction the parent sprint drew still holds and is why this list is
    # separate from `OFF_PATH_KEYS_BASELINE`: that one is TOLERATED DEFECTS,
    # argued individually; this one was a QUARANTINE awaiting triage. The triage
    # happened. What remains is four keys whose off-path answer this sprint did
    # NOT resolve, each with the reason it is still here.
    #
    # `credibility_weights` — REMOVED
    # with its read: `resolve_credibility` had no caller, and the
    # accessor served `None`.
    # `protagonist.self_reference` (then spelled by its retired accessor name) —
    # REMOVED from the baseline 2026-09-11
    # The declared-surface
    # exemption in `clean_candidates` reads it from a step every discovery flow
    # carries, so every read site the scanner finds is now reachable from a
    # production family root. The ratchet is what noticed; leaving the entry
    # would have baselined a key that is no longer off-path, which is the
    # opposite of what the list is for.
    # `entity_constraints.types` / `entity_constraints.types_hierarchy` —
    # REMOVED by the same sprint with the two callerless seams that read them
    # (`anchor_scanner._build_deterministic_anchor_registry`,
    # `SieveRegistry.from_bundle_config`;
    # docs/refactor/naming-parity/entity_constraints.types.md). The quarantine is
    # EMPTY: every key it held was triaged, and a key going off-path from here on
    # is in neither list and fails the suite.
)

OFF_PATH_KEYS_BASELINE = (
    # TWELVE
    # ENTRIES REMOVED, and the removal is the finding.
    #
    # Ten of the thirteen keys here were baselined for one reason: they are read
    # at `KnowledgeGraphExtractor.run_pipeline` or at
    # `preprocessing.pipeline.build_pipeline_from_bundle` — the DISPATCH FUNNELS
    # every pipeline passes through — and the reachability walk starts AT a
    # family root and cannot see UPWARD. So the reads were fine, the routes were
    # fine, and the instrument could not see either.
    #
    # A baseline is a list of TOLERATED DEFECTS. Ten non-defects sitting on it
    # made it a worse instrument in both directions: it overstated how much dead
    # config the engine carried, and it gave a real defect ten places to hide.
    #
    # The fix: declare the two
    # funnels as ROOTS — `DISPATCH_FUNNEL_ROOTS` in
    # `scripts/contracts/_pipeline_roots.py`, walked as their own `funnel`
    # family — and let the walk see what was always there. The partial-routing ratchets
    # deliberately do NOT count that family; see the reasoning in
    # `tests/architecture/test_pipeline_reachability_contract.py`.
    #
    # TWO REMAIN, each named with its cause, which is the bar.
    #
    # `ontology.children_by_parent` (then its retired accessor) LEFT this list:
    # the model-proposal admission gate (`spine_bindings.
    # _model_proposal_seat_gate`, the family rule) reads the artifact's
    # `children_by_parent` families on every discovery flow, so the key is
    # pipeline-reachable and the ratchet reported the entry stale. The finding
    # the entry carried — the convergence scorer has no production caller
    # (SPEC F12) — is unchanged and is not closed by this read.
    # `dotted_abbreviations` LEFT this list: its only off-path read site
    # (`linguistic_preprocessor._text_to_sentences`) is deleted with the module,
    # and the on-path read (`spine_bindings.preprocess_layout`, served by
    # `VocabularyView.dotted_abbreviations`) is one the taint tracker does not
    # resolve — so the key has no recorded site at all (dev-report, Mechanism gaps).
    # ---- the entry is GONE, and not because its bug was fixed ----
    # `type_entropy_thresholds` was baselined because its consumer
    # (`type_scorer._resolve_type_for_constraint`) is ORPHANED, so the walk
    # independently re-derived the filed bug. The compile-path cutover
    # folded that read: no NativeBundle accessor serves the key, so the per-type
    # lookup always fell through to the `1.5` literal, which is now written as the
    # constant it has always been. A key with no read site cannot be off-path.
    #
    # **That bug does NOT close on this.** Its subject is the orphaned consumer,
    # and the consumer is still orphaned; what went is one defaulted read inside
    # it. Removed here because the gate requires a baseline to describe a read
    # that exists, and kept as a note because "the entry disappeared" and "the bug
    # was fixed" are different events that look identical in a diff.
    #
    # ---- NOT dead config ----
    # `ner_models` is read at the RUN ENTRY, `flow.executor.ner_model_binding`
    # (called by `Executor.run` / `Executor.resume` before the first step), and at
    # `run_v63_extract`'s preflight — never inside a step handler. The steps reach
    # the declared models through the bound set (`execution.ner_models.
    # active_model_set`, the SERVICE_MEDIATED_READS entry below). The walk starts at
    # step handlers and the dispatch funnels, and `Executor.run` is neither, so the
    # instrument cannot see upward to it: the partial-routing shape the funnel roots
    # fixed for `run_pipeline`. Until `Executor.run` is declared a funnel root,
    # it is named here.
    "ner_models",
    # `identity.linguistic_pack.parser_facts` left this list in (FLEET-ADR-114): the
    # parser facts are read through the declared list fields (`flow/list_fields.py`, `bundle.lists`), and the old key
    # is read nowhere, so the ratchet reported its row stale.
)


# ---------------------------------------------------------------------------
# The FIELD -> STEP MAP's declarations. Read by
# scripts/contracts/_field_steps.py; each entry is checked against the registry
# (a declaration naming no read site is STALE and fails generation).
# ---------------------------------------------------------------------------

#: Bundle fields a step reads through a SERVICE the entrypoint builds from the
#: bundle — a path no call edge records, so the static walk cannot tag it. The
#: ``accessor`` is the one function steps call to reach the service; the steps
#: whose closure contains it are the field's readers.
SERVICE_MEDIATED_READS: tuple = (
    {
        "service": "calibrator",
        "keys": ("ontology.<TYPE>.evidence_weights", "ontology.<TYPE>.key_path"),
        "accessor": "kgspin_core.flow.bindings:_calibrator",
        "built_by": ("scripts/spec/run_v63_extract.py",
                     "kgspin_core.flow.state_export:_calibrator_for"),
        "why": ("The entrypoint builds Calibrator(weights, type_paths) from every type's "
                "evidence_weights and key_path and hands it in as the `calibrator` "
                "service; observation calibrates every marker through it."),
    },
    {
        "service": "ner_model_set",
        "keys": ("ner_models",),
        "accessor": "kgspin_core.execution.ner_models:active_model_set",
        "built_by": ("kgspin_core.flow.executor:ner_model_binding",
                     "scripts/spec/run_v63_extract.py"),
        "why": ("The executor resolves the artifact's "
                "ner_models block (the document's genre override, else the domain set) once "
                "per run and binds it; every step that runs a declared model — model NER, "
                "and every syntax consumer (tokenizer, parser, dep-walks) — reaches it "
                "through active_model_set. A model change is an extraction change: no "
                "replay."),
    },
    {
        # Fold split: the executor binds the v2 SurfaceRun from the bundle once per
        # run (`dispatch.bind` reads every predicate's cue fold), and the anchor scan reads it through the run's
        # ContextVar — a path no call edge records. The read takes effect at the anchor scan only: the index's wider
        # fold postings move no exact lookup, bound or list (MAJOR-4, C1), so earlier cuts stay bundle-neutral.
        "service": "surface_run",
        "keys": ("relationships.<REL>.cue_fold",),
        "accessor": "kgspin_core.execution.anchor_scanner:_scan_for_anchors",
        "built_by": ("kgspin_core.surface.dispatch:bind",),
        "why": ("dispatch.bind builds SurfaceRun.cue_folds (the index union) from relationships.<REL>.cue_fold; the "
                "anchor scan reads the same field itself (anchor_scanner._cue_fold) and dispatch.compile_anchor_keywords "
                "groups the anchor entries by it, refusing a fold that differs from the bound run's"),
    },
)

#: A read site that reads only NAMED CELLS under its key (a family constant at
#: the site), so a change to any other cell does not touch it. Pinned by
#: tests/architecture/test_field_step_map_adr106_20261012.py against the code's
#: own constants.
CELL_NARROWINGS: tuple = (
    {
        "key_path": "ontology.<TYPE>.evidence_weights",
        "seam": "kgspin_core.execution._anchor_bind:role_weight_declared",
        "cells": ("role",),
        "why": ("every call passes spine_bindings._ROLE_FAMILY ('role'): the site asks "
                "whether the (type, role) cell is declared"),
    },
    {
        "key_path": "ontology.<TYPE>.evidence_weights",
        "seam": "kgspin_core.execution._seat_prior:seat_prior_weight",
        "cells": ("seat_prior",),
        "why": "reads evidence_weights.<T>.seat_prior (SEAT_PRIOR_FAMILY) only",
    },
    # CONTAINER sites the scanner records as a whole-container read. An empty
    # `cells` tuple: the site reads the KEY SET only (the predicate names).
    {
        "key_path": "relationships",
        # BUG-958/959: the relationship negation cues are read by evidence_anchors itself (the bind it injects
        # receives them), so the read site is reachable on every flow that runs the step
        "seam": "kgspin_core.flow.spine_bindings:_relationship_negation_cues",
        "cells": ("<REL_NAME>.negation",),
        "why": ("`for name, rel in bundle.relationships.items()` reading `rel.negation_entries`, the derived view of "
                "relationships.<REL>.negation (each predicate's entries whole)"),
    },
    {
        "key_path": "relationships",
        # BUG-969: the list-unit site reads the shared parse, so this is reached from discover_relationship_candidates
        # too; recorded whole, it put every relationship cell's replay class at the pretyping cut
        "seam": "kgspin_core.flow.spine_bindings:_passive_seat",
        "cells": ("<REL_NAME>.direction", "<REL_NAME>.symmetric"),
        "why": ("`bundle.relationships.get(predicate)` reading `rel.direction`, the derived view of "
                "relationships.<REL_NAME>.direction and .symmetric (the passive seat on an undirected predicate)"),
    },
    {
        "key_path": "relationships",
        # BUG-972: the predicate names, to record each whose seat choice is not armed; each predicate's
        # seat_choice is read through _seat_spec_of (its own read site)
        "seam": "kgspin_core.flow.spine_bindings:_record_seat_choice_not_armed",
        "cells": (),
        "why": "`sorted(bundle.relationships)` - the predicate names only",
    },
    {
        "key_path": "relationships",
        "seam": "kgspin_core.flow.spine_bindings:_relation_model_propose",
        "cells": (),
        "why": "`labels = sorted(bundle.relationships)` — the predicate names only",
    },
    {
        "key_path": "relationships",
        "seam": "kgspin_core.execution._native_formation:artifact_declares",
        "cells": (),
        "why": ("`for predicate in bundle.relationships` — the names; each predicate's "
                "formation block is read through formation_block (its own read site)"),
    },
    # A derived view's SOURCE narrowed to the cells the view reads under it.
    {
        "key_path": "ontology.label_projection",
        "source": "ontology.<SPACY_TYPE>.<DOMAIN_TYPE>.evidence_weights",
        "cells": ("spacy.subtype_prior",),
        "why": ("NativeBundle._subtype_prior reads evidence_weights.spacy.subtype_prior "
                "and no other cell"),
    },
)

#: (registry key, derived-view source) pairs that read PLACEMENT only — where a
#: domain type sits (its parent, its YAML path, the tier membership), never a
#: type's fields, which each view declares separately when it reads one
#: (label_projection: evidence_weights). Placement changes only when a type is
#: added, removed or moved, and such a STRUCTURAL delta is a full rerun
#: (kgspin_core.replay); a change to a type's fields does not touch these
#: sources. Pinned by tests/architecture/test_field_step_map_adr106_20261012.py:
#: every derived view declaring a whole type or the whole parent tier as a
#: source must appear here (or be reviewed and left value-read).
PLACEMENT_SOURCES: tuple = (
    ("ontology.<TYPE>.key_path", "ontology.<SPACY_TYPE>.<DOMAIN_TYPE>"),
    ("ontology.<TYPE>.parent", "ontology.<SPACY_TYPE>"),
    ("ontology.children_by_parent", "ontology.<SPACY_TYPE>"),
    ("ontology.eligibility", "ontology.<SPACY_TYPE>"),
    ("ontology.label_projection", "ontology.<SPACY_TYPE>"),
    ("protagonist.declaration", "ontology.<SPACY_TYPE>"),
)
