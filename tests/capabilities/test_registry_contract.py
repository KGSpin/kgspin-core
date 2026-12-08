"""The engine capability registry honours its own requirements spec (R1-R9).

These are CONTRACT tests, not unit tests: each asserts a property
``capability-registry.REQUIREMENTS-v1.md`` asks the registry to have, so that a
later edit which quietly drops one fails here rather than in a flow compile six
months later.
"""

from __future__ import annotations

import pytest

from kgspin_core import capabilities as reg
from kgspin_core.capabilities import adornments, compositions, decorators, leashes
from kgspin_core.capabilities import evidence_families as fam
from kgspin_core.capabilities import vocabularies as vocab
from kgspin_core.capabilities._types import ContractKind, KnobType


# --- R1 ---------------------------------------------------------------------


def test_r1_registry_is_internally_consistent():
    reg.self_check()


def test_r1_declares_the_fourteen_worked_flow_steps_plus_the_named_additions():
    worked_flow = {
        "preprocess_layout",
        "scan_relationship_signals",
        "birth_slugs",
        "coalesce_slugs",
        "evidence_keywords",
        "evidence_model_ner",
        "evidence_anchors",
        "register_doc_aliases",
        "observe_type",
        "identity_snap",
        "bind_relationships",
        "re_observe",
        "admit",
        "suppressed_entity_registry",
    }
    additions = {
        "detect_entities",
        "chunk_text",
        # ``extract_relationships_lmodule`` was here. R1 named it, and the
        # registry declared it, until: it
        # WAS the centroid fingerprint scorer on discovery, and that mechanism was
        # dropped on measurement. R1's list is the spec of record and
        # this test is the place the divergence is stated rather than silently
        # absorbed — discovery's relationship producers are now the trigger
        # rule and the H-module.
        "extract_relationships_hmodule",
        "enrich_relation_model",
        "agentic_extract",
        "enforce_schema",
    }
    assert len(worked_flow) == 14, "R1 says the worked flow has 14 steps"
    missing = (worked_flow | additions) - set(reg.CAPABILITIES)
    assert not missing, f"R1 names these and the registry does not declare them: {sorted(missing)}"


def test_r1_every_port_declares_a_cardinality_and_every_capability_a_provenance():
    for name, capability in reg.CAPABILITIES.items():
        assert capability.provenance, f"{name} has no provenance"
        for port in tuple(capability.consumes) + tuple(capability.emits):
            assert isinstance(port.cardinality, reg.Cardinality)


def test_r1_only_the_flow_input_kind_has_no_producer():
    produced = set()
    for capability in reg.CAPABILITIES.values():
        produced.update(capability.emitted_kinds())
    unproduced = set(reg.DATA_KINDS) - produced
    assert unproduced == set(reg.FLOW_INPUT_KINDS)


# --- R2 ---------------------------------------------------------------------


def test_r2_every_knob_declares_a_type_and_a_provenance():
    for name, capability in reg.CAPABILITIES.items():
        for knob_name, spec in capability.knobs.items():
            assert spec.name == knob_name
            assert isinstance(spec.type, KnobType)
            assert spec.provenance, f"{name}.{knob_name} has no provenance"


def test_r2_every_enum_knob_declares_its_members():
    for capability in reg.CAPABILITIES.values():
        for spec in capability.knobs.values():
            if spec.type in (KnobType.ENUM, KnobType.LIST_OF_ENUM):
                assert spec.members, f"{capability.name}.{spec.name} is an enum with no members"


# --- R3 ---------------------------------------------------------------------


def test_r3_each_contract_is_implemented_by_exactly_the_expected_capability():
    assert reg.capabilities_implementing(ContractKind.OBSERVATION) == ("observe_type",)
    assert reg.capabilities_implementing(ContractKind.RE_ENTRY) == ("re_observe",)
    assert reg.capabilities_implementing(ContractKind.ADMISSION) == ("admit",)


def test_r3_the_observation_capability_consumes_the_ontology():
    """K-9, Option A: 'Registry: add the input to the observation capability
    contract.'  A required port, so a flow that observes cannot run without it."""
    for name in ("observe_type", "re_observe"):
        kinds = reg.CAPABILITIES[name].consumed_kinds(required_only=True)
        assert "children_by_parent" in kinds, name


def test_the_ontology_input_is_caller_supplied_not_step_produced():
    """No step emits it — the compiler does, from the bundle."""
    assert "children_by_parent" in reg.FLOW_INPUT_KINDS
    producers = [
        n for n, c in reg.CAPABILITIES.items()
        if "children_by_parent" in c.emitted_kinds()
    ]
    assert not producers, f"{producers} claim to produce a compiler-supplied input"


def test_r3_the_re_entry_capability_declares_all_three_leashes_plus_passes():
    knobs = set(reg.CAPABILITIES["re_observe"].knobs)
    assert {"passes", "monotone", "retraction", "min_independent_sources"} <= knobs


# --- R4 ---------------------------------------------------------------------


def test_r4_evidence_families_are_the_model_s4_six_minus_fingerprint_plus_agentic_and_role():
    assert set(fam.EVIDENCE_FAMILIES) == {
        "spacy",
        "gliner",
        "keyword",
        "anchor",
        "master_data",
        # "fingerprint" was the sixth s4 family. Removed by
        # (ruling): its only producer
        # was the centroid mechanism, dropped on measurement, so the family
        # had no emitter. Quorum counts FAMILIES, so this is a design act and
        # not a tidy-up — which is exactly why it is asserted here.
        "agentic",  # ruling 2026-09-02: the agentic family's settled claim (kick-out 3)
        "capitalization",  # BUG-371 (1b), ruling 2026-11-06: the capitalisation vote (scope: declared_only)
        # AMENDMENT-3 . TYPING FROM A CLAIMED
        # SPAN: a proper-noun run inside a sentence whose declared cues reached
        # their threshold carries the claiming predicate's object type at the
        # cue sum. Its own family for the reason `role` is: quorum counts
        # FAMILIES, and folding this into `anchor` would make the claim
        # invisible to the quorum in exactly the cases it exists for. Asserted
        # here because a seventh family changes what `quorum_min_families: 2`
        # means everywhere, which is a design act.
        # RENAMED to `seat_prior` by (D1).
        # `span_claim` was cue-path-only and no artifact ever declared its
        # weight cell, so it failed closed at every read site — 261 claimed
        # sentences across four filings typed nothing. `seat_prior` is the same
        # design act with the scope the CEO's 2026-09-12 ruling gives it: the
        # rel's seat types are the prior for its members WHEREVER a rel fixed
        # point exists (cue claim, H-module proposal, declared anchor), on
        # every flow. `assert_family("span_claim")` now raises with a pointer.
        "seat_prior",
        # BUG-389 (ADR-071). Typing by
        # STRUCTURAL ROLE: the object seat of a relationship whose anchor entry
        # declares `bind.role_types` votes on its own type. A DESIGN ACT for
        # the reason this file states about every entry here — quorum counts
        # FAMILIES, so a seventh changes what `quorum_min_families: 2` means
        # everywhere. It is the point rather than a side effect: the offers RCA
        # of 2026-09-10 measured a drug brand in prose drawing ONE observing
        # family and abstaining at `quorum_gate refused (1 of 2)`, and no other
        # family in this list can say `product` without a registered-mark
        # delimiter. Independence is real: `anchor` observes the SURFACE and
        # `role` observes the SYNTACTIC POSITION, and the two can disagree.
        "role",
        # item 4
        # (ADR-074, PROPOSED). A cue-headed list is one unit and its members vote
        # on each other's type: the share of siblings without contrary evidence.
        # A DESIGN ACT for this file's reason — quorum counts FAMILIES; the list
        # is an observer independent of the models, of `seat_prior` and of
        # `anchor`. The one family with a core neutral default weight.
        "sibling",
        # PRD-139 (ADR-106/107 amendment D14(g), ACCEPTED at G1 2026-10-30). The
        # embedded-master claim: a mastered name at the HEAD of a proper-noun run
        # votes the flagged predicate's other-seat type. A DESIGN ACT for this
        # file's reason — quorum counts FAMILIES. Its independence claim (it
        # observes that a master heads the run, which no model, seat, list or
        # whole-surface snap observes) is asserted by the amendment; the A12
        # sprint validates it (DS-4). Emits only when a predicate declares it on.
        "embedded_master",
        # Dropped-label vote (per pair). The AGAINST family: a model label mapped to
        # `drop` on the same span votes against the candidate's type by its (label x type) row. It never counts as
        # an agreeing or active family, so the quorum's family count is unchanged by it; core default 0.0.
        "model_label_drop",
    }


def test_r4_is_the_single_authority_for_component_lists():
    for name in ("detect_entities", "evidence_model_ner", "observe_type"):
        spec = reg.CAPABILITIES[name].knobs["components"]
        assert set(spec.members) <= set(fam.EVIDENCE_FAMILIES)


def test_r4_rejects_an_undeclared_family_loudly():
    with pytest.raises(ValueError, match="unknown evidence family"):
        fam.assert_family("gazetteer")


# --- R5 ---------------------------------------------------------------------


def test_r5_declares_pipeline_legality_per_decorator():
    assert decorators.DECORATORS["provenance_stamping"].pipeline_target_legal is True
    assert decorators.DECORATORS["assertion_semantics"].pipeline_target_legal is False


# --- R6 ---------------------------------------------------------------------


def test_r6_none_is_not_an_available_abstention():
    assert "NONE" not in vocab.ABSTENTION_VERDICTS
    assert "NONE" in vocab.RETIRED_ABSTENTION_VERDICTS


def test_r6_extraction_hints_are_the_three_a5_flags():
    assert set(vocab.EXTRACTION_HINT_FLAGS) == {
        "subject_coreference",
        "object_coreference_to_main",
        "allow_parent_type",
    }
    assert vocab.EXTRACTION_HINT_VALUES == ("enabled", "disabled")


def test_r6_provisional_rosters_are_marked_as_such():
    # The honesty property: a roster read off a schema EXAMPLE must not be
    # indistinguishable from one a ruling closed.
    assert vocab.THRESHOLD_NAMES_ARE_PROVISIONAL is True


def test_r6_section_shape_classes_are_engine_owned_and_domain_free():
    """C6, as the split ruling settles it.

    "engine-recognizable SHAPE CLASSES ... are engine capability and STAY in the
    registry; the section-NAME roster and any filing-format jargon move out."

    So the registry declares SHAPES, and there is no roster of section NAMES
    here at all — that is the half that moved to the genre instances.
    """
    assert vocab.SECTION_SHAPE_CLASSES
    assert not hasattr(vocab, "SECTION_FEATURES"), (
        "the section-NAME roster moved to genre instances"
    )
    assert vocab.is_shape_class("signature_block")
    assert not vocab.is_shape_class("xbrl_processing"), (
        "filing-format jargon is a genre's business, not the engine's"
    )


def test_r6_a_genre_section_name_is_free_but_its_shape_is_checked():
    """Names belong to the genre instance; shapes are validated at compile."""
    assert vocab.validate_section_shape("Item 7A", "prose") == "prose"
    assert vocab.validate_section_shape("anything at all", "table") == "table"
    with pytest.raises(ValueError, match="cannot recognize"):
        vocab.validate_section_shape("exhibit", "xbrl_processing")


def test_r6_every_shape_class_names_the_module_that_recognizes_it():
    """The provenance property: a shape the engine cannot actually recognize is
    a name in an enum, not a capability."""
    for shape, description in vocab.SECTION_SHAPE_CLASSES.items():
        assert description, shape
    structural = ("signature_block", "key_value_block", "table")
    for shape in structural:
        assert ".py" in vocab.SECTION_SHAPE_CLASSES[shape], (
            f"{shape} should name the module that recognizes it"
        )


# --- R7 ---------------------------------------------------------------------


def test_r7_monotone_enum_holds_only_the_a8_replacement():
    assert leashes.MONOTONE_MODES == ("strictly_improving",)
    assert "up_family_only" in leashes.RETIRED_MONOTONE_MODES


def test_r7_keep_distribution_is_an_invariant_not_a_knob():
    assert leashes.KEEP_DISTRIBUTION is True
    for capability in reg.CAPABILITIES.values():
        assert "keep_distribution" not in capability.knobs


def test_r7_min_independent_sources_floor_is_two():
    assert leashes.MIN_INDEPENDENT_SOURCES_FLOOR == 2


def test_r7_dedupe_key_is_source_id_and_claim_class():
    assert leashes.DEDUPE_KEY_FIELDS == ("source_id", "claim_class")
    assert leashes.dedupe_key("spacy", "typing") == ("spacy", "typing")
    with pytest.raises(ValueError, match="unknown claim class"):
        leashes.dedupe_key("spacy", "vibes")


# --- R8 ---------------------------------------------------------------------


def test_r8_every_sugar_declares_its_defaults_and_a_legal_use():
    for field, sugar in adornments.SUGARS.items():
        assert "use" in sugar.defaults, f"{field} declares no use"
        assert sugar.use in adornments.USES
        assert sugar.provenance, f"{field} has no provenance"


def test_r8_the_eight_f7_defaults_are_declared():
    """F7 closure: eight (sugar, adornment) pairs previously admitted with no
    declared default now have one, and the registry re-exports them."""
    assert adornments.SUGARS["anchors"].defaults["case"] == "insensitive"
    assert adornments.SUGARS["keywords"].defaults["case"] == "insensitive"
    assert adornments.SUGARS["stoplist"].defaults["case"] == "insensitive"
    assert adornments.SUGARS["self_reference"].defaults["case"] == "insensitive"
    assert adornments.SUGARS["keywords"].defaults["match"] == "word_boundary"
    assert adornments.SUGARS["self_reference"].defaults["match"] == "whole_surface"
    assert adornments.SUGARS["negation"].defaults["position"] == "preceding"
    assert adornments.SUGARS["negation"].defaults["window"] == 3


def test_r8_renders_effective_adornments_literal_over_inherited():
    effective = adornments.effective_adornments("stoplist", {"tokens": "Common Stock"})
    assert effective == {
        "use": "suppress",
        "match": "whole_surface",
        "case": "insensitive",
        "tokens": "Common Stock",
    }

    overridden = adornments.effective_adornments(
        "stoplist", {"tokens": "Common Stock", "match": "exact"}
    )
    assert overridden["match"] == "exact", "a literal adornment must beat the inherited default"


def test_r8_bare_string_sugar_is_normalized_before_validation():
    """``"Foo" == {tokens: "Foo"}`` -- normalised, so a bare string cannot skip
    validation by not being a mapping."""
    assert adornments.validate_entry("stoplist", "company") == {
        "use": "suppress", "match": "whole_surface", "case": "insensitive",
        "tokens": "company",
    }


def test_r8_the_union_is_discriminated_by_use():
    adornments.validate_entry("anchors", {"tokens": "Inc.", "position": "trailing"})
    with pytest.raises(adornments.AnchorEntryError, match="not admitted by use: suppress"):
        adornments.validate_entry("stoplist", {"tokens": "company", "position": "trailing"})


def test_r8_value_sets_are_per_use_not_global():
    """``whole_surface`` is legal for suppress and not for assert; ``preceding``
    is legal for negate and not for assert.  One global enum would let both
    through."""
    adornments.validate_entry("stoplist", {"tokens": "x", "match": "whole_surface"})
    with pytest.raises(adornments.AnchorEntryError, match="not legal under use: assert"):
        adornments.validate_entry("anchors", {"tokens": "x", "match": "whole_surface"})

    adornments.validate_entry("negation", {"tokens": "formerly", "position": "following"})
    with pytest.raises(adornments.AnchorEntryError, match="not legal under use: negate"):
        adornments.validate_entry("negation", {"tokens": "formerly", "position": "leading"})


def test_r8_a_negation_cue_always_has_a_reach():
    """F7's sharpest case: a cue with no window has no defined reach."""
    assert adornments.effective_adornments("negation", "formerly")["window"] == 3
    with pytest.raises(adornments.AnchorEntryError, match="positive integer"):
        adornments.validate_entry("negation", {"tokens": "formerly", "window": 0})


def test_r8_reserved_surface_replace_is_refused_with_its_reason():
    with pytest.raises(adornments.AnchorEntryError, match="RESERVED"):
        adornments.validate_entry("anchors", {"tokens": "Inc.", "surface": "replace"})


# --- R9 ---------------------------------------------------------------------


def test_r9_the_similarity_ignore_set_went_with_its_owner():
    """R9 declares ``similarity_ignore_set``, owned by
    ``evidence_fingerprint_similarity``.

    removed that capability, and a
    composition whose owner does not exist is a default nothing can apply —
    so the composition went with it. Asserted as a refusal rather than
    deleted, so R9's list and the registry are reconciled in one place.
    """
    with pytest.raises(ValueError, match="unknown composition"):
        compositions.resolve_composition("similarity_ignore_set")


def test_r9_cross_chunk_barred_set_is_the_f3_ruling():
    """F3 (2026-08-29) resolved R9's broken composition.

    As written, R9 composed the barred-set from ``office_titles + class_nouns +
    anaphora_tokens``; two of those stopped existing the same day.  The ruling is
    ``office_titles`` ONLY -- "the set grows via demonstrated leakage, never
    pre-seeded" -- and the single ref is the ruling, not a shortcut.
    """
    composition = compositions.resolve_composition("cross_chunk_barred_set")
    assert composition.refs == ("linguistic/vocabulary/office_titles",)
    assert not composition.blocked
    assert "office_titles ref ONLY" in composition.provenance


def test_r9_composition_refs_are_grammatical_full_path_uris():
    """F8 normalised refs to full section paths; both compositions comply."""
    from kgspin_core.capabilities.uri import parse_uri

    for composition in compositions.COMPOSITIONS.values():
        for ref in composition.refs:
            uri = parse_uri(ref)
            assert uri.artifact == "linguistic"
            assert len(uri.path) >= 2, f"{ref} elides its section (F8)"


# --- F11: the closed spaCy parent vocabulary --------------------------------


def test_f11_spacy_parent_vocabulary_is_the_enumerated_eighteen():
    # AMENDED by ADR-116: the 18 en_core_web_sm
    # labels + the reserved OTHER (CEO). BUG-775: no domain model's labels are listed;
    # a declared model derives its own (tests/capabilities/test_model_derived_parents_bug775.py)
    assert len(vocab.SPACY_PARENT_VOCABULARY) == 19
    assert vocab.SPACY_PARENT_VOCABULARY[18:] == ("OTHER",)
    assert vocab.OTHER_PARENT == "OTHER" and vocab.is_spacy_parent("OTHER")
    assert vocab.is_spacy_parent("PERSON")
    assert vocab.is_spacy_parent("WORK_OF_ART")
    assert not vocab.is_spacy_parent("HUMAN"), (
        "'Arbitrary parents (e.g. HUMAN) are a compile error'"
    )


def test_r6_spacy_vocabulary_is_a_vocabulary_not_a_map():
    """Structural guard against re-creating what FLEET-ADR-069 deleted.

    ADR-069 makes the spaCy label->TYPE mapping bundle-declared and bans it from
    engine code.  F11 asks the registry for the label VOCABULARY.  Keeping this a
    flat tuple of labels -- with no values attached -- is what stops the second
    from quietly becoming the first.
    """
    assert isinstance(vocab.SPACY_PARENT_VOCABULARY, tuple)
    assert all(isinstance(label, str) for label in vocab.SPACY_PARENT_VOCABULARY)


# --- C5: attribute obligations on emitted kinds -----------------------------


def test_c5_entity_candidate_declares_its_attribute_obligations():
    """Ruled: a REGISTRY contract note, not folklore.

    A marker carries no span — it is (source_id, family, type, raw_score,
    derivation) and nothing else, which is also what lets two families emit on
    one span. So the calibration log locates an emission by its CANDIDATE'S
    span, and every capability emitting one owes it.
    """
    from kgspin_core.capabilities.data_kinds import obligations_for

    assert obligations_for("entity_candidate") == ("surface", "span")


def test_c5_the_obligation_reaches_every_emitting_capability():
    """K-7's nineteen unbound capabilities inherit this as a requirement."""
    from kgspin_core.capabilities.data_kinds import obligations_for

    emitters = [
        name for name, cap in reg.CAPABILITIES.items()
        if "entity_candidate" in cap.emitted_kinds()
    ]
    # BUG-390 / ADR-072 added the fourth: `extract_relationships_trigger`
    # synthesises a candidate for a member of a BOUND list row that no detector
    # born, before it resolves the seats that member fills. The pin is UPDATED
    # rather than loosened — the point of enumerating the emitters is that a new
    # birth seam is a decision somebody made, and this line is where it has to
    # be made visible.
    # AMENDMENT-7 adds the fifth:
    # `claim_spans` synthesises the proper-noun members of a CLAIMED span
    # BEFORE the observation, which is the whole content of that amendment — a
    # member born after `observe_type` is never typed and seats UNKNOWN. Same
    # rule as the fourth: the pin is UPDATED, not loosened, because a new birth
    # seam is a decision somebody made.
    # (BUG-351, ADR-103) adds two:
    # `evidence_anchors` and `resolve_self_reference` put the protagonist
    # PLACEHOLDER on the wire when no candidate is the declared protagonist.
    # adds another: `evidence_model_ner`
    # births from a model hit inside an anchor window when the flow declares
    # `birth_components` (absent = evidence only, as before). Same rule: the pin
    # is UPDATED because a new birth seam is a decision somebody made.
    # ADR-106 Amendment 4:
    # `discover_relationship_candidates` is the pre-collapse birth seam of the relationship's rules (BUG-907 fixed by
    # the move). The trigger keeps its declared port; under the collapse order it births nothing.
    assert set(emitters) == {"claim_spans", "evidence_anchors", "resolve_self_reference", "coalesce_slugs", "detect_entities",
                             "enforce_schema", "evidence_model_ner",
                             "extract_relationships_trigger", "discover_relationship_candidates"}
    assert all(obligations_for("entity_candidate") for _ in emitters)


def test_c5_kinds_without_an_obligation_return_empty_not_none():
    from kgspin_core.capabilities.data_kinds import obligations_for

    assert obligations_for("chunk") == ()
