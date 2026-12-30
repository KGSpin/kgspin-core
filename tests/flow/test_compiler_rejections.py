"""What the compiler REFUSES, and with which rule.

R2's whole content is "a typo'd knob fails compile", and R3's is "policy: on a
non-observation step is a compile error".  A registry whose violations are only
documented is a style guide.  Each test below names the requirement it defends.
"""

from __future__ import annotations

import copy

import pytest
import yaml

from kgspin_core.flow.compiler import FlowCompileError, compile_flow

from tests._step import with_starting_knobs

BASE = with_starting_knobs(yaml.safe_load(
    """
identity:
  name: probe
  display_name: Probe
  description: A minimal well-formed flow used to probe the compiler.
  version: "6.3.0"
  pipeline_schema_version: "6.3"
  engine_release: core-2026.09.1
dependencies:
  linguistic_pack: linguistic/en@6
scoring_scope: birth_seeded
flow:
  - step: preprocess_layout
  - step: chunk_text
    max_chars: 4000
    overlap: 200
  - step: detect_entities
    models: {spacy: [en_core_web_sm@3.8.0]}
  - step: evidence_keywords
  - step: observe_type
    tags: [typing]
    policy:
      quorum_min_families: 2
      dominance: {test: ratio, threshold: 1.25}
      abstention: [UNKNOWN, AMBIGUOUS]
      protection: [identity_confirmed_entropy_lock]
      k_truncation: 5
      cut_name_master_min_families: 1
  - step: re_observe
    passes: 1
    monotone: strictly_improving
    retraction: derived_markers
    min_independent_sources: 2
  - step: admit
    graduation: {min_rel_support: 3}
  - step: suppressed_entity_registry
decorators:
  provenance_stamping:
    decorates: pipeline
    disposition: wired
"""
))


def flow(**mutations):
    raw = copy.deepcopy(BASE)
    for key, value in mutations.items():
        if value is None:
            raw.pop(key, None)
        else:
            raw[key] = value
    return raw


def step_index(raw, name):
    return next(i for i, s in enumerate(raw["flow"]) if s["step"] == name)


def test_the_probe_flow_itself_compiles():
    compiled = compile_flow(flow())
    assert compiled.name == "probe"
    assert not compiled.warnings


# --- R1: ordering -----------------------------------------------------------


def test_ordering_a_consumer_before_its_producer_is_a_compile_error():
    raw = flow()
    i = step_index(raw, "detect_entities")
    j = step_index(raw, "chunk_text")
    raw["flow"][i], raw["flow"][j] = raw["flow"][j], raw["flow"][i]
    with pytest.raises(FlowCompileError) as exc:
        compile_flow(raw)
    assert "consumes 'chunk'" in str(exc.value)
    assert "LATER in this flow" in str(exc.value), "the error should say where the producer is"


def test_ordering_a_missing_producer_names_the_absence():
    raw = flow()
    raw["flow"] = [s for s in raw["flow"] if s["step"] != "chunk_text"]
    with pytest.raises(FlowCompileError, match="No step in this flow emits it"):
        compile_flow(raw)


def test_a_rel_first_binder_cannot_appear_without_a_signal_scan():
    """bind_relationships requires rel_signal -- the contract expression of the
    fan-out/discovery split."""
    raw = flow()
    raw["flow"].insert(step_index(raw, "admit"), {"step": "bind_relationships"})
    with pytest.raises(FlowCompileError, match="consumes 'rel_signal'"):
        compile_flow(with_starting_knobs(raw))


def test_optional_inputs_do_not_constrain_order():
    """admit's type_verdict port is 0..n, so an agentic-shaped flow is valid."""
    raw = flow(scoring_scope=None)
    raw["flow"] = [
        {"step": "preprocess_layout"},
        {"step": "chunk_text", "max_chars": 12000, "overlap": 400},
        {"step": "agentic_extract", "template": "full_shot"},
        {"step": "enforce_schema"},
        {"step": "admit", "graduation": {"min_rel_support": 1}},
        {"step": "suppressed_entity_registry"},
    ]
    raw["prompts"] = {
        "full_shot": {"region": "extraction", "value": "Extract. {domain_schema}"}
    }
    compile_flow(with_starting_knobs(raw))


# --- R1: closed table -------------------------------------------------------


def test_an_undeclared_capability_is_rejected():
    raw = flow()
    raw["flow"].append({"step": "apply_gazetteer"})
    with pytest.raises(FlowCompileError, match="unknown capability 'apply_gazetteer'"):
        compile_flow(raw)


def test_a_non_repeatable_capability_cannot_appear_twice():
    raw = flow()
    raw["flow"].append({"step": "evidence_keywords"})
    with pytest.raises(FlowCompileError, match="not declared repeatable"):
        compile_flow(raw)


# --- R2: knobs --------------------------------------------------------------


def test_a_typod_knob_fails_compile():
    raw = flow()
    raw["flow"][step_index(raw, "chunk_text")]["max_chrs"] = 4000
    with pytest.raises(FlowCompileError, match="unknown knob 'max_chrs'"):
        compile_flow(raw)


def test_a_knob_on_the_wrong_capability_fails_compile():
    raw = flow()
    raw["flow"][step_index(raw, "evidence_keywords")]["max_chars"] = 4000
    with pytest.raises(FlowCompileError, match="unknown knob 'max_chars'"):
        compile_flow(raw)


def test_a_knob_of_the_wrong_type_fails_compile():
    raw = flow()
    raw["flow"][step_index(raw, "chunk_text")]["max_chars"] = "4000"
    with pytest.raises(FlowCompileError, match="must be an integer"):
        compile_flow(raw)


def test_a_component_outside_the_evidence_family_roster_fails_compile():
    raw = flow()
    raw["flow"][step_index(raw, "detect_entities")]["models"]["gazetteer"] = ["acme/names@1"]
    with pytest.raises(FlowCompileError, match="gazetteer"):
        compile_flow(raw)


def test_a_missing_required_knob_fails_compile():
    raw = flow()
    del raw["flow"][step_index(raw, "detect_entities")]["models"]
    with pytest.raises(FlowCompileError, match="required knob 'models'"):
        compile_flow(raw)


# --- R3: the M3 enforcement point ------------------------------------------


def test_policy_on_a_non_observation_step_is_a_compile_error():
    raw = flow()
    raw["flow"][step_index(raw, "evidence_keywords")]["policy"] = {
        "quorum_min_families": 2,
        "dominance": {"test": "ratio", "threshold": 1.25},
        "abstention": ["UNKNOWN"],
        "protection": [],
        "k_truncation": 5,
        "cut_name_master_min_families": 1,
    }
    with pytest.raises(FlowCompileError) as exc:
        compile_flow(raw)
    assert "M3 enforcement point" in str(exc.value)


def test_an_observation_step_without_an_inline_policy_is_a_compile_error():
    raw = flow()
    del raw["flow"][step_index(raw, "observe_type")]["policy"]
    with pytest.raises(FlowCompileError, match="policy INLINE"):
        compile_flow(raw)


# --- R7: the leashes --------------------------------------------------------


def test_keep_distribution_is_not_a_policy_key():
    raw = flow()
    raw["flow"][step_index(raw, "observe_type")]["policy"]["keep_distribution"] = True
    with pytest.raises(FlowCompileError) as exc:
        compile_flow(raw)
    assert "A10" in str(exc.value) and "INVARIANT" in str(exc.value)


def test_min_independent_sources_below_the_floor_is_a_compile_error():
    raw = flow()
    raw["flow"][step_index(raw, "re_observe")]["min_independent_sources"] = 1
    with pytest.raises(FlowCompileError) as exc:
        compile_flow(raw)
    assert "normative floor 2" in str(exc.value) and "A11" in str(exc.value)


def test_a_flow_may_raise_the_reinforcement_floor():
    raw = flow()
    raw["flow"][step_index(raw, "re_observe")]["min_independent_sources"] = 3
    assert compile_flow(raw).steps[step_index(raw, "re_observe")].leashes.min_independent_sources == 3


def test_the_retired_none_abstention_is_rejected_with_its_ruling():
    raw = flow()
    raw["flow"][step_index(raw, "observe_type")]["policy"]["abstention"] = ["NONE"]
    with pytest.raises(FlowCompileError) as exc:
        compile_flow(raw)
    assert "entityhood verdicts belong to ADMISSION" in str(exc.value)


def test_an_unknown_protection_rule_is_rejected():
    raw = flow()
    raw["flow"][step_index(raw, "observe_type")]["policy"]["protection"] = ["trust_me"]
    with pytest.raises(FlowCompileError, match="R6"):
        compile_flow(raw)


# --- R5: decorators ---------------------------------------------------------


def test_an_unknown_decorator_is_rejected():
    raw = flow()
    raw["decorators"]["vibe_check"] = {"decorates": "pipeline", "disposition": "wired"}
    with pytest.raises(FlowCompileError, match="unknown decorator"):
        compile_flow(raw)


def test_a_decorator_that_may_not_target_the_pipeline_is_rejected():
    raw = flow()
    raw["decorators"]["assertion_semantics"] = {
        "decorates": "pipeline",
        "disposition": "wired",
    }
    with pytest.raises(FlowCompileError, match="not legal for 'assertion_semantics'"):
        compile_flow(raw)


def test_a_decorator_target_that_resolves_to_nothing_is_rejected():
    raw = flow()
    raw["decorators"]["assertion_semantics"] = {
        "decorates": ["bind_relationships"],
        "disposition": {"excluded": "no demonstrated output effect"},
    }
    with pytest.raises(FlowCompileError, match="resolves to no step name and no tag"):
        compile_flow(raw)


def test_an_excluded_decorator_must_carry_a_reason():
    raw = flow()
    raw["decorators"]["provenance_stamping"]["disposition"] = {"excluded": "  "}
    with pytest.raises(FlowCompileError, match="must carry a REASON"):
        compile_flow(raw)


def test_a_bare_toggle_disposition_is_rejected():
    raw = flow()
    raw["decorators"]["provenance_stamping"]["disposition"] = True
    with pytest.raises(FlowCompileError, match="disposition must be"):
        compile_flow(raw)


# --- prompts and the placeholder contract ----------------------------------


def agentic(**prompt_overrides):
    raw = flow(scoring_scope=None)
    raw["flow"] = [
        {"step": "preprocess_layout"},
        {"step": "chunk_text", "max_chars": 12000, "overlap": 400},
        {"step": "agentic_extract", "template": "full_shot"},
        {"step": "enforce_schema"},
        {"step": "admit", "graduation": {"min_rel_support": 1}},
        {"step": "suppressed_entity_registry"},
    ]
    template = {"region": "extraction", "value": "Extract. {domain_schema}"}
    template.update(prompt_overrides)
    raw["prompts"] = {"full_shot": template}
    return with_starting_knobs(raw)


def test_an_undeclared_placeholder_fails_compile():
    with pytest.raises(FlowCompileError, match="undeclared placeholder"):
        compile_flow(agentic(value="Extract using {secret_sauce}."))


def test_an_extraction_template_may_not_use_an_evaluation_slot():
    with pytest.raises(FlowCompileError) as exc:
        compile_flow(agentic(value="Extract. Apply {rubric}."))
    assert "asymmetric rule" in str(exc.value)


def test_an_extraction_template_may_use_a_shared_slot():
    compile_flow(agentic(value="Extract for {domain_name}. {predicate_roster}"))


def test_json_braces_in_a_prompt_are_not_placeholders():
    """'Counting those would manufacture contract gaps.'"""
    compile_flow(agentic(value='Return {"a": 1} shaped output for {domain_schema}.'))


def test_a_step_naming_an_undeclared_template_fails_compile():
    raw = agentic()
    raw["flow"][2]["template"] = "no_such_template"
    with pytest.raises(FlowCompileError, match="not declared in prompts"):
        compile_flow(raw)


def test_prompts_without_an_agentic_step_are_rejected():
    raw = flow()
    raw["prompts"] = {"full_shot": {"region": "extraction", "value": "Extract."}}
    with pytest.raises(FlowCompileError, match="AGENTIC PIPELINES ONLY"):
        compile_flow(raw)


def test_a_declared_but_unrendered_template_is_rejected():
    raw = agentic()
    raw["prompts"]["orphan"] = {"region": "extraction", "value": "Nobody renders me."}
    with pytest.raises(FlowCompileError, match="no agentic_extract step"):
        compile_flow(raw)


# --- file shape -------------------------------------------------------------


def test_an_unknown_top_level_section_is_rejected():
    raw = flow()
    raw["tuning"] = {"aggressiveness": 11}
    with pytest.raises(FlowCompileError, match="unknown top-level keys"):
        compile_flow(raw)


def test_a_flow_whose_step_reads_scoring_scope_must_declare_it():
    raw = flow(scoring_scope=None)
    with pytest.raises(FlowCompileError, match="reads the flow-level field 'scoring_scope'"):
        compile_flow(raw)


def test_a_pack_dependency_without_a_version_is_rejected():
    raw = flow(dependencies={"linguistic_pack": "linguistic/en"})
    with pytest.raises(FlowCompileError, match="uri@version"):
        compile_flow(raw)
