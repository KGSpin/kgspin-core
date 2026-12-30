"""Compile a v6.3 pipeline file against the engine capability registry.

    "THE ORDERED LIST IS THE FILE. ... Order is contract; a step not declared
    does not run. ... No stage-kind taxonomy; validity derives from each
    capability's registry contract."
        -- the v6.3 pipeline-file schema

Everything this module rejects, it rejects with the rule that rejected it.  A
compile error that only says "invalid" sends the reader to the schema; one that
quotes the rule sends them to the reason for it.

What is checked, and under which authority:

  * top-level shape                 pipeline schema (closed key set)
  * step names                      R1 (closed capability table)
  * knob names / types / enums      R2 ("a typo'd knob fails compile")
  * ORDERING VALIDITY               R1 ("derives ONLY from these contracts")
  * policy on a non-observation step R3 (the M3 enforcement point)
  * the three leashes               R7
  * decorator names + targets       R5
  * placeholders + region rule      MODEL s5 / placeholder-contract-v1
  * pack refs are grammatical       A3 (RESOLUTION is A13's compile-time job,
                                    and needs the artifact set -- see
                                    resolve_refs())

WARNINGS vs ERRORS.  A warning is for a file that is internally valid but
carries an unstamped field the code round is supposed to fill (``engine_release:
<set-at-code-round>``).  Everything else is an error.  There is no "lenient
mode": a flag that turns errors off is how a compile gate stops being one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import yaml

from kgspin_core.capabilities import (
    CAPABILITIES,
    DECORATORS,
    FLOW_INPUT_KINDS,
    PIPELINE_TARGET,
    UNIVERSAL_ENTRY_KEYS,
    Capability,
    ContractKind,
    ContractViolation,
    Graduation,
    KnobType,
    ObservationPolicy,
    ReEntryLeashes,
    validate_graduation,
    validate_observation_policy,
    validate_re_entry,
)
from kgspin_core.capabilities.decorators import (
    DISPOSITION_EXCLUDED,
    DISPOSITION_WIRED,
)
from kgspin_core.capabilities.vocabularies import (
    SCORING_SCOPES,
    THRESHOLD_NAMES,
)
from kgspin_core.flow import placeholders as ph
from kgspin_core.capabilities.evidence_families import ONE_MODEL_DETECTORS, PACKAGED_DETECTORS
from kgspin_core.capabilities.model_ref import ModelRefRefused, parse_archives, parse_model_ref, step_models
from kgspin_core.capabilities.uri import UriError, parse_uri

__all__ = [
    "CompiledFlow",
    "CompiledStep",
    "CompiledDecorator",
    "CompiledTemplate",
    "FlowCompileError",
    "compile_flow",
    "compile_flow_file",
]


class FlowCompileError(ValueError):
    """A pipeline file that the registry rejects."""


#: The sentinel the eight ratified flows carry in ``engine_release``.  The code
#: round is what fills it; until it is filled the flow is not pinned to a
#: release, which is a real gap and is reported as a warning rather than
#: silently normalised away.
UNSTAMPED_ENGINE_RELEASE = "<set-at-code-round>"

_TOP_LEVEL_KEYS = frozenset(
    {
        "identity",
        "dependencies",
        "scoring_scope",
        "flow",
        "decorators",
        "prompts",
        "thresholds",
    }
)

_IDENTITY_REQUIRED = (
    "name",
    "display_name",
    "description",
    "version",
    "pipeline_schema_version",
    "engine_release",
)


# ---------------------------------------------------------------------------
# Compiled shapes
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CompiledStep:
    index: int
    capability: Capability
    tags: Tuple[str, ...]
    knobs: Mapping[str, Any]
    policy: Optional[ObservationPolicy] = None
    leashes: Optional[ReEntryLeashes] = None
    graduation: Optional[Graduation] = None
    #: The step's ``policy:`` block for a NON-observation capability, flattened
    #: onto the registry's dotted policy names (F3 / F4 / F8). Empty when the
    #: file declared none — and an empty block must leave the engine byte-
    #: identical, which is why nothing here is filled in from a default.
    step_policy: Mapping[str, Any] = field(default_factory=dict)
    #: Knob names the FILE wrote, as distinct from registry defaults the compiler
    #: filled in. The schema's threshold rule ("every *_floor/*_threshold in any
    #: step names its parent") binds what the author CHOSE; a documented default
    #: nobody wrote is not a choice (Phase B, 2026-09-01).
    declared_knobs: Tuple[str, ...] = ()

    @property
    def name(self) -> str:
        return self.capability.name

    @property
    def detectors(self) -> Tuple[str, ...]:
        """The detectors this step runs: the families it names models for, in the file's order."""
        return tuple((self.knobs.get("models") or {}))

    @property
    def label(self) -> str:
        """How this step is named in an error: position disambiguates repeats."""
        return f"flow[{self.index}] {self.capability.name}"


@dataclass(frozen=True)
class CompiledDecorator:
    name: str
    targets: Tuple[str, ...]
    disposition: str
    excluded_reason: str
    priority: Optional[int]

    @property
    def wired(self) -> bool:
        return self.disposition == DISPOSITION_WIRED


@dataclass(frozen=True)
class CompiledTemplate:
    name: str
    region: str
    value: str
    used_placeholders: Tuple[str, ...]


@dataclass(frozen=True)
class CompiledFlow:
    name: str
    identity: Mapping[str, Any]
    dependencies: Mapping[str, Any]
    scoring_scope: Optional[str]
    steps: Tuple[CompiledStep, ...]
    decorators: Mapping[str, CompiledDecorator]
    prompts: Mapping[str, CompiledTemplate]
    threshold_hierarchy: Tuple[str, ...]
    warnings: Tuple[str, ...] = ()
    source: Optional[Path] = None

    def tags(self) -> Tuple[str, ...]:
        seen: dict = {}
        for step in self.steps:
            for tag in step.tags:
                seen.setdefault(tag, None)
        return tuple(seen)

    def steps_for_target(self, target: str) -> Tuple[CompiledStep, ...]:
        """Resolve a decorator target (step name OR tag) to concrete steps."""
        return tuple(
            s for s in self.steps if s.name == target or target in s.tags
        )

    def pack_refs(self) -> Tuple[str, ...]:
        """A3 URIs this flow will need resolved against the artifact set (A13)."""
        refs: List[str] = []
        for step in self.steps:
            for knob_name, spec in step.capability.knobs.items():
                if spec.type is not KnobType.LIST_OF_URI:
                    continue
                value = step.knobs.get(knob_name)
                refs.extend(value or ())
        seen: dict = {}
        for ref in refs:
            seen.setdefault(ref, None)
        return tuple(seen)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------


def compile_flow_file(path: Path | str) -> CompiledFlow:
    path = Path(path)
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise FlowCompileError(f"{path}: not parseable YAML: {exc}") from exc
    return compile_flow(raw, source=path)


def compile_flow(raw: Any, *, source: Optional[Path] = None) -> CompiledFlow:
    where = str(source) if source else "<flow>"
    if not isinstance(raw, Mapping):
        raise FlowCompileError(f"{where}: a pipeline file is a mapping")

    unknown = sorted(set(raw) - _TOP_LEVEL_KEYS)
    if unknown:
        raise FlowCompileError(
            f"{where}: unknown top-level keys {unknown}.  A pipeline file is "
            f"CONFIG THE ENGINE EXECUTES -- 'nothing the engine doesn't read "
            f"(identity excepted)'.  Declared sections: {sorted(_TOP_LEVEL_KEYS)}"
        )

    warnings: List[str] = []
    identity = _compile_identity(raw.get("identity"), where, warnings)
    name = identity["name"]
    where = f"{name}"

    dependencies = _compile_dependencies(raw.get("dependencies"), where)
    scoring_scope = _compile_scoring_scope(raw.get("scoring_scope"), where)
    prompts = _compile_prompts(raw.get("prompts"), where,
                               experiment=ph.is_experiment_flow_path(source))
    threshold_hierarchy = _compile_thresholds(raw.get("thresholds"), where)

    _check_experiment_toggles(raw.get("flow"), where, experiment=ph.is_experiment_flow_path(source))
    steps = _compile_steps(raw.get("flow"), where, prompts)
    _check_ordering(steps, where)
    _check_selection_source(steps, where)
    _check_flow_fields(steps, scoring_scope, raw, where)
    _check_prompts_are_agentic_only(steps, prompts, where)
    _check_threshold_parents(steps, threshold_hierarchy, where)
    _check_refs_are_grammatical(steps, where)
    _check_local_models(steps, dependencies, where)

    flow = CompiledFlow(
        name=name,
        identity=identity,
        dependencies=dependencies,
        scoring_scope=scoring_scope,
        steps=steps,
        decorators={},
        prompts=prompts,
        threshold_hierarchy=threshold_hierarchy,
        warnings=tuple(warnings),
        source=source,
    )
    decorators = _compile_decorators(raw.get("decorators"), flow, where)
    return CompiledFlow(
        name=flow.name,
        identity=flow.identity,
        dependencies=flow.dependencies,
        scoring_scope=flow.scoring_scope,
        steps=flow.steps,
        decorators=decorators,
        prompts=flow.prompts,
        threshold_hierarchy=flow.threshold_hierarchy,
        warnings=flow.warnings,
        source=flow.source,
    )


# ---------------------------------------------------------------------------
# Sections
# ---------------------------------------------------------------------------


def _compile_identity(
    identity: Any, where: str, warnings: List[str]
) -> Mapping[str, Any]:
    if not isinstance(identity, Mapping):
        raise FlowCompileError(f"{where}: identity: is required and is a mapping")
    missing = [k for k in _IDENTITY_REQUIRED if k not in identity]
    if missing:
        raise FlowCompileError(f"{where}: identity is missing {missing}")
    for key in _IDENTITY_REQUIRED:
        if not isinstance(identity[key], str) or not identity[key]:
            raise FlowCompileError(f"{where}: identity.{key} must be a non-empty string")
    if identity["engine_release"] == UNSTAMPED_ENGINE_RELEASE:
        warnings.append(
            f"identity.engine_release is the unstamped sentinel "
            f"{UNSTAMPED_ENGINE_RELEASE!r}.  The schema calls this field the "
            f"'contract immutability anchor'; until a release stamps it, this "
            f"flow is not pinned to any engine version."
        )
    return dict(identity)


#: What a run needs that no single step owns: the pinned linguistic pack; ``syntax_model``, the parser every step
#: shares; ``model_archives``, the address and sha256 of each model above or below that is installed as a package.
_DEPENDENCIES = ("linguistic_pack", "syntax_model", "model_archives")


def _compile_dependencies(dependencies: Any, where: str) -> Mapping[str, Any]:
    if dependencies is None:
        return {}
    if not isinstance(dependencies, Mapping):
        raise FlowCompileError(f"{where}: dependencies: must be a mapping")
    unknown = sorted(set(dependencies) - set(_DEPENDENCIES))
    if unknown:
        raise FlowCompileError(
            f"{where}: unknown dependencies keys {unknown}; the schema declares "
            f"{list(_DEPENDENCIES)}"
        )
    pack = dependencies.get("linguistic_pack")
    if pack is not None and (not isinstance(pack, str) or "@" not in pack):
        raise FlowCompileError(
            f"{where}: dependencies.linguistic_pack must be uri@version "
            f"(e.g. linguistic/en@6), got {pack!r}.  A pack dependency without "
            f"a version cannot be pinned, and 'dependents pin a pack VERSION' "
            f"is what stops a pack release from silently moving a compiled bundle."
        )
    try:
        if "syntax_model" in dependencies:
            parse_model_ref(dependencies["syntax_model"])
    except ModelRefRefused as exc:
        raise FlowCompileError(f"{where}: dependencies.syntax_model: {exc}") from None
    try:
        parse_archives(dependencies.get("model_archives"))
    except ModelRefRefused as exc:
        raise FlowCompileError(f"{where}: dependencies.model_archives: {exc}") from None
    return dict(dependencies)


def _compile_scoring_scope(value: Any, where: str) -> Optional[str]:
    if value is None:
        return None
    if value not in SCORING_SCOPES:
        raise FlowCompileError(
            f"{where}: scoring_scope {value!r} is not in {list(SCORING_SCOPES)}"
        )
    return value


def _compile_thresholds(thresholds: Any, where: str) -> Tuple[str, ...]:
    if thresholds is None:
        return ()
    if not isinstance(thresholds, Mapping):
        raise FlowCompileError(f"{where}: thresholds: must be a mapping")
    unknown = sorted(set(thresholds) - {"threshold_hierarchy"})
    if unknown:
        raise FlowCompileError(f"{where}: unknown thresholds keys {unknown}")
    chain = thresholds.get("threshold_hierarchy", [])
    if not isinstance(chain, Sequence) or isinstance(chain, str):
        raise FlowCompileError(f"{where}: thresholds.threshold_hierarchy must be a list")
    for item in chain:
        if item not in THRESHOLD_NAMES:
            raise FlowCompileError(
                f"{where}: threshold name {item!r} is not in the registry roster "
                f"{list(THRESHOLD_NAMES)} (R6)"
            )
    return tuple(chain)


def _check_experiment_toggles(flow: Any, where: str, *, experiment: bool) -> None:
    """An experiment-only toggle (``gold_examples``) may be
    switched ON only in a flow file under ``flows/experiments/``. Checked on the step's own
    toggles and on every consensus shot group's."""
    if experiment or not isinstance(flow, list):
        return
    from kgspin_core.prompting.slots import EXPERIMENT_ONLY_TOGGLES
    for i, entry in enumerate(flow):
        if not isinstance(entry, Mapping):
            continue
        sets = [("toggles", entry.get("toggles"))]
        for gi, group in enumerate((entry.get("consensus") or {}).get("shot_groups") or ()
                                   if isinstance(entry.get("consensus"), Mapping) else ()):
            if isinstance(group, Mapping):
                sets.append((f"consensus.shot_groups[{gi}].toggles", group.get("toggles")))
        for label, toggles in sets:
            if not isinstance(toggles, Mapping):
                continue
            on = sorted(t for t in EXPERIMENT_ONLY_TOGGLES if toggles.get(t))
            if on:
                raise FlowCompileError(
                    f"{where}: flow[{i}] ({entry.get('step')}) {label}: {on} is admitted only in a flow "
                    f"file under a '{'/'.join(ph.EXPERIMENT_FLOW_DIR)}/' directory (F4, the asymmetric "
                    f"rule). A production flow may not carry gold-derived "
                    f"content in an extraction prompt.")


def _check_selection_source(steps: Sequence[Any], where: str) -> None:
    """A pass that reads
    ``toggles.chunk_source: selection`` shows only what a ``select_prose`` step kept, so a
    ``select_prose`` step must come BEFORE it. Without one (or with it after) the pass could only
    refuse at run time; the compiler refuses instead. Checked on the step's own toggles and on every
    consensus shot group's."""
    for i, step in enumerate(steps):
        knobs = getattr(step, "knobs", None) or {}
        sets = [knobs.get("toggles")]
        consensus = knobs.get("consensus")
        if isinstance(consensus, Mapping):
            sets += [g.get("toggles") for g in consensus.get("shot_groups") or () if isinstance(g, Mapping)]
        if not any(isinstance(t, Mapping) and t.get("chunk_source") == "selection" for t in sets):
            continue
        if not any(s.capability.name == "select_prose" for s in steps[:i]):
            later = any(s.capability.name == "select_prose" for s in steps[i + 1:])
            raise FlowCompileError(
                f"{where}: flow step {i} ({step.capability.name}) reads toggles.chunk_source: selection but "
                + ("its select_prose step comes AFTER it" if later else "the flow has no select_prose step")
                + "; a select_prose step must come before it")


def _compile_prompts(prompts: Any, where: str, *, experiment: bool = False) -> Mapping[str, CompiledTemplate]:
    if prompts is None:
        return {}
    if not isinstance(prompts, Mapping):
        raise FlowCompileError(f"{where}: prompts: must be a mapping")
    compiled: Dict[str, CompiledTemplate] = {}
    for tname, block in prompts.items():
        at = f"{where}: prompts.{tname}"
        if not isinstance(block, Mapping):
            raise FlowCompileError(f"{at}: must be a mapping")
        unknown = sorted(set(block) - {"region", "value"})
        if unknown:
            raise FlowCompileError(f"{at}: unknown keys {unknown}")
        region = block.get("region")
        if region not in ph.REGIONS:
            raise FlowCompileError(
                f"{at}: region {region!r} must be one of {list(ph.REGIONS)}.  "
                f"Membership is DECLARED, never derived by construction on one "
                f"side and declared on the other."
            )
        value = block.get("value")
        if not isinstance(value, str) or not value:
            raise FlowCompileError(f"{at}: value must be a non-empty string")

        used = ph.extract_placeholders(value)
        visible = ph.regions_visible_to(region)
        for slot in used:
            if slot not in ph.PLACEHOLDERS:
                raise FlowCompileError(
                    f"{at}: undeclared placeholder {{{slot}}}.  The placeholder "
                    f"vocabulary is declared once and validated -- an undeclared "
                    f"placeholder is a compile failure (MODEL s5)."
                )
            membership = ph.region_of(slot)
            if membership not in visible:
                raise FlowCompileError(
                    f"{at}: placeholder {{{slot}}} belongs to the {membership!r} "
                    f"region; a {region!r} template may use "
                    f"{sorted(visible)} only (F4, the asymmetric rule)."
                )
            if slot in ph.EXPERIMENT_ONLY_SLOTS and not experiment:
                raise FlowCompileError(
                    f"{at}: placeholder {{{slot}}} is admitted only in a flow file under a "
                    f"'{'/'.join(ph.EXPERIMENT_FLOW_DIR)}/' directory (F4, the asymmetric rule). "
                    f"A production flow may not carry "
                    f"gold-derived or prior-extraction content in an extraction prompt."
                )
        compiled[tname] = CompiledTemplate(
            name=tname, region=region, value=value, used_placeholders=used
        )
    return compiled


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------


#: Step ids that were renamed. An old id is REFUSED at compile, naming the new one (no alias, no fallback).
RENAMED_STEPS: Mapping[str, str] = {"enrich_glirel": "enrich_relation_model"}


def _compile_steps(
    flow: Any, where: str, prompts: Mapping[str, CompiledTemplate]
) -> Tuple[CompiledStep, ...]:
    if not isinstance(flow, Sequence) or isinstance(flow, str) or not flow:
        raise FlowCompileError(
            f"{where}: flow: must be a non-empty ordered list -- 'THE ORDERED "
            f"LIST IS THE FILE'"
        )

    seen_counts: Dict[str, int] = {}
    steps: List[CompiledStep] = []
    for index, entry in enumerate(flow):
        if not isinstance(entry, Mapping):
            raise FlowCompileError(f"{where}: flow[{index}] must be a mapping")
        step_name = entry.get("step")
        if not isinstance(step_name, str) or not step_name:
            raise FlowCompileError(f"{where}: flow[{index}] has no step:")
        if step_name in RENAMED_STEPS:
            raise FlowCompileError(
                f"{where}: flow[{index}] names {step_name!r}, which was renamed to "
                f"{RENAMED_STEPS[step_name]!r}. There is no alias: "
                f"write `step: {RENAMED_STEPS[step_name]}`."
            )
        if step_name not in CAPABILITIES:
            raise FlowCompileError(
                f"{where}: flow[{index}] names unknown capability {step_name!r}. "
                f"The registry table is CLOSED (R1); declared capabilities are "
                f"{sorted(CAPABILITIES)}"
            )
        capability = CAPABILITIES[step_name]
        at = f"{where}: flow[{index}] {step_name}"

        seen_counts[step_name] = seen_counts.get(step_name, 0) + 1
        if seen_counts[step_name] > 1 and not capability.repeatable:
            raise FlowCompileError(
                f"{at}: capability {step_name!r} appears {seen_counts[step_name]} "
                f"times but is not declared repeatable (R1).  Two runs of a "
                f"non-repeatable step would emit the same kind twice with no "
                f"rule for which one downstream consumes."
            )

        tags = _compile_tags(entry.get("tags"), at)

        # Contract blocks are validated BEFORE the knob table, so that a
        # ``policy:`` on the wrong capability gets the M3 rule as its error
        # rather than a generic "unknown knob".
        policy = leashes = graduation = None
        step_policy: Mapping[str, Any] = {}
        if "policy" in entry:
            if capability.implements(ContractKind.OBSERVATION):
                policy = _wrap(validate_observation_policy, entry["policy"], where=at)
            elif capability.takes_step_policy:
                # R3's SECOND shape (SPEC-feature-parity-v632 §A rule 3). A
                # capability that DECLARES a policy table takes the block and
                # has every entry checked against that table; one that declares
                # none still gets the M3 refusal below, so the enforcement
                # point is unchanged for every capability that had it.
                step_policy = _compile_step_policy(entry["policy"], capability, at)
            else:
                raise FlowCompileError(
                    f"{at}: a policy: block on a step whose capability does not "
                    f"implement the OBSERVATION contract and declares no policy "
                    f"table is a compile error (R3 -- the M3 enforcement point). "
                    f"Observation capabilities: "
                    f"{sorted(n for n, c in CAPABILITIES.items() if c.implements(ContractKind.OBSERVATION))}; "
                    f"capabilities declaring a step policy table: "
                    f"{sorted(n for n, c in CAPABILITIES.items() if c.takes_step_policy)}"
                )
        if capability.implements(ContractKind.OBSERVATION) and "policy" not in entry:
            raise FlowCompileError(
                f"{at}: an observation step must carry its policy INLINE "
                f"(no presets)."
            )

        if capability.implements(ContractKind.RE_ENTRY):
            leashes = _wrap(validate_re_entry, entry, where=at)
        if capability.implements(ContractKind.ADMISSION):
            graduation = _wrap(validate_graduation, entry.get("graduation"), where=at)

        knobs = _compile_knobs(entry, capability, at)
        declared_knobs = tuple(k for k in entry if k in capability.knobs)

        if step_name == "agentic_extract":
            template = entry.get("template")
            if template in prompts:
                # The TRANSITION WINDOW: inline text is still accepted; the pass
                # ledgers that it ran one.
                if prompts[template].region != ph.EXTRACTION:
                    raise FlowCompileError(
                        f"{at}: template {template!r} declares region "
                        f"{prompts[template].region!r}; a pipeline extraction step "
                        f"drives an EXTRACTION template."
                    )
                if "task" in entry or "toggles" in entry or "profile" in entry:
                    from kgspin_core.prompting.templates import TRANSITION_TEMPLATE
                    _check_template_ref(TRANSITION_TEMPLATE, entry, at, prompts)
            else:
                _check_template_ref(template, entry, at, prompts)

        if step_name == "agentic_consensus":
            _check_consensus(entry, at, prompts)

        steps.append(
            CompiledStep(
                index=index,
                capability=capability,
                tags=tags,
                knobs=knobs,
                policy=policy,
                leashes=leashes,
                graduation=graduation,
                step_policy=step_policy,
                declared_knobs=declared_knobs,
            )
        )
    return tuple(steps)


def _compile_tags(tags: Any, at: str) -> Tuple[str, ...]:
    if tags is None:
        return ()
    if isinstance(tags, str) or not isinstance(tags, Sequence):
        raise FlowCompileError(f"{at}: tags: must be a list of strings")
    for tag in tags:
        if not isinstance(tag, str) or not tag:
            raise FlowCompileError(f"{at}: tags entries must be non-empty strings")
    if len(set(tags)) != len(tags):
        raise FlowCompileError(f"{at}: duplicate tags {list(tags)}")
    return tuple(tags)


#: Keys a CONTRACT validator owns.  They still appear in the capability's knob
#: table -- R2 asks the registry to document every knob, and the leashes are
#: knobs -- but their VALUES are checked by the contract validator, so
#: ``_compile_knobs`` records them without re-checking.  Re-checking would mean
#: two places could disagree about, say, the A11 floor.
_CONTRACT_VALIDATED_KEYS = frozenset(
    {"policy", "passes", "monotone", "retraction", "min_independent_sources",
     "graduation"}
)


def _compile_knobs(
    entry: Mapping[str, Any], capability: Capability, at: str
) -> Mapping[str, Any]:
    knobs: Dict[str, Any] = {}
    for key, value in entry.items():
        if key in UNIVERSAL_ENTRY_KEYS:
            continue
        if key == "policy" and capability.takes_step_policy:
            # Validated by `_compile_step_policy` against the capability's
            # POLICY table, which is a different table from its knobs. Falling
            # through would report "unknown knob 'policy'" on a block the
            # registry does explicitly declare — the observation capabilities
            # avoid this only because they happen to declare `policy` as a
            # BLOCK knob as well.
            continue
        spec = capability.knob(key)
        if spec is None:
            raise FlowCompileError(
                f"{at}: unknown knob {key!r}.  {capability.name} declares "
                f"{sorted(capability.knobs) or '[]'} (R2 -- a typo'd knob fails "
                f"compile)."
            )
        if key in _CONTRACT_VALIDATED_KEYS or spec.type is KnobType.BLOCK:
            knobs[key] = value
            continue
        knobs[key] = _check_knob_value(spec, value, at)

    for spec in capability.knobs.values():
        if spec.name not in knobs and (spec.required or spec.required_with in knobs):
            raise FlowCompileError(
                f"{at}: required knob {spec.name!r} is not declared.  "
                f"{spec.description}"
            )
    return knobs


def _flatten_policy(block: Mapping[str, Any], prefix: str = "") -> Dict[str, Any]:
    """``{promotion: {top_k: 5}}`` -> ``{"promotion.top_k": 5}``.

    The FILE writes the nesting a human reads; the REGISTRY declares the dotted
    name; this is the one place the two meet. Flattening at compile rather than
    at read is deliberate: a handler that walked the nesting itself would have
    to decide what a missing intermediate level means, and "the author wrote
    ``promotion:`` but not ``promotion.top_k``" would then be indistinguishable
    from "the author wrote neither" at the only site that could tell.
    """
    out: Dict[str, Any] = {}
    for key, value in block.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            out.update(_flatten_policy(value, prefix=f"{name}."))
        else:
            out[name] = value
    return out


def _compile_step_policy(
    block: Any, capability: Capability, at: str
) -> Mapping[str, Any]:
    """Validate a NON-observation step's ``policy:`` against its policy table.

    Same rule as R2's for knobs, and for the same reason: a typo'd policy key
    must FAIL rather than leave a cap unset. An unset cap is invisible — the
    step simply does not cut anything — so a silent typo here is exactly the
    "declared but never acts" family this sprint exists to close.
    """
    if not isinstance(block, Mapping):
        raise FlowCompileError(
            f"{at}: policy: must be a mapping of the capability's declared "
            f"policy entries ({sorted(capability.policy)})"
        )
    flat = _flatten_policy(block)
    out: Dict[str, Any] = {}
    for key, value in flat.items():
        spec = capability.policy_spec(key)
        if spec is None:
            raise FlowCompileError(
                f"{at}: unknown policy entry {key!r}. {capability.name} "
                f"declares {sorted(capability.policy) or '[]'}. A typo'd policy "
                f"key cannot be tolerated: an unset cap does not cut, so the "
                f"typo would read as a step that ran and found nothing to do."
            )
        out[key] = _check_knob_value(spec, value, at)
    for spec in capability.policy.values():
        if spec.required and spec.name not in out:
            raise FlowCompileError(
                f"{at}: required policy entry {spec.name!r} is not declared. "
                f"{spec.description}"
            )
    # NO DEFAULT FILL, deliberately (AC-6 arm C): an entry the file did not
    # write stays absent, and the handler leaves the engine doing exactly what
    # it did before this sprint. Filling a default here would put the constant
    # back in the engine, which is what F8 removes.
    return out


def _check_knob_value(spec, value: Any, at: str) -> Any:
    kind = spec.type
    if kind is KnobType.INTEGER:
        if isinstance(value, bool) or not isinstance(value, int):
            raise FlowCompileError(f"{at}: knob {spec.name} must be an integer, got {value!r}")
    elif kind is KnobType.FLOAT:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise FlowCompileError(f"{at}: knob {spec.name} must be a number, got {value!r}")
    elif kind is KnobType.STRING:
        if not isinstance(value, str):
            raise FlowCompileError(f"{at}: knob {spec.name} must be a string, got {value!r}")
    elif kind is KnobType.BOOLEAN:
        if not isinstance(value, bool):
            raise FlowCompileError(f"{at}: knob {spec.name} must be a boolean, got {value!r}")
    elif kind is KnobType.ENUM:
        if value not in spec.members:
            raise FlowCompileError(
                f"{at}: knob {spec.name}: {value!r} is not in {list(spec.members)}"
            )
    elif kind is KnobType.LIST_OF_ENUM:
        if isinstance(value, str) or not isinstance(value, Sequence):
            raise FlowCompileError(f"{at}: knob {spec.name} must be a list")
        if not value:
            raise FlowCompileError(
                f"{at}: knob {spec.name} is empty.  Chosen values only -- an "
                f"empty list declares a choice that selects nothing."
            )
        for item in value:
            if item not in spec.members:
                raise FlowCompileError(
                    f"{at}: knob {spec.name}: {item!r} is not in {list(spec.members)}"
                )
        if len(set(value)) != len(value):
            raise FlowCompileError(f"{at}: knob {spec.name} has duplicate entries")
    elif kind in (KnobType.LIST_OF_STRING, KnobType.LIST_OF_URI):
        if isinstance(value, str) or not isinstance(value, Sequence):
            raise FlowCompileError(f"{at}: knob {spec.name} must be a list")
        for item in value:
            if not isinstance(item, str):
                raise FlowCompileError(f"{at}: knob {spec.name} entries must be strings")
    elif kind is KnobType.MAP:
        if not isinstance(value, Mapping):
            raise FlowCompileError(f"{at}: knob {spec.name} must be a mapping")
    elif kind is KnobType.MODEL:
        _check_model(value, f"{at}: knob {spec.name}")
    elif kind is KnobType.MODELS_BY_FAMILY:
        if not isinstance(value, Mapping) or not (value or spec.may_be_empty):
            raise FlowCompileError(f"{at}: knob {spec.name}: no model. It is a map from detector "
                                   f"({', '.join(spec.members)}) to a list of models, got {value!r}")
        for family, models in value.items():
            here = f"{at}: knob {spec.name}.{family}"
            if family not in spec.members:
                raise FlowCompileError(f"{here}: {family!r} is not in {list(spec.members)}")
            if not isinstance(models, (list, tuple)) or not models:
                raise FlowCompileError(f"{here}: no model; expected a list of name@revision, got {models!r}")
            for model in models:
                _check_model(model, here)
            if len(set(models)) != len(models):
                raise FlowCompileError(f"{here}: a model is named twice: {list(models)}")
            if family in ONE_MODEL_DETECTORS and len(models) > 1:
                raise FlowCompileError(f"{here}: names {len(models)} models, and this detector runs one per step")

    if spec.minimum is not None and isinstance(value, (int, float)) and not isinstance(value, bool):
        if value < spec.minimum:
            raise FlowCompileError(
                f"{at}: knob {spec.name}: {value} is below the declared minimum "
                f"{spec.minimum}"
            )
    if spec.maximum is not None and isinstance(value, (int, float)) and not isinstance(value, bool):
        if value > spec.maximum:
            raise FlowCompileError(
                f"{at}: knob {spec.name}: {value} is above the declared maximum "
                f"{spec.maximum}"
            )
    return value


def _check_model(value: Any, at: str) -> None:
    try:
        parse_model_ref(value)
    except ModelRefRefused as exc:
        raise FlowCompileError(f"{at}: {exc}") from None


def _wrap(validator, payload, *, where: str):
    try:
        return validator(payload, where=where)
    except ContractViolation as exc:
        raise FlowCompileError(str(exc)) from exc


# ---------------------------------------------------------------------------
# Cross-step checks
# ---------------------------------------------------------------------------


def _check_ordering(steps: Sequence[CompiledStep], where: str) -> None:
    """R1: ordering validity derives ONLY from the step contracts.

    A step is valid at its position iff every REQUIRED consumed kind is already
    on the wire -- supplied by the caller, or emitted by an earlier step --
    AND every ATTRIBUTE it requires has been written by an earlier step.

    Optional ports (min 0) constrain nothing, deliberately: an optional input is
    an input the step can do without, so it cannot make an order invalid.

    THE ATTRIBUTE HALF IS NOT OPTIONAL BOOKKEEPING. Under the registry amendment
    markers and verdicts hang on the entity_candidate instead of
    flowing as their own kinds. Without attribute-aware ordering, an observation
    placed before every evidence step would compile -- the candidate is on the
    wire, after all -- and the proof that evidence precedes observation would
    have quietly disappeared with the port that used to carry it.
    """
    available = set(FLOW_INPUT_KINDS)
    written: Dict[str, str] = {}
    for step in steps:
        for port in step.capability.consumes:
            if not port.required:
                continue
            if port.kind not in available:
                later = [
                    s.name
                    for s in steps
                    if s.index > step.index and port.kind in s.capability.emitted_kinds()
                ]
                hint = (
                    f"  {sorted(set(later))} emit it, but LATER in this flow."
                    if later
                    else "  No step in this flow emits it."
                )
                raise FlowCompileError(
                    f"{where}: {step.label} consumes {port.kind!r} "
                    f"({port.cardinality}) but nothing has produced it yet.{hint}  "
                    f"Ordering validity derives ONLY from the registry's step "
                    f"contracts (R1)."
                )
            for attribute in port.requires_attributes:
                if attribute in written:
                    continue
                later = [
                    s.name
                    for s in steps
                    if s.index > step.index and attribute in s.capability.mutates
                ]
                hint = (
                    f"  {sorted(set(later))} write it, but LATER in this flow."
                    if later
                    else "  No step in this flow writes it."
                )
                raise FlowCompileError(
                    f"{where}: {step.label} consumes {port.kind!r} requiring the "
                    f"attribute {attribute!r}, which no earlier step has "
                    f"written.{hint}  Markers and verdicts travel ON the "
                    f"candidate (registry amendment 2026-08-30), so ordering "
                    f"reads attributes as well as kinds."
                )
        for kind in step.capability.emitted_kinds():
            available.add(kind)
        for attribute in step.capability.mutates:
            written.setdefault(attribute, step.name)


def _check_flow_fields(
    steps: Sequence[CompiledStep],
    scoring_scope: Optional[str],
    raw: Mapping[str, Any],
    where: str,
) -> None:
    """A capability's declared flow-level reads must be present in the file.

    Chosen-values doctrine says absence means the engine's documented default,
    but ``scoring_scope`` has no documented default in the ratified set -- so a
    flow whose steps READ it must declare it, and a flow whose steps never read
    it is not forced to.  That is why the two agentic flows, which run no
    observation, legitimately omit the field.
    """
    present = {"scoring_scope": scoring_scope is not None}
    for step in steps:
        for field_name in step.capability.requires_flow_fields:
            if not present.get(field_name, field_name in raw):
                raise FlowCompileError(
                    f"{where}: {step.label} reads the flow-level field "
                    f"{field_name!r}, which this file does not declare."
                )


def _check_local_models(steps: Sequence[CompiledStep], dependencies: Mapping[str, Any], where: str) -> None:
    """The parser is named where a step may read the parse, and every packaged model has its archive."""
    reader = next((s for s in steps if s.capability.reads_syntax), None)
    if reader is not None and "syntax_model" not in dependencies:
        raise FlowCompileError(
            f"{where}: {reader.label}: no parser. This step reads the sentence parse and the flow names no "
            f"dependencies.syntax_model (name@version); the engine has none of its own.")
    packaged: Dict[str, str] = {}
    if "syntax_model" in dependencies:
        packaged[parse_model_ref(dependencies["syntax_model"]).ref] = "dependencies.syntax_model"
    for step in steps:
        for family, models in step_models(step).items():
            if family in PACKAGED_DETECTORS:
                for model in models:
                    packaged.setdefault(model.ref, f"{step.label}: models.{family}")
    archives = parse_archives(dependencies.get("model_archives"))
    for ref, at in packaged.items():
        if ref not in archives:
            raise FlowCompileError(f"{where}: {at} names {ref} and dependencies.model_archives has no entry for it: "
                                   f"write the url and sha256 of its archive there.")
    unused = sorted(set(archives) - set(packaged))
    if unused:
        raise FlowCompileError(f"{where}: dependencies.model_archives lists {unused}, which nothing in the flow names.")


def _check_template_ref(template: Any, entry: Mapping[str, Any], at: str,
                        prompts: Mapping[str, CompiledTemplate]) -> None:
    """A template referenced BY ID must exist in the shared template library,
    render the step's task in the extraction region, and the step's toggle
    overrides must be declared toggles of the right kind."""
    from kgspin_core.prompting import PromptRefused, load_template
    from kgspin_core.prompting.render import effective_toggles

    try:
        tpl = load_template(str(template))
    except PromptRefused as exc:
        raise FlowCompileError(
            f"{at}: template {template!r} is not declared in prompts: "
            f"(declared: {sorted(prompts)}) and is not a shared prompt template ({exc})"
        ) from None
    task = entry["task"]
    try:
        effective_toggles(tpl, task, entry.get("toggles") or {}, profile=entry.get("profile") or None)
    except PromptRefused as exc:
        raise FlowCompileError(f"{at}: {exc}") from None
    if tpl.tasks[task].region != ph.EXTRACTION:
        raise FlowCompileError(
            f"{at}: template {tpl.ref} renders task {task!r} in the "
            f"{tpl.tasks[task].region!r} region; a pipeline extraction step "
            f"drives an EXTRACTION template.")


def _check_consensus(entry: Mapping[str, Any], at: str,
                     prompts: Mapping[str, CompiledTemplate]) -> None:
    """The ``consensus:`` block: n >= 1, 1 <= k <= total shots, every
    model_slot a slot NAME (never a model id), every group's profile and toggles
    valid for the template, and the judge's task a grading task of the same
    template.  REFUSES by name.  Whether each slot is BOUND is a run-time
    question: the step refuses an unbound slot by name before any call."""
    from kgspin_core.flow.consensus import ConsensusError, parse_consensus
    from kgspin_core.prompting import PromptRefused, load_template
    from kgspin_core.prompting.templates import TRANSITION_TEMPLATE

    try:
        cfg = parse_consensus(entry.get("consensus"))
    except ConsensusError as exc:
        raise FlowCompileError(f"{at}: {exc}") from None
    template = entry.get("template")
    inline = template in prompts
    if inline and prompts[template].region != ph.EXTRACTION:
        raise FlowCompileError(f"{at}: template {template!r} declares region "
                               f"{prompts[template].region!r}; the shots drive an EXTRACTION template.")
    ref = TRANSITION_TEMPLATE if inline else template
    for gi, group in enumerate(cfg.groups):
        shaped = {"task": entry.get("task"), "toggles": dict(group.toggles),
                  "profile": group.profile}
        _check_template_ref(ref, shaped, f"{at} consensus.shot_groups[{gi}]", prompts)
    if cfg.judge.enabled:
        tpl = load_template(str(ref))
        if cfg.judge.task not in tpl.tasks or tpl.tasks[cfg.judge.task].output != "grading":
            raise FlowCompileError(
                f"{at}: consensus.judge.task {cfg.judge.task!r} is not a grading task of {tpl.ref} "
                f"(grading tasks: {sorted(t for t, s in tpl.tasks.items() if s.output == 'grading')}); "
                f"the judge renders the shared template, never a copied prompt")
        try:
            from kgspin_core.prompting.render import effective_toggles
            vocab = [v["token"] for v in effective_toggles(tpl, cfg.judge.task).get("verdict_vocabulary") or ()]
        except PromptRefused as exc:
            raise FlowCompileError(f"{at}: {exc}") from None
        unknown = [v for v in cfg.judge.keep_verdicts if v not in vocab]
        if unknown:
            raise FlowCompileError(f"{at}: consensus.judge.keep_verdicts {unknown} are not verdicts of "
                                   f"{tpl.ref} task {cfg.judge.task!r} ({vocab})")


def _check_prompts_are_agentic_only(
    steps: Sequence[CompiledStep],
    prompts: Mapping[str, CompiledTemplate],
    where: str,
) -> None:
    if not prompts:
        return
    if not any(s.name in ("agentic_extract", "agentic_consensus") for s in steps):
        raise FlowCompileError(
            f"{where}: prompts: is declared but no step consumes a template.  "
            f"The schema scopes this section to AGENTIC PIPELINES ONLY; a "
            f"template nothing renders is config the engine does not read."
        )
    unused = sorted(
        set(prompts) - {s.knobs.get("template") for s in steps if s.name in ("agentic_extract", "agentic_consensus")}
    )
    if unused:
        raise FlowCompileError(
            f"{where}: prompts {unused} are declared but no agentic_extract step "
            f"names them.  'Chosen values only' -- an unrendered template is a "
            f"prompt nobody can tell is dead."
        )


def _check_threshold_parents(
    steps: Sequence[CompiledStep], chain: Tuple[str, ...], where: str
) -> None:
    """Every step-level ``*_floor``/``*_threshold`` knob names a parent (schema).

    A flow writes every number its steps read, so a step that has one is named here.
    """
    for step in steps:
        for knob_name in step.declared_knobs:
            if knob_name.endswith("_floor") or knob_name.endswith("_threshold"):
                if knob_name not in chain:
                    raise FlowCompileError(
                        f"{where}: {step.label} declares {knob_name!r} but the "
                        f"file's threshold_hierarchy does not name it.  'Every "
                        f"*_floor/*_threshold in any step names its parent here.'"
                    )


def _check_refs_are_grammatical(steps: Sequence[CompiledStep], where: str) -> None:
    for step in steps:
        for knob_name, spec in step.capability.knobs.items():
            if spec.type is not KnobType.LIST_OF_URI:
                continue
            for ref in step.knobs.get(knob_name, ()) or ():
                try:
                    parse_uri(ref)
                except UriError as exc:
                    raise FlowCompileError(
                        f"{where}: {step.label} knob {knob_name}: {exc}"
                    ) from exc


def _compile_decorators(
    decorators: Any, flow: CompiledFlow, where: str
) -> Mapping[str, CompiledDecorator]:
    if decorators is None:
        return {}
    if not isinstance(decorators, Mapping):
        raise FlowCompileError(f"{where}: decorators: must be a mapping")

    compiled: Dict[str, CompiledDecorator] = {}
    for dname, block in decorators.items():
        at = f"{where}: decorators.{dname}"
        if dname not in DECORATORS:
            raise FlowCompileError(
                f"{at}: unknown decorator; the registry declares "
                f"{sorted(DECORATORS)} (R5)"
            )
        spec = DECORATORS[dname]
        if not isinstance(block, Mapping):
            raise FlowCompileError(f"{at}: must be a mapping")
        unknown = sorted(set(block) - {"decorates", "disposition", "priority"})
        if unknown:
            raise FlowCompileError(f"{at}: unknown keys {unknown}")

        if "decorates" not in block:
            raise FlowCompileError(
                f"{at}: decorates: is required.  'Every feature either occupies "
                f"a flow position or names its attachment point -- no bare "
                f"toggles.'"
            )
        targets = _decorator_targets(block["decorates"], at)
        for target in targets:
            if target == PIPELINE_TARGET:
                if not spec.pipeline_target_legal:
                    raise FlowCompileError(
                        f"{at}: decorates: pipeline is not legal for {dname!r} "
                        f"(R5).  {spec.summary}"
                    )
                continue
            if not flow.steps_for_target(target):
                raise FlowCompileError(
                    f"{at}: decorates: {target!r} resolves to no step name and "
                    f"no tag in this flow.  Declared tags: "
                    f"{list(flow.tags())}; steps: "
                    f"{sorted({s.name for s in flow.steps})}"
                )

        disposition, reason = _decorator_disposition(block.get("disposition"), at)
        priority = block.get("priority")
        if priority is not None and (isinstance(priority, bool) or not isinstance(priority, int)):
            raise FlowCompileError(f"{at}: priority must be an integer")

        compiled[dname] = CompiledDecorator(
            name=dname,
            targets=targets,
            disposition=disposition,
            excluded_reason=reason,
            priority=priority,
        )

    _check_priority_uniqueness(compiled, where)
    return compiled


def _decorator_targets(decorates: Any, at: str) -> Tuple[str, ...]:
    if isinstance(decorates, str):
        return (decorates,)
    if isinstance(decorates, Sequence):
        for item in decorates:
            if not isinstance(item, str) or not item:
                raise FlowCompileError(f"{at}: decorates entries must be non-empty strings")
        if not decorates:
            raise FlowCompileError(f"{at}: decorates: is an empty list")
        return tuple(decorates)
    raise FlowCompileError(
        f"{at}: decorates: must be a step name, a tag, a list of either, or "
        f"'pipeline'"
    )


def _decorator_disposition(disposition: Any, at: str) -> Tuple[str, str]:
    if disposition == DISPOSITION_WIRED:
        return DISPOSITION_WIRED, ""
    if isinstance(disposition, Mapping) and set(disposition) == {DISPOSITION_EXCLUDED}:
        reason = disposition[DISPOSITION_EXCLUDED]
        if not isinstance(reason, str) or not reason.strip():
            raise FlowCompileError(
                f"{at}: an excluded disposition must carry a REASON.  A bare "
                f"exclusion is the toggle the schema forbids."
            )
        return DISPOSITION_EXCLUDED, reason
    raise FlowCompileError(
        f"{at}: disposition must be 'wired' or {{excluded: <reason>}}, got "
        f"{disposition!r}"
    )


def _check_priority_uniqueness(
    decorators: Mapping[str, CompiledDecorator], where: str
) -> None:
    """Two WIRED decorators stacked on one target need distinct priorities.

    'priority: Ordering among stacked decorators on one target.'  Two wired
    decorators on one target with equal (or both-absent) priority have no
    declared order, and an undeclared order between two wrappers is a
    nondeterminism -- which the T2 determinism probe would catch later and more
    expensively.
    """
    by_target: Dict[str, List[CompiledDecorator]] = {}
    for decorator in decorators.values():
        if not decorator.wired:
            continue
        for target in decorator.targets:
            by_target.setdefault(target, []).append(decorator)
    for target, stacked in by_target.items():
        if len(stacked) < 2:
            continue
        priorities = [d.priority for d in stacked]
        if len(set(priorities)) != len(priorities):
            raise FlowCompileError(
                f"{where}: decorators {sorted(d.name for d in stacked)} are all "
                f"wired on {target!r} with ambiguous priorities {priorities}.  "
                f"Stacked decorators on one target need a declared order."
            )
