"""Agentic bindings on the v6.3 flow engine — ``agentic_extract`` and ``enforce_schema``.

The legacy agentic flash and analyst extractors are PORTED, not imported: their
prompt text lived in a config object, and the v6.3 contract is that prompt text
comes ONLY from the flow's ``prompts:`` block through the placeholder contract.
What this module keeps from the legacy path: one LLM call per
chunk, the analyst's carried entity map (the scratchpad the prior extraction
port carries — the model's own ``updated_entity_map`` when it returns one),
the lenient JSON parser, and ``enforce_schema`` as the vocabulary filter — the
ONLY guard (agentic is a black box). The model's type is ONE
settled claim from ``source_id=agentic``:
raw_score = the model's confidence when it gives one, else 1.0 marked
uncalibrated in the derivation; the candidate's verdict carries that claim
(reason ``agentic_claim``). No typing machinery runs beyond it — no pooling,
no dominance test, no calibration.

Provider and model (the agentic LLM is a RUNTIME decision, never a pipeline
property — models change too often): the RUN REQUEST names both (the
``llm_provider`` / ``llm_model`` services the caller passes; ``--provider`` /
``--model`` on the runner), and every other consensus slot is named by
``llm_model_slots`` (``--model-slot``). Nothing else supplies one: not the key
that happens to be set, not a machine setting, not this module, and never the
flow file (the compiler refuses a provider or model knob). A run that lacks
one is refused before its first step (:func:`llm_refusal`). What was asked for
and what the replies say answered are both recorded
(``provenance.models_ran``). An ``llm_backend`` service, when a caller hands
one in, is used as it is — that is how the recorded-response tests run with no
network — and must say which model it stands for.

Prompt layout (disclosed): after the flow's rendered template the
engine appends the chunk body and, on a carried pass, the entity map, under two
fixed headings. That scaffolding is layout, not instruction; the
placeholder-contract amendment adding ``{chunk_text}`` / ``{entity_map}``
extraction slots will hand the whole layout to the flow.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from kgspin_core.execution import _self_reference_case as _src_case
from kgspin_core.algebra import MarkerArray, TypedObject
from kgspin_core.capabilities.relationship_sources import SOURCE_AGENTIC_PROPOSAL
from kgspin_core.execution._agentic_helpers import (
    EVIDENCE_VALIDATED_MECHANISM, EVIDENCE_VALIDATION_KEY, WINDOW_CHUNK_OFFSETS, WINDOW_NUMBERED, cue_surfaces,
    evidence_window, relation_evidence_assertion, validate_agentic_relation, window_assertion,
)
from kgspin_core.execution._word_edges import search_whole
from kgspin_core.flow.compiler import CompiledStep
from kgspin_core.flow import _formations as _FM
from kgspin_core.flow import _rel_producers as _RP
from kgspin_core.flow import document_names as _document_names
from kgspin_core.flow import protagonist as _protagonist
from kgspin_core.flow.executor import Bindings, RunContext
from kgspin_core.flow.state import FlowState
from kgspin_core.provenance import models_ran as _models_ran

_log = logging.getLogger(__name__)

__all__ = ["AGENTIC_BINDINGS", "bind_agentic", "LLM_BACKEND", "LLM_PROVIDER", "LLM_MODEL", "LLM_UPSTREAM",
           "EXPERIMENT_SLOTS",
           "LLM_MODEL_SLOTS", "PRIMARY_SLOT", "resolve_backend", "resolve_slot", "upstream_pin",
           "resolve_self_reference", "ProviderUnbuildable", "ProviderCallsFailed", "LLM_STEPS", "llm_refusal", "provider_refusal"]


class ProviderUnbuildable(RuntimeError):
    """The requested LLM provider was chosen but its backend could not be built
    (a broken client package, a bad setting). The run is refused: an agentic
    step with no backend would emit nothing, and a run that made no LLM call
    must not finish as if it had found nothing."""


class ProviderCallsFailed(ProviderUnbuildable):
    """Every LLM call of an agentic pass failed (a wrong model id, no credits, rate limits, a dead endpoint, ...).
    The run is refused, as for an unbuildable provider: finishing would write an empty graph that reads as "the
    document has nothing in it"."""

#: Service key: a caller-supplied ModelBackend (tests, recorded responses).
LLM_BACKEND = "llm_backend"
#: Run-request services: the provider and model the CALLER
#: chose for this run. Both are required.
LLM_PROVIDER = "llm_provider"
LLM_MODEL = "llm_model"
#: The UPSTREAM the caller pins
#: an openrouter call to — OpenRouter's ``provider.order = [X]`` with
#: ``allow_fallbacks = false``. A run-time setting beside the model, never a
#: pipeline property. Absent = unpinned (today's behaviour), ledgered as not
#: reproducible.
LLM_UPSTREAM = "llm_upstream"
#: The caller's REASONING request for an
#: openrouter call, a run-time setting beside the model and upstream, never a pipeline property.
#: ``"off"`` sends OpenRouter's ``reasoning: {"enabled": false}``; absent = the provider's default.
#: Any other value is refused by name (the step is unbound, nothing is guessed).
LLM_REASONING = "llm_reasoning"
REASONING_VALUES = ("off",)
#: The run-time values of
#: the experiment-only slots (``placeholders.EXPERIMENT_ONLY_SLOTS``), as
#: ``{"firewall": {...}, "<slot>": "<rendered block>", ...}``. A template naming one renders it
#: only when ``firewall`` is a checked record with an empty ``overlap`` (example documents vs the
#: frame and the holdout, by canonical id); the record's sha256 and each value's sha256 are stamped.
EXPERIMENT_SLOTS = "experiment_slots"
#: Run-time bindings of NAMED model slots (a consensus flow's ``model_slot``):
#: ``{slot: {"provider", "model", "upstream"}}`` or ``{slot: <backend>}``. The
#: slot ``primary`` is the run request above; every other slot must be bound
#: here or the run is refused by name.
LLM_MODEL_SLOTS = "llm_model_slots"
PRIMARY_SLOT = "primary"
#: The environment names each provider's key may be under. Which key is set never chooses the provider.
PROVIDER_KEYS: Dict[str, Tuple[str, ...]] = {
    "openrouter": ("OPENROUTER_API_KEY",),
    "gemini": ("GEMINI_API_KEY", "GOOGLE_GENAI_API_KEY"),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
}
#: The flow steps that call an LLM: a flow holding one needs a provider before it runs.
LLM_STEPS = frozenset({"agentic_extract", "agentic_consensus", "agentic_correct"})
#: Each agentic provider's client package and the kgspin-core extra that installs it.
PROVIDER_SDK: Dict[str, Tuple[str, str]] = {
    "openrouter": ("openai", "openai"),
    "gemini": ("google.genai", "gemini"),
    "anthropic": ("anthropic", "anthropic"),
}
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
#: Per-call latency bound for the OpenAI-compatible provider, env-scoped so a
#: run can declare it without a flow change (model A/B: 180 s
#: with one retry; a provider slower than that on a two-thousand-character
#: passage is itself a finding). Unset = the SDK defaults (600 s, 2 retries).
ENV_TIMEOUT_S = "KGSPIN_AGENTIC_TIMEOUT_S"
ENV_MAX_RETRIES = "KGSPIN_AGENTIC_MAX_RETRIES"


def _latency_bounds() -> Tuple[Optional[float], Optional[int]]:
    t = os.getenv(ENV_TIMEOUT_S); r = os.getenv(ENV_MAX_RETRIES)
    return (float(t) if t else None), (int(r) if r else None)


def _sb():
    # the spine helpers, imported lazily: spine_bindings imports this module
    from kgspin_core.flow import spine_bindings as sb
    return sb


# ---------------------------------------------------------------------------
# provider resolution
# ---------------------------------------------------------------------------


def upstream_pin(backend: Any) -> Optional[str]:
    """The upstream an openrouter backend is pinned to, or None (unpinned)."""
    routing = getattr(backend, "provider_routing", None) or {}
    order = (routing.get("provider") or {}).get("order") if isinstance(routing, Mapping) else None
    return str(order[0]) if order else None


def reasoning_setting(backend: Any) -> Optional[str]:
    """``"off"`` when an openrouter backend sends reasoning disabled; None (the provider's default) otherwise."""
    routing = getattr(backend, "provider_routing", None) or {}
    r = routing.get("reasoning") if isinstance(routing, Mapping) else None
    return "off" if isinstance(r, Mapping) and r.get("enabled") is False else None


def _reproducible(provider_ran: str, pin: Optional[str]) -> Optional[bool]:
    """False for an UNPINNED openrouter run; None where the question
    does not arise (a caller-supplied backend, or a direct provider)."""
    return (pin is not None) if provider_ran == "openrouter" else None


def _pin_clause(provider_ran: str, pin: Optional[str]) -> str:
    if provider_ran != "openrouter":
        return ""
    if pin:
        return f"; upstream PINNED to {pin} (no fallbacks)"
    return ("; upstream UNPINNED: OpenRouter may route each call to any upstream, so this run "
            "is NOT reproducible — pin one with the run's upstream setting")


def _key_names(name: str) -> str:
    keys = PROVIDER_KEYS.get(name, ())
    return " or ".join(keys)


def _sdk_present(module: str) -> bool:
    import importlib.util
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):  # a parent package that is absent
        return False


def provider_refusal(provider: Optional[str], model: Optional[str]) -> Optional[str]:
    """Why an agentic run with this provider and model cannot start, in one line; None when it can.

    Checks only what is knowable before any call: both are named, the provider is one the agentic steps build, its
    key is in the environment, and its client package is installed. No network, no backend constructed.
    """
    name, model = str(provider or "").strip().lower(), str(model or "").strip()
    if not name or not model:
        missing = " and ".join(what for what, given in (("provider", name), ("model", model)) if not given)
        return f"no LLM {missing} is named (the run must name both; there is no default)"
    if name not in PROVIDER_KEYS:
        each = [f"{n} ({keys[0]})" for n, keys in PROVIDER_KEYS.items()]
        return (f"provider {name!r} is not one the agentic steps can use: use {', '.join(each[:-1])} or {each[-1]}")
    if not any(os.getenv(k) for k in PROVIDER_KEYS[name]):
        return f"provider {name}: {_key_names(name)} is not set"
    module, extra = PROVIDER_SDK[name]
    if not _sdk_present(module):
        return (f"provider {name}: its client package ({module}) is not installed: "
                f"pip install 'kgspin-core[{extra}]'")
    return None


def _supplied_model(backend: Any, model: Any = None) -> str:
    """The model a caller-supplied backend stands for: the run request's, else the backend's own ``model``."""
    return str(model or getattr(backend, "model", "") or "")


_SUPPLIED_UNNAMED = "the backend supplied by the caller does not say which model it is (llm_model, or its `model`)"


def _slot_refusal(services: Mapping[str, Any], slot: str) -> Optional[str]:
    """Why the model slot ``slot`` cannot be used, or None."""
    if slot == PRIMARY_SLOT:
        supplied = services.get(LLM_BACKEND)
        if supplied is None:
            return provider_refusal(services.get(LLM_PROVIDER), services.get(LLM_MODEL))
        return None if _supplied_model(supplied, services.get(LLM_MODEL)) else _SUPPLIED_UNNAMED
    slots = services.get(LLM_MODEL_SLOTS) or {}
    bound = slots.get(slot)
    if bound is None:
        return (f"model_slot {slot!r} is not bound at run time (bound: {sorted([PRIMARY_SLOT, *slots])}); a slot "
                f"other than {PRIMARY_SLOT!r} must be bound by the caller")
    if hasattr(bound, "complete"):
        return None if _supplied_model(bound) else f"model_slot {slot!r}: {_SUPPLIED_UNNAMED}"
    if not isinstance(bound, Mapping):
        return f"model_slot {slot!r} is bound to {bound!r}, not {{provider, model, upstream}}"
    why = provider_refusal(bound.get("provider"), bound.get("model"))
    return f"model_slot {slot!r}: {why}" if why else None


def llm_refusal(steps: Sequence[CompiledStep], services: Mapping[str, Any]) -> Optional[Tuple[str, str]]:
    """``(model slot, why)`` when one of ``steps`` calls an LLM the run does not name or cannot use; None otherwise.
    Read before the first step runs, so no call is made and no empty graph is written."""
    from kgspin_core.flow.consensus import ConsensusError, parse_consensus
    for step in steps:
        if step.name not in LLM_STEPS:
            continue
        slots: Sequence[str] = (PRIMARY_SLOT,)
        if step.name == "agentic_consensus":
            try:
                slots = parse_consensus(step.knobs.get("consensus")).slots
            except ConsensusError:   # the step refuses its own settings by name
                continue
        # a slot the run names is checked whether or not a step reads it
        for slot in dict.fromkeys([*slots, *(services.get(LLM_MODEL_SLOTS) or {})]):
            why = _slot_refusal(services, slot)
            if why:
                return slot, why
    return None


def resolve_backend(ctx: RunContext, provider: Optional[str] = None, model: Optional[str] = None,
                    upstream: Optional[str] = None) -> Tuple[Optional[Any], str, str, str]:
    """Return ``(backend, provider_ran, model_ran, reason)``.

    ``provider`` / ``model`` / ``upstream`` are the RUN REQUEST (the
    ``llm_provider`` / ``llm_model`` / ``llm_upstream`` services when the
    arguments are not given). A provider or model that is not named, an
    unknown provider, a missing key or a backend that cannot be built raises
    :class:`ProviderUnbuildable`: the run is refused. ``backend`` is None only
    for a reasoning request this module does not know; ``reason`` then says so.
    ``upstream`` pins an openrouter call to one upstream
    — :func:`upstream_pin` reads it back off the backend.
    """
    services = ctx.services if hasattr(ctx, "services") else {}
    provider = str(provider or services.get(LLM_PROVIDER) or "").strip().lower()
    model = str(model or services.get(LLM_MODEL) or "").strip()
    upstream = str(upstream or services.get(LLM_UPSTREAM) or "").strip() or None
    reasoning = services.get(LLM_REASONING)
    if reasoning is not None and str(reasoning).strip().lower() not in REASONING_VALUES:
        return None, "", "", (f"{LLM_REASONING}={reasoning!r} is not one of {REASONING_VALUES} "
                              f"(absent = the provider's default)")
    reasoning = str(reasoning).strip().lower() if reasoning is not None else None
    supplied = services.get(LLM_BACKEND)
    why = _slot_refusal(services, PRIMARY_SLOT) if supplied is not None else provider_refusal(provider, model)
    if why:
        raise ProviderUnbuildable(f"{why}; the run is refused, no LLM call was made")
    if supplied is not None:
        return supplied, "service", _supplied_model(supplied, model), "llm_backend service supplied by the caller"
    how = "run request"
    try:
        if provider == "openrouter":
            from kgspin_core.agents.backends.openai import OpenAIBackend
            timeout, retries = _latency_bounds()
            how += (
                # Each bound is formatted only when it is set (retries alone used to raise a TypeError)
                f"; per-call timeout {f'{timeout:g}s' if timeout is not None else 'SDK-default'}, "
                f"{retries if retries is not None else 'SDK-default'} retr{'y' if retries == 1 else 'ies'}"
                if timeout is not None or retries is not None else "")
            routing = {"provider": {"order": [upstream], "allow_fallbacks": False}} if upstream else {}
            if reasoning == "off":
                routing["reasoning"] = {"enabled": False}
                how += "; reasoning OFF (run request)"
            backend = OpenAIBackend(model=model, base_url=OPENROUTER_BASE_URL, api_key_env=PROVIDER_KEYS[provider][0],
                                    timeout=timeout, max_retries=retries, provider_routing=routing or None)
        elif provider == "gemini":
            from kgspin_core.agents.backends.gemini import GeminiBackend
            backend = GeminiBackend(model=model)
        else:
            from kgspin_core.agents.backends.anthropic import AnthropicBackend
            backend = AnthropicBackend(model=model)
    except Exception as exc:  # noqa: BLE001 — re-raised as the run's refusal, naming the provider
        raise ProviderUnbuildable(
            f"provider={provider}: backend could not be constructed ({type(exc).__name__}: {exc}); "
            f"the run is refused, no LLM call was made") from exc
    return backend, provider, model, how


def resolve_slot(ctx: RunContext, slot: str) -> Tuple[Optional[Any], str, str, str]:
    """``resolve_backend`` for a NAMED model slot (a consensus flow's
    ``model_slot``). ``primary`` is the run request; any other slot must be
    bound in the ``llm_model_slots`` service — a mapping ``{provider, model,
    upstream}`` or a backend object — or the run is refused naming the slot.
    Never a silent fallback to ``primary``."""
    if slot == PRIMARY_SLOT:
        return resolve_backend(ctx)
    services = ctx.services if hasattr(ctx, "services") else {}
    why = _slot_refusal(services, slot)
    if why:
        raise ProviderUnbuildable(f"{why}; the run is refused, no LLM call was made")
    bound = services[LLM_MODEL_SLOTS][slot]
    if hasattr(bound, "complete"):
        return bound, "service", _supplied_model(bound), f"model_slot {slot!r}: a backend supplied by the caller"
    backend, provider_ran, model_ran, why = resolve_backend(
        _SlotContext(ctx), provider=str(bound["provider"]), model=str(bound["model"]),
        upstream=bound.get("upstream") or None)
    return backend, provider_ran, model_ran, f"model_slot {slot!r}: {why}"


def _note_llm(backend: Any, provider_ran: str, model_ran: str, answers: Sequence[Mapping[str, Any]],
              slot: Optional[str] = None) -> None:
    """Put an LLM's answered calls on the run's record of the models that ran. A backend the caller supplied may say
    which provider it stands for (``provider``) and that its replies are saved ones (``from_saved_record``)."""
    _models_ran.note_llm(provider=str(getattr(backend, "provider", None) or provider_ran), model=model_ran,
                         upstream=upstream_pin(backend), slot=slot, answers=answers,
                         from_saved_record=bool(getattr(backend, "from_saved_record", False)))


def _answer(result: Any) -> Dict[str, Any]:
    """Who answered one call, as the reply says; null where it does not say."""
    return {"provider": getattr(result, "served_provider", None), "model": getattr(result, "served_model", None)}


class _SlotContext:
    """The run context with the run request's backend service hidden, so a
    NAMED slot resolves its own binding and never the caller's primary one."""

    def __init__(self, ctx: RunContext) -> None:
        self.services = {k: v for k, v in (ctx.services or {}).items()
                         if k not in (LLM_BACKEND, LLM_PROVIDER, LLM_MODEL, LLM_UPSTREAM, LLM_REASONING)}


# ---------------------------------------------------------------------------
# the prompt — the shared prompting module
# ---------------------------------------------------------------------------
#
# Every agentic prompt renders through kgspin_core.prompting: ONE bundle field
# reader, ONE set of block renderers, ONE renderer, ONE chunker and ONE
# enforcer. A step names a shared template BY ID
# (``template: agentic``); during the transition window a flow's INLINE
# ``prompts:`` text is still rendered — its slots filled by the same reader and
# blocks — and every pass ledgers which kind it ran.


class _Slots(dict):
    """Kept for callers of the pre-module name; the mechanism is
    :class:`kgspin_core.prompting.render.Slots`."""

    def __init__(self, values):
        super().__init__(values)
        self.missing: List[str] = []

    def __missing__(self, key):
        self.missing.append(key)
        return "{" + key + "}"


def _render(template_value: str, values: Mapping[str, str], **per_chunk: str) -> str:
    """THE renderer (:func:`kgspin_core.prompting.format_slots`) for an inline
    flow template; a slot nobody supplied is an ENGINE gap and refuses."""
    from kgspin_core.prompting import PromptRefused, format_slots
    from kgspin_core.flow.executor import ExecutionError
    try:
        return format_slots(template_value, {**values, **per_chunk}, where="agentic template")
    except PromptRefused as exc:
        raise ExecutionError(str(exc)) from None


class _Prompt:
    """What one agentic pass renders with: the template (package or inline),
    the task, the toggles in force, the bundle's fields and the stamp."""

    def __init__(self, step: CompiledStep, ctx: RunContext, bundle: Any,
                 knobs: Optional[Mapping[str, Any]] = None) -> None:
        # ``knobs``: a consensus shot group's own template / task / profile /
        # toggles; absent = the step's (agentic_extract).
        knobs = step.knobs if knobs is None else knobs
        from kgspin_core.prompting import PromptRefused, load_template, read_fields
        from kgspin_core.prompting.render import effective_toggles
        from kgspin_core.prompting.templates import INLINE_DEFAULT_PROFILE, TRANSITION_TEMPLATE

        sb = _sb()
        ref = str(knobs["template"])
        self.inline = ctx.flow.prompts.get(ref) if ref in ctx.flow.prompts else None
        self.task = str(knobs["task"])
        self.library = load_template(TRANSITION_TEMPLATE if self.inline is not None else ref)
        # An INLINE template runs under main a65a214a1's path unless its step
        # names another profile: merging the shared
        # module is then neutral for today's inline flows.
        self.profile = (str(knobs.get("profile") or "")
                        or (INLINE_DEFAULT_PROFILE if self.inline is not None else "")) or None
        self.toggles = effective_toggles(self.library, self.task, knobs.get("toggles") or {},
                                         profile=self.profile)
        self.fields = read_fields(bundle)
        # an artifact that declares no examples at all gets no examples section (the toggle is
        # off for this render) and the ledger says so; before, the pass REFUSED and the graph was empty
        # on every bundle without examples, the shipped twowiki example among them.
        self.examples_withheld = bool(self.toggles.get("include_examples")) and not any(
            s.positive_examples or s.negative_examples
            for s in (*self.fields.types, *self.fields.relationships))
        if self.examples_withheld:
            self.toggles = dict(self.toggles, include_examples=False)
        self.main_entity = str(ctx.services.get(sb.MAIN_ENTITY) or "").strip()
        self.persona_override = str(ctx.services.get("persona_prompt") or "").strip()
        self.guardrails = dict(bundle.agentic or {})
        # A self-reference is a word for the document's own author: with no
        # protagonist on the run there is nothing it can refer to, so the
        # tokens are withheld (resolve_after renders nothing, emit renders its
        # "none declared" form) and the ledger says so.
        self.self_reference_withheld = (not self.main_entity
                                        and self.toggles.get("self_reference_mode") != "none"
                                        and bool(self.fields.self_reference))
        if self.inline is not None:
            text = self.inline.value
            self.name = self.inline.name
            self.stamp = {"template_id": f"flow:{ctx.flow.name}.{self.inline.name}",
                          "template_version": str(ctx.flow.identity.get("version") or ""),
                          "template_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                          "template_source": "inline"}
        else:
            self.name = self.library.ref
            self.stamp = dict(self.library.stamp(), template_source="package")
        self.stamp.update(task=self.task, fields_digest=self.fields.digest(), profile=self.profile or "")
        # The anchor/threshold blocks and the
        # experiment-only slots, filled only when the inline template names them, so every
        # other pass renders and stamps exactly as before.
        self.extra_values = self._extra_values(ctx, bundle)
        # The output structure this prompt STATES, the keys a reply must
        # carry for it, and the template section of the one repair attempt
        from kgspin_core.prompting.compliance import required_keys
        self.repair_section = None
        self.stated_schema: Optional[str] = None
        if self.toggles.get("schema_repair"):
            self.repair_section = next((s for s in self.library.sections if s.id == "schema_repair"), None)
            if self.repair_section is None:
                raise PromptRefused(f"toggle schema_repair is on but template {self.library.ref} declares no "
                                    f"schema_repair section (the repair attempt's words are the template's)")
            self.stated_schema = self._stated_schema()
        self.stated_keys = required_keys(self.stated_schema)
        # A package template's scope toggle shapes the stated structure exactly, so every
        # stated key is required. An INLINE template's own words decide what its pass
        # returns (an entity pass reads "Extract ONLY entities" over a schema showing both
        # keys), so there only "one JSON object" is judged.
        self.required_keys = () if self.inline is not None else self.stated_keys
        self.check_schema = self.stated_schema is not None
        # Evidence shape (c): the
        # numbered-sentence text, and the template's words that ask for located evidence
        self.numbered = self.toggles.get("chunk_layout", "plain") == "numbered_sentences"
        _dotless, _dotted = bundle.lists.abbreviation_masks(reader="_Prompt")
        self.abbreviations = (frozenset(_dotless or ()), frozenset(_dotted or ()))
        self._sentence_index: Optional[Any] = None
        self.evidence_section = None
        if self.toggles.get("evidence_shape") == "quote_and_positions":
            self.evidence_section = next((s for s in self.library.sections if s.id == "evidence_positions"), None)
            if self.evidence_section is None:
                raise PromptRefused(f"toggle evidence_shape is quote_and_positions but template "
                                    f"{self.library.ref} declares no evidence_positions section")
            if self.inline is not None and "chunk_text" in self.inline.used_placeholders:
                raise PromptRefused(f"inline template {self.inline.name!r} places the text itself, so the "
                                    f"evidence_positions section cannot be placed before it")

    def _extra_values(self, ctx: RunContext, bundle: Any) -> Dict[str, str]:
        from kgspin_core.flow import placeholders as _ph
        from kgspin_core.prompting import PromptRefused
        if self.inline is not None:
            used = set(self.inline.used_placeholders)
        else:
            # a package template (agentic@4): the toggle in force switches the section on
            gates = {"anchor_block": "anchor_block", "threshold_block": "threshold_block",
                     "gold_examples": "gold_examples_block"}
            used = {slot for toggle, slot in gates.items() if self.toggles.get(toggle)}
        out: Dict[str, str] = {}
        if used & {"anchor_block", "threshold_block"}:
            from kgspin_core.prompting import blocks
            from kgspin_core.prompting.fields import read_cue_fields
            cues = read_cue_fields(bundle)
            if "anchor_block" in used:
                out["anchor_block"] = blocks.anchor_block(cues)
            if "threshold_block" in used:
                out["threshold_block"] = blocks.threshold_block(cues)
            self.stamp.update(cue_fields_digest=cues.digest(), cue_fields_uncovered=list(cues.uncovered))
        wanted = sorted(used & _ph.EXPERIMENT_ONLY_SLOTS)
        if wanted:
            supplied = (ctx.services.get(EXPERIMENT_SLOTS) if hasattr(ctx, "services") else None) or {}
            firewall = supplied.get("firewall")
            if not isinstance(firewall, Mapping) or firewall.get("checked") is not True:
                raise PromptRefused(f"template {self.name!r} names {wanted} but the run carries no checked "
                                    f"firewall record (service {EXPERIMENT_SLOTS!r}.firewall)")
            if firewall.get("overlap"):
                raise PromptRefused(f"the firewall record lists an overlap {list(firewall['overlap'])[:5]}: an "
                                    f"example document is in the frame or the holdout")
            absent = [n for n in wanted if not isinstance(supplied.get(n), str) or not supplied[n].strip()]
            if absent:
                raise PromptRefused(f"template {self.name!r} names {absent} and the run supplied no value "
                                    f"(service {EXPERIMENT_SLOTS!r})")
            for n in wanted:
                out[n] = supplied[n]
            self.stamp.update(
                firewall_sha256=hashlib.sha256(json.dumps(firewall, sort_keys=True, ensure_ascii=False,
                                                          default=str).encode("utf-8")).hexdigest(),
                experiment_slots={n: hashlib.sha256(out[n].encode("utf-8")).hexdigest() for n in wanted})
        return out

    def _stated_schema(self) -> Optional[str]:
        """The JSON structure the rendered prompt shows the model: ``domain_schema``
        under the pre_module layout or in an inline template that names it,
        ``output_schema`` in the template's sections; None when the prompt states none."""
        from kgspin_core.prompting.render import slot_values
        values = slot_values(self.fields, self.toggles, task=self.task,
                             self_reference_type=self.library.self_reference_type,
                             guardrails=self.guardrails, formats=self.library.formats)
        if self.inline is not None:
            used = self.inline.used_placeholders
            return (values.get("domain_schema") if "domain_schema" in used else
                    values.get("output_schema") if "output_schema" in used else None)
        return values.get("domain_schema" if self.toggles.get("layout") == "pre_module" else "output_schema")

    def repair_prompt(self, prompt_text: str, missing: Sequence[str]) -> str:
        """The ONE repair attempt: the same prompt, then the template's
        ``schema_repair`` section naming the missing keys and restating the structure."""
        from kgspin_core.prompting import format_slots
        section = self.repair_section
        text = format_slots(section.text, {"missing_output_keys": ", ".join(f'"{k}"' for k in missing),
                                           "output_schema": self.stated_schema or ""},
                            where=f"prompt template {self.library.ref} section schema_repair")
        return prompt_text + section.joiner + text

    @property
    def self_reference_type(self) -> Optional[str]:
        """The type the model emits self-references under, when this pass
        asked for them (``emit`` mode) — the enforcer's SELF_REF toggle."""
        if self.toggles.get("self_reference_mode") == "emit" and not self.self_reference_withheld:
            return self.library.self_reference_type or None
        return None

    def windows(self, state: FlowState, layout_text: str) -> List[Any]:
        """The prompt windows: the shared chunker over the layout document, or
        (``chunk_source: flow``) the flow's own chunk stream, as main read it.
        A flow stream the flow never cut REFUSES (:class:`PromptRefused`)."""
        from kgspin_core.prompting import PromptRefused, chunk_windows
        if self.toggles.get("chunk_source", "template") == "selection":
            return self._selection_windows(state, layout_text)
        if self.toggles.get("chunk_source", "template") == "flow":
            if not state.has("chunk"):
                raise PromptRefused("chunk_source is flow but the flow cut no chunk stream "
                                    "(declare a chunk_text step before this one)")
            windows: List[Any] = [_FlowWindow(i, c) for i, c in enumerate(state.get("chunk"))]
        else:
            windows = chunk_windows(layout_text, max_chars=int(self.toggles["chunk_max_chars"]),
                                    overlap=int(self.toggles["chunk_overlap"]))
        if not self.numbered:
            return windows
        if self._sentence_index is None or self._sentence_index.text != layout_text:
            from kgspin_core.prompting.numbered import SentenceIndex
            self._sentence_index = SentenceIndex(layout_text, dotless_abbreviations=self.abbreviations[0],
                                                 dotted_abbreviations=self.abbreviations[1])
        return [_NumberedWindow(w, self._sentence_index.view(*_document_span(w, layout_text))) for w in windows]

    def _selection_windows(self, state: FlowState, layout_text: str) -> List[Any]:
        """The sentences a ``select_prose`` step kept,
        packed in document order into windows of at most ``chunk_max_chars`` shown characters, each
        shown as a SPARSE numbered view (document-level numbers, only the kept sentences)."""
        from kgspin_core.prompting import PromptRefused
        from kgspin_core.prompting.numbered import SentenceIndex, shown_line, sparse_view
        if not self.numbered:
            raise PromptRefused("chunk_source selection needs chunk_layout numbered_sentences (the model must be "
                                "shown document-level sentence numbers over a sparse set)")
        if not state.has("prose_selection"):
            raise PromptRefused("chunk_source is selection but the flow ran no select_prose step")
        record = state.one("prose_selection")
        if self._sentence_index is None or self._sentence_index.text != layout_text:
            self._sentence_index = SentenceIndex(layout_text, dotless_abbreviations=self.abbreviations[0],
                                                 dotted_abbreviations=self.abbreviations[1])
        idx = self._sentence_index
        mine = {s.index: (s.start, s.end) for s in idx.sentences}
        kept = []
        for i, start, end in record.get("sentences") or ():
            if mine.get(int(i)) != (int(start), int(end)):
                raise PromptRefused(f"the selection's sentence {i} [{start}, {end}) is not this pass's sentence "
                                    f"{mine.get(int(i))}; the two must split the layout text identically")
            kept.append(int(i))
        budget = int(self.toggles["chunk_max_chars"])
        groups: List[List[int]] = []
        size = 0
        for i in kept:
            s = idx.sentences[i]
            width = len(f"[{i}] ") + len(shown_line(layout_text[s.start:s.end])) + 1
            if groups and size + width <= budget:
                groups[-1].append(i)
                size += width
            else:
                groups.append([i])
                size = width
        out: List[Any] = []
        for gi, group in enumerate(groups):
            view = sparse_view(idx, group)
            lo, hi = view.span
            out.append(_NumberedWindow(_SelectionWindow(gi, f"selection-{gi}", lo, layout_text[lo:hi]), view))
        return out

    def _map_source_words(self, map_source: str) -> str:
        fmt = self.library.formats.get(self.toggles.get("slot_format", "blocks")) or {}
        return str((fmt.get("entity_map_source") or {}).get("model" if map_source == "model" else "derived", ""))

    def render(self, *, index: int, count: int, window: Any, entity_map: Sequence[Tuple[str, str]],
               map_source: str, extra: Optional[Mapping[str, str]] = None) -> str:
        from kgspin_core.prompting import format_slots, render
        from kgspin_core.prompting.render import slot_values

        shown = getattr(window, "shown", window.text)   # the numbered block under numbered_sentences
        if self.inline is None:
            values: Dict[str, str] = {
                "chunk_text": shown, "chunk_id": window.id, "i": str(index + 1), "n": str(count),
                "entity_map": json.dumps([list(e) for e in entity_map], ensure_ascii=False) if entity_map else "",
                "entity_map_source": self._map_source_words(map_source),
                "main_entity": self.main_entity}
            if self.persona_override:
                values["persona_prompt"] = self.persona_override
            if self.self_reference_withheld:
                values["self_reference_block"] = ""
            values.update(self.extra_values)
            values.update(extra or {})
            return render(self.library, self.fields, task=self.task, toggles=self.toggles, values=values,
                          guardrails=self.guardrails).text
        # TRANSITION WINDOW: the flow's own text, its slots filled by the SAME
        # reader and blocks; the engine's fixed layout follows it unless the
        # template names the payload slots itself.
        values = slot_values(self.fields, self.toggles, task=self.task,
                             self_reference_type=self.library.self_reference_type,
                             guardrails=self.guardrails, formats=self.library.formats)
        values.update(persona_prompt=self.persona_override or values["persona_prompt"],
                      n=str(count), main_entity=self.main_entity, chunk_id=window.id,
                      chunk_text=shown,
                      entity_map=json.dumps([list(e) for e in entity_map], ensure_ascii=False) if entity_map else "")
        values.update(self.extra_values)
        values.update(extra or {})
        rendered = _render(self.inline.value, values, i=str(index + 1))
        if "chunk_text" in self.inline.used_placeholders:
            return rendered
        body = f"\n\n## Text (chunk {index + 1} of {count})\n{shown}"
        if self.evidence_section is not None:
            # the template's own words, immediately before the text (as E1 placed them)
            body = "\n\n" + format_slots(self.evidence_section.text, {},
                                          where=f"prompt template {self.library.ref} section evidence_positions") + body
        if entity_map:
            body = (f"\n\n## Entity map so far ({'maintained by the model' if map_source == 'model' else 'derived from prior extractions'})\n"
                    f"{json.dumps(entity_map, ensure_ascii=False)}") + body
        return rendered + body


class _SelectionWindow:
    """One window of a prose selection: the layout span from its first kept sentence's start to its
    last's end (what entity spans are placed against); the model is shown only the kept sentences."""

    __slots__ = ("index", "id", "start", "end", "text")

    def __init__(self, index: int, wid: str, start: int, text: str) -> None:
        self.index, self.id, self.start, self.text = index, wid, start, text
        self.end = start + len(text)


class _FlowWindow:
    """One window of the flow's own chunk stream (``chunk_source: flow``), with
    the id and offset main read off the chunk (``chunk-<i>`` when it has none)."""

    __slots__ = ("index", "id", "start", "text", "offsets")

    def __init__(self, index: int, chunk: Mapping[str, Any]) -> None:
        self.index = index
        self.id = chunk.get("id", f"chunk-{index}")
        self.start = chunk.get("start", 0)
        self.text = chunk["text"]
        self.offsets = chunk.get("offsets")


def _document_span(window: Any, layout_text: str) -> Tuple[int, int]:
    """The ``[start, end)`` of the layout text one window covers. A template window
    is a slice (``start``/``end``); a flow chunk joins its sentences with one space,
    so its span comes from its offset map, else from an exact match at
    its start. A window with neither has no honest span: the pass REFUSES."""
    from kgspin_core.prompting import PromptRefused
    if hasattr(window, "end"):
        return int(window.start), int(window.end)
    offsets = getattr(window, "offsets", None)
    if offsets:
        return int(offsets[0][1]), int(offsets[-1][1]) + int(offsets[-1][2])
    start = int(window.start or 0)
    if layout_text[start:start + len(window.text)] == window.text:
        return start, start + len(window.text)
    raise PromptRefused(f"chunk_layout numbered_sentences: window {window.id!r} carries no offset map and "
                        f"is not the layout text at its start, so its sentences cannot be numbered")


class _NumberedWindow:
    """A prompt window under ``chunk_layout: numbered_sentences``: the window as cut
    (its id, start and text, which the entity spans still read) plus what the model
    is SHOWN — the numbered block — and the sentences it numbers."""

    __slots__ = ("index", "id", "start", "text", "shown", "view")

    def __init__(self, window: Any, view: Any) -> None:
        self.index, self.id, self.start, self.text = window.index, window.id, window.start, window.text
        self.shown, self.view = view.text, view

    def record(self) -> Dict[str, Any]:
        """What the payload carries so enforce_schema can read a sentence number back."""
        out = {"chunk_layout": "numbered_sentences",
               "shown_span": list(self.view.span) if self.view.span else None,
               "shown_sentences": [[s.index, s.start, s.end] for s in self.view.sentences]}
        if getattr(self.view, "sparse", False):
            out["sparse_selection"] = True     # the containment check reads it (T2, M3)
        return out


# ---------------------------------------------------------------------------
# agentic_extract
# ---------------------------------------------------------------------------


def agentic_extract(state: FlowState, step: CompiledStep, ctx: RunContext):
    sb = _sb()
    from kgspin_core.prompting import MissingField, PromptRefused

    # WHICH prompt template a pass ran is the flow's own
    # declaration and the single biggest determinant of what the model was
    # asked for; two passes of one flow differ by nothing else.
    from kgspin_core.flow.declared_input import declared_input as _declared_input
    _declared_input(
        state, step, policy_key=f"{step.capability.name}.template",
        value_used=step.knobs["template"],
        reason=f"the agentic pass ran the flow's declared template "
               f"{step.knobs['template']!r}")
    bundle = sb._bundle(ctx)
    try:
        prompt = _Prompt(step, ctx, bundle)
    except (MissingField, PromptRefused) as exc:
        sb._mark(state, step, "agentic_call", "refused",
                 f"template {step.knobs['template']!r}: the prompt cannot be rendered honestly — {exc}; "
                 f"the pass emitted nothing (a prompt that names a type and says nothing about it "
                 f"reads downstream as a model failure)",
                 template=str(step.knobs["template"]), refusal=str(exc)[:500])
        return sb._emit(agentic_extraction=state.put("agentic_extraction", []))
    template_name = prompt.name
    stamp = prompt.stamp
    if prompt.inline is not None:
        _log.warning("agentic_extract: flow %s runs INLINE prompt text %r (transition window); "
                     "reference a shared template by id", ctx.flow.name, template_name)
    # The prompt windows: the shared chunker over the LAYOUT DOCUMENT, at the
    # template's settings. Each window is an exact document substring.
    layout = state.one("layout_document")
    try:
        windows = prompt.windows(state, layout["text"])
    except PromptRefused as exc:
        sb._mark(state, step, "agentic_call", "refused",
                 f"template {template_name!r}: no prompt windows — {exc}; the pass emitted nothing",
                 template=template_name, refusal=str(exc)[:500], **stamp)
        return sb._emit(agentic_extraction=state.put("agentic_extraction", []))
    flow_chunks = len(state.get("chunk")) if state.has("chunk") else None
    from_flow = prompt.toggles.get("chunk_source", "template") == "flow"
    prior = list(state.get("agentic_extraction")) if state.has("agentic_extraction") else []
    # Provider/model come from the RUN REQUEST, never from the flow (no such knob exists; the compiler refuses one)
    backend, provider_ran, model_ran, why = resolve_backend(ctx)
    provider_knob, model_knob = provider_ran, model_ran
    if backend is None:
        sb._mark(state, step, "agentic_call", "refused",
                 f"template {template_name!r}: no LLM provider — {why}; the step is UNBOUND AT RUN "
                 f"TIME and emitted nothing (this is a missing provider, not an empty document)",
                 template=template_name, provider=provider_knob, model=model_knob or "", refusal=why, **stamp)
        return sb._emit(agentic_extraction=state.put("agentic_extraction", []))
    pin = upstream_pin(backend)
    sb._mark(state, step, "agentic_call", "applied",
             f"template {template_name!r} ({stamp['template_source']} "
             + ("text — the TRANSITION WINDOW: reference a shared template by id" if prompt.inline is not None
                else f"{stamp['template_id']}@{stamp['template_version']} sha {stamp['template_sha256'][:12]}")
             + f"; task {prompt.task}): provider {provider_ran} ({why}), model {model_ran!r}, "
             + (f"{len(windows)} window(s): the flow's own chunk stream (chunk_source flow)" if from_flow else
                f"{len(windows)} window(s) cut by the shared chunker at {prompt.toggles['chunk_max_chars']}/"
                f"{prompt.toggles['chunk_overlap']} chars"
                + (f" (the flow's chunk stream holds {flow_chunks}; it is not the prompt windows)" if flow_chunks is not None else ""))
             + ("; self-reference tokens withheld: the run names no protagonist" if prompt.self_reference_withheld else "")
             + ("; declared examples withheld: include_examples is on but the artifact declares none, so the "
                "examples section is omitted" if prompt.examples_withheld else "")
             + ", temperature 0" + _pin_clause(provider_ran, pin),
             template=template_name, provider=provider_ran, model=model_ran, chunks=len(windows),
             flow_chunks=flow_chunks, prior_passes=len({p.get('template') for p in prior}),
             toggles=dict(prompt.toggles), self_reference_withheld=prompt.self_reference_withheld,
             examples_withheld=prompt.examples_withheld,
             upstream_pin=pin, reproducible=_reproducible(provider_ran, pin),
             **({"reasoning": reasoning_setting(backend)} if reasoning_setting(backend) else {}), **stamp)
    answers: List[Dict[str, Any]] = []
    payloads = _run_pass(prompt=prompt, windows=windows, backend=backend, provider_ran=provider_ran,
                         model_ran=model_ran, prior=prior, stamp=stamp, answers=answers,
                         mark=lambda *a, **k: sb._mark(state, step, *a, **k))
    _note_llm(backend, provider_ran, model_ran, answers)
    return sb._emit(agentic_extraction=state.put("agentic_extraction", payloads))


def _carried_map(prior: Sequence[Mapping[str, Any]]):
    """The analyst's scratchpad (legacy _chunk_prompt entity_map, ported
    faithfully): the map the MODEL
    maintains (``updated_entity_map`` in its response) is carried chunk to
    chunk within a pass and pass to pass; when a response carries none, the
    entities it extracted extend the map instead, and the ledger says which."""

    class _Map:
        def __init__(self) -> None:
            self.entries: List[Tuple[str, str]] = []
            self.seen: set = set()
            self.source = "derived"

        def extend(self, entries, *, replace: bool = False) -> None:
            if replace:
                self.entries, self.seen = [], set()
            for ent in entries or ():
                if isinstance(ent, dict):
                    text_, type_ = str(ent.get("text", "")).strip(), str(ent.get("entity_type", ""))
                elif isinstance(ent, (list, tuple)) and len(ent) >= 2:
                    text_, type_ = str(ent[0]).strip(), str(ent[1])
                else:
                    continue
                key = (text_.lower(), type_)
                if text_ and key not in self.seen:
                    self.seen.add(key)
                    self.entries.append((text_, type_))

    carried = _Map()
    for payload in prior:
        if payload.get("updated_entity_map"):
            carried.extend(payload["updated_entity_map"], replace=True)
            carried.source = "model"
        else:
            carried.extend(payload.get("entities"))
    return carried


def _is_auth_failure(exc: BaseException) -> bool:
    """A provider error that says the credentials are missing or rejected (HTTP 401/403, the SDKs'
    AuthenticationError / PermissionDeniedError, or the anthropic client's TypeError when it finds no key)."""
    if type(exc).__name__ in ("AuthenticationError", "PermissionDeniedError"):
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    if status in (401, 403):
        return True
    return isinstance(exc, TypeError) and "authentication" in str(exc).lower()


def _run_pass(*, prompt: "_Prompt", windows: Sequence[Any], backend: Any, provider_ran: str, model_ran: str,
              prior: Sequence[Mapping[str, Any]], stamp: Mapping[str, Any], mark: Any, answers: List[Dict[str, Any]],
              shot: Optional[Mapping[str, Any]] = None,
              window_values: Optional[Any] = None, parse_reply: Optional[Any] = None,
              refuse_if_all_failed: bool = True) -> List[Dict[str, Any]]:
    """ONE agentic pass: every window in order, one call each, the entity map
    carried. ``mark(mechanism, outcome, reason, **inputs)`` records each event;
    a consensus shot passes a buffering ``mark`` (its calls run on a worker
    thread) and names itself in ``shot`` ({shot, group}), which every event and
    payload then carries. ``answers`` receives who answered each call."""
    from kgspin_core.execution._agentic_helpers import parse_entities_and_rels, parse_entities_rels_map

    template_name = prompt.name
    tag = dict(shot or {})
    where = (f"shot {tag['shot'] + 1}: " if "shot" in tag else "")
    carried = _carried_map(prior)
    payloads: List[Dict[str, Any]] = []
    tokens_total = tokens_in_total = tokens_out_total = 0
    split_reported = False
    failures = 0
    for index, window in enumerate(windows):
        # T3 (agentic_correct): per-window slot values and the reply's own parser; absent for every
        # other pass, which renders and parses exactly as before
        prompt_text = prompt.render(index=index, count=len(windows), window=window,
                                    entity_map=carried.entries, map_source=carried.source,
                                    extra=window_values(index, window) if window_values else None)
        digest = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
        payload: Dict[str, Any] = {
            "template": template_name, "chunk": index, "chunk_id": window.id,
            "chunk_start": window.start, "chunk_text": window.text,
            "provider": provider_ran, "model": model_ran, "prompt_sha256": digest,
            "self_reference_type": prompt.self_reference_type,
            "candidate_record": prompt.toggles.get("candidate_record", "shared"),
            "entities": [], "relationships": [], "tokens_used": 0, "error": "", **stamp, **tag,
        }
        if isinstance(window, _NumberedWindow):
            payload.update(window.record())
        started = time.perf_counter()
        try:
            result = backend.complete(prompt_text, temperature=0.0)
        except Exception as exc:  # noqa: BLE001 — ledgered, never swallowed
            if _is_auth_failure(exc):
                # Every later call would fail the same way: refuse the run instead of finishing it empty
                keys = _key_names(provider_ran)
                raise ProviderUnbuildable(
                    f"provider={provider_ran}: the provider did not accept the credentials "
                    f"({type(exc).__name__}: {str(exc)[:200]})"
                    + (f"; check {keys}" if keys else "") + "; the run is refused") from exc
            from kgspin_core.surface.refusal import record_swallow
            record_swallow('flow.agentic_bindings._run_pass', exc)
            elapsed = time.perf_counter() - started
            failures += 1
            timed_out = "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower()
            payload["error"] = f"{type(exc).__name__}: {exc}"
            payload["elapsed_s"] = round(elapsed, 3)
            mark("agentic_call", "refused",
                 f"{where}chunk {index + 1}/{len(windows)}: provider {provider_ran} "
                 f"{'TIMED OUT' if timed_out else 'failed'} after {elapsed:.1f}s "
                 f"({type(exc).__name__}: {str(exc)[:200]}); no extraction for this chunk",
                 template=template_name, chunk=index, provider=provider_ran, model=model_ran,
                 prompt_sha256=digest, error=f"{type(exc).__name__}: {str(exc)[:500]}",
                 elapsed_s=round(elapsed, 3), timeout=timed_out, **stamp, **tag)
            payloads.append(payload)
            continue
        answers.append(_answer(result))
        text = getattr(result, "text", "") or ""
        # A reply that does not carry the stated output structure is asked
        # again ONCE; a persistent failure is a ledgered refusal, never a silent zero
        repair_tokens = (0, None, None)
        if prompt.check_schema:
            text, repair_tokens = _repair_if_noncompliant(
                prompt=prompt, prompt_text=prompt_text, text=text, backend=backend, payload=payload,
                index=index, count=len(windows), where=where, mark=mark, stamp=stamp, tag=tag, answers=answers)
        elapsed = time.perf_counter() - started
        payload["elapsed_s"] = round(elapsed, 3)
        parsed = parse_entities_and_rels(text)
        raw_map = parse_entities_rels_map(text).get("updated_entity_map") if "updated_entity_map" in text else None
        payload["entities"] = [e for e in parsed.get("entities") or () if isinstance(e, dict)]
        payload["relationships"] = [r for r in parsed.get("relationships") or () if isinstance(r, dict)]
        if parse_reply is not None:
            payload["correction"] = parse_reply(text)
        payload["updated_entity_map"] = [list(x) if isinstance(x, (list, tuple)) else x for x in (raw_map or ())] if isinstance(raw_map, list) else []
        payload["tokens_used"] = int(getattr(result, "tokens_used", 0) or 0) + repair_tokens[0]
        payload["tokens_in"] = _add_tokens(getattr(result, "prompt_tokens", None), repair_tokens[1])
        payload["tokens_out"] = _add_tokens(getattr(result, "completion_tokens", None), repair_tokens[2])
        payload["model"] = str(getattr(result, "model", None) or model_ran)
        # WHO served the call, as the response says (None = it did not say)
        payload["served_provider"] = getattr(result, "served_provider", None)
        payload["served_model"] = getattr(result, "served_model", None)
        payload["response_sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
        # hy-c27: the completion tokens the provider reports as reasoning (absent = not reported)
        reasoning_tokens = getattr(result, "reasoning_tokens", None)
        tokens_total += payload["tokens_used"]
        if payload["tokens_in"] is not None or payload["tokens_out"] is not None:
            split_reported = True
            tokens_in_total += int(payload["tokens_in"] or 0)
            tokens_out_total += int(payload["tokens_out"] or 0)
        # carry the scratchpad forward within this pass
        if payload["updated_entity_map"]:
            carried.extend(payload["updated_entity_map"], replace=True); carried.source = "model"
        else:
            carried.extend(payload["entities"])
        mark("agentic_call", "applied",
             f"{where}chunk {index + 1}/{len(windows)}: {len(payload['entities'])} entit(ies), "
             f"{len(payload['relationships'])} relationship(s) from {payload['model']} "
             f"({payload['tokens_used']} tokens"
             + (f", {payload['tokens_in']} in / {payload['tokens_out']} out" if payload["tokens_in"] is not None or payload["tokens_out"] is not None else "")
             + f"; prompt {digest[:12]}; entity map {'from the model' if payload['updated_entity_map'] else 'derived'}"
             + (f"; served by {payload['served_provider']} as {payload['served_model']!r}" if payload["served_provider"] else "")
             + ")",
             template=template_name, chunk=index, provider=provider_ran, model=payload["model"],
             served_provider=payload["served_provider"], served_model=payload["served_model"],
             tokens_used=payload["tokens_used"], tokens_in=payload["tokens_in"], tokens_out=payload["tokens_out"],
             elapsed_s=payload["elapsed_s"],
             **({"reasoning_tokens": int(reasoning_tokens)} if isinstance(reasoning_tokens, int) else {}),
             prompt_sha256=digest, response_sha256=payload["response_sha256"],
             entities=len(payload["entities"]), relationships=len(payload["relationships"]),
             entity_map_source=("model" if payload["updated_entity_map"] else "derived"),
             entity_map_size=len(carried.entries),
             cost_class=("local" if provider_ran == "service" else "metered"), **stamp, **tag)
        payloads.append(payload)
    # The pass's repair count, on its summary
    repairs = _repair_counts(payloads)
    # The summary may never read applied over failures.
    summary_outcome = ("no_op" if not payloads else
                       "refused" if failures == len(payloads) else
                       "partial" if failures else "applied")
    mark("agentic_call", summary_outcome,
         f"{where}template {template_name!r}: {len(payloads)} chunk(s) processed, {failures} failed, "
         f"{tokens_total} tokens"
         + (f" ({tokens_in_total} in / {tokens_out_total} out)" if split_reported else " (the provider reported no in/out split)")
         + (f"; output-schema repair: {repairs['attempted']} attempted, {repairs['repaired']} repaired, "
            f"{repairs['refused']} refused" if prompt.check_schema else "; output-schema repair off"),
         template=template_name, chunks=len(payloads), failed=failures, tokens_total=tokens_total,
         schema_repair=repairs if prompt.check_schema else None,
         tokens_in_total=(tokens_in_total if split_reported else None),
         tokens_out_total=(tokens_out_total if split_reported else None),
         provider=provider_ran, model=model_ran, **stamp, **tag)
    if refuse_if_all_failed and payloads and failures == len(payloads):
        # Every call failed (any reason): an empty graph would read as "the document has no entities"
        last = next(p["error"] for p in reversed(payloads) if p.get("error"))
        raise ProviderCallsFailed(
            f"{where}provider={provider_ran} model={model_ran}: every one of the {len(payloads)} call(s) failed; "
            f"the last error: {last[:300]}; the run is refused")
    return payloads


def _repair_counts(payloads: Sequence[Mapping[str, Any]]) -> Dict[str, int]:
    """``{attempted, repaired, refused}`` over payloads' ``schema_repair`` records."""
    from kgspin_core.capabilities.vocabularies import OUTPUT_SCHEMA_REPAIRED
    records = [p["schema_repair"] for p in payloads if p.get("schema_repair")]
    repaired = sum(1 for r in records if r.get("outcome") == OUTPUT_SCHEMA_REPAIRED)
    return {"attempted": len(records), "repaired": repaired, "refused": len(records) - repaired}


def _add_tokens(a: Optional[int], b: Optional[int]) -> Optional[int]:
    return a if b is None else (int(a or 0) + int(b))


def _repair_if_noncompliant(*, prompt: "_Prompt", prompt_text: str, text: str, backend: Any,
                            payload: Dict[str, Any], index: int, count: int, where: str, mark: Any,
                            stamp: Mapping[str, Any], tag: Mapping[str, Any], answers: List[Dict[str, Any]]
                            ) -> Tuple[str, Tuple[int, Optional[int], Optional[int]]]:
    """The output-schema refusal / repair seam of one chunk.

    Returns ``(reply text to parse, (tokens, tokens in, tokens out) of the repair call))``.
    A compliant first reply returns unchanged, with no event and no call. Otherwise ONE
    repair call is made (the same prompt plus the template's ``schema_repair`` section,
    the stated structure restated) and one ``output_schema_repair`` event says what came
    of it, with a reason code from the closed roster
    (``capabilities.vocabularies.OUTPUT_SCHEMA_REASON_CODES``); the payload carries the
    same record under ``schema_repair``.
    """
    from kgspin_core.capabilities.vocabularies import (
        OUTPUT_SCHEMA_NONCOMPLIANT, OUTPUT_SCHEMA_REPAIR_CALL_FAILED, OUTPUT_SCHEMA_REPAIRED)
    from kgspin_core.prompting.compliance import check_reply

    first = check_reply(text, prompt.required_keys, prompt.stated_keys)
    if first is None:
        return text, (0, None, None)
    repair_text = prompt.repair_prompt(prompt_text, first.missing)
    record: Dict[str, Any] = {"violation": first.code, "missing": list(first.missing),
                              "required": list(prompt.required_keys),
                              "first_response_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                              "repair_prompt_sha256": hashlib.sha256(repair_text.encode("utf-8")).hexdigest()}
    head = (f"{where}chunk {index + 1}/{count}: the reply did not carry the stated output structure "
            f"({first.code}: {', '.join(first.missing)})")
    common = dict(template=prompt.name, chunk=index, violation=first.code, missing=list(first.missing),
                  required=list(prompt.required_keys), first_response_sha256=record["first_response_sha256"],
                  repair_prompt_sha256=record["repair_prompt_sha256"], **stamp, **tag)
    try:
        result = backend.complete(repair_text, temperature=0.0)
    except Exception as exc:  # noqa: BLE001 — ledgered; the first reply stands
        from kgspin_core.surface.refusal import record_swallow
        record_swallow('flow.agentic_bindings._repair_if_noncompliant', exc)
        record.update(outcome=OUTPUT_SCHEMA_REPAIR_CALL_FAILED, error=f"{type(exc).__name__}: {str(exc)[:500]}")
        payload["schema_repair"] = record
        mark("output_schema_repair", "refused",
             f"{head}; the ONE repair call failed ({type(exc).__name__}: {str(exc)[:200]}) — REFUSED, the "
             f"first reply is parsed as it came",
             reason_code=OUTPUT_SCHEMA_REPAIR_CALL_FAILED, error=record["error"], **common)
        return text, (0, None, None)
    answers.append(_answer(result))
    second_text = getattr(result, "text", "") or ""
    tokens = (int(getattr(result, "tokens_used", 0) or 0), getattr(result, "prompt_tokens", None),
              getattr(result, "completion_tokens", None))
    second = check_reply(second_text, prompt.required_keys, prompt.stated_keys)
    record["repair_response_sha256"] = hashlib.sha256(second_text.encode("utf-8")).hexdigest()
    if second is None:
        record["outcome"] = OUTPUT_SCHEMA_REPAIRED
        payload["schema_repair"] = record
        mark("output_schema_repair", "applied",
             f"{head}; the ONE repair attempt (the template's schema_repair section, the structure "
             f"restated) returned a compliant reply, which is used",
             reason_code=OUTPUT_SCHEMA_REPAIRED, repair_response_sha256=record["repair_response_sha256"],
             repair_tokens=tokens[0], **common)
        return second_text, tokens
    use_repair = len(second.missing) < len(first.missing)
    record.update(outcome=OUTPUT_SCHEMA_NONCOMPLIANT, repair_violation=second.code,
                  repair_missing=list(second.missing), parsed="repair" if use_repair else "first")
    payload["schema_repair"] = record
    mark("output_schema_repair", "refused",
         f"{head}; the ONE repair attempt did not comply either ({second.code}: {', '.join(second.missing)}) — "
         f"REFUSED as {OUTPUT_SCHEMA_NONCOMPLIANT}: the {'repair' if use_repair else 'first'} reply (fewer "
         f"missing keys{'' if use_repair else ', or a tie'}) is parsed as it came and its yield is not a "
         f"model finding about the document",
         reason_code=OUTPUT_SCHEMA_NONCOMPLIANT, repair_violation=second.code, repair_missing=list(second.missing),
         parsed=record["parsed"], repair_response_sha256=record["repair_response_sha256"],
         repair_tokens=tokens[0], **common)
    return (second_text if use_repair else text), tokens


# ---------------------------------------------------------------------------
# agentic_consensus — N shots, a deterministic merge, a judge on the disputed edges
# ---------------------------------------------------------------------------


def _shot_backend(backend: Any, shot: Any) -> Any:
    """A caller-supplied backend may give each shot its own replica (``for_shot``
    — how a replay answers shot 2 differently from shot 1 on the same prompt)."""
    fork = getattr(backend, "for_shot", None)
    return fork(shot) if callable(fork) else backend


def agentic_consensus(state: FlowState, step: CompiledStep, ctx: RunContext):
    """Run every shot group's N full shots in parallel (each one
    complete ``agentic_extract`` pass, the SAME prompt), merge them
    deterministically, keep the edges ≥ k shots agree on, send each disputed
    edge (1 ≤ agreement < k) with its pooled evidence to the shared template's
    grade task, and hand the kept result to ``enforce_schema`` on the
    ``agentic_extraction`` port. Every kept relationship carries
    ``agreement`` ("a/N"), ``shots``, ``pooled_evidence`` and, when judged,
    ``judge_verdict`` / ``judge_reason``."""
    import concurrent.futures as cf

    from kgspin_core.flow.consensus import ConsensusError, merge_shots, parse_consensus, parse_verdict, pool_composition
    from kgspin_core.flow.declared_input import declared_input as _declared_input
    from kgspin_core.prompting import MissingField, PromptRefused, render
    from kgspin_core.prompting.render import effective_toggles

    sb = _sb()
    mark = lambda *a, **k: sb._mark(state, step, *a, **k)  # noqa: E731
    empty = lambda: sb._emit(agentic_extraction=state.put("agentic_extraction", []))  # noqa: E731
    _declared_input(state, step, policy_key=f"{step.capability.name}.template", value_used=step.knobs["template"],
                    reason=f"the consensus shots ran the flow's declared template {step.knobs['template']!r}")
    try:
        cfg = parse_consensus(step.knobs.get("consensus"))
    except ConsensusError as exc:
        mark("agentic_call", "refused", f"consensus: {exc}; the step emitted nothing", refusal=str(exc)[:500])
        return empty()
    # Every slot is bound BEFORE any call: an unbound slot refuses the run by
    # name (never a silent fallback to primary, never a partial consensus).
    bound: Dict[str, Tuple[Any, str, str, str]] = {}
    for slot in cfg.slots:
        backend, provider_ran, model_ran, why = resolve_slot(ctx, slot)
        if backend is None:
            mark("agentic_call", "refused",
                 f"consensus: {why}; the step is UNBOUND AT RUN TIME and emitted nothing",
                 model_slot=slot, refusal=why)
            return empty()
        bound[slot] = (backend, provider_ran, model_ran, why)
    bundle = sb._bundle(ctx)
    layout = state.one("layout_document")
    prompts, windows = [], []
    for gi, group in enumerate(cfg.groups):
        knobs = {"template": step.knobs["template"], "task": step.knobs["task"],
                 "profile": group.profile, "toggles": dict(group.toggles)}
        try:
            prompt = _Prompt(step, ctx, bundle, knobs=knobs)
            prompts.append(prompt)
            windows.append(prompt.windows(state, layout["text"]))
        except (MissingField, PromptRefused) as exc:
            mark("agentic_call", "refused",
                 f"consensus shot group {gi + 1}: the prompt cannot be rendered honestly — {exc}; the step "
                 f"emitted nothing", group=gi, refusal=str(exc)[:500])
            return empty()
    plan = [(gi, group) for gi, group in enumerate(cfg.groups) for _ in range(group.n)]
    pins = {slot: upstream_pin(b[0]) for slot, b in bound.items()}
    mark("agentic_call", "applied",
         f"consensus: {cfg.total_shots} shot(s) in {len(cfg.groups)} group(s) "
         + ", ".join(f"[{g.n} x slot {g.model_slot!r} -> {bound[g.model_slot][1]} {bound[g.model_slot][2]!r}"
                     f"{_pin_clause(bound[g.model_slot][1], pins[g.model_slot])}; profile {g.profile or 'none'}; "
                     f"{len(windows[gi])} window(s)]" for gi, g in enumerate(cfg.groups))
         + f"; keep agreement >= {cfg.k}; judge "
         + (f"on (slot {cfg.judge.model_slot!r}, task {cfg.judge.task}, the disputed edges)" if cfg.judge.enabled else "off")
         + f"; at most {cfg.max_parallel} in parallel; temperature 0",
         template=str(step.knobs["template"]), total_shots=cfg.total_shots, k=cfg.k,
         groups=[{"n": g.n, "model_slot": g.model_slot, "profile": g.profile or "",
                  "provider": bound[g.model_slot][1], "model": bound[g.model_slot][2],
                  "upstream_pin": pins[g.model_slot], "windows": len(windows[gi]),
                  "reproducible": _reproducible(bound[g.model_slot][1], pins[g.model_slot])}
                 for gi, g in enumerate(cfg.groups)],
         judge={"enabled": cfg.judge.enabled, "model_slot": cfg.judge.model_slot, "task": cfg.judge.task}
         if cfg.judge.enabled else {"enabled": False},
         max_parallel=cfg.max_parallel, **prompts[0].stamp)

    def run_shot(index: int):
        gi, group = plan[index]
        backend, provider_ran, model_ran, _ = bound[group.model_slot]
        buffered: List[Tuple[tuple, dict]] = []
        answers: List[Dict[str, Any]] = []
        started = time.perf_counter()
        payloads = _run_pass(prompt=prompts[gi], windows=windows[gi], backend=_shot_backend(backend, index),
                             provider_ran=provider_ran, model_ran=model_ran, prior=[], stamp=prompts[gi].stamp,
                             mark=lambda *a, **k: buffered.append((a, k)), shot={"shot": index, "group": gi},
                             answers=answers, refuse_if_all_failed=False)
        return payloads, buffered, answers, time.perf_counter() - started

    with cf.ThreadPoolExecutor(max_workers=cfg.max_parallel) as pool:
        results = list(pool.map(run_shot, range(cfg.total_shots)))
    # the shots' events, in SHOT order (they ran on worker threads)
    for (_gi, group), (_payloads, buffered, answers, _elapsed) in zip(plan, results):
        for args, kwargs in buffered:
            mark(*args, **kwargs)
        _note_llm(*bound[group.model_slot][:3], answers, slot=group.model_slot)
    shots = [r[0] for r in results]
    _calls = [p for shot in shots for p in shot]
    if _calls and all(p.get("error") for p in _calls):
        # Every call of every shot failed: refuse, as a single pass does (one failed shot among working ones
        # is ledgered and the others carry the run)
        raise ProviderCallsFailed(
            f"consensus: every one of the {len(_calls)} call(s) over {len(shots)} shot(s) failed; the last error: "
            f"{_calls[-1]['error'][:300]}; the run is refused")
    merge = merge_shots(shots, sb._normalize)
    total = merge.total_shots
    from kgspin_core.surface.refusal import record_cap  # injected into the consensus core
    for edge in merge.edges.values():
        # The pool names the object (and the subject) when the emitting chunks do; its make-up is ledgered
        edge.pooled_evidence, edge.pool_composition = pool_composition(edge, cfg.judge, record_cap=record_cap)
        if len(edge.shots) >= cfg.k:
            edge.kept_by = "agreement"
    disputed = [e for e in merge.edges.values() if not e.kept_by]
    judged = judge_calls = 0
    if cfg.judge.enabled and disputed:
        library = prompts[0].library
        grade = effective_toggles(library, cfg.judge.task)
        vocabulary = [v["token"] for v in grade.get("verdict_vocabulary") or ()]
        keep_tokens = set(cfg.judge.keep_verdicts or vocabulary[:1])
        jbackend, jprovider, jmodel, _ = bound[cfg.judge.model_slot]

        def judge_one(edge):
            if not edge.pooled_evidence:
                return None, "no sentence of the emitting chunks names either member; not sent", None, None
            try:
                text = render(library, prompts[0].fields, task=cfg.judge.task, toggles=grade, values={
                    "subject": edge.subject["text"], "predicate": edge.predicate, "object": edge.object["text"],
                    "passage": "\n".join(edge.pooled_evidence)}).text
            except (MissingField, PromptRefused) as exc:
                return None, f"not gradable: {exc}", None, None
            started = time.perf_counter()
            try:
                result = _shot_backend(jbackend, "judge").complete(text, temperature=0.0)
            except Exception as exc:  # noqa: BLE001 — ledgered; a failed judge call keeps nothing
                from kgspin_core.surface.refusal import record_swallow
                record_swallow('flow.agentic_bindings.agentic_consensus.judge_one', exc)
                return None, f"judge call failed: {type(exc).__name__}: {str(exc)[:200]}", text, None
            verdict, reason = parse_verdict(getattr(result, "text", "") or "", vocabulary)
            return verdict, reason, text, {"elapsed_s": round(time.perf_counter() - started, 3),
                                           "tokens_used": int(getattr(result, "tokens_used", 0) or 0),
                                           "tokens_in": getattr(result, "prompt_tokens", None),
                                           "tokens_out": getattr(result, "completion_tokens", None),
                                           "served_provider": getattr(result, "served_provider", None),
                                           "served_model": getattr(result, "served_model", None),
                                           "response_sha256": hashlib.sha256(
                                               (getattr(result, "text", "") or "").encode("utf-8")).hexdigest()}

        with cf.ThreadPoolExecutor(max_workers=cfg.max_parallel) as pool:
            verdicts = list(pool.map(judge_one, disputed))
        for edge, (verdict, reason, text, call) in zip(disputed, verdicts):
            judged += 1
            judge_calls += call is not None
            if call is not None:
                _note_llm(jbackend, jprovider, jmodel, [{"provider": call["served_provider"],
                                                         "model": call["served_model"]}], slot=cfg.judge.model_slot)
            edge.judge_verdict, edge.judge_reason = verdict, reason
            if verdict is not None and verdict in keep_tokens:
                edge.kept_by = "judge"
            mark("consensus_judge", "applied" if edge.kept_by else "refused",
                 f"{edge.subject['text']!r} {edge.predicate} {edge.object['text']!r} (agreement "
                 f"{len(edge.shots)}/{total}): {verdict or 'no verdict'} — {reason[:200]}; "
                 + ("KEPT" if edge.kept_by else "not kept"),
                 subject=edge.subject["text"], predicate=edge.predicate, object=edge.object["text"],
                 agreement=f"{len(edge.shots)}/{total}", verdict=verdict, judge_reason=reason[:500],
                 evidence_sentences=len(edge.pooled_evidence), pool_composition=edge.pool_composition,
                 prompt_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest() if text else None,
                 model_slot=cfg.judge.model_slot, provider=jprovider, model=jmodel, **(call or {}))
    kept_edges = [e for e in merge.edges.values() if e.kept_by]
    endpoints = {k for e in kept_edges for k in (e.key[0], e.key[2])}
    kept_entities = {k for k, e in merge.entities.items() if len(e.shots) >= cfg.k or k in endpoints}
    by_key = {e.key: e for e in kept_edges}
    # The merged payloads: one per distinct window, in first-seen (shot, window)
    # order, carrying every KEPT occurrence (shot order within a window), so the
    # enforcer sees exactly what a single pass would for n = 1 and counts support.
    merged: Dict[Tuple[int, str], Dict[str, Any]] = {}
    for shot_index, payloads in enumerate(shots):
        for payload in payloads:
            wkey = (int(payload.get("chunk_start", 0) or 0), str(payload.get("chunk_text", "")))
            out = merged.get(wkey)
            if out is None:
                out = {k: v for k, v in payload.items()
                       if k not in ("entities", "relationships", "updated_entity_map", "shot", "group")}
                out.update(entities=[], relationships=[], shots=[])
                merged[wkey] = out
            out["shots"].append(shot_index)
            for raw in payload.get("entities") or ():
                m = {"text": str(raw.get("text") or "").strip(), "entity_type": str(raw.get("entity_type") or "").strip()}
                if m["text"] and (sb._normalize(m["text"]), m["entity_type"]) in kept_entities:
                    out["entities"].append(raw)
            for raw in payload.get("relationships") or ():
                s_ = raw.get("subject") if isinstance(raw.get("subject"), Mapping) else {}
                o_ = raw.get("object") if isinstance(raw.get("object"), Mapping) else {}
                key = ((sb._normalize(str(s_.get("text") or "").strip()), str(s_.get("entity_type") or "").strip()),
                       str(raw.get("predicate") or "").strip(),
                       (sb._normalize(str(o_.get("text") or "").strip()), str(o_.get("entity_type") or "").strip()))
                edge = by_key.get(key)
                if edge is None:
                    continue
                note = {"agreement": f"{len(edge.shots)}/{total}", "shots": list(edge.shots),
                        "pooled_evidence": list(edge.pooled_evidence)}
                if edge.judge_verdict is not None or edge.judge_reason is not None:
                    note.update(judge_verdict=edge.judge_verdict, judge_reason=edge.judge_reason)
                out["relationships"].append(dict(raw, **note))
    # What the merge did not keep, one item each. A disputed
    # edge the judge graded is already per-item (`consensus_judge`); with the judge off it
    # was a count. An entity under k shots that no kept edge names was a count either way.
    _unkept: List[Dict[str, Any]] = []
    if not cfg.judge.enabled:
        _unkept.extend({"kind": "edge", "edge_subject": list(e.key[0]), "edge_predicate": e.key[1],
                        "edge_object": list(e.key[2]), "agreement": f"{len(e.shots)}/{total}",
                        "reason_code": "agreement_below_k", "rule": f"agentic_consensus.k={cfg.k}"}
                       for e in disputed)
    _unkept.extend({"kind": "entity", "surface": list(k_)[0] if isinstance(k_, tuple) else str(k_),
                    "entity_type": (list(k_)[1] if isinstance(k_, tuple) and len(k_) > 1 else None),
                    "agreement": f"{len(e_.shots)}/{total}", "reason_code": "agreement_below_k",
                    "rule": f"agentic_consensus.k={cfg.k}"}
                   for k_, e_ in merge.entities.items() if k_ not in kept_entities)
    if _unkept:
        state.signals.suppress(step.capability.name, "consensus_merge",
                               "an edge or entity proposed by fewer than k shots (and not kept by "
                               "the judge, or no judge) is not kept", _unkept)
    hist = merge.histogram()
    # The pools that still name no object although the emitting chunks do (0 by
    # construction, unless the cap cannot hold even the object's anchor sentence)
    object_missing = sum(1 for e in merge.edges.values()
                         if e.pool_composition.get("object_in_chunks") and not e.pool_composition.get("object_in_pool"))
    anchored = sum(1 for e in merge.edges.values() if e.pool_composition.get("roles", {}).get("object_anchor"))
    mark("consensus_merge", "applied" if kept_edges else "no_op",
         f"consensus merge over {total} shot(s): {len(merge.edges)} distinct edge(s) (agreement histogram "
         + ", ".join(f"{a}/{total}: {n}" for a, n in sorted(hist.items()))
         + f"); {sum(1 for e in kept_edges if e.kept_by == 'agreement')} kept by agreement >= {cfg.k}, "
         f"{sum(1 for e in kept_edges if e.kept_by == 'judge')} kept by the judge of {judged} disputed "
         f"({judge_calls} judge call(s)); {len(kept_entities)} of {len(merge.entities)} entit(ies) kept; evidence "
         f"pools: {anchored} carry the object's anchor sentence, {object_missing} name no object the chunks name",
         total_shots=total, k=cfg.k, distinct_edges=len(merge.edges),
         agreement_histogram={str(a): n for a, n in sorted(hist.items())},
         kept_by_agreement=sum(1 for e in kept_edges if e.kept_by == "agreement"),
         kept_by_judge=sum(1 for e in kept_edges if e.kept_by == "judge"),
         disputed=len(disputed), judged=judged, judge_calls=judge_calls,
         schema_repair=_repair_counts([p for payloads in shots for p in payloads]),
         entities=len(merge.entities), kept_entities=len(kept_entities),
         pools_with_object_anchor=anchored, pools_missing_object=object_missing,
         shot_elapsed_s=[round(elapsed, 3) for *_, elapsed in results])
    return sb._emit(agentic_extraction=state.put("agentic_extraction", list(merged.values())))


# ---------------------------------------------------------------------------
# enforce_schema — the vocabulary filter, and nothing else
# ---------------------------------------------------------------------------


def _enforcer(bundle: Any, eligibility: Any, self_reference_type: Optional[str]) -> Any:
    """THE enforcer (:class:`kgspin_core.prompting.Enforcer`) over the compiled
    vocabulary. A declared child type satisfies a seat that names its parent
    (legacy type_hierarchy), read from the eligibility tier map."""
    from kgspin_core.prompting import Enforcer, EnforcerConfig
    sb = _sb()
    parent_of: Dict[str, str] = {}
    for parent, children in (getattr(eligibility, "children_by_parent", None) or {}).items():
        for child in children:
            parent_of[child] = parent
    seats = {name: (tuple(rel.anchor_scan.get("source") or ()), tuple(rel.anchor_scan.get("target") or ()))
             for name, rel in bundle.relationships.items()}
    return Enforcer(types=set(sb._type_vocabulary(bundle)), seats=seats, parent_of=parent_of,
                    config=EnforcerConfig(self_reference_type=self_reference_type),
                    self_reference=tuple(bundle.protagonist.self_reference),
                    self_reference_sensitive=tuple(getattr(bundle.protagonist, "self_reference_sensitive", ())
                                                   or ()))


#: What a consensus merge attaches to a relationship it hands on;
#: enforce_schema carries these keys
#: onto the candidate, and admission onto the admitted edge. A relationship from
#: a single pass carries none of them, so its record is unchanged.
CONSENSUS_KEYS = ("agreement", "shots", "judge_verdict", "judge_reason", "pooled_evidence")


def _consensus_record(rel: Mapping[str, Any]) -> Dict[str, Any]:
    return {k: rel[k] for k in CONSENSUS_KEYS if k in rel}


def _malformed_endpoint(predicate: str, seat: str, value: Any):
    """The refusal for a relationship endpoint of the wrong SHAPE.

    Kind ``malformed_endpoint`` is counted under ``refused_other``; the detail
    names the seat, the predicate and the value's type plus a bounded preview, so
    the ledger line says what the model returned without carrying its answer.
    (Non-mapping records and entities never reach this step: ``agentic_extract``
    keeps only dict records when it parses the response.)
    """
    from kgspin_core.prompting import Refusal

    return Refusal("malformed_endpoint",
                   f"schema_enforcement refused malformed_endpoint: the {seat} of "
                   f"{predicate!r} is a {type(value).__name__} ({str(value)[:80]!r}), not a "
                   f"mapping with text and entity_type — the record is refused, the "
                   f"document goes on",
                   {"reason_code": "malformed_endpoint", "seat": seat, "predicate": predicate,
                    "value_type": type(value).__name__, "value_preview": str(value)[:80]})


#: the detail a sparse selection's containment check writes (T2, M3); the evidence_validated event names it
OUTSIDE_SHOWN_SENTENCES = "outside_shown_sentences"


def _contain_in_shown_sentences(verdict: Any, payload: Mapping[str, Any]) -> Any:
    """A SPARSE selection's window is the hull of the
    sentences shown, so a quote can be located in a sentence inside the hull that the model was NOT
    shown. Such a verdict becomes ``position_out_of_bounds`` with detail ``outside_shown_sentences``
    (an existing reason code: ``VALIDATOR_VERSION`` is unchanged). Any other payload is untouched."""
    if not payload.get("sparse_selection") or not getattr(verdict, "verified", False):
        return verdict
    span = verdict.source_span or verdict.quote_span
    shown = [(int(s), int(e)) for _i, s, e in payload.get("shown_sentences") or ()]
    if span is not None and any(s <= int(span[0]) and int(span[1]) <= e for s, e in shown):
        return verdict
    import dataclasses
    from kgspin_core.evidence.validate import POSITION_OUT_OF_BOUNDS, UNVERIFIED
    return dataclasses.replace(verdict, evidence_status=UNVERIFIED, reason=POSITION_OUT_OF_BOUNDS,
                               detail=OUTSIDE_SHOWN_SENTENCES)


class _EvidenceValidation:
    """Validate every relation enforce_schema keeps.

    ONE prepared text per
    document (the layout text every prompt window is cut from), built once;
    each kept relation's asserted evidence is validated against the window its
    model was shown, the verdict rides on the record under
    ``metadata.evidence_validation`` and one ``evidence_validated`` event per
    edge names it — with the predicate's bundle cue list under
    ``inputs.reads`` (contract 1.4). An ``unverified`` edge is KEPT.
    """

    def __init__(self, state: FlowState, step: CompiledStep, bundle: Any,
                 flow_chunks: Optional[Mapping[Tuple[str, str], Mapping[str, Any]]] = None,
                 services: Optional[Mapping[str, Any]] = None) -> None:
        from kgspin_core.evidence import PreparedText
        from kgspin_core.prompting import read_fields

        self._state, self._step, self._bundle = state, step, bundle
        # the run's declared subject, and the bundle's self-reference tokens (THE prompt field reader:
        # the list the prompt showed the model). An edge whose endpoint IS the subject is located in a sentence
        # that writes the subject as a self-reference ("we", "the Company") too.
        self._is_subject = _subject_surface_test(services, bundle) if services is not None else None
        names = _protagonist.declaration(services).names if self._is_subject is not None else ()
        self._names = frozenset(names)
        self._self_reference = tuple(names) + tuple(sorted(
            {str(x).strip() for x in read_fields(bundle, require_definitions=False).self_reference
             if str(x).strip()} - set(names), key=len, reverse=True)) if self._is_subject is not None else ()
        # the flow's chunks that carry an offset map, by (id, text): A3 places such a
        # chunk in the layout text when it is not a substring of it
        self._flow_chunks = dict(flow_chunks or {})
        layout = state.one("layout_document") if state.has("layout_document") else {}
        self._layout_text = str((layout or {}).get("text") or "")
        _dotless, _dotted = bundle.lists.abbreviation_masks(reader="_EvidenceValidation")
        self._dotless = frozenset(_dotless or ())
        self._dotted = frozenset(_dotted or ())
        self._prepared: Dict[str, Any] = {}
        self._make = lambda text: PreparedText(text, dotless_abbreviations=self._dotless,
                                               dotted_abbreviations=self._dotted)
        self._last_text = ""
        self.counts: Dict[str, int] = {}

    def text_at(self, a: int, b: int) -> str:
        return self._last_text[a:b]

    def _via_self_reference(self, verdict: Any, placed: Any, prepared: Any, window: Any, subject: str,
                            obj: str, cues: Tuple[Tuple[str, bool], ...]) -> Any:
        """A ``surface_missing`` verdict on an edge with the declared subject at an end is checked
        again with each declared name of the subject (the main entity, then its aliases), then each declared
        self-reference token, standing for that end: the same validator, the same quote; the first located one
        is the verdict, its detail naming the form. Containment, not truth."""
        from kgspin_core.evidence.validate import SURFACE_MISSING
        if verdict.verified or verdict.reason != SURFACE_MISSING or self._is_subject is None:
            return verdict
        ends = [(s, o) for s, o, at in ((None, obj, subject), (subject, None, obj)) if self._is_subject(at)]
        for s, o in ends:
            for token in self._self_reference:
                again = validate_agentic_relation(placed, prepared, window=window,
                                                  subject_surface=token if s is None else s,
                                                  object_surface=token if o is None else o, cues=cues)
                if again.verified:
                    import dataclasses
                    end = "subject" if s is None else "object"
                    via = SUBJECT_VIA_DECLARED_NAME if token in self._names else SUBJECT_VIA_SELF_REFERENCE
                    return dataclasses.replace(again, detail=f"{via}: the {end} end located as {token!r}")
        return verdict

    def __call__(self, record: Dict[str, Any], assertion: Mapping[str, Any], payload: Mapping[str, Any],
                 subject_surface: Any, object_surface: Any, cues: Tuple[Tuple[str, bool], ...]) -> Any:
        from kgspin_core.provenance.ledger_contract import read_keys

        predicate = str(record.get("predicate") or "")
        chunk = self._flow_chunks.get((str(payload.get("chunk_id")), str(payload.get("chunk_text", ""))))
        offsets = (chunk or {}).get("offsets")
        text, window, basis = evidence_window(payload, self._layout_text, chunk_offsets=offsets)
        prepared = self._prepared.get(text)
        if prepared is None:
            prepared = self._prepared.setdefault(text, self._make(text))
        self._last_text = text
        placed = window_assertion(assertion, payload, text, window, basis, chunk_offsets=offsets)
        verdict = validate_agentic_relation(
            placed, prepared, window=window, subject_surface=str(subject_surface or ""),
            object_surface=str(object_surface or ""), cues=cues)
        verdict = self._via_self_reference(verdict, placed, prepared, window, str(subject_surface or ""),
                                           str(object_surface or ""), cues)
        verdict = _contain_in_shown_sentences(verdict, payload)
        out = verdict.to_dict()
        record["metadata"] = {**dict(record.get("metadata") or {}), EVIDENCE_VALIDATION_KEY: out}
        key = f"{verdict.evidence_status}:{verdict.reason}"
        self.counts[key] = self.counts.get(key, 0) + 1
        _sb()._mark(
            self._state, self._step, EVIDENCE_VALIDATED_MECHANISM, "applied",
            f"{predicate!r} {record.get('subject')!r} -> {record.get('object')!r}: evidence "
            f"{verdict.evidence_status} ({verdict.reason}"
            + (f"; {verdict.detail}" if verdict.detail else "") + ") — "
            + ("the edge is kept and carries the verdict" if not verdict.verified
               else "the located sentence holds both surfaces (containment, not truth)"),
            predicate=predicate, subject=record.get("subject"), object=record.get("object"),
            chunk=payload.get("chunk"), template=str(payload.get("template", "")),
            evidence_status=verdict.evidence_status, reason_code=verdict.reason,
            doc_text_digest=verdict.doc_text_digest,
            window=list(window) if window is not None else None,
            source_span=out["source_span"], quote_span=out["quote_span"],
            subject_span=out["subject_span"], object_span=out["object_span"], cue_span=out["cue_span"],
            method=verdict.method, occurrences=verdict.occurrences, positions_agree=verdict.positions_agree,
            asserted=sorted(assertion), validator_version=out["validator_version"],
            # the M3 firewall refusal, by name, on the event (only this detail: every other verdict's event is
            # unchanged, so no existing ledger or decision chain moves)
            **({"detail": verdict.detail} if verdict.detail == OUTSIDE_SHOWN_SENTENCES else {}),
            # how the window was placed, when it is not the plain exact slice (A2/A3)
            **({"window_basis": basis} if basis in (WINDOW_NUMBERED, WINDOW_CHUNK_OFFSETS) else {}),
            **read_keys((f"relationships.{predicate}.cues", [spelling for spelling, _ in cues])))
        return verdict

    def summarise(self) -> None:
        """One run-level count of every kept edge by status and reason — the
        unverified count is always beside the verified one."""
        total = sum(self.counts.values())
        verified = sum(n for k, n in self.counts.items() if k.startswith("verified:"))
        _sb()._mark(
            self._state, self._step, "evidence_validation_summary", "applied" if total else "no_op",
            f"evidence validation: {verified} of {total} kept agentic edge(s) verified, "
            f"{total - verified} unverified and KEPT ("
            + (", ".join(f"{k}: {n}" for k, n in sorted(self.counts.items())) or "no edges")
            + f"); sentences split with the pack's {len(self._dotless)} dotless and {len(self._dotted)} "
            f"dotted abbreviation(s), as the layout splits them",
            edges=total, verified=verified, unverified=total - verified,
            by_reason=dict(sorted(self.counts.items())),
            prepared_texts=len(self._prepared),
            dotless_abbreviations=len(self._dotless), dotted_abbreviations=len(self._dotted))


def _assertion_formation(state: FlowState, *, rel: Mapping[str, Any], payload: Mapping[str, Any], subject: Any,
                         object: Any, offsets: Any,  # noqa: A002 - a seat name
                         quoted_at: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    """The evidence record of one relationship an LLM asserted: the text it read (its own quote where it gave one that
    stands in the window it was shown, else that window), the two names where they are written there, and no confidence
    - the model gave none for the relationship."""
    layout = str((state.one("layout_document") or {}).get("text") or "") if state.has("layout_document") else ""
    text, window, _basis = evidence_window(payload, layout, chunk_offsets=offsets)
    placed = window is not None and text == layout
    quote = str(relation_evidence_assertion(rel).get("quote") or "").strip()
    at = layout.find(quote, int(window[0]), int(window[1])) if placed and quote else -1
    support = None if not placed else (at, at + len(quote)) if at >= 0 else tuple(quoted_at or window)

    def written(surface: Any) -> Optional[Tuple[int, int]]:
        found = search_whole(layout[support[0]:support[1]], str(surface or "")) if support and surface else None
        return (support[0] + found.start(), support[0] + found.end()) if found else None
    return _sb()._formation(state, None, producer=_RP.PRODUCER_AGENTIC_PROPOSAL, element=_FM.NO_ELEMENT,
                            reason="agentic_assertion", confidence=None, basis=_FM.UNDECLARED, support=support,
                            subject=written(subject), object=written(object))


def _is_verified(record: Mapping[str, Any]) -> bool:
    """Does the evidence the record carries stand verified?"""
    from kgspin_core.evidence.validate import VERIFIED
    return ((record.get("metadata") or {}).get(EVIDENCE_VALIDATION_KEY) or {}).get("evidence_status") == VERIFIED


def _relation_cues(bundle: Any, predicate: str,
                   memo: Dict[str, Tuple[Tuple[str, bool], ...]]) -> Tuple[Tuple[str, bool], ...]:
    """``relationships.<predicate>.cues`` as ``(spelling, stem)`` pairs — the
    bundle's declared relation cues, the ONLY cue source (core ships none). A
    predicate that declares none (or is not a bundle relationship) reads ``()``."""
    if predicate not in memo:
        rel = bundle.relationships.get(predicate)
        memo[predicate] = cue_surfaces(rel.cues if rel is not None else None)
    return memo[predicate]


def enforce_schema(state: FlowState, step: CompiledStep, ctx: RunContext):
    sb = _sb()
    bundle = sb._bundle(ctx)
    types = set(sb._type_vocabulary(bundle))
    eligibility = ctx.services.get("children_by_parent") or bundle.ontology.eligibility
    enforcers: Dict[Optional[str], Any] = {}
    main_entity = str(ctx.services.get(sb.MAIN_ENTITY) or "").strip()
    protagonist_type = bundle.protagonist.declaration_type
    objects: Dict[str, TypedObject] = {}
    refused_types = refused_preds = refused_seats = refused_other = 0
    kept_entities = kept_rels = 0

    def refuse(refusal, payload) -> None:
        nonlocal refused_types, refused_preds, refused_seats, refused_other
        if refusal.kind == "entity_type":
            refused_types += 1
        elif refusal.kind == "predicate":
            refused_preds += 1
        elif refusal.kind == "seat":
            refused_seats += 1
        else:
            refused_other += 1
        sb._mark(state, step, "vocabulary_filter", "refused", refusal.reason,
                 **dict(refusal.detail), refusal_kind=refusal.kind, chunk=payload.get("chunk"))

    #: object id -> {type: [claims, of them in a relationship's seat, the first confidence given with one]}
    claims: Dict[str, Dict[str, List[Any]]] = {}

    def candidate(text: str, type_name: str, payload: Mapping[str, Any], enforcer: Any,
                  confidence: Any = None, seated: bool = False) -> Optional[TypedObject]:
        nonlocal kept_entities
        surface = str(text or "").strip()
        if not surface:
            return None
        refusal = enforcer.check_entity(surface, type_name)
        if refusal is not None:
            refuse(refusal, payload)
            return None
        written = surface
        if enforcer.is_self_reference(surface, type_name):
            # emit mode: a declared self-reference token IS the run's protagonist
            # (the same identity rule resolve_self_reference applies); with no
            # protagonist on the run it cannot be seated and is refused.
            if not main_entity or protagonist_type not in types:
                from kgspin_core.prompting import Refusal
                refuse(Refusal("self_reference", f"{surface!r} is a declared self-reference but the run "
                                                 f"names no protagonist to resolve it to — refused",
                               {"surface": surface, "entity_type": type_name}), payload)
                return None
            surface, type_name = main_entity, protagonist_type
        object_id = f"default:{sb._normalize(surface)}"
        obj = objects.get(object_id)
        if obj is None:
            attrs: Dict[str, Any] = {"surface": surface, "section_id": "default", "output_appearances": 0,
                                     "all_spans": [],
                                     "agentic_template": str(payload.get("template", ""))}
            obj = TypedObject(object_id=object_id, markers=MarkerArray(), attributes=attrs)
            objects[object_id] = obj
            kept_entities += 1
        found = search_whole(str(payload.get("chunk_text", "")), written)
        at = found.start() if found else -1
        span = _window_span(payload, at, len(written)) if at >= 0 else None
        if span is not None:
            spans = list(obj.attributes.get("all_spans") or [])
            if span not in spans:
                spans.append(span)
            obj.attributes = dict(obj.attributes, all_spans=spans, span=obj.attributes.get("span") or span)
        claim = claims.setdefault(object_id, {}).setdefault(type_name, [0, 0, None])
        claim[0] += 1
        claim[1] += seated
        if confidence is not None and claim[2] is None:
            try:
                claim[2] = float(confidence)
            except (TypeError, ValueError):
                pass
        obj.attributes = dict(obj.attributes, output_appearances=int(obj.attributes.get("output_appearances", 0)) + 1)
        return obj

    # THE CHUNK→DOCUMENT SEAM. A `chunk_source: flow` window IS a flow
    # chunk: its text joins sentences with one space, so `chunk_start + at`
    # drifts by whatever the document had between them and the
    # drift accumulates down the chunk. Such a window maps through the chunk's
    # own offset map; a match straddling a join has no document span. A
    # template window is a contiguous slice of the layout text, where
    # `start + at` is exact.
    flow_chunks = {(str(c.get("id")), str(c.get("text"))): c
                   for c in (state.get("chunk") if state.has("chunk") else ()) if c.get("offsets")}

    def _window_span(payload: Mapping[str, Any], at: int, length: int) -> Optional[Tuple[int, int]]:
        chunk = flow_chunks.get((str(payload.get("chunk_id")), str(payload.get("chunk_text", ""))))
        if chunk is not None:
            doc_at = sb._chunk_to_doc(chunk, at, length)
            return None if doc_at is None else (doc_at, doc_at + length)
        start = int(payload.get("chunk_start", 0) or 0)
        return (start + at, start + at + length)

    triples: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    validate = _EvidenceValidation(state, step, bundle, flow_chunks, services=ctx.services)
    cue_memo: Dict[str, Tuple[Tuple[str, bool], ...]] = {}
    for payload in state.get("agentic_extraction"):
        srt = payload.get("self_reference_type") or None
        if srt not in enforcers:
            enforcers[srt] = _enforcer(bundle, eligibility, srt)
        enforcer = enforcers[srt]
        for ent in payload.get("entities") or ():
            candidate(ent.get("text"), str(ent.get("entity_type") or "").strip(), payload, enforcer, ent.get("confidence"))
        for rel in payload.get("relationships") or ():
            pred = str(rel.get("predicate") or "").strip()
            refusal = enforcer.check_predicate(pred)
            if refusal is not None:
                refuse(refusal, payload)
                continue
            subj = rel.get("subject") or {}
            obj_ = rel.get("object") or {}
            # Refuse and ledger, never crash: an endpoint that is not a {text, entity_type} mapping
            # (a cheap model returned `"subject": "<surface>"`) is a malformed
            # candidate, refused by name like any other the filter rejects. The
            # record admits nothing; the document keeps its other candidates.
            bad = next(((seat, v) for seat, v in (("subject", subj), ("object", obj_))
                        if not isinstance(v, Mapping)), None)
            if bad is not None:
                refuse(_malformed_endpoint(pred, bad[0], bad[1]), payload)
                continue
            s_type = str(subj.get("entity_type") or "").strip()
            o_type = str(obj_.get("entity_type") or "").strip()
            refusal = enforcer.check_seats(pred, s_type, o_type)
            if refusal is not None:
                refuse(refusal, payload)
                continue
            s_obj = candidate(subj.get("text"), s_type, payload, enforcer, seated=True)
            o_obj = candidate(obj_.get("text"), o_type, payload, enforcer, seated=True)
            if s_obj is None or o_obj is None or s_obj.object_id == o_obj.object_id:
                continue
            key = (s_obj.object_id, pred, o_obj.object_id)
            held = triples.get(key)
            read = {"rel": rel, "payload": payload, "subject": subj.get("text"), "object": obj_.get("text"),
                    "offsets": (flow_chunks.get((str(payload.get("chunk_id")), str(payload.get("chunk_text", ""))))
                                or {}).get("offsets")}
            if held is not None:
                held["support"] += 1
                if payload.get("candidate_record") == "pre_module" or _is_verified(held):
                    _FM.add(held, _assertion_formation(state, **read))
                    continue
            else:
                kept_rels += 1
            if payload.get("candidate_record") == "pre_module":
                # main a65a214a1's record, exactly (the main_inline profile)
                triples[key] = {
                    "subject": s_obj.object_id, "predicate": pred, "object": o_obj.object_id,
                    "confidence": None, _RP.BASIS_KEY: _FM.UNDECLARED, "evidence": str(payload.get("chunk_text", ""))[:300],
                    "support": 1, "source": f"agentic:{payload.get('template', '')}",
                    "evidence_source": SOURCE_AGENTIC_PROPOSAL, "bound_on": [],
                    **_consensus_record(rel),
                    _FM.FORMATIONS_KEY: [_assertion_formation(state, **read)],
                }
                # main's record never read the model's evidence, so under this
                # profile the edge asserts none (validated all the same)
                validate(triples[key], {}, payload, subj.get("text"), obj_.get("text"),
                         _relation_cues(bundle, pred, cue_memo))
                continue
            assertion = relation_evidence_assertion(rel)
            quoted = str(assertion.get("quote") or "").strip()
            record = {
                "subject": s_obj.object_id, "predicate": pred, "object": o_obj.object_id,
                # the model's quoted sentence when the prompt asked for one
                # (evidence_required); else the chunk's head, as before
                "confidence": None, _RP.BASIS_KEY: _FM.UNDECLARED, "evidence": quoted or str(payload.get("chunk_text", ""))[:300],
                "evidence_origin": "model_quote" if quoted else "chunk_prefix",
                "support": 1, "source": f"agentic:{payload.get('template', '')}",
                "prompt_template": {k: payload.get(k) for k in ("template_id", "template_version", "template_sha256")},
                # The rel-evidence source: the model said the relation was there, so the
                # per-source floor that judges it is `agentic_proposal`. The model
                # gave no confidence, so the edge states none; having passed the
                # vocabulary filter it stands on any floor.
                "evidence_source": SOURCE_AGENTIC_PROPOSAL,
                "bound_on": [],
                **_consensus_record(rel),
            }
            verdict = validate(record, assertion, payload, subj.get("text"), obj_.get("text"),
                               _relation_cues(bundle, pred, cue_memo))
            _FM.add(record, _assertion_formation(state, **read, quoted_at=verdict.quote_span))
            if held is not None and not verdict.verified:
                _FM.join(held, record)
                continue                    # the edge keeps the evidence it was first given
            if held is not None:
                record[_FM.FORMATIONS_KEY] = held[_FM.FORMATIONS_KEY] + record[_FM.FORMATIONS_KEY]
            triples[key] = {**record, "support": held["support"]} if held is not None else record
            if not quoted and verdict.quote_span is not None and verdict.method == "positions":
                # positions alone, located: the edge's quote is the text they name
                # (the model's own assertion, read verbatim from the prepared text)
                a, b = verdict.quote_span
                triples[key]["evidence"] = validate.text_at(a, b)
                triples[key]["evidence_origin"] = "model_positions"
    validate.summarise()
    from kgspin_core.algebra import Derivation, EvidenceMarker
    from kgspin_core.algebra.observation import STATE_TYPED, Verdict
    from kgspin_core.flow.bindings import _calibrator
    calibrator = _calibrator(ctx) if objects else None
    markers = []
    for obj in objects.values():
        # The model's type is ONE settled claim from
        # source_id=agentic — raw_score = the model's confidence when it gave
        # one, else 1.0, marked so in the derivation — attached as the
        # candidate's only marker, and the verdict carries it, weighed at the
        # type's `evidence_weights.<T>.agentic`. No observation runs: no pooling,
        # no dominance test.
        # A name the model claimed as several types is the one it claimed most often; on a tie, the one it gave the
        # name in a relationship's seat (it was read there with what the name does), then the one it gave first.
        said = claims[obj.object_id]
        claim = max(said, key=lambda t: (said[t][0], said[t][1]))
        conf = said[claim][2]
        obj.attributes = dict(obj.attributes, agentic_type=claim)
        given = conf is not None
        score = float(conf) if given else 1.0
        score = min(1.0, max(0.0, score))
        marker = obj.markers.append(EvidenceMarker(
            source_id="agentic", family="agentic", type_name=claim, raw_score=score,
            derivation=Derivation("agentic_claim", detail={
                "score_source": "model confidence" if given else "absent - read as 1.0",
                "template": obj.attributes.get("agentic_template", "")})))
        markers.append(marker)
        # the claim is also the verdict's ONE counted typing vote, so every site that reads a type's evidence (the
        # admit per-type floor) reads the model's claim, not an empty count.
        vote = calibrator.calibrate(marker)
        obj.verdict = Verdict(state=STATE_TYPED, type_name=claim, reason="agentic_claim",
                              dominance=None, dominance_test="none", active_families=("agentic",),
                              distribution=((claim, vote.calibrated),), universe=((claim, vote.calibrated),),
                              locked=False,
                              counted=(vote,))
        state.register(obj)
    sb._mark(state, step, "vocabulary_filter", "applied",
             f"vocabulary filter (the ONLY agentic guard; kgspin_core.prompting.Enforcer): {kept_entities} "
             f"entit(ies) and {kept_rels} relationship(s) kept; refused {refused_types} entity type(s), "
             f"{refused_preds} predicate(s), {refused_seats} seat-type violation(s), {refused_other} other; "
             f"the model's type claim is carried as each candidate's verdict (reason agentic_claim) — "
             f"no observation ran",
             kept_entities=kept_entities, kept_relationships=kept_rels,
             refused_entity_types=refused_types, refused_predicates=refused_preds,
             refused_seat_types=refused_seats, refused_other=refused_other)
    return sb._emit(
        entity_candidate=state.put("entity_candidate", list(objects.values())),
        relationship_candidate=state.put("relationship_candidate", list(triples.values())),
        evidence_markers=markers,
    )


# ---------------------------------------------------------------------------
# resolve_self_reference — the identity rule on the agentic spine
# ---------------------------------------------------------------------------

#: ``resolved_by`` on a candidate whose surface is a FULLER FORM of the declared name
FULLER_FORM = f"{_document_names.JOINED_BY}{_document_names.CUT_FORM}"
#: the evidence-validation detail of a subject edge verified through a declared self-reference token
SUBJECT_VIA_SELF_REFERENCE = "subject_via_self_reference"
#: ... and through a declared name of the subject, when the edge's endpoint is a fuller form of it
SUBJECT_VIA_DECLARED_NAME = "subject_via_declared_name"


def _fuller_form_extra(surface: str, name: str, lead: frozenset, trail: frozenset) -> Optional[int]:
    """Agentic only. How many words ``surface`` adds around ONE whole-word occurrence of the declared
    ``name`` ("LucasArts Entertainment Company, LLC" around "LucasArts", "Dr. Sextus Barbour" around "Sextus
    Barbour"), or None when it is not a fuller form of it: the name is not in it, the surface IS the name, or an
    added word is written in lower case and is not declared decoration ("LucasArts games" names something else).
    The declared NAME only, never an alias: an alias such as a surname is contained in a relative's full name."""
    sb = _sb()
    occ = _protagonist.find_in_text(surface, [name])
    if len(occ) != 1 or sb._normalize(surface) == sb._normalize(name):
        return None
    extra = [w for w in re.split(r"[\s,]+", surface[:occ[0].start] + " " + surface[occ[0].end:]) if w]
    for w in extra:
        letters = [c for c in w if c.isalpha()]
        if letters and letters[0].islower() and sb._normalize(w) not in lead | trail:
            return None
    return len(extra)


def _subject_surface_test(services: Mapping[str, Any], bundle: Any) -> Optional[Callable[[str], bool]]:
    """Agentic only: is an edge endpoint's surface the run's declared subject (a declared name or alias,
    exactly or with declared decoration stripped, or a fuller form of the declared name)? None when the run
    declares no subject."""
    decl = _protagonist.declaration(services)
    if not decl.declared:
        return None
    sb = _sb()
    lead, trail = sb._strip_sets(bundle)
    without_title = sb._title_remover(bundle)

    def test(surface: str) -> bool:
        return bool(surface) and (_protagonist.match([surface], decl, lead, trail,
                                                     without_title=without_title) is not None
                                  or _fuller_form_extra(surface, decl.name, lead, trail) is not None)
    return test


#: The filer's DEFINED short name, bound on the agentic spine.
REGISTRANT_DEFINED_TERM = "registrant_defined_term"


def _bind_registrant_defined_terms(state: FlowState, step: CompiledStep, sb: Any, bundle: Any,
                                   protagonist: TypedObject, candidates: Sequence[TypedObject]) -> int:
    """The filing's defined term for its FILER ("Acme Holdings, Inc. ("Acme")", or
    "References … to “Acme,” “we,” … mean Acme Holdings, Inc.") IS the registrant.

    The deterministic spines bind it in ``register_doc_aliases`` (C7: the
    registrant's own parenthetical, by position; R1: a short form quoted before the
    registrant in one sentence). The agentic flows run no such step, so a model
    candidate written as the filer's short name stayed a node of its own and an
    admission gate could refuse it as a heading word. This reads
    the SAME two forms with the SAME helpers, for the registrant only, where its type's record lists ``defined_term``
    (:mod:`kgspin_core.flow.document_names`), and binds
    each term that names another candidate onto it (``resolves_to``,
    ``resolved_by="doc_alias:defined_term"``) — admission then re-canonicalises
    every edge bound on it, as it does for the fuller forms, under the fuller forms'
    type guard. Only this step's own mechanism is marked (``self_reference_registration``).
    Returns the number bound.
    """
    layout = state.one("layout_document") if state.has("layout_document") else {}
    text = str((layout or {}).get("text") or "")
    reg_surface = str(protagonist.attributes.get("surface", ""))
    if not text or not reg_surface:
        return 0
    by_norm: Dict[str, TypedObject] = {}
    for o in candidates:
        if o is protagonist or o.attributes.get(sb.RESOLVES_TO):
            continue
        by_norm.setdefault(sb._normalize(o.attributes.get("surface", "")), o)
    if not by_norm:
        return 0
    defined: Dict[str, Dict[str, TypedObject]] = {}
    positional: set = set()
    # C7, the registrant's own parenthetical: every quoted term in it, by position.
    ends = {int(sp[1]) for sp in (protagonist.attributes.get("all_spans") or ())}
    ends.update(m.end() for m in re.finditer(re.escape(reg_surface), text))
    for end in sorted(ends):
        j = end
        while j < len(text) and j - end < sb._DEFINED_TERM_GAP and text[j] in sb._DEFINED_TERM_GAP_CHARS:
            j += 1
        if j >= len(text) or text[j] != "(":
            continue
        close = text.find(")", j + 1, j + 2 + sb._DEFINED_TERM_MAX_CHARS)
        if close < 0:
            continue
        for q_term in sb._quoted_terms(text[j + 1:close].strip()):
            other = by_norm.get(sb._normalize(q_term))
            if other is not None and sb._is_short_form_of(q_term, reg_surface):
                defined.setdefault(other.object_id, {})[protagonist.object_id] = protagonist
                positional.add(other.object_id)
    # R1, a short form quoted before the registrant in one sentence.
    quoted_before = sb._registrant_terms_quoted_before(
        text, [protagonist], by_norm, {protagonist.object_id: protagonist}, defined)
    by_id = {o.object_id: o for o in candidates}
    ptype_declared = bundle.protagonist.declaration_type
    bound = 0
    for term_id in sorted(defined):
        term_obj = by_id.get(term_id)
        if term_obj is None or term_obj.attributes.get(sb.RESOLVES_TO):
            continue
        # The fuller forms' guard: a term whose claimed type is not the declared protagonist
        # type is not bound (a product written as the filer's short name stays a product).
        claimed = term_obj.verdict.type_name if term_obj.verdict is not None and term_obj.verdict.typed else ""
        if ptype_declared and claimed and claimed != ptype_declared:
            continue
        term_obj.attributes = dict(term_obj.attributes, resolves_to=protagonist.object_id,
                                   resolved_by=f"doc_alias:{sb.ALIAS_KIND_DEFINED_TERM}",
                                   referent=reg_surface, mention_id=term_obj.object_id)
        protagonist.attributes = dict(protagonist.attributes, mentions=int(protagonist.attributes.get(
            "mentions", 1)) + int(term_obj.attributes.get("mentions", 1)))
        # a mention an earlier step resolved onto the term carries the final identity
        for obj in candidates:
            if obj is not term_obj and obj.attributes.get(sb.RESOLVES_TO) == term_obj.object_id:
                obj.attributes = dict(obj.attributes, resolves_to=protagonist.object_id)
        bound += 1
        how = ("quoted before the registrant in one sentence" if term_id in quoted_before
               else "quoted in the parenthetical that follows the registrant")
        sb._mark(state, step, "self_reference_registration", "resolved",
                 f"{term_obj.attributes.get('surface')!r} is the filing's defined term for its filer "
                 f"{reg_surface!r} ({how}): its identity is now {protagonist.object_id!r} for admission "
                 f"and every edge bound on it, as register_doc_aliases binds it on the deterministic spines",
                 object_id=term_obj.object_id, resolved_to=protagonist.object_id,
                 reason_code=REGISTRANT_DEFINED_TERM)
    return bound


def resolve_self_reference(state: FlowState, step: CompiledStep, ctx: RunContext):
    """A declared self-reference surface IS the registrant.

    The other spines resolve self-references in evidence_anchors (fan-out) or
    at birth (ent-first). The agentic flows declare neither, so "the Company"
    arrived as its own node with degree 104 on the JNJ flash run. This step
    substitutes identity exactly as those sites do: ``resolves_to`` the
    protagonist candidate, ``resolved_by="self_reference"``; admission then
    vetoes the mention and re-canonicalises every edge bound on it. No
    evidence is emitted. No protagonist on the wire = a ledgered refusal.

    The tokens come from THE prompt field reader (kgspin_core.prompting), the
    same list the prompt's self-reference section showed the model.

    A DECLARED PROTAGONIST WRITTEN IN THE TEXT IS A CANDIDATE here too:
    when the model extracted no candidate that is the
    protagonist, THE shared search (:func:`kgspin_core.flow.protagonist.birth_declared`,
    the one ``evidence_anchors`` runs) looks for the declared names in the layout text
    the model read, and a candidate is born on them before any placeholder is created
    — typed by the protagonist declaration, as the placeholder is (the agentic spine
    runs no observation). A placeholder only when the search misses.
    """
    from kgspin_core.prompting import read_fields
    # `P.` (a local alias of the module), as spine_bindings calls it: the read-site
    # registry's call graph resolves it (dev report, Mechanism gaps)
    P = _protagonist
    sb = _sb()
    bundle = sb._bundle(ctx)
    tokens = sorted({str(x).strip() for x in read_fields(bundle, require_definitions=False).self_reference
                     if str(x).strip()}, key=len, reverse=True)

    def key_steps(obj: TypedObject) -> Tuple[str, ...]:
        """The key steps of the declared protagonist type, or of the type the model claimed when none is declared."""
        claimed = obj.verdict.type_name if obj.verdict is not None and obj.verdict.typed else ""
        return _document_names.steps_of(bundle, bundle.protagonist.declaration_type or claimed, sb._genre_id(ctx))

    lead, trail = sb._strip_sets(bundle)
    # The run's REGISTRANT. The bundle is domain-level, so it cannot name one.
    decl = P.declaration(ctx.services)
    candidates = [o for o in state.get("entity_candidate") if not o.attributes.get(sb.RESOLVES_TO)]
    # a `case: sensitive` token is a self-reference only as written; with none, the folded set test
    is_self_reference = _src_case.declared_test(
        tokens, getattr(bundle.protagonist, "self_reference_sensitive", ()) or (), sb._normalize)
    # THE shared resolution (`flow/protagonist.py`), the same one the
    # deterministic spine runs in evidence_anchors. A declared protagonist no
    # candidate is becomes a PLACEHOLDER, and "the Company" resolves onto it.
    without_title = sb._title_remover(bundle)
    chosen = P.match([o.attributes.get("surface", "") for o in candidates], decl, lead, trail, is_self_reference,
                     without_title=without_title)
    # did the MODEL write a declared name as a candidate of its own? (the name behind a title is a fuller form of it)
    model_named_it = chosen is not None and chosen.basis != P.UNTITLED
    born: Optional[TypedObject] = None
    if chosen is None and decl.declared:
        # ...unless the text WRITES a declared name: the shared search, before any placeholder
        born = P.birth_declared(state, step, bundle, decl, candidates, P.whole_text(),
                                typed_by="no marker: the agentic spine types it by the protagonist declaration")
        if born is not None:
            candidates.append(born)
            chosen = P.match([o.attributes.get("surface", "") for o in candidates], decl, lead, trail,
                             is_self_reference, without_title=without_title)
    # when the model never wrote the declared name as a candidate of its own, its FULLER
    # FORMS of it ("LucasArts Entertainment Company, LLC", "Dr. Sextus Barbour") are its names for the subject. The
    # fewest-words one IS the subject when nothing else is (the birth search refuses an occurrence inside a
    # candidate); every other one binds to the subject where the type's document_name_matching lists `cut_form` (the
    # declared name is the form the model wrote only inside longer ones). A fuller form whose claimed type is not the declared
    # protagonist type does not bind. When the model wrote the name itself, its fuller forms are its own nodes.
    fuller: List[Tuple[int, Tuple[int, int], int, TypedObject]] = []
    if decl.declared and not model_named_it:
        ptype_declared = bundle.protagonist.declaration_type
        for i, o in enumerate(candidates):
            if o is born:
                continue
            n = _fuller_form_extra(str(o.attributes.get("surface", "")), decl.name, lead, trail)
            claimed = o.verdict.type_name if o.verdict is not None and o.verdict.typed else ""
            if n is None or (ptype_declared and claimed and claimed != ptype_declared):
                continue
            fuller.append((n, tuple(o.attributes.get("span") or (1 << 62, 0)), i, o))
        fuller.sort(key=lambda r: (r[0], r[1], r[2]))
        if chosen is None and fuller:
            _n, _span, i, o = fuller.pop(0)
            chosen = P.Match(i, str(o.attributes.get("surface", "")), decl.name, FULLER_FORM, True, len(fuller) + 1)
    placeholder_obj: Optional[TypedObject] = None
    if chosen is not None:
        protagonist: Optional[TypedObject] = candidates[chosen.index]
    elif decl.declared:
        placeholder_obj = state.register(P.placeholder(decl))
        protagonist = placeholder_obj
    else:
        protagonist = None
    P.record(state, step, decl,
             outcome=(P.MATCHED_CANDIDATE if chosen is not None else
                      P.PLACEHOLDER_CREATED if placeholder_obj is not None else P.NONE_DECLARED),
             chosen=chosen, candidates=len(candidates),
             born_by=P.PROTAGONIST_DECLARATION if born is not None and protagonist is born else None,
             protagonist_id=protagonist.object_id if protagonist is not None else None)
    if protagonist is not None:
        P.stamp(protagonist, decl, placeholder_=placeholder_obj is not None)
        for _n, _span, _i, obj in fuller:
            if obj is protagonist or _document_names.CUT_FORM not in key_steps(obj):
                continue
            obj.attributes = dict(obj.attributes, resolves_to=protagonist.object_id, resolved_by=FULLER_FORM,
                                  referent=protagonist.attributes.get("surface"), mention_id=obj.object_id)
            protagonist.attributes = dict(protagonist.attributes, mentions=int(protagonist.attributes.get(
                "mentions", 1)) + int(obj.attributes.get("mentions", 1)))
            sb._mark(state, step, "self_reference_registration", "resolved",
                     f"{obj.attributes.get('surface')!r} is a fuller form of the declared name {decl.name!r}: its "
                     f"identity is now {protagonist.object_id!r} for admission and every edge bound on it",
                     object_id=obj.object_id, resolved_to=protagonist.object_id, reason_code=FULLER_FORM)
        # The filer's DEFINED short name is the registrant too (a term the filing defines for it).
        if _document_names.DEFINED_TERM in key_steps(protagonist):
            _bind_registrant_defined_terms(state, step, sb, bundle, protagonist, candidates)
    # The born candidate goes on the wire whatever follows (it is a candidate of its
    # own, located by its spans), typed by the declaration.
    wire: List[TypedObject] = []
    wire_markers: List[Any] = []

    def done(objs: Sequence[TypedObject] = (), markers: Sequence[Any] = ()):
        out = wire + list(objs)
        if not out:
            return sb._emit()
        return sb._emit(entity_candidate=state.put("entity_candidate", out),
                        evidence_markers=wire_markers + list(markers))

    def typed_by_declaration(obj: TypedObject, what: str):
        """``(marker, None)`` or ``(None, refusal reason)``: the declaration's type on
        ``obj`` — marker and verdict, the way enforce_schema sets the model's claim."""
        from kgspin_core.algebra import Derivation, EvidenceMarker
        from kgspin_core.algebra.observation import STATE_TYPED, Verdict
        from kgspin_core.flow.bindings import _calibrator
        # A bundle that declares no protagonist type: the type the model CLAIMED for
        # the earliest mention that resolved onto it (its only evidence).
        ptype = bundle.protagonist.declaration_type
        typed_by = "protagonist.declaration_type"
        if not ptype:
            # sorted by span only (a stable sort keeps candidate order on a tie: two spanless mentions are
            # common, and the objects themselves have no order)
            firsts = sorted(((tuple(o.attributes.get("span") or (1 << 62, 0)), o) for o in candidates
                             if o.attributes.get(sb.RESOLVES_TO) == obj.object_id
                             and o.verdict is not None and o.verdict.typed), key=lambda t: t[0])
            ptype = firsts[0][1].verdict.type_name if firsts else ""
            typed_by = "resolved_mention_claim"
        if not ptype:
            return None, (f"the protagonist {what} {decl.name!r} has no type: the bundle declares no "
                          f"protagonist.declaration_type and no resolved mention carries a claimed type; it is "
                          f"not put on the wire")
        marker = obj.markers.append(EvidenceMarker(
            source_id="protagonist:declaration_type", family="master_data", type_name=ptype,
            raw_score=1.0, derivation=Derivation("protagonist_declaration",
                                                 detail={"declared": ptype, "typed_by": typed_by})))
        # the declaration is also the verdict's ONE counted typing vote, weighed at the type's
        # `evidence_weights.<T>.master_data`, so the admit per-type floor reads it instead of an empty count
        vote = _calibrator(ctx).calibrate(marker)
        obj.verdict = Verdict(state=STATE_TYPED, type_name=ptype, reason="protagonist_declaration",
                              dominance=None, dominance_test="none", active_families=("master_data",),
                              distribution=((ptype, vote.calibrated),), universe=((ptype, vote.calibrated),),
                              locked=False,
                              counted=(vote,))
        obj.attributes = dict(obj.attributes, agentic_type=ptype)
        return marker, None

    def put_born() -> None:
        if born is None:
            return
        marker, why = typed_by_declaration(born, "candidate")
        if why is not None:
            sb._mark(state, step, "self_reference_registration", "refused", why,
                     object_id=born.object_id, reason_code="protagonist_candidate_untyped")
            return
        wire.append(born)
        if marker is not None:
            wire_markers.append(marker)

    if not tokens:
        sb._mark(state, step, "self_reference_registration", "no_op",
                 "the bundle declares no self-reference surfaces; nothing to resolve")
        put_born()
        return done()
    if protagonist is None:
        sb._mark(state, step, "self_reference_registration", "refused",
                 f"the run declares no protagonist; {len(tokens)} declared "
                 f"self-reference surface(s) stay unresolved",
                 tokens=len(tokens), main_entity=decl.name)
        return done()
    resolved = 0
    for obj in candidates:
        if obj is protagonist:
            continue
        if is_self_reference(obj.attributes.get("surface", "")):     # was an undefined name (7bad1ff71)
            obj.attributes = dict(obj.attributes, resolves_to=protagonist.object_id,
                                  resolved_by="self_reference", referent=protagonist.attributes.get("surface"),
                                  mention_id=obj.object_id)
            protagonist.attributes = dict(protagonist.attributes, is_protagonist=True,
                                          mentions=int(protagonist.attributes.get("mentions", 1)) + int(obj.attributes.get("mentions", 1)))
            resolved += 1
            sb._mark(state, step, "self_reference_registration", "resolved",
                     f"{obj.attributes.get('surface')!r} is a declared self-reference: its identity is now "
                     f"{protagonist.object_id!r} for admission and every edge bound on it",
                     object_id=obj.object_id, resolved_to=protagonist.object_id)
    sb._mark(state, step, "self_reference_registration", "applied" if resolved else "no_op",
             f"{resolved} declared self-reference mention(s) resolved to the protagonist "
             f"{protagonist.object_id!r} ({len(tokens)} declared surface(s))",
             resolved=resolved, tokens=len(tokens), protagonist=protagonist.object_id)
    put_born()
    if placeholder_obj is None:
        return done()
    first = P.first_mention_span(candidates, placeholder_obj.object_id)
    if first is None:
        # a placeholder nothing in the text attests stays off the wire (C5: a
        # candidate is located by its span; its only locator is a mention)
        sb._mark(state, step, "self_reference_registration", "refused",
                 f"the protagonist placeholder {decl.name!r} has no located self-reference "
                 f"mention, so nothing in the text attests it; it is not put on the wire",
                 object_id=placeholder_obj.object_id, reason_code=P.PLACEHOLDER_WITHOUT_MENTIONS)
        return done()
    # TYPED BY THE DECLARATION, as the deterministic spine types it
    # (register_doc_aliases' `protagonist_declaration` marker): the agentic
    # spine runs no observation, so the verdict is set here, the way
    # enforce_schema sets the model's claim on every other candidate.
    marker, why = typed_by_declaration(placeholder_obj, "placeholder")
    if why is not None:
        sb._mark(state, step, "self_reference_registration", "refused", why,
                 object_id=placeholder_obj.object_id, reason_code="protagonist_placeholder_untyped")
        return done()
    placeholder_obj.attributes = dict(placeholder_obj.attributes, span=first)
    return done([placeholder_obj], [marker] if marker is not None else [])


def select_prose(state: FlowState, step: CompiledStep, ctx: RunContext):
    """Keep the sentences with a
    relationship signal or at least ``min_candidate_mentions`` candidate mentions (hy-c25), plus ``context_sentences``
    of context, read from another run's ``post_typing`` state export (run service
    ``prose_selection_source``: a path; its sha256 is ledgered). Lock-free: no model runs here.
    A missing source or a failed guard REFUSES and emits no selection (the agentic step then
    refuses too: a selection that silently fell back to the whole text would be a different arm)."""
    sb = _sb()
    from kgspin_core.flow import prose_selector as ps
    from kgspin_core.prompting.numbered import SentenceIndex

    layout = state.one("layout_document")
    text = str(layout.get("text") or "")
    k_min, k_ctx = step.knobs.get("min_candidate_mentions"), step.knobs.get("context_sentences")
    services = ctx.services if hasattr(ctx, "services") else {}
    source = services.get(ps.SELECTION_SOURCE)
    if not source:
        sb._mark(state, step, "prose_selection", "refused",
                 f"select_prose: the run names no selection source (service {ps.SELECTION_SOURCE!r}); "
                 f"nothing selected", reason_code="no_selection_source")
        return sb._emit()
    masks = (ctx.services["bundle"].lists.abbreviation_masks(reader="select_prose") if "bundle" in services
             else ((), ()))
    idx = SentenceIndex(text,
                        dotless_abbreviations=frozenset(masks[0] or ()),
                        dotted_abbreviations=frozenset(masks[1] or ()))
    try:
        signals = ps.load_source(source, layout_text=text, engine_src_digest=services.get(ps.SELECTION_ENGINE))
        chosen = ps.select_sentences([(s.start, s.end) for s in idx.sentences],
                                     candidate_mentions=signals.candidate_mentions,
                                     rel_signal_sentences=signals.rel_signal_sentences,
                                     min_candidate_mentions=k_min, context_sentences=k_ctx)
    except ps.SelectionRefused as exc:
        sb._mark(state, step, "prose_selection", "refused", f"select_prose: {exc}; nothing selected",
                 reason_code="selection_refused", source=str(source), refusal=str(exc)[:500])
        return sb._emit()
    record = ps.selection_record(idx.sentences, chosen, signals, min_candidate_mentions=k_min,
                                 context_sentences=k_ctx)
    sb._mark(state, step, "prose_selection", "applied" if chosen["kept"] else "no_op",
             f"select_prose: kept {len(chosen['kept'])} of {chosen['total']} sentence(s) "
             f"({chosen['kept_share']:.1%}): {len(chosen['seeds_rel_signal'])} with a relationship signal, "
             f"{len(chosen['seeds_candidate_mentions'])} with >= {k_min} candidate mention(s), +-{k_ctx} context; "
             f"source "
             f"{signals.sha256[:12]}",
             **{k: v for k, v in record.items() if k != "sentences"})
    return sb._emit(prose_selection=state.put("prose_selection", [record]))


def agentic_correct(state: FlowState, step: CompiledStep, ctx: RunContext):
    """Show the model a PRIOR extraction of each chunk
    (run service ``prior_extraction_source``: the A0 extract's path) beside the numbered chunk, and read
    back drops (each with a reason) and adds (each with located evidence, validated by the evidence validator).

    Emits ONE ``correction_record``; never a mutated extract, nothing to any store. The extract is read
    through a read-only handle, its sha256 pinned in ``<doc>.a0.sha256`` BEFORE the first call and
    recomputed AFTER the last: a change is a refusal (``prior_extraction_changed``) the runner exits on.
    Every refusal emits a record whose ``status`` names it, so a refused corrector never reads as a
    corrector that found nothing to correct."""
    sb = _sb()
    from kgspin_core.flow import corrector as cr
    from kgspin_core.prompting import MissingField, PromptRefused

    def refuse(code: str, why: str, **extra: Any):
        sb._mark(state, step, "agentic_correction", "refused", f"agentic_correct: {why}; nothing corrected",
                 reason_code=code, **extra)
        return sb._emit(correction_record=state.put("correction_record", [{"status": code, "reason": why,
                                                                            **extra}]))

    bundle = sb._bundle(ctx)
    try:
        prompt = _Prompt(step, ctx, bundle)
    except (MissingField, PromptRefused) as exc:
        return refuse("prompt_refused", f"template {step.knobs['template']!r}: {exc}")
    if prompt.task != "correct" or not prompt.toggles.get("prior_extraction"):
        return refuse("not_a_correct_pass", f"the step renders task {prompt.task!r} with prior_extraction "
                      f"{bool(prompt.toggles.get('prior_extraction'))}; agentic_correct needs task correct and "
                      f"toggles.prior_extraction true")
    if not prompt.numbered or prompt.toggles.get("evidence_shape") != "quote_and_positions":
        return refuse("evidence_unlocatable", "an add's evidence is validated by sentence number and positions, "
                      "so the pass needs chunk_layout numbered_sentences and evidence_shape quote_and_positions")
    services = ctx.services if hasattr(ctx, "services") else {}
    source = services.get(cr.PRIOR_SOURCE)
    if not source:
        return refuse("no_prior_extraction", f"the run names no prior extract (service {cr.PRIOR_SOURCE!r})")
    try:
        prior = cr.read_prior(source)
        sidecar = cr.pin_prior(prior)
    except cr.PriorRefused as exc:
        return refuse("prior_extraction_refused", str(exc), source=str(source))
    layout_text = str(state.one("layout_document").get("text") or "")
    try:
        windows = prompt.windows(state, layout_text)
    except PromptRefused as exc:
        return refuse("no_windows", str(exc), source=prior.path, source_sha256=prior.sha256)
    starts = [s.start for s in prompt._sentence_index.sentences] if prompt._sentence_index is not None else []
    edges = cr.prior_edges(prior.doc, layout_text, starts)
    spans = [tuple(w.view.span) if getattr(w.view, "span", None) else (0, 0) for w in windows]
    per_window = cr.assign_edges(edges, spans)
    backend, provider_ran, model_ran, why = resolve_backend(ctx)
    if backend is None:
        return refuse("no_provider", f"no LLM provider ({why})", source=prior.path, source_sha256=prior.sha256)
    stamp = dict(prompt.stamp, prior_extraction_sha256=prior.sha256)
    sb._mark(state, step, "agentic_correction", "applied",
             f"agentic_correct: prior extract {Path(prior.path).name} sha {prior.sha256[:12]} pinned in "
             f"{sidecar.name}; {len(edges)} prior relationship(s) over {len(windows)} window(s); provider "
             f"{provider_ran} ({why}), model {model_ran!r}, temperature 0",
             source=prior.path, source_sha256=prior.sha256, sidecar=str(sidecar), prior_edges=len(edges),
             chunks=len(windows), provider=provider_ran, model=model_ran, toggles=dict(prompt.toggles), **stamp)
    answers: List[Dict[str, Any]] = []
    payloads = _run_pass(prompt=prompt, windows=windows, backend=backend, provider_ran=provider_ran,
                         model_ran=model_ran, prior=[], stamp=stamp, answers=answers,
                         mark=lambda *a, **k: sb._mark(state, step, *a, **k),
                         window_values=lambda i, _w: {"prior_extraction_block": cr.prior_block(per_window[i])},
                         parse_reply=cr.parse_reply)
    _note_llm(backend, provider_ran, model_ran, answers)
    unchanged, sha_now = cr.verify_prior(prior)
    if not unchanged:
        return refuse("prior_extraction_changed", f"the prior extract hashed {prior.sha256[:12]} before the run "
                      f"and {sha_now[:12]} after (sidecar {sidecar.name})", source=prior.path,
                      source_sha256=prior.sha256, source_sha256_after=sha_now)
    validate = _EvidenceValidation(state, step, bundle)
    memo: Dict[str, Tuple[Tuple[str, bool], ...]] = {}
    drops, drops_refused, adds, adds_refused = [], [], [], []
    for i, payload in enumerate(payloads):
        checked = cr.check_reply(payload.get("correction") or {}, per_window[i])
        for d in checked["drops"]:
            drops.append(dict(d, chunk=i))
        for r in checked["drops_refused"] + checked["adds_refused"]:
            (drops_refused if r["reason"].startswith("drop") else adds_refused).append(dict(r, chunk=i))
        for a in checked["adds"]:
            record = {"subject": a["subject"]["text"], "predicate": a["predicate"], "object": a["object"]["text"],
                      "source_id": "agentic_correction"}
            verdict = validate(record, a["evidence"], payload, a["subject"]["text"], a["object"]["text"],
                               _relation_cues(bundle, a["predicate"], memo))
            out = verdict.to_dict()
            span = verdict.quote_span or verdict.source_span
            adds.append(dict(a, chunk=i, source_id="agentic_correction", evidence_validation=out,
                             layout_span=[int(span[0]), int(span[1])] if span is not None else None))
    for r in drops_refused + adds_refused:
        sb._mark(state, step, "agentic_correction", "refused",
                 f"agentic_correct: chunk {r['chunk'] + 1} item {r['index']} refused ({r['reason']}); not used",
                 reason_code=r["reason"], chunk=r["chunk"], index=r["index"])
    counts = {"prior_edges": len(edges), "drops": len(drops), "drops_refused": len(drops_refused),
              "adds": len(adds), "adds_refused": len(adds_refused),
              "adds_verified": sum(1 for a in adds if a["evidence_validation"].get("evidence_status") == "verified"),
              "chunks_failed": sum(1 for p in payloads if p.get("error"))}
    sb._mark(state, step, "agentic_correction", "applied" if (drops or adds) else "no_op",
             f"agentic_correct: {counts['drops']} drop(s) kept, {counts['drops_refused']} refused; {counts['adds']} "
             f"add(s) kept ({counts['adds_verified']} with verified evidence), {counts['adds_refused']} refused; "
             f"prior extract unchanged (sha {prior.sha256[:12]})", **counts, source_sha256=prior.sha256)
    record = {"status": "applied", "source": prior.path, "source_sha256": prior.sha256, "sidecar": str(sidecar),
              "a0_unchanged": True, "counts": counts, "drops": drops, "drops_refused": drops_refused,
              "adds": adds, "adds_refused": adds_refused, "stamp": stamp,
              "chunks": [{k: p.get(k) for k in ("chunk", "chunk_id", "prompt_sha256", "response_sha256", "model",
                                                 "tokens_used", "error")} for p in payloads]}
    return sb._emit(correction_record=state.put("correction_record", [record]))


AGENTIC_BINDINGS = (Bindings().bind("agentic_extract", agentic_extract).bind("enforce_schema", enforce_schema)
                    .bind("select_prose", select_prose).bind("agentic_correct", agentic_correct)
                    .bind("resolve_self_reference", resolve_self_reference)
                    .bind("agentic_consensus", agentic_consensus))


def bind_agentic(bindings: Bindings) -> Bindings:
    return bindings.extend(AGENTIC_BINDINGS)
