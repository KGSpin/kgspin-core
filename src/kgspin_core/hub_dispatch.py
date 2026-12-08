"""4-Hub dispatch helpers for V8 Control Plane extraction.

wired the 4 hook points in ``_post_dispatch.py`` + ``run_pipeline``
against these helpers. moves them here from the (deleted)
``registry.py`` module as part of the "Core is the Extraction Engine;
Admin is the Registry Sovereign" separation.

Contracts:

- **Bundle-list-order dispatch.** Each helper iterates the caller-provided
  ``list[RegisteredPlugin]`` in order. No implicit sorting.
- **REQ-001 isinstance guard.** Before calling a plugin's hook method, each
  helper asserts ``isinstance(entry.plugin, <ExpectedHub>)``. Non-matching
  plugins skip with ERROR log + failure-counter increment. Defends against
  hand-constructed ``RegisteredPlugin`` objects (test fixtures, forked
  resolvers) that bypass ``PluginResolver.resolve``'s hub validation.
- **Permissive-on-failure.** Plugin exceptions caught, logged at ERROR with
  name + version + hook + traceback, counter incremented, pass-through.
- **None = drop** (Normalization only), **False = drop** (Sieve any-false).
- **No-whole-cloth** (Synthesis): output entities must trace to input.
"""

from __future__ import annotations

import logging
from typing import Any

from kgspin_interface import DocumentMetadata, PluginContext
from kgspin_interface.plugin import (
    DocumentPlugin,
    FlowIdentity,
    NormalizationPlugin,
    SievePlugin,
    SynthesisPlugin,
)

from kgspin_core.plugin_metrics import increment_plugin_failure
from kgspin_core.plugin_resolver import PluginContractViolation, RegisteredPlugin

logger = logging.getLogger(__name__)


def flow_identity_of(artifact: Any) -> FlowIdentity:
    """The run's five-part identity, read off the artifact by its YAML names."""
    # the pack identity went with the old pack shape: the list-field header records the lists
    return FlowIdentity(
        domain=artifact.identity.domain,
        domain_version=artifact.identity.domain_version,
        schema_version=artifact.identity.bundle_schema_version,
        digest=artifact.compile_provenance.digest,
        linguistic_pack="",
    )


# ---------------------------------------------------------------------------
# PluginContext helper
# ---------------------------------------------------------------------------


_DEFAULT_DOCUMENT_METADATA = DocumentMetadata(
    mime_type="application/octet-stream",
    source_url="",
)


def build_plugin_context(
    artifact: Any,
    main_entity: str,
    source_document: str,
    document_metadata: dict[str, Any] | DocumentMetadata | None,
    chunk_id: str | None = None,
) -> PluginContext:
    """Build the interface's ``PluginContext`` for one extraction.

    ``artifact`` is the compiled artifact the run executes against — a
    :class:`~kgspin_core.flow.native_bundle.NativeBundle`. It is handed to the
    plugin as-is (never copied). The context's ``flow`` identity is built by
    :func:`flow_identity_of` from the artifact's YAML-named fields, all five of
    them, so no caller can assemble a partial identity.

    ``NativeBundle`` speaks the schema's own names, so it
    no longer satisfies kgspin-interface's ``CompiledArtifact`` protocol, whose
    members are the legacy accessor names, and ``FlowIdentity.of`` (which reads
    them) cannot be pointed at it. The protocol is renamed in kgspin-interface
    (docs/refactor/naming-parity/CONSUMER-MEMO.md); until then core fills the
    interface's model directly. That is not a shim: no name here answers for a
    legacy one.

    This once took the pre-cutover ``bundle_version`` /
    ``bundle_domain`` strings, which interface b05c8f8 (2026-09-07) retired
    in favour of ``artifact`` + ``flow``. The interface refused every
    context built here, and nothing in core noticed because no run path
    with a plugin was exercised. ``tests/test_plugin_context_contract_bug414.py``
    now pins the factory to the interface's field set.

    Accepts either a typed ``DocumentMetadata`` (pydantic BaseModel) or
    a loose ``dict``. Dicts are coerced by pulling known keys out; missing
    keys get placeholders so the contract stays non-optional at the callee.
    """
    if isinstance(document_metadata, DocumentMetadata):
        dm = document_metadata
    elif isinstance(document_metadata, dict):
        extras = {
            k: v
            for k, v in document_metadata.items()
            if k not in {"mime_type", "source_url", "fetch_timestamp", "etag"}
        }
        dm = DocumentMetadata(
            mime_type=document_metadata.get("mime_type", "application/octet-stream"),
            source_url=document_metadata.get("source_url", ""),
            fetch_timestamp=document_metadata.get("fetch_timestamp"),
            etag=document_metadata.get("etag"),
            extras=extras,
        )
    else:
        dm = _DEFAULT_DOCUMENT_METADATA

    return PluginContext(
        artifact=artifact,
        flow=flow_identity_of(artifact),
        main_entity=main_entity,
        source_document=source_document,
        document_metadata=dm,
        chunk_id=chunk_id,
    )


# ---------------------------------------------------------------------------
# Failure instrumentation
# ---------------------------------------------------------------------------


def _log_plugin_failure(
    plugin: RegisteredPlugin,
    hook: str,
    idx: int,
    exc: BaseException,
) -> None:
    """Emit the standardized ERROR-level log + increment failure counter.

    Attaches structured ``extra`` fields so operators running SIEM / log-search tools
    can filter on plugin_name / plugin_version / hook_name / exc_type
    without regex-parsing the message string.
    """
    logger.error(
        "plugin failure suppressed: name=%s version=%s hook=%s "
        "idx=%d exc_type=%s exc_msg=%s",
        plugin.name, plugin.version, hook, idx,
        type(exc).__name__, exc,
        exc_info=True,
        extra={
            "plugin_name": plugin.name,
            "plugin_version": plugin.version,
            "hook_name": hook,
            "hook_idx": idx,
            "exc_type": type(exc).__name__,
        },
    )
    increment_plugin_failure(plugin.name, hook)


def _log_hub_mismatch(plugin: RegisteredPlugin, hook: str, expected: type) -> None:
    """REQ-001 closure — ERROR log when a plugin wrapped
    into the wrong hub dispatcher is detected at dispatch time.

    PluginResolver.resolve validates hub subclass at resolution; this
    is the execution-time boundary defense against hand-constructed
    RegisteredPlugin fixtures that skip resolution.

    Attaches structured ``extra`` fields. Operators do not have to regex the message
    to identify which bundle needs regeneration.
    """
    logger.error(
        "plugin hub mismatch (REQ-001 guard): name=%s version=%s hook=%s "
        "expected=%s actual=%s — skipping plugin",
        plugin.name, plugin.version, hook,
        expected.__name__, type(plugin.plugin).__name__,
        extra={
            "plugin_name": plugin.name,
            "plugin_version": plugin.version,
            "hook_name": hook,
            "expected_hub": expected.__name__,
            "actual_class": type(plugin.plugin).__name__,
        },
    )
    increment_plugin_failure(plugin.name, hook)


# ---------------------------------------------------------------------------
# DocumentPlugin dispatch
# ---------------------------------------------------------------------------


def apply_document_preprocess_hooks(
    plugins: list[RegisteredPlugin],
    raw_content: bytes,
    context: PluginContext,
) -> str:
    """Chain DocumentPlugin hooks: each plugin takes the previous
    plugin's output re-encoded as bytes; final plugin returns str.

    Empty ``plugins`` list: return the bytes decoded as UTF-8.
    Failure: skip the offending plugin, carry previous output forward.
    REQ-001: isinstance(plugin, DocumentPlugin) guard.
    """
    if not plugins:
        return raw_content.decode("utf-8", errors="replace")

    # HALT-002: typed
    # PreprocessingError raised by a preprocessor plugin signals a
    # *data-integrity* failure (e.g., malformed HTML that the plugin
    # cannot transform without polluting the downstream LLM context).
    # This is a pipeline-boundary surface, not a
    # per-plugin permissive-skip case. Re-raise so the orchestrator
    # halts the document instead of delivering raw contaminated text.
    from kgspin_errors import PreprocessingError

    current: bytes = raw_content
    last_text: str | None = None
    for idx, entry in enumerate(plugins):
        if not isinstance(entry.plugin, DocumentPlugin):
            _log_hub_mismatch(entry, "preprocess_document", DocumentPlugin)
            continue
        try:
            out = entry.plugin.preprocess_document(current, context)
        except PreprocessingError:
            # Surface — do NOT swallow. Operators (and tests) rely on
            # this being a halt boundary per HALT-002.
            raise
        except Exception as exc:
            from kgspin_core.surface.refusal import record_swallow
            record_swallow('hub_dispatch.apply_document_preprocess_hooks', exc)
            _log_plugin_failure(entry, "preprocess_document", idx, exc)
            continue
        if not isinstance(out, str):
            logger.error(
                "plugin %s@%s returned non-str from preprocess_document: %r",
                entry.name, entry.version, type(out).__name__,
            )
            increment_plugin_failure(entry.name, "preprocess_document")
            continue
        last_text = out
        current = out.encode("utf-8")

    if last_text is None:
        return raw_content.decode("utf-8", errors="replace")
    return last_text


# ---------------------------------------------------------------------------
# NormalizationPlugin dispatch (REQ-001 fix site)
# ---------------------------------------------------------------------------


def apply_normalization_hooks(
    plugins: list[RegisteredPlugin],
    entities: list[Any],
    context: PluginContext,
) -> list[Any]:
    """Run NormalizationPlugin.normalize_entity across every entity for
    every plugin in bundle list order.

    Contracts:
      - REQ-001: isinstance(plugin, NormalizationPlugin) guard.
        Non-matching plugin skipped with ERROR log + counter.
      - ``None`` return drops the entity.
      - Plugin exceptions caught, logged at ERROR, counted; input entity
        passes through unchanged for that plugin.
      - Mutations emit DEBUG log tagged with plugin name+version.
    """
    current = list(entities)
    for entry in plugins:
        plugin = entry.plugin
        if not isinstance(plugin, NormalizationPlugin):
            _log_hub_mismatch(entry, "normalize_entity", NormalizationPlugin)
            continue
        next_inventory: list[Any] = []
        for idx, entity in enumerate(current):
            try:
                result = plugin.normalize_entity(entity, context)
            except Exception as exc:
                from kgspin_core.surface.refusal import record_swallow
                record_swallow('hub_dispatch.apply_normalization_hooks', exc)
                _log_plugin_failure(entry, "normalize_entity", idx, exc)
                next_inventory.append(entity)
                continue

            if result is None:
                logger.debug(
                    "plugin=%s version=%s action=dropped entity_idx=%d",
                    entry.name, entry.version, idx,
                )
                continue
            if result is not entity:
                logger.debug(
                    "plugin=%s version=%s action=mutated entity_idx=%d",
                    entry.name, entry.version, idx,
                )
            next_inventory.append(result)
        current = next_inventory
    return current


# ---------------------------------------------------------------------------
# SynthesisPlugin dispatch
# ---------------------------------------------------------------------------


def apply_synthesis_hooks(
    plugins: list[RegisteredPlugin],
    candidates: list[Any],
    context: PluginContext,
) -> list[Any]:
    """Chain SynthesisPlugin.synthesize_entities: each plugin receives
    the previous plugin's output. Enforces the no-whole-cloth contract.

    REQ-001: isinstance(plugin, SynthesisPlugin) guard.
    """
    if not plugins:
        return candidates

    current = candidates
    seen: set[int] = {id(c) for c in candidates}
    for idx, entry in enumerate(plugins):
        if not isinstance(entry.plugin, SynthesisPlugin):
            _log_hub_mismatch(entry, "synthesize_entities", SynthesisPlugin)
            continue
        try:
            out = entry.plugin.synthesize_entities(current, context)
        except Exception as exc:
            from kgspin_core.surface.refusal import record_swallow
            record_swallow('hub_dispatch.apply_synthesis_hooks', exc)
            _log_plugin_failure(entry, "synthesize_entities", idx, exc)
            continue
        if not isinstance(out, list):
            logger.error(
                "plugin %s@%s returned non-list from synthesize_entities: %r",
                entry.name, entry.version, type(out).__name__,
            )
            increment_plugin_failure(entry.name, "synthesize_entities")
            continue

        new_ids = {id(c) for c in out}
        fabricated = new_ids - seen
        if fabricated:
            raise PluginContractViolation(
                f"plugin {entry.name!r}@{entry.version!r} fabricated "
                f"{len(fabricated)} entities not present at any prior "
                f"stage — synthesize_entities is fuse/split/drop only "
                f"(no-whole-cloth)"
            )

        seen |= new_ids
        current = out
    return current


# ---------------------------------------------------------------------------
# SievePlugin dispatch
# ---------------------------------------------------------------------------


def apply_sieve_hooks(
    plugins: list[RegisteredPlugin],
    triples: list[Any],
    context: PluginContext,
) -> list[Any]:
    """Filter triples via SievePlugin.filter_triple (any-false-drops).

    For each triple, call every plugin's ``filter_triple``. If any
    plugin returns ``False``, the triple is dropped. A plugin that
    raises votes "keep" (permissive-on-failure).

    REQ-001: isinstance(plugin, SievePlugin) guard.
    """
    if not plugins:
        return triples

    # Pre-compute which plugins pass the hub check; mismatches logged once
    # (not once-per-triple).
    valid_plugins: list[RegisteredPlugin] = []
    for entry in plugins:
        if not isinstance(entry.plugin, SievePlugin):
            _log_hub_mismatch(entry, "filter_triple", SievePlugin)
            continue
        valid_plugins.append(entry)

    kept: list[Any] = []
    for idx, triple in enumerate(triples):
        drop = False
        subject, predicate, obj = _unpack_triple(triple)
        for entry in valid_plugins:
            try:
                vote = entry.plugin.filter_triple(subject, predicate, obj, context)
            except Exception as exc:
                from kgspin_core.surface.refusal import record_swallow
                record_swallow('hub_dispatch.apply_sieve_hooks', exc)
                _log_plugin_failure(entry, "filter_triple", idx, exc)
                # Permissive: treat failure as "keep"
                continue
            if vote is False:
                drop = True
                break
        if not drop:
            kept.append(triple)
    return kept


def _unpack_triple(triple: Any) -> tuple[Any, str, Any]:
    """Accept either a 3-tuple or an object with .subject/.predicate/.object."""
    if isinstance(triple, tuple) and len(triple) == 3:
        return triple
    subj = getattr(triple, "subject", None)
    pred = getattr(triple, "predicate", None)
    obj = getattr(triple, "object", None)
    if pred is None:
        raise PluginContractViolation(
            f"triple {triple!r} lacks .predicate — sieve dispatch needs "
            f"(subject, predicate, object) shape"
        )
    return subj, pred, obj
