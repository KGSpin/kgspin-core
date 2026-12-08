"""Single :class:`PluginContext` factory for the preprocessing path.

Every caller that hands a context to ``PreprocessorPipeline.run_on_*`` —
``DocumentParser.parse(...)``, the lorem conformance runner's plugin-bearing
cell (``scripts/spec/run_v63_extract.py --preprocessors``) and the tuning workflow's
``prepare_document`` — builds it with :func:`build_preprocessor_context`.
Centralising the constructor forecloses on subtle
field-by-field divergence between callers.

Field-source contract (the pinned ``kgspin_interface.plugin.PluginContext``):

- ``artifact`` is the compiled artifact the run executes against, and
  ``flow`` is its identity, read off it by ``FlowIdentity.of``.
- ``main_entity``, ``source_document``, ``document_metadata`` come
  from the caller's extraction request.
- ``chunk_id`` is extraction-instance-specific (defaults to ``None``
  for whole-document preprocessing).

There are no environment-derived overrides and no caller-injected
mutations beyond the listed fields. The repo-grep test
``test_plugincontext_constructor_only_in_factory`` statically guards the
invariant that no other site constructs ``PluginContext``, and
``tests/test_plugin_context_contract_bug414.py`` pins the field set this
factory passes to the one the installed interface declares.
"""

from __future__ import annotations

from typing import Any

from kgspin_interface import DocumentMetadata, PluginContext

from kgspin_core.hub_dispatch import build_plugin_context


def build_preprocessor_context(
    artifact: Any,
    main_entity: str,
    source_document: str,
    document_metadata: dict[str, Any] | DocumentMetadata | None,
    chunk_id: str | None = None,
) -> PluginContext:
    """Build the ``PluginContext`` the preprocessing pipeline hands to
    every ``DocumentPlugin``.

    ``artifact`` is the loaded compiled artifact (a ``NativeBundle``); the
    plugin receives it together with its flow identity. Everything else is
    per-extraction. Construction, including coercion of the loose
    ``document_metadata`` dict shape, is delegated to
    :func:`kgspin_core.hub_dispatch.build_plugin_context` so there is only
    ever one constructor in the codebase.
    """
    return build_plugin_context(
        artifact=artifact,
        main_entity=main_entity,
        source_document=source_document,
        document_metadata=document_metadata,
        chunk_id=chunk_id,
    )
