"""tests — REQ-001 guard log records carry structured ``extra`` fields.

Closes VP Eng Sprint-17 test-eval Condition #2 + Required Follow-Up #2:
operators running SIEM / log-search tools can filter on plugin_name,
expected_hub, actual_class etc. without regex-parsing the message.
"""
from __future__ import annotations

import logging

import pytest

from kgspin_interface.plugin import (
    DocumentPlugin,
    NormalizationPlugin,
    SievePlugin,
    SynthesisPlugin,
)

from kgspin_core.hub_dispatch import (
    apply_document_preprocess_hooks,
    apply_normalization_hooks,
    apply_sieve_hooks,
    apply_synthesis_hooks,
    build_plugin_context,
)
from kgspin_core.plugin_resolver import RegisteredPlugin


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def _make_ctx():
    from _native_bundle_double import minimal_native_bundle

    return build_plugin_context(
        artifact=minimal_native_bundle(),
        main_entity="Acme",
        source_document="test-doc",
        document_metadata=None,
    )


def _make_entry_with_wrong_hub(name: str, version: str) -> RegisteredPlugin:
    """Return a RegisteredPlugin whose plugin attribute is the WRONG class.

    Any real plugin must subclass exactly one of the 4 hub types. Here we
    hand-construct a DocumentPlugin instance to register into every slot
    so each hook's REQ-001 guard fires.
    """

    class _FakeDoc(DocumentPlugin):
        name = "wrong-hub"
        version = "1.0.0"

        def preprocess_document(self, raw_content, context):
            return raw_content

    return RegisteredPlugin(
        name=name,
        version=version,
        schema_version="1",
        plugin=_FakeDoc(),
    )


# -----------------------------------------------------------------------------
# REQ-001 hub-mismatch ERROR log — structured extra fields
# -----------------------------------------------------------------------------


def _assert_extra_fields_present(
    record: logging.LogRecord,
    *,
    expected_plugin_name: str,
    expected_hook: str,
    expected_hub: str,
    expected_actual: str,
) -> None:
    """All 5 keys MUST be present on the LogRecord (VP Eng mandate)."""
    assert getattr(record, "plugin_name", None) == expected_plugin_name
    assert getattr(record, "plugin_version", None) == "1.0.0"
    assert getattr(record, "hook_name", None) == expected_hook
    assert getattr(record, "expected_hub", None) == expected_hub
    assert getattr(record, "actual_class", None) == expected_actual


def test_normalization_hook_mismatch_has_structured_extra(caplog):
    entry = _make_entry_with_wrong_hub(name="np-mismatch", version="1.0.0")

    with caplog.at_level(logging.ERROR, logger="kgspin_core.hub_dispatch"):
        apply_normalization_hooks([entry], entities=[], context=_make_ctx())

    mismatch_records = [
        r for r in caplog.records if "plugin hub mismatch" in r.getMessage()
    ]
    assert len(mismatch_records) == 1, "expected one REQ-001 guard log"
    _assert_extra_fields_present(
        mismatch_records[0],
        expected_plugin_name="np-mismatch",
        expected_hook="normalize_entity",
        expected_hub=NormalizationPlugin.__name__,
        expected_actual="_FakeDoc",
    )


def test_synthesis_hook_mismatch_has_structured_extra(caplog):
    entry = _make_entry_with_wrong_hub(name="sp-mismatch", version="1.0.0")

    with caplog.at_level(logging.ERROR, logger="kgspin_core.hub_dispatch"):
        apply_synthesis_hooks(
            [entry], candidates=[], context=_make_ctx(),
        )

    mismatch_records = [
        r for r in caplog.records if "plugin hub mismatch" in r.getMessage()
    ]
    assert len(mismatch_records) == 1
    _assert_extra_fields_present(
        mismatch_records[0],
        expected_plugin_name="sp-mismatch",
        expected_hook="synthesize_entities",
        expected_hub=SynthesisPlugin.__name__,
        expected_actual="_FakeDoc",
    )


def test_sieve_hook_mismatch_has_structured_extra(caplog):
    entry = _make_entry_with_wrong_hub(name="sv-mismatch", version="1.0.0")

    with caplog.at_level(logging.ERROR, logger="kgspin_core.hub_dispatch"):
        apply_sieve_hooks([entry], triples=[], context=_make_ctx())

    mismatch_records = [
        r for r in caplog.records if "plugin hub mismatch" in r.getMessage()
    ]
    assert len(mismatch_records) == 1
    _assert_extra_fields_present(
        mismatch_records[0],
        expected_plugin_name="sv-mismatch",
        expected_hook="filter_triple",
        expected_hub=SievePlugin.__name__,
        expected_actual="_FakeDoc",
    )


def test_document_hook_mismatch_has_structured_extra(caplog):
    """Edge case: register a *NormalizationPlugin* into the document slot.

    The DocumentPlugin guard fires because plugin is not a DocumentPlugin.
    """

    class _FakeNorm(NormalizationPlugin):
        name = "doc-wrong"
        version = "1.0.0"

        def normalize_entity(self, entity, context):
            return entity

    entry = RegisteredPlugin(
        name="doc-wrong",
        version="1.0.0",
        schema_version="1",
        plugin=_FakeNorm(),
    )

    with caplog.at_level(logging.ERROR, logger="kgspin_core.hub_dispatch"):
        apply_document_preprocess_hooks(
            [entry],
            raw_content=b"hello",
            context=_make_ctx(),
        )

    mismatch_records = [
        r for r in caplog.records if "plugin hub mismatch" in r.getMessage()
    ]
    assert len(mismatch_records) == 1
    _assert_extra_fields_present(
        mismatch_records[0],
        expected_plugin_name="doc-wrong",
        expected_hook="preprocess_document",
        expected_hub=DocumentPlugin.__name__,
        expected_actual="_FakeNorm",
    )


# -----------------------------------------------------------------------------
# Plugin failure ERROR log — structured extra fields
# -----------------------------------------------------------------------------


def test_plugin_failure_has_structured_extra(caplog):
    """When a plugin hook raises, the ERROR log must include structured
    ``extra`` fields identifying the plugin + hook + exc_type so SIEM
    filters work without regexing the message."""

    class _ExplodingNorm(NormalizationPlugin):
        name = "exploder"
        version = "1.0.0"

        def normalize_entity(self, entity, context):
            raise RuntimeError("boom")

    entry = RegisteredPlugin(
        name="exploder",
        version="1.0.0",
        schema_version="1",
        plugin=_ExplodingNorm(),
    )

    class _Ent:
        text = "Acme"
        entity_type = "COMPANY"

    with caplog.at_level(logging.ERROR, logger="kgspin_core.hub_dispatch"):
        apply_normalization_hooks([entry], entities=[_Ent()], context=_make_ctx())

    failure_records = [
        r for r in caplog.records if "plugin failure suppressed" in r.getMessage()
    ]
    assert len(failure_records) == 1
    rec = failure_records[0]
    assert getattr(rec, "plugin_name", None) == "exploder"
    assert getattr(rec, "plugin_version", None) == "1.0.0"
    assert getattr(rec, "hook_name", None) == "normalize_entity"
    assert getattr(rec, "exc_type", None) == "RuntimeError"
    assert getattr(rec, "hook_idx", None) == 0
