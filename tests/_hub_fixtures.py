"""Shared fixtures for hub-dispatch tests.

Used by ``test_hub_dispatch_document.py``,
``test_hub_dispatch_normalization.py``,
``test_hub_dispatch_synthesis.py``, and
``test_hub_dispatch_sieve.py``.
"""

from __future__ import annotations

from typing import Any

from kgspin_interface import DocumentMetadata, PluginContext
from kgspin_interface.plugin import (
    DocumentPlugin,
    NormalizationPlugin,
    SievePlugin,
    SynthesisPlugin,
)

from _native_bundle_double import minimal_native_bundle  # noqa: E402

from kgspin_core.hub_dispatch import RegisteredPlugin, build_plugin_context


def make_plugin_context(*, chunk_id: str | None = None) -> PluginContext:
    # Built THROUGH core's factory (BUG-414): a fixture that constructed the
    # context by hand kept the pre-cutover shape alive in tests long after the
    # interface refused it.
    return build_plugin_context(
        artifact=minimal_native_bundle(),
        main_entity="TestEntity",
        source_document="test.html",
        document_metadata=DocumentMetadata(
            mime_type="text/html",
            source_url="https://example.com/doc",
        ),
        chunk_id=chunk_id,
    )


def wrap(plugin: Any, name: str | None = None, version: str | None = None) -> RegisteredPlugin:
    """Wrap a plugin instance in a RegisteredPlugin for dispatch tests."""
    return RegisteredPlugin(
        name=name or plugin.name,
        version=version or plugin.version,
        schema_version=getattr(plugin, "schema_version", "2.0"),
        plugin=plugin,
    )


# ---------------------------------------------------------------------------
# DocumentPlugin fixtures
# ---------------------------------------------------------------------------


class UTF8Decoder(DocumentPlugin):
    name = "utf8_decoder"
    version = "1.0.0"

    def preprocess_document(self, raw_content: bytes, context: PluginContext) -> str:
        return raw_content.decode("utf-8", errors="replace")


class UppercaserPlugin(DocumentPlugin):
    name = "uppercaser"
    version = "1.0.0"

    def preprocess_document(self, raw_content: bytes, context: PluginContext) -> str:
        return raw_content.decode("utf-8", errors="replace").upper()


class HashRecordingDocumentPlugin(DocumentPlugin):
    """Records SHA-256 of the raw bytes received — used to assert
    that the plugin receives the ORIGINAL raw bytes before any core
    text-transformation (VP Eng MAJOR Condition 3 rev2)."""
    name = "hash_recorder"
    version = "1.0.0"
    seen_hashes: list[str] = []

    def preprocess_document(self, raw_content: bytes, context: PluginContext) -> str:
        import hashlib
        self.__class__.seen_hashes.append(hashlib.sha256(raw_content).hexdigest())
        return raw_content.decode("utf-8", errors="replace")


class ExplodingDocumentPlugin(DocumentPlugin):
    name = "exploding_doc"
    version = "1.0.0"

    def preprocess_document(self, raw_content: bytes, context: PluginContext) -> str:
        raise RuntimeError("boom: document plugin failed")


# ---------------------------------------------------------------------------
# NormalizationPlugin fixtures
# ---------------------------------------------------------------------------


class IdentityNormalizer(NormalizationPlugin):
    name = "identity_norm"
    version = "1.0.0"

    def normalize_entity(self, entity: Any, context: PluginContext) -> Any:
        return entity


class DroppingNormalizer(NormalizationPlugin):
    """Returns None for entities whose ``drop`` key is True."""
    name = "dropper_norm"
    version = "1.0.0"

    def normalize_entity(self, entity: Any, context: PluginContext) -> Any | None:
        if isinstance(entity, dict) and entity.get("drop"):
            return None
        return entity


class MutatingNormalizer(NormalizationPlugin):
    name = "mutator_norm"
    version = "1.0.0"

    def normalize_entity(self, entity: Any, context: PluginContext) -> Any:
        return {**entity, "normalized_by": "mutator_norm"}


class ExplodingNormalizer(NormalizationPlugin):
    name = "exploding_norm"
    version = "1.0.0"

    def normalize_entity(self, entity: Any, context: PluginContext) -> Any:
        raise RuntimeError("boom: normalizer failed")


# ---------------------------------------------------------------------------
# SynthesisPlugin fixtures
# ---------------------------------------------------------------------------


class IdentitySynthesizer(SynthesisPlugin):
    name = "identity_synth"
    version = "1.0.0"

    def synthesize_entities(self, candidates: list[Any], context: PluginContext) -> list[Any]:
        return candidates


class DedupSynthesizer(SynthesisPlugin):
    """Drops duplicates by dict 'id' key — valid fuse operation."""
    name = "dedup_synth"
    version = "1.0.0"

    def synthesize_entities(self, candidates: list[Any], context: PluginContext) -> list[Any]:
        seen = set()
        out = []
        for c in candidates:
            key = c.get("id") if isinstance(c, dict) else id(c)
            if key not in seen:
                seen.add(key)
                out.append(c)
        return out


class FabricatingSynthesizer(SynthesisPlugin):
    """Appends a synthetic entity not in input — VIOLATES the
    no-whole-cloth contract. Core should raise PluginContractViolation."""
    name = "fabricator_synth"
    version = "1.0.0"

    def synthesize_entities(self, candidates: list[Any], context: PluginContext) -> list[Any]:
        fake = {"id": "FABRICATED", "entity_type": "GHOST"}
        return [*candidates, fake]


class ExplodingSynthesizer(SynthesisPlugin):
    name = "exploding_synth"
    version = "1.0.0"

    def synthesize_entities(self, candidates: list[Any], context: PluginContext) -> list[Any]:
        raise RuntimeError("boom: synthesizer failed")


# ---------------------------------------------------------------------------
# SievePlugin fixtures
# ---------------------------------------------------------------------------


class KeepAllSieve(SievePlugin):
    name = "keep_all"
    version = "1.0.0"

    def filter_triple(self, subject: Any, predicate: str, obj: Any, context: PluginContext) -> bool:
        return True


class DropAllSieve(SievePlugin):
    name = "drop_all"
    version = "1.0.0"

    def filter_triple(self, subject: Any, predicate: str, obj: Any, context: PluginContext) -> bool:
        return False


class PredicateSieve(SievePlugin):
    """Drops triples whose predicate is in the banlist."""
    name = "predicate_sieve"
    version = "1.0.0"
    banlist: set[str] = set()

    def filter_triple(self, subject: Any, predicate: str, obj: Any, context: PluginContext) -> bool:
        return predicate not in self.banlist


class ExplodingSieve(SievePlugin):
    name = "exploding_sieve"
    version = "1.0.0"

    def filter_triple(self, subject: Any, predicate: str, obj: Any, context: PluginContext) -> bool:
        raise RuntimeError("boom: sieve failed")
