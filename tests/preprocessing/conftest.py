"""Shared fixtures for the preprocessor-pipeline tests.

The tests need to exercise the pipeline end-to-end without standing up
the admin service. We achieve that by writing fixture ``DocumentPlugin``
sources to a temp directory shaped like ``AdminPluginFetcher``'s cache
layout (``{cache_dir}/{name}/{version}/plugin.py``). When the fetcher
is constructed with ``cache_dir`` pointing at this directory and no
``admin_url``, the cache-hit branch of ``fetch()`` returns the path
without ever attempting an HTTP fetch.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from kgspin_core.plugin_fetcher import AdminPluginFetcher
from kgspin_core.plugin_resolver import PluginSpec
from _native_bundle_double import NativeBundleDouble, native_bundle  # noqa: E402  (bundle stubs need the full NativeBundle surface)


@dataclass
class FakeBundle(NativeBundleDouble):
    """Minimal bundle stand-in carrying the fields the preprocessor
    pipeline reads off ``self.bundle``.

    The real :class:`kgspin_core.execution._bundle_types.ExtractionBundle`
    has ~80 fields and a heavy import surface; using a fake here keeps
    pipeline tests focused.
    """

    #: ``version`` / ``domain`` stay plain test-local fields because the
    #: shared ``_specs_holder.build_from_holder`` builds its error label from
    #: them. What core reads is the artifact's identity, served below.
    version: str = "test-bundle@1.0.0"
    domain: str = "financial"
    preprocessors: list[Any] = field(default_factory=list)

    def __post_init__(self) -> None:
        # ADR-075: the run's identity is read off the artifact by its YAML
        # names (`identity.domain`, `identity.domain_version`,
        # `compile_provenance.digest`). Serve them from a REAL bundle carrying
        # this identity, so the flow identity core builds is the loader's.
        real = native_bundle(identity={"domain": self.domain,
                                       "domain_version": self.version})
        self.identity = real.identity
        self.compile_provenance = real.compile_provenance


def _plugin_source(name: str, version: str, body: str, *, schema_version: str | None = None) -> str:
    """Render a fixture ``DocumentPlugin`` source file.

    ``body`` is the body of ``preprocess_document`` after the standard
    signature; it should reference ``raw_content`` and ``context`` and
    ``return`` a string.

    ``schema_version`` defaults to whatever ``kgspin_interface``
    declares as ``SCHEMA_V2`` so the resolver's
    ``assert_schema_compatible`` check passes; supply an explicit value
    to test the negative case.
    """
    if schema_version is None:
        schema_clause = ""
    else:
        schema_clause = f'    schema_version = "{schema_version}"\n'

    indented_body = textwrap.indent(textwrap.dedent(body), " " * 8)
    return textwrap.dedent(
        f'''\
        """Test fixture plugin: {name}@{version}."""
        from __future__ import annotations

        from kgspin_interface import PluginContext
        from kgspin_interface.plugin import DocumentPlugin

        __version__ = "{version}"


        class FixturePlugin(DocumentPlugin):
            name = "{name}"
            version = "{version}"
        {schema_clause}
            def preprocess_document(
                self, raw_content: bytes, context: PluginContext
            ) -> str:
        '''
    ) + indented_body + "\n"


@dataclass
class CacheLayout:
    """Helper to write fixture plugins into the on-disk fetcher cache."""

    root: Path

    def write(
        self,
        name: str,
        version: str,
        body: str,
        *,
        schema_version: str | None = None,
    ) -> Path:
        leaf = self.root / name / version
        leaf.mkdir(parents=True, exist_ok=True)
        path = leaf / "plugin.py"
        path.write_text(
            _plugin_source(name, version, body, schema_version=schema_version),
            encoding="utf-8",
        )
        return path

    def fetcher(self) -> AdminPluginFetcher:
        # admin_url=None; cache_dir is pre-populated, so HTTP is never hit.
        return AdminPluginFetcher(admin_url=None, cache_dir=self.root)


@pytest.fixture
def cache(tmp_path) -> CacheLayout:
    return CacheLayout(root=tmp_path / "plugins")


@pytest.fixture
def upper_plugin(cache: CacheLayout) -> PluginSpec:
    cache.write(
        "upper", "1.0.0",
        body='return raw_content.decode("utf-8", errors="replace").upper()',
    )
    return PluginSpec(name="upper", version="1.0.0")


@pytest.fixture
def reverse_plugin(cache: CacheLayout) -> PluginSpec:
    cache.write(
        "reverse", "1.0.0",
        body='return raw_content.decode("utf-8", errors="replace")[::-1]',
    )
    return PluginSpec(name="reverse", version="1.0.0")


@pytest.fixture
def slow_plugin(cache: CacheLayout) -> PluginSpec:
    """A plugin that sleeps ~2 seconds — used to exercise the
    pipeline-level execution timeout."""
    cache.write(
        "slow", "1.0.0",
        body='import time\ntime.sleep(2.0)\nreturn raw_content.decode("utf-8", errors="replace")',
    )
    return PluginSpec(name="slow", version="1.0.0")
