"""Plugin resolution for V8 Control Plane dispatch.

**Renamed from `PluginRegistry` to `PluginResolver` in.** "Registry" is
admin's word — admin is the Registry Sovereign; core is the Extraction Engine
that *resolves* plugin specs into instantiated hooks via admin's fetcher.

Flow:

1. Bundle declares plugins explicitly per hub by ``{name, version}`` (``PluginSpec``).
2. Core's orchestrator calls ``PluginResolver.resolve_all(specs, hub, fetcher)``.
3. ``resolve_all`` walks the list in declaration order; each spec asks
   ``AdminPluginFetcher`` for the plugin code.
4. The fetcher returns a local ``.py`` path (cache hit or fresh fetch from admin).
5. ``PluginResolver.resolve`` imports the module, finds the Hub subclass,
   validates it, instantiates it, wraps it in a ``RegisteredPlugin``.

Dispatch order = bundle list order. No ``archetype_domains`` (removed).
No priority-based sorting.
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass
from pathlib import Path

from kgspin_interface import (
    SCHEMA_V2,
    BasePlugin,
    assert_schema_compatible,
)
from kgspin_interface.plugin import (
    DocumentPlugin,
    NormalizationPlugin,
    SievePlugin,
    SynthesisPlugin,
)

from kgspin_core.plugin_fetcher import AdminPluginFetcher

logger = logging.getLogger(__name__)

HubType = type[BasePlugin]


class PluginContractViolation(Exception):
    """Raised when a loaded plugin violates the plugin contract.

    Examples:
    - Module contains no Hub subclass matching the expected hub.
    - Multiple Hub subclasses of the same hub type in one module.
    - Plugin's declared ``name``/``version`` disagrees with the bundle spec.
    """


@dataclass(frozen=True)
class PluginSpec:
    """A bundle-declared reference to a plugin version.

    Bundles carry lists of these under ``preprocessors``, ``normalizers``,
    ``synthesizers``, ``sievers``. Dispatch order is the list order.
    """

    name: str
    version: str


@dataclass(frozen=True)
class RegisteredPlugin:
    """An instantiated plugin + the spec it was resolved from."""

    name: str
    version: str
    schema_version: str
    plugin: BasePlugin


class PluginResolver:
    """Resolves bundle-declared plugin specs via the admin fetcher.

    rename from ``PluginRegistry``. "Registry" is admin's word;
    core *resolves*, admin *registers*.
    """

    @classmethod
    def resolve(
        cls,
        spec: PluginSpec,
        hub: HubType,
        fetcher: AdminPluginFetcher,
    ) -> RegisteredPlugin:
        """Fetch + import + validate + instantiate the plugin named by
        ``spec``, asserting it subclasses ``hub``."""
        cached_path = fetcher.fetch(spec.name, spec.version)
        plugin_cls = _load_hub_subclass(cached_path, hub)

        declared_name = getattr(plugin_cls, "name", None)
        declared_version = getattr(plugin_cls, "version", None)
        if declared_name != spec.name:
            raise PluginContractViolation(
                f"plugin at {cached_path} declares name={declared_name!r} "
                f"but bundle spec names {spec.name!r}"
            )
        if declared_version != spec.version:
            raise PluginContractViolation(
                f"plugin {spec.name!r} at {cached_path} declares "
                f"version={declared_version!r} but bundle spec pins "
                f"{spec.version!r}"
            )

        assert_schema_compatible(
            getattr(plugin_cls, "schema_version", None),
            expected=SCHEMA_V2,
            artifact_path=str(cached_path),
        )

        plugin_instance = plugin_cls()
        return RegisteredPlugin(
            name=spec.name,
            version=spec.version,
            schema_version=plugin_cls.schema_version,
            plugin=plugin_instance,
        )

    @classmethod
    def resolve_all(
        cls,
        specs: list[PluginSpec],
        hub: HubType,
        fetcher: AdminPluginFetcher,
    ) -> list[RegisteredPlugin]:
        """Bulk-resolve a bundle's per-hub list in declaration order.

        Returns the resolved list in the same order. If any ``resolve``
        raises, the exception propagates — partial resolution is not
        supported at the 1.0.0 contract.
        """
        return [cls.resolve(spec, hub, fetcher) for spec in specs]


def _load_hub_subclass(path: Path, hub: HubType) -> type[BasePlugin]:
    """Load ``path`` as a Python module and return the single subclass
    of ``hub`` it contains.

    Raises ``PluginContractViolation`` if the module contains zero or
    more than one subclass of ``hub``.
    """
    module_name = f"_kgspin_plugin_{path.parent.parent.name}_{path.parent.name}".replace(
        "-", "_"
    ).replace(".", "_")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise PluginContractViolation(
            f"cannot build importlib spec for plugin at {path}"
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    matches: list[type[BasePlugin]] = []
    for attr_name in dir(module):
        obj = getattr(module, attr_name)
        if (
            isinstance(obj, type)
            and issubclass(obj, hub)
            and obj is not hub
            and obj not in (BasePlugin, DocumentPlugin, NormalizationPlugin, SynthesisPlugin, SievePlugin)
        ):
            matches.append(obj)

    if not matches:
        raise PluginContractViolation(
            f"plugin module at {path} contains no subclass of "
            f"{hub.__name__}"
        )
    if len(matches) > 1:
        names = [m.__name__ for m in matches]
        raise PluginContractViolation(
            f"plugin module at {path} contains multiple subclasses of "
            f"{hub.__name__}: {names}. One module = one Hub subclass."
        )
    return matches[0]
