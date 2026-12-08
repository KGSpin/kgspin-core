"""Admin-registry resolver for a YAML pipeline config by ``{name, version}``.

Wave 3 (2026-04-21): replaces the :class:`PipelineEngine`-era helper
that also did shape detection + stage-runner dispatch. This slimmer
module carries only the pieces that survived the
extractor-hierarchy rewrite:

- :class:`PipelineConfigRef` — caller-supplied ``{name, version}``
  identifying a registered pipeline config.
- :func:`load_pipeline_config_via_registry` — resolves the ref through
  admin, reads the bytes, parses to a concrete
  ``*ExtractorConfig`` via ``kgspin_interface.pipelines``, and guards
  the schema version.

What happens AFTER resolution changed:
it used to be a lookup of the
concrete ``Extractor`` subclass in the legacy dispatch table, from
``KnowledgeGraphExtractor.run_pipeline``. Both are deleted. This module now
ends at resolution — it hands back a parsed ``*ExtractorConfig`` and names no
dispatcher, because the v6.3 flow engine dispatches through a compiled flow's
step bindings, not through a discriminator table.
"""

from __future__ import annotations

import logging

import yaml
from pydantic import BaseModel, ConfigDict

from kgspin_interface import Pointer
from kgspin_interface.pipelines import (
    ExtractorConfigBase,
    PipelineConfigError,
    load_pipeline_config,
)
from kgspin_interface.registry_client import ResourceRegistryClient
from kgspin_interface.version import PIPELINE_CONFIG_SCHEMA_VERSION

from kgspin_core.pointers import PointerResolutionError, read_pointer

logger = logging.getLogger(__name__)


class PipelineNotLoadableError(RuntimeError):
    """Raised when admin is unreachable, the pointer is missing, or the
    YAML bytes cannot be parsed into a concrete extractor config."""


class UnsupportedSchemaVersionError(RuntimeError):
    """Raised when a pipeline config's declared ``schema_version`` is
    ahead of what this core build understands. Operator must upgrade
    core or downgrade the pipeline config. Bumping the axis requires
    an ADR-level change (REQ-006 amendment)."""

    def __init__(self, config_name: str, config_version: str, declared: int) -> None:
        self.config_name = config_name
        self.config_version = config_version
        self.declared = declared
        self.supported = PIPELINE_CONFIG_SCHEMA_VERSION
        super().__init__(
            f"PipelineConfig {config_name!r}@{config_version} declares "
            f"schema_version={declared} but this kgspin-core build "
            f"supports up to schema_version={self.supported}. Upgrade "
            f"kgspin-core, OR downgrade the pipeline config, OR open an "
            f"ADR (REQ-006 §'schema-version discipline') to coordinate "
            f"bumping the axis across core + admin + interface."
        )


class PipelineConfigRef(BaseModel):
    """Caller-supplied ``{name, version}`` naming a registered pipeline.

    The resolver builds the admin resource id as
    ``f"pipeline_config:{name}:{version}"`` and delegates pointer
    resolution to ``ResourceRegistryClient.resolve_pointer``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    version: str

    def resource_id(self) -> str:
        return f"pipeline_config:{self.name}:{self.version}"


def load_pipeline_config_via_registry(
    ref: PipelineConfigRef,
    registry_client: ResourceRegistryClient,
) -> ExtractorConfigBase:
    """Resolve ``ref`` → admin pointer → bytes → parsed extractor config.

    Steps:
        1. ``registry_client.resolve_pointer(ref.resource_id())`` → Pointer
        2. :func:`read_pointer` → YAML bytes
        3. ``yaml.safe_load`` → dict
        4. ``load_pipeline_config`` → concrete ``*ExtractorConfig``
        5. Schema-version guard — fail fast if declared > supported

    Raises:
        PipelineNotLoadableError: admin unreachable, pointer missing,
            YAML malformed, or pipeline config fails validation.
        UnsupportedSchemaVersionError: ``config.schema_version`` exceeds
            ``PIPELINE_CONFIG_SCHEMA_VERSION``.
    """
    resource_id = ref.resource_id()

    try:
        pointer: Pointer | None = registry_client.resolve_pointer(resource_id)
    except Exception as exc:
        raise PipelineNotLoadableError(
            f"admin resolve_pointer failed for {resource_id!r}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    if pointer is None:
        raise PipelineNotLoadableError(
            f"admin returned no pointer for {resource_id!r}. Either the "
            f"pipeline has not been registered, or the ref names a "
            f"different version. Register it with the registry "
            f"or POST /resources/pipeline_config with "
            f"the YAML content."
        )

    try:
        yaml_bytes = read_pointer(pointer, resource_id=resource_id)
    except PointerResolutionError as exc:
        raise PipelineNotLoadableError(
            f"pointer resolution failed for {resource_id!r}: {exc}"
        ) from exc
    except NotImplementedError as exc:
        raise PipelineNotLoadableError(
            f"pointer scheme not yet supported for {resource_id!r}: {exc}"
        ) from exc

    try:
        data = yaml.safe_load(yaml_bytes)
    except yaml.YAMLError as exc:
        raise PipelineNotLoadableError(
            f"YAML parse failure for {resource_id!r}: {exc}"
        ) from exc

    try:
        config = load_pipeline_config(data)
    except PipelineConfigError as exc:
        raise PipelineNotLoadableError(
            f"PipelineConfig validation failed for {resource_id!r}: {exc}"
        ) from exc

    if config.schema_version > PIPELINE_CONFIG_SCHEMA_VERSION:
        raise UnsupportedSchemaVersionError(
            config_name=config.name,
            config_version=config.version,
            declared=config.schema_version,
        )

    return config


__all__ = [
    "PIPELINE_CONFIG_SCHEMA_VERSION",
    "PipelineConfigRef",
    "PipelineNotLoadableError",
    "UnsupportedSchemaVersionError",
    "load_pipeline_config_via_registry",
]
