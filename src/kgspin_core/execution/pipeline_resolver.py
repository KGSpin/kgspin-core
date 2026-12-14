"""Pipeline config resolution via the admin registry.

Consumers (demo apps, tuning tools, downstream extractor harnesses) call
``PipelineResolver(admin_url).resolve(pipeline_id)`` to get a pipeline
config dict. Admin returns a ``Resource`` envelope with a ``pointer``
to the YAML bytes; the resolver follows that pointer (``file://`` or
``https://``), parses, and caches the dict in-process.

Wave 3 (2026-04-21): the legacy ``load_pipeline_yaml`` filesystem
loader is gone. Consumers that still need dict-shape access resolve
through this client; consumers that need the typed
``*ExtractorConfig`` resolve through
:func:`kgspin_core.execution.pipeline_resolver_ref.load_pipeline_config_via_registry`.

Usage::

    from kgspin_core.execution.pipeline_resolver import PipelineResolver

    resolver = PipelineResolver()  # reads KGSPIN_ADMIN_URL
    config = resolver.resolve("pipeline_config:agentic_flash:1.0.0")

Tests inject ``http_get`` to avoid real HTTP — see ``tests/test_pipeline_resolver.py``.
"""

from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError

from kgspin_core.exceptions import PipelineNotFoundError
from kgspin_core.registry_client import AdminServiceUnreachableError

__all__ = [
    "PipelineResolver",
    "AdminUnreachableError",
]

# Reuse the admin-client's equivalent error
# on connection failure. The alias keeps the established name
# while avoiding a parallel error hierarchy.
AdminUnreachableError = AdminServiceUnreachableError

from kgspin_core.http_config import HTTP_TIMEOUT_SECONDS as _HTTP_TIMEOUT_SECONDS

_DEFAULT_PIPELINE_VERSION = "v1"


def _qualify_pipeline_id(pipeline_id: str) -> str:
    """Return admin's full resource id for ``pipeline_id``.

    Already-qualified ids (``pipeline_config:<name>:<version>``) pass
    through unchanged. Bare names pick up the default ``pipeline_config``
    kind prefix and ``v1`` version suffix — matching the identity shape
    admin writes in ``references/pipelines/`` sync (W1-C).
    """
    if pipeline_id.startswith("pipeline_config:"):
        return pipeline_id
    return f"pipeline_config:{pipeline_id}:{_DEFAULT_PIPELINE_VERSION}"


class PipelineResolver:
    """Admin-client for resolving pipeline configs to dicts.

    Cache semantics: entries are memoized per resolver instance keyed by
    ``pipeline_id``. Call ``refresh()`` to drop everything — matches the
    LLM alias resolver's alias-style cache.

    The resolver does NOT fall back to filesystem loading. If admin is
    unreachable, callers see ``AdminUnreachableError`` with structured
    recovery paths — legacy YAML sources must land in admin's registry
    before they can be resolved.
    """

    def __init__(
        self,
        admin_url: str | None = None,
        *,
        http_get: Callable[[str], bytes] | None = None,
    ) -> None:
        url = admin_url or os.environ.get("KGSPIN_ADMIN_URL", "").strip()
        if not url:
            raise ValueError(
                "PipelineResolver needs the registry's address: pass admin_url or set KGSPIN_ADMIN_URL "
                "(there is no built-in default)")
        self.admin_url = url
        self._http_get = http_get or self._default_http_get
        self._cache: dict[str, dict] = {}

    def resolve(self, pipeline_id: str) -> dict:
        """Return the pipeline config dict for ``pipeline_id``.

        ``pipeline_id`` may be either admin's full resource id (e.g.
        ``"pipeline_config:fan-out:v1"``) or a bare pipeline name (e.g.
        ``"fan-out"``). Bare names are auto-qualified to
        ``"pipeline_config:<name>:v1"`` so UI layers that hand the user's
        dropdown selection straight through don't need to know the admin
        identity shape. Cached per-instance; use ``refresh()`` to invalidate.
        """
        resolved_id = _qualify_pipeline_id(pipeline_id)
        cached = self._cache.get(resolved_id)
        if cached is not None:
            return cached

        resource = self._fetch_resource(resolved_id)
        pointer = resource.get("pointer")
        if not isinstance(pointer, dict):
            raise PipelineNotFoundError(
                f"admin response for {pipeline_id!r} has no pointer; "
                f"resource cannot be resolved to a YAML config."
            )
        yaml_bytes = self._read_pointer(pointer, resolved_id)
        config = _parse_yaml(yaml_bytes, resolved_id)
        self._cache[resolved_id] = config
        return config

    def refresh(self) -> None:
        """Clear the in-process cache. Next ``resolve()`` re-fetches."""
        self._cache.clear()

    # -- Internals --

    def _fetch_resource(self, pipeline_id: str) -> dict:
        """GET admin's resource envelope for ``pipeline_id``.

        404 is translated to ``PipelineNotFoundError`` so callers get
        the actionable product error, not a raw HTTP status. Other
        network failures surface as ``AdminUnreachableError`` via
        ``_default_http_get``; injected ``http_get`` callables should
        raise the same for consistency.
        """
        url = (
            f"{self.admin_url.rstrip('/')}"
            f"/resources/{urllib.parse.quote(pipeline_id, safe=':/')}"
        )
        try:
            raw = self._http_get(url)
        except HTTPError as exc:
            if exc.code == 404:
                raise PipelineNotFoundError(
                    f"Pipeline config {pipeline_id!r} not found in admin "
                    f"registry at {self.admin_url!r}.\n"
                    f"To enable:\n"
                    f"  (a) Register it with the registry, from "
                    f"<kgspin-blueprint>/references/pipelines/.\n"
                    f"  (b) Or list available ids: "
                    f"`curl {self.admin_url}/resources?kind=pipeline_config`.\n"
                    f"  (c) Verify the name + version in the "
                    f"registry's pipeline listing."
                ) from exc
            raise
        if not raw:
            raise PipelineNotFoundError(
                f"admin returned an empty body for {pipeline_id!r}."
            )
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise PipelineNotFoundError(
                f"admin response for {pipeline_id!r} is not valid JSON: "
                f"{exc}"
            ) from exc

    def _read_pointer(self, pointer: dict, pipeline_id: str) -> bytes:
        """Resolve a pointer dict (from admin's Resource) to raw YAML bytes.

        Supports ``file://`` (local path) and ``https://`` (URL)
        pointers — the two schemes that admin registers for pipeline
        configs today. Other pointer kinds raise ``PipelineNotFoundError``
        with a clear "unsupported pointer scheme" message so operators
        see the concrete failure shape.
        """
        ptr_type = pointer.get("type")
        value = pointer.get("value")
        if not isinstance(value, str):
            raise PipelineNotFoundError(
                f"admin pointer for {pipeline_id!r} has no 'value' "
                f"field: {pointer!r}"
            )
        if ptr_type == "file":
            try:
                return Path(value).read_bytes()
            except FileNotFoundError as exc:
                raise PipelineNotFoundError(
                    f"admin FilePointer for {pipeline_id!r} targets "
                    f"{value!r} which does not exist on disk. Re-sync "
                    f"admin from kgspin-blueprint or re-register the "
                    f"pipeline config."
                ) from exc
        if ptr_type == "https":
            return self._http_get(value)
        raise PipelineNotFoundError(
            f"admin pointer for {pipeline_id!r} uses unsupported scheme "
            f"{ptr_type!r}; PipelineResolver accepts 'file' and 'https' "
            f"only in Wave 1."
        )

    def _default_http_get(self, url: str) -> bytes:
        """Default HTTP GET using stdlib urllib (no new deps, matches the alias resolver)."""
        try:
            with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT_SECONDS) as resp:
                return resp.read()
        except HTTPError:
            # Let the caller translate status codes. HTTPError carries
            # .code which ``_fetch_resource`` uses to detect 404.
            raise
        except URLError as exc:
            raise AdminUnreachableError.for_operation(
                operation=f"GET {url}",
                admin_url=self.admin_url,
                cause=exc,
            ) from exc


def _parse_yaml(raw: bytes, pipeline_id: str) -> dict:
    """Parse YAML bytes into a dict with a targeted error on non-dicts."""
    import yaml

    try:
        loaded = yaml.safe_load(raw)
    except yaml.YAMLError as exc:
        raise PipelineNotFoundError(
            f"pipeline YAML for {pipeline_id!r} failed to parse: {exc}"
        ) from exc
    if not isinstance(loaded, dict):
        raise PipelineNotFoundError(
            f"pipeline YAML for {pipeline_id!r} did not parse to a "
            f"dict (got {type(loaded).__name__}); resolver expects a "
            f"mapping at the document root."
        )
    return loaded
