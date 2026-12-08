"""HTTP adapter implementing kgspin-interface's ``ResourceRegistryClient``
Protocol (REQ-005 T1).

Core consumes admin's Resource Registry over HTTP. Core NEVER imports
the admin package — the dep graph is: interface upstream of everything;
admin downstream; sibling repos (including core) never import admin
directly.

Trust model (1.0.0):
- No TLS enforcement — intended for localhost / trusted-internal-network.
- No signature verification.
- ``X-Actor`` header required on every mutation for audit lineage
  (non-negotiable). The ``actor`` kwarg on every
  register_* method becomes the header value.

Configuration:
- ``KGSPIN_ADMIN_URL`` env var (shared with ``AdminPluginFetcher``).
  Defaults to ``http://127.0.0.1:8750`` matching admin's bootstrap.

Structured recovery:
``AdminServiceUnreachableError.for_operation(...)`` carries the failed
operation name, the URL core tried, and the 3 recovery paths as
structured fields + a message. Not a string-only error.

Artifact class: admin's
bundle-registration routes require an ``artifact_class`` discriminator
and 422 without it. Core is a named external registrant, so both
``register_bundle_compiled`` and ``register_bundle_source_yaml`` ALWAYS
put the key on the wire. See ``ARTIFACT_CLASSES`` below.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError

from kgspin_interface.installation import InstallationConfig
from kgspin_interface.resources import (
    BundleCompiledMetadata,
    BundleSourceYamlMetadata,
    CorpusDocumentMetadata,
    FetcherMetadata,
    FilePointer,
    HttpsPointer,
    PipelineConfigMetadata,
    Pointer,
    PluginMetadata,
    PromptTemplateMetadata,
    Resource,
    ResourceKind,
    ResourceStatus,
)
from kgspin_interface.tuning import TuningRunMetadata

logger = logging.getLogger(__name__)


from kgspin_core.http_config import HTTP_TIMEOUT_SECONDS as _HTTP_TIMEOUT_SECONDS

_DEFAULT_ADMIN_URL = "http://127.0.0.1:8750"


# ---------------------------------------------------------------------------
# Artifact class
# ---------------------------------------------------------------------------

# Admin's bundle registry discriminates what a registered bundle record
# actually IS, so a typing-schema distillation can never capture a
# domain route from an authored extraction bundle (the `tech-v3` trap).
# Registration is fail-loud: a POST to /resources/bundle_compiled or
# /resources/bundle_source_yaml without `artifact_class` is a 422, and
# an out-of-vocabulary value is a 400.
#
# The vocabulary is MIRRORED here, not imported: core never imports
# the admin package (see the dep graph in the module docstring). Admin owns the source of truth
# (its artifact-class registry); if that set
# grows, this mirror is the drift point.
ARTIFACT_CLASS_EXTRACTION_BUNDLE = "extraction-bundle"
ARTIFACT_CLASS_TYPING_SCHEMA = "typing-schema"
ARTIFACT_CLASS_ALPHA = "alpha"
ARTIFACT_CLASS_OTHER = "other"

ARTIFACT_CLASSES = frozenset(
    {
        ARTIFACT_CLASS_EXTRACTION_BUNDLE,
        ARTIFACT_CLASS_TYPING_SCHEMA,
        ARTIFACT_CLASS_ALPHA,
        ARTIFACT_CLASS_OTHER,
    }
)

# Core is a pure extraction engine: every bundle it can compile and
# register is an authored extraction bundle. It has no typing-schema
# distillation or alpha-artifact emission path, so this default is the
# correct classification for core's own registrations — not a
# convenience fallback. Callers registering something else pass the
# class explicitly; an unknown value fails loud locally.
DEFAULT_ARTIFACT_CLASS = ARTIFACT_CLASS_EXTRACTION_BUNDLE

# The wire key. Sibling of `metadata`, NOT a field on it: admin's
# request models are `extra="forbid"` and so are the interface's
# BundleCompiledMetadata / BundleSourceYamlMetadata, so nesting the key
# under `metadata` would 422 on the metadata model instead.
ARTIFACT_CLASS_BODY_KEY = "artifact_class"


def validate_artifact_class(value: str) -> str:
    """Return ``value`` iff it names a member of :data:`ARTIFACT_CLASSES`.

    Raises ``ValueError`` naming the valid set otherwise. Mirrors admin's
    ``validate_artifact_class`` so a typo fails here, at the call site,
    instead of costing an HTTP round-trip to learn it's a 400.
    """
    if not isinstance(value, str) or value not in ARTIFACT_CLASSES:
        valid = ", ".join(sorted(ARTIFACT_CLASSES))
        raise ValueError(
            f"invalid artifact_class {value!r}; valid values: {valid}"
        )
    return value


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class AdminServiceError(Exception):
    """Base class for admin-API errors surfaced to core."""


@dataclass(frozen=True)
class RecoveryPath:
    """One of the structured enablement steps operators can try.

    Structured, not just string.
    """

    label: str  # e.g., "Check KGSPIN_ADMIN_URL"
    command: str  # e.g., "env | grep KGSPIN_ADMIN_URL"
    detail: str  # human-readable expansion


class AdminServiceUnreachableError(AdminServiceError):
    """Raised when admin's HTTP endpoint is unreachable + we can't
    proceed (e.g., no cached fallback for the operation).

    Structured recovery. Callers can
    introspect ``.operation``, ``.admin_url``, ``.recovery_paths`` for
    UI rendering; the string form is a fallback for bare ``except``
    handlers.
    """

    def __init__(
        self,
        operation: str,
        admin_url: str | None,
        cause: BaseException | None = None,
        recovery_paths: list[RecoveryPath] | None = None,
    ) -> None:
        self.operation = operation
        self.admin_url = admin_url
        self.cause = cause
        self.recovery_paths = recovery_paths or _default_recovery_paths(admin_url)

        url_desc = admin_url or "<unset KGSPIN_ADMIN_URL>"
        paths_text = "\n".join(
            f"  ({chr(ord('a') + i)}) {p.label}: {p.command}\n       {p.detail}"
            for i, p in enumerate(self.recovery_paths)
        )
        message = (
            f"resource registry service unreachable during "
            f"{operation!r} against {url_desc}. "
            f"Core is a pure extraction engine and cannot proceed "
            f"without admin for this operation.\n"
            f"Recovery paths:\n{paths_text}"
        )
        super().__init__(message)

    @classmethod
    def for_operation(
        cls,
        operation: str,
        admin_url: str | None,
        cause: BaseException | None = None,
    ) -> "AdminServiceUnreachableError":
        return cls(operation=operation, admin_url=admin_url, cause=cause)


def _default_recovery_paths(admin_url: str | None) -> list[RecoveryPath]:
    url = admin_url or _DEFAULT_ADMIN_URL
    return [
        RecoveryPath(
            label="Start the admin service",
            command="start the resource registry service (host 127.0.0.1, port 8750)",
            detail=(
                f"Run the admin FastAPI service so it listens at "
                f"{url}. Verify with `curl {url}/health`."
            ),
        ),
        RecoveryPath(
            label="Verify KGSPIN_ADMIN_URL is correct",
            command="env | grep KGSPIN_ADMIN_URL",
            detail=(
                f"Core read KGSPIN_ADMIN_URL={admin_url!r}. If that "
                f"points at the wrong host/port, export the correct "
                f"value before re-running."
            ),
        ),
        RecoveryPath(
            label="Check network / firewall reachability",
            command=f"curl -v {url}/health",
            detail=(
                "A 'Connection refused' means admin isn't running; a "
                "timeout means a firewall is blocking the path. For "
                "docker deployments, verify the admin container's "
                "port mapping covers the above URL."
            ),
        ),
    ]


class InstallationConfigNotFound(AdminServiceError):
    """No active installation_config is registered, or the requested
    version_hash is not in the registry.

    Phase 2 INSTALLATION: provenance integrity is
    non-negotiable — we fail fast at orchestrator startup instead of
    silently falling back to a stale cached config.
    """


class InstallationConfigInvalid(AdminServiceError):
    """Admin returned a malformed or schema-violating installation_config
    body. Wraps the underlying ``pydantic.ValidationError`` as ``.cause``.
    """

    def __init__(self, message: str, cause: BaseException | None = None) -> None:
        super().__init__(message)
        self.cause = cause


class AdminServiceHTTPError(AdminServiceError):
    """Admin returned a non-2xx response. RFC-7807 error body parsed
    into ``.problem_detail`` if present."""

    def __init__(
        self,
        status: int,
        operation: str,
        admin_url: str,
        problem_detail: dict[str, Any] | None = None,
        raw_body: str = "",
    ) -> None:
        self.status = status
        self.operation = operation
        self.admin_url = admin_url
        self.problem_detail = problem_detail or {}
        self.raw_body = raw_body
        title = (problem_detail or {}).get("title", "")
        detail = (problem_detail or {}).get("detail", "")
        msg = (
            f"admin {operation!r} returned HTTP {status} from "
            f"{admin_url}"
        )
        if title:
            msg += f" ({title})"
        if detail:
            msg += f": {detail}"
        super().__init__(msg)


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------


class AdminResourceRegistryClient:
    """HTTP implementation of ``kgspin_interface.ResourceRegistryClient``.

    Satisfies the Protocol structurally; callers inject via DI.

    Example::

        from kgspin_core.registry_client import AdminResourceRegistryClient
        client = AdminResourceRegistryClient()  # reads KGSPIN_ADMIN_URL
        resources = client.list(kind=ResourceKind.CORPUS_DOCUMENT)
    """

    def __init__(self, admin_url: str | None = None) -> None:
        self.admin_url = (
            admin_url
            or os.environ.get("KGSPIN_ADMIN_URL")
            or _DEFAULT_ADMIN_URL
        )

    # -- Registration (POST) --

    def register_corpus_document(
        self,
        metadata: CorpusDocumentMetadata,
        pointer: Pointer,
        actor: str,
    ) -> Resource:
        body = {
            "metadata": _model_to_dict(metadata),
            "pointer": _model_to_dict(pointer),
        }
        return self._post("corpus_document", body, actor)

    def register_bundle_source_yaml(
        self,
        metadata: BundleSourceYamlMetadata,
        pointer: Pointer,
        actor: str,
        *,
        artifact_class: str = DEFAULT_ARTIFACT_CLASS,
    ) -> Resource:
        """Register an authored bundle YAML.

        ``artifact_class`` is always sent — admin 422s without it. It
        defaults to ``extraction-bundle`` because that is what core
        emits; see :data:`DEFAULT_ARTIFACT_CLASS`.
        """
        body = {
            "metadata": _model_to_dict(metadata),
            "pointer": _model_to_dict(pointer),
            ARTIFACT_CLASS_BODY_KEY: validate_artifact_class(artifact_class),
        }
        return self._post("bundle_source_yaml", body, actor)

    def register_bundle_compiled(
        self,
        metadata: BundleCompiledMetadata,
        pointer: Pointer,
        actor: str,
        compiled_from_run_id: str | None = None,
        *,
        artifact_class: str = DEFAULT_ARTIFACT_CLASS,
    ) -> Resource:
        """Register a compiled bundle.

        ``artifact_class`` is always sent — admin 422s without it. It
        defaults to ``extraction-bundle`` because that is what core
        emits; see :data:`DEFAULT_ARTIFACT_CLASS`.
        """
        body: dict[str, Any] = {
            "metadata": _model_to_dict(metadata),
            "pointer": _model_to_dict(pointer),
            ARTIFACT_CLASS_BODY_KEY: validate_artifact_class(artifact_class),
        }
        if compiled_from_run_id is not None:
            body["compiled_from_run_id"] = compiled_from_run_id
        return self._post("bundle_compiled", body, actor)

    def register_fetcher(
        self,
        metadata: FetcherMetadata,
        actor: str,
    ) -> Resource:
        body = {"metadata": _model_to_dict(metadata)}
        return self._post("fetcher", body, actor)

    def register_plugin(
        self,
        metadata: PluginMetadata,
        actor: str,
    ) -> Resource:
        body = {"metadata": _model_to_dict(metadata)}
        return self._post("plugin", body, actor)

    def register_tuning_run(
        self,
        metadata: TuningRunMetadata,
        actor: str,
    ) -> Resource:
        body = {"metadata": _model_to_dict(metadata)}
        return self._post("tuning_run", body, actor)

    def register_pipeline_config(
        self,
        metadata: PipelineConfigMetadata,
        pointer: Pointer,
        actor: str,
    ) -> Resource:
        body = {
            "metadata": _model_to_dict(metadata),
            "pointer": _model_to_dict(pointer),
        }
        return self._post("pipeline_config", body, actor)

    def register_prompt_template(
        self,
        metadata: PromptTemplateMetadata,
        pointer: Pointer,
        actor: str,
    ) -> Resource:
        body = {
            "metadata": _model_to_dict(metadata),
            "pointer": _model_to_dict(pointer),
        }
        return self._post("prompt_template", body, actor)

    # -- Read (GET) --

    def get(self, id: str) -> Resource | None:
        op = f"get(id={id!r})"
        url = f"{self.admin_url.rstrip('/')}/resources/{id}"
        try:
            data = self._http_get(url, op)
        except AdminServiceHTTPError as exc:
            if exc.status == 404:
                return None
            raise
        return _resource_from_dict(data)

    def list(
        self,
        kind: ResourceKind,
        *,
        domain: str | None = None,
        source: str | None = None,
        status: ResourceStatus | None = None,
        limit: int | None = None,
    ) -> list[Resource]:
        op = f"list(kind={kind!r})"
        params: list[str] = [f"kind={kind.value}"]
        if domain is not None:
            params.append(f"domain={urllib.parse.quote(domain)}")
        if source is not None:
            params.append(f"source={urllib.parse.quote(source)}")
        if status is not None:
            params.append(f"status={status.value}")
        if limit is not None:
            params.append(f"limit={int(limit)}")
        url = f"{self.admin_url.rstrip('/')}/resources?{'&'.join(params)}"
        data = self._http_get(url, op)
        items = data.get("items") if isinstance(data, dict) else data
        if not isinstance(items, list):
            raise AdminServiceHTTPError(
                status=200,
                operation=op,
                admin_url=self.admin_url,
                raw_body=json.dumps(data),
                problem_detail={"detail": "response missing 'items' list"},
            )
        return [_resource_from_dict(item) for item in items]

    def get_active_installation_config(self) -> InstallationConfig:
        """Fetch admin's currently-active ``InstallationConfig``.

        Phase 2 INSTALLATION. Mirrors the admin route
        ``GET /resources/installation_config/active`` and resolves the returned pointer
        to load the canonical-JSON body.

        Failure modes:
        - 404 (no active config): raises :class:`InstallationConfigNotFound`.
        - Pointer resolution failure (file missing, scheme unsupported):
          raises :class:`InstallationConfigInvalid`.
        - Body parse failure: raises :class:`InstallationConfigInvalid`
          wrapping the ``pydantic.ValidationError`` as ``.cause``.
        - Admin unreachable: raises :class:`AdminServiceUnreachableError`
          (provenance integrity is non-negotiable — no silent fallback
          to a "last known good" cached config).
        """
        op = "get_active_installation_config"
        url = (
            f"{self.admin_url.rstrip('/')}"
            f"/resources/installation_config/active"
        )
        try:
            data = self._http_get(url, op)
        except AdminServiceHTTPError as exc:
            if exc.status == 404:
                raise InstallationConfigNotFound(
                    "no active installation_config is registered with admin"
                ) from exc
            raise
        if not isinstance(data, dict):
            raise InstallationConfigInvalid(
                f"admin returned non-dict response for {op}: {type(data).__name__}"
            )
        resource = _resource_from_dict(data)
        return self._load_installation_config_body(resource, op)

    def get_installation_config(self, version_hash: str) -> InstallationConfig:
        """Fetch a specific ``InstallationConfig`` version by its hash.

        Used for replay / pinned-extract reproduction. Mirrors the
        generic ``GET /resources/{id}`` route (admin derives the
        resource ID from the hash).
        """
        op = f"get_installation_config(hash={version_hash!r})"
        # Admin's id convention: f"installation_config:{hash}". We
        # accept either the raw hash or the prefixed id.
        rid = (
            version_hash if version_hash.startswith("installation_config:")
            else f"installation_config:{version_hash}"
        )
        url = f"{self.admin_url.rstrip('/')}/resources/{rid}"
        try:
            data = self._http_get(url, op)
        except AdminServiceHTTPError as exc:
            if exc.status == 404:
                raise InstallationConfigNotFound(
                    f"installation_config version {version_hash!r} "
                    f"not found in admin registry"
                ) from exc
            raise
        if not isinstance(data, dict):
            raise InstallationConfigInvalid(
                f"admin returned non-dict response for {op}: "
                f"{type(data).__name__}"
            )
        resource = _resource_from_dict(data)
        return self._load_installation_config_body(resource, op)

    def _load_installation_config_body(
        self, resource: Resource, op: str,
    ) -> InstallationConfig:
        """Resolve the resource's pointer to the body bytes, parse + validate.

        Split out so tests can mock the network leg without re-implementing
        body loading.
        """
        from pydantic import ValidationError as _ValidationError

        pointer = resource.pointer
        if pointer is None:
            raise InstallationConfigInvalid(
                f"resource {resource.id!r} has no pointer to a body file"
            )

        try:
            body_bytes = self._read_pointer_bytes(pointer, op)
        except (OSError, ValueError) as exc:
            raise InstallationConfigInvalid(
                f"failed to read installation_config body from "
                f"pointer {pointer!r}: {exc}"
            ) from exc

        try:
            body_dict = json.loads(body_bytes)
        except json.JSONDecodeError as exc:
            raise InstallationConfigInvalid(
                f"installation_config body at {pointer!r} is not "
                f"valid JSON: {exc}"
            ) from exc

        try:
            return InstallationConfig.model_validate(body_dict)
        except _ValidationError as exc:
            raise InstallationConfigInvalid(
                f"installation_config body fails schema validation: {exc}",
                cause=exc,
            ) from exc

    def _read_pointer_bytes(self, pointer: Pointer, op: str) -> bytes:
        """Resolve a Pointer to its body bytes.

        Currently supports FilePointer (local filesystem read) and
        HttpsPointer (GET via admin's HTTP envelope). Other pointer
        types raise ``ValueError`` — extend here when admin starts
        emitting them for installation_config bodies.
        """
        if isinstance(pointer, FilePointer):
            with open(pointer.value, "rb") as fh:
                return fh.read()
        if isinstance(pointer, HttpsPointer):
            # Use the same admin HTTP path so transient errors are
            # mapped to AdminServiceUnreachableError consistently.
            try:
                with urllib.request.urlopen(
                    pointer.value, timeout=_HTTP_TIMEOUT_SECONDS,
                ) as resp:
                    return resp.read() or b""
            except (HTTPError, URLError) as exc:
                raise AdminServiceUnreachableError.for_operation(
                    operation=f"{op}:resolve_pointer",
                    admin_url=str(pointer.value),
                    cause=exc,
                ) from exc
        raise ValueError(
            f"unsupported pointer type for installation_config body: "
            f"{type(pointer).__name__}"
        )

    def resolve_pointer(self, id: str) -> Pointer | None:
        op = f"resolve_pointer(id={id!r})"
        # (2026-04-19) URL fix: admin's real route is
        # `/pointer/{id}`, not
        # `/resources/{id}/pointer`. Prior tests passed because the mock
        # fixture matched the client's wrong URL; hitting real admin
        # would 404 every time. See consumer memo §"Read side".
        url = f"{self.admin_url.rstrip('/')}/pointer/{id}"
        try:
            data = self._http_get(url, op)
        except AdminServiceHTTPError as exc:
            if exc.status == 404:
                return None
            raise
        if data is None:
            return None
        return _pointer_from_dict(data)

    # -- Internals --

    def _post(self, kind: str, body: dict[str, Any], actor: str) -> Resource:
        op = f"register_{kind}"
        url = f"{self.admin_url.rstrip('/')}/resources/{kind}"
        data = self._http_post(url, body, actor, op)
        return _resource_from_dict(data)

    def _http_post(
        self,
        url: str,
        body: dict[str, Any],
        actor: str,
        operation: str,
    ) -> Any:
        """HTTP POST with X-Actor audit header + RFC-7807 error parsing."""
        if not actor:
            raise ValueError(
                f"admin mutations require a non-empty `actor` (X-Actor "
                f"header); received empty string for {operation}"
            )
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Content-Type": "application/json",
                "X-Actor": actor,
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_SECONDS) as resp:
                return json.loads(resp.read() or b"null")
        except HTTPError as exc:
            raise self._http_error_to_admin_error(
                exc, operation=operation,
            ) from exc
        except URLError as exc:
            raise AdminServiceUnreachableError.for_operation(
                operation=operation, admin_url=self.admin_url, cause=exc,
            ) from exc

    def _http_get(self, url: str, operation: str) -> Any:
        try:
            with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT_SECONDS) as resp:
                raw = resp.read()
                if not raw:
                    return None
                return json.loads(raw)
        except HTTPError as exc:
            raise self._http_error_to_admin_error(
                exc, operation=operation,
            ) from exc
        except URLError as exc:
            raise AdminServiceUnreachableError.for_operation(
                operation=operation, admin_url=self.admin_url, cause=exc,
            ) from exc

    def _http_error_to_admin_error(
        self, exc: HTTPError, operation: str,
    ) -> AdminServiceHTTPError:
        raw = ""
        problem: dict[str, Any] | None = None
        try:
            raw_bytes = exc.read()
            raw = raw_bytes.decode("utf-8", errors="replace")
            parsed = json.loads(raw) if raw else None
            if isinstance(parsed, dict):
                problem = parsed
        except Exception as parse_exc:
            # RFC-7807 parse failed — we still return the HTTP error
            # envelope without structured problem detail, but log the
            # class of parse failure so "problem_detail is None"
            # mysteries are debuggable.
            logger.warning(
                "admin RFC-7807 parse failed for %s (%s: %s); "
                "returning HTTP error without structured problem detail",
                operation, type(parse_exc).__name__, parse_exc,
            )
        return AdminServiceHTTPError(
            status=exc.code,
            operation=operation,
            admin_url=self.admin_url,
            problem_detail=problem,
            raw_body=raw,
        )


# ---------------------------------------------------------------------------
# Serialization helpers
# ---------------------------------------------------------------------------


def _model_to_dict(model: Any) -> dict[str, Any]:
    """Convert a pydantic BaseModel to a JSON-serializable dict.

    Preserves discriminator fields on Pointer union + ResourceKind enum
    values.
    """
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json", by_alias=True)
    # Defensive — admin always ships pydantic models per the Protocol.
    raise TypeError(
        f"expected pydantic BaseModel, got {type(model).__name__}"
    )


def _resource_from_dict(data: Any) -> Resource:
    if not isinstance(data, dict):
        raise ValueError(
            f"expected Resource dict, got {type(data).__name__}: {data!r}"
        )
    return Resource.model_validate(data)


def _pointer_from_dict(data: Any) -> Pointer:
    if not isinstance(data, dict):
        raise ValueError(
            f"expected Pointer dict, got {type(data).__name__}: {data!r}"
        )
    from pydantic import TypeAdapter

    return TypeAdapter(Pointer).validate_python(data)
