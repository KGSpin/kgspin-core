"""``PreprocessorPipeline`` — the only legitimate runner for the chain
of bundle-declared :class:`DocumentPlugin` instances.

Construction goes through
:func:`build_pipeline_from_specs` (via :func:`build_pipeline_from_genre`) and only through that function;
resolution failures aggregate into a single
:class:`PreprocessorResolutionError` that names every missing spec,
the declaring bundle, and the admin catalog endpoint the operator
should consult.

Run-time semantics inherit from
:func:`kgspin_core.hub_dispatch.apply_document_preprocess_hooks`:
permissive-on-failure for individual plugin exceptions, but a
pipeline-level execution timeout (``PreprocessorExecutionError``) is a
hard fail-fast — silent skip-and-continue here would re-introduce the
same class of silent-divergence bug this pipeline closes.
"""

from __future__ import annotations

import logging
import os
import signal
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from kgspin_interface import PluginContext
from kgspin_interface.plugin import DocumentPlugin

from kgspin_core.hub_dispatch import apply_document_preprocess_hooks
from kgspin_core.plugin_fetcher import (
    AdminPluginFetcher,
    PluginFetchError,
)
from kgspin_core.plugin_resolver import (
    PluginContractViolation,
    PluginResolver,
    PluginSpec,
    RegisteredPlugin,
)

logger = logging.getLogger(__name__)

# Sub-task 2b (VP Sec M-2): pipeline-level execution timeout. Defaults
# to 60 seconds; configurable per-deployment via env var.
_DEFAULT_TIMEOUT_ENV = "KGSPIN_PREPROCESSOR_TIMEOUT_SECONDS"
_DEFAULT_TIMEOUT_SECONDS = 60.0


def _read_default_timeout() -> float | None:
    raw = os.environ.get(_DEFAULT_TIMEOUT_ENV)
    if raw is None:
        return _DEFAULT_TIMEOUT_SECONDS
    raw = raw.strip()
    if not raw:
        return _DEFAULT_TIMEOUT_SECONDS
    if raw.lower() in {"0", "off", "none", "disabled"}:
        return None
    try:
        value = float(raw)
    except ValueError:
        logger.warning(
            "ignoring non-numeric %s=%r; using default %.1fs",
            _DEFAULT_TIMEOUT_ENV, raw, _DEFAULT_TIMEOUT_SECONDS,
        )
        return _DEFAULT_TIMEOUT_SECONDS
    if value <= 0:
        return None
    return value


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _MissingSpecRecord:
    """One missing-spec finding aggregated by ``build_pipeline_from_specs``."""

    spec: PluginSpec
    reason: str


class PreprocessorResolutionError(PluginContractViolation):
    """Raised at pipeline construction when one or more declared
    preprocessor specs do not resolve against admin's catalog.

    Aggregates **all** missing specs (not first-miss-wins) so the
    operator gets the full picture in a single error. Subclasses
    :class:`PluginContractViolation` so existing handlers still catch
    it.

    Attributes:
        missing_specs: every :class:`PluginSpec` that failed to resolve.
        catalog_url: the admin catalog endpoint the operator should
            consult; ``None`` when ``KGSPIN_ADMIN_URL`` is unset.
        bundle_label: a short human-readable description of the bundle
            that declared the unresolvable specs (typically
            ``"<domain>@<version>"``); used in the error message so
            operators can locate the bundle without hunting.
    """

    def __init__(
        self,
        missing_specs: list[PluginSpec],
        catalog_url: str | None,
        bundle_label: str,
        per_spec_reasons: dict[tuple[str, str], str] | None = None,
    ) -> None:
        self.missing_specs = list(missing_specs)
        self.catalog_url = catalog_url
        self.bundle_label = bundle_label
        self.per_spec_reasons = dict(per_spec_reasons or {})
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        lines = [
            f"PreprocessorResolutionError: {len(self.missing_specs)} declared "
            f"preprocessor(s) did not resolve for bundle {self.bundle_label!r}.",
        ]
        for spec in self.missing_specs:
            reason = self.per_spec_reasons.get((spec.name, spec.version))
            suffix = f" — {reason}" if reason else ""
            lines.append(f"  - {spec.name}@{spec.version}{suffix}")
        if self.catalog_url:
            lines.append(
                f"Consult admin catalog at {self.catalog_url} for available plugins."
            )
        else:
            lines.append(
                "Set KGSPIN_ADMIN_URL to point at the admin catalog endpoint."
            )
        lines.append(
            "Next step: update the bundle's `preprocessors:` list or register "
            "the missing plugin with admin."
        )
        return "\n".join(lines)


class PreprocessorSpecError(PluginContractViolation):
    """Raised at pipeline construction when one or more declared
    preprocessor entries cannot be coerced into a ``{name, version}``
    :class:`PluginSpec`.

    This **replaces** the legacy ``WARNING; skip the entry`` behaviour in
    the legacy bundle coercer that dropped chains silently: a bundle
    whose declared preprocessors used an uncoercible shape (e.g. the
    version-less legacy ``{name, phase, file_types}`` shape, or a parsed
    :class:`kgspin_interface.bundle.Preprocessor` carrying a blank
    ``version``) had its entire chain silently dropped to ``[]``. The
    tuning then ran against an empty chain — a non-production signal
    that invalidated the measurement.

    The spec shape is ``{name, version}``
    and the version is part of the train/inference parity invariant
    (same name + same version → same admin-fetched source). An entry
    that omits either is a structurally broken bundle declaration and is
    surfaced here rather than silently no-op'd at extraction time.

    Aggregates **all** uncoercible entries (not first-bad-wins) so the
    operator sees every malformed entry in one error. Subclasses
    :class:`PluginContractViolation` so existing handlers still catch it.

    Attributes:
        bundle_label: ``"<domain>@<version>"`` of the declaring bundle.
        invalid_entries: ``(entry, reason)`` pairs — the raw declared
            entry and the human-readable reason it could not be coerced.
    """

    def __init__(
        self,
        bundle_label: str,
        invalid_entries: list[tuple[Any, str]],
    ) -> None:
        self.bundle_label = bundle_label
        self.invalid_entries = list(invalid_entries)
        super().__init__(self._format_message())

    def _format_message(self) -> str:
        count = len(self.invalid_entries)
        noun = "entry" if count == 1 else "entries"
        lines = [
            f"PreprocessorSpecError: {count} declared preprocessor {noun} on "
            f"bundle {self.bundle_label!r} could not be coerced to a "
            f"{{name, version}} spec. Silent-drop is removed — "
            f"uncoercible entries now fail loud:",
        ]
        for _entry, reason in self.invalid_entries:
            lines.append(f"  - {reason}")
        lines.append(
            "Fix the bundle's `preprocessors:` list so every entry declares "
            "both `name` and a pinned `version` (e.g. `version: '1.0.0'`)."
        )
        return "\n".join(lines)


class PreprocessorExecutionError(PluginContractViolation):
    """Raised when ``PreprocessorPipeline.run_on_bytes`` exceeds the
    configured ``timeout_seconds`` cap.

    Names the currently-executing plugin (when known) and the elapsed
    wall-clock time. Subclasses :class:`PluginContractViolation` so
    existing handlers still catch it.

    Hard fail-fast: there is no fallback to raw and no skip-and-continue
    (Anti-Pattern: Silent Failures).
    """

    def __init__(
        self,
        offending_plugin: str | None,
        elapsed_seconds: float,
        timeout_seconds: float,
    ) -> None:
        self.offending_plugin = offending_plugin
        self.elapsed_seconds = elapsed_seconds
        self.timeout_seconds = timeout_seconds
        offender = offending_plugin or "<unknown>"
        super().__init__(
            f"PreprocessorExecutionError: pipeline exceeded "
            f"timeout_seconds={timeout_seconds:.3f}s "
            f"(elapsed={elapsed_seconds:.3f}s) "
            f"while executing plugin {offender!r}. "
            f"Override via KGSPIN_PREPROCESSOR_TIMEOUT_SECONDS or pass "
            f"timeout_seconds=... to run_on_bytes()."
        )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PreprocessorPipeline:
    """An immutable, resolved chain of :class:`DocumentPlugin` instances
    plus the bundle metadata they were resolved against.

    Construction is the responsibility of
    :func:`build_pipeline_from_specs`; instances are not normally
    constructed directly. Two run methods share a single byte-path
    implementation so the path-vs-bytes split that produced the
    earlier parity bug cannot recur.
    """

    plugins: tuple[RegisteredPlugin, ...]
    bundle_label: str

    # ---- Run methods ---------------------------------------------------

    def run_on_bytes(
        self,
        raw_content: bytes,
        context: PluginContext,
        timeout_seconds: float | None = ...,
    ) -> str:
        """Apply the chain to ``raw_content``, returning the final string.

        Empty chain returns the bytes decoded as UTF-8 (a legitimate
        no-op state, distinct from "preprocessors silently dropped":
        the pipeline object still exists and observability sees a
        zero-length chain).

        ``timeout_seconds`` defaults to the value of
        ``KGSPIN_PREPROCESSOR_TIMEOUT_SECONDS`` (or 60s if unset).
        Pass an explicit ``None`` to disable the cap; pass a number to
        override. On expiry, raises :class:`PreprocessorExecutionError`
        — there is no skip-and-continue.
        """
        if timeout_seconds is ...:
            effective_timeout = _read_default_timeout()
        else:
            effective_timeout = timeout_seconds

        chain_len = len(self.plugins)
        source = getattr(context, "source_document", "")
        logger.info(
            "preprocessor_run_start chain_len=%d source=%s bundle=%s "
            "timeout_seconds=%s",
            chain_len, source, self.bundle_label,
            "off" if effective_timeout is None else f"{effective_timeout:.1f}",
        )

        start = time.monotonic()
        with _ExecutionTimeout(
            effective_timeout, plugin_holder=_CurrentPluginHolder(),
        ) as guard:
            try:
                result = _dispatch_with_progress_tracking(
                    list(self.plugins), raw_content, context, guard,
                )
            except _PreprocessorTimeout as exc:
                elapsed = time.monotonic() - start
                logger.error(
                    "preprocessor_run_timeout chain_len=%d elapsed_ms=%.1f "
                    "plugin=%s timeout_seconds=%.3f",
                    chain_len, elapsed * 1000.0,
                    exc.plugin or "<unknown>", exc.timeout_seconds,
                )
                raise PreprocessorExecutionError(
                    offending_plugin=exc.plugin,
                    elapsed_seconds=elapsed,
                    timeout_seconds=exc.timeout_seconds,
                ) from None

        elapsed = time.monotonic() - start
        logger.info(
            "preprocessor_run_complete chain_len=%d duration_ms=%.1f source=%s",
            chain_len, elapsed * 1000.0, source,
        )
        return result

    def run_on_path(
        self,
        file_path: Path,
        context: PluginContext,
        timeout_seconds: float | None = ...,
    ) -> str:
        """Read ``file_path`` as bytes and delegate to
        :meth:`run_on_bytes`. The path entry point is a thin shim over
        the bytes entry point — same chain, same context, same timeout
        contract."""
        raw = Path(file_path).read_bytes()
        return self.run_on_bytes(raw, context, timeout_seconds=timeout_seconds)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def build_pipeline_from_genre(
    genre: Any,
    fetcher: AdminPluginFetcher | None = None,
) -> PreprocessorPipeline:
    """Build the chain the GENRE declares (``ingest.plugins``).

    Normalization is a genre feature — a
    fact about the DOCUMENT FORM, not about the domain — so the chain is read
    from the genre artifact, never from a bundle. The legacy bundle
    ``preprocessors`` key and ``build_pipeline_from_bundle`` are REMOVED (intent
    record ``docs/refactor/unserved-keys/preprocessors.md``; consumer migration
    in ``docs/refactor/unserved-keys/CONSUMER-MEMO.md``).

    Entries are ``name@version`` strings (or ``{name, version}`` mappings). A
    genre that declares no chain yields the empty pipeline — its legitimate
    state. An entry that cannot be pinned (``@UNREGISTERED``, no version)
    raises :class:`PreprocessorSpecError`: a declared chain that cannot resolve
    is a refusal, never an empty chain.
    """
    ingest = _genre_block(genre, "ingest")
    entries = list((ingest or {}).get("plugins") or ())
    label = _genre_label(genre)
    return build_pipeline_from_specs(entries, label=label, fetcher=fetcher)


def build_pipeline_from_specs(
    entries: Any,
    *,
    label: str,
    fetcher: AdminPluginFetcher | None = None,
) -> PreprocessorPipeline:
    """Build a :class:`PreprocessorPipeline` from declared entries.

    The ONE constructor: :func:`build_pipeline_from_genre` and a
    caller that holds the specs as data (the run harness's opt-in file) both
    flow through it, which is what keeps train/inference parity testable.

    Resolution failures **aggregate** — every missing spec is collected
    before raising :class:`PreprocessorResolutionError`. The legacy
    "WARNING; continue with []" behaviour is removed.
    """
    specs = coerce_preprocessor_specs(entries, label=label)
    bundle_label = label

    if not specs:
        # Legitimate empty-chain state: pipeline exists, length 0.
        # Observability sees a zero-length chain rather than a missing
        # chain.
        logger.info(
            "preprocessor_chain_resolved bundle=%s plugins=[]",
            bundle_label,
        )
        return PreprocessorPipeline(plugins=(), bundle_label=bundle_label)

    fetcher = fetcher or AdminPluginFetcher()

    resolved: list[RegisteredPlugin] = []
    missing: list[_MissingSpecRecord] = []
    for spec in specs:
        try:
            resolved.append(
                PluginResolver.resolve(spec, DocumentPlugin, fetcher),
            )
        except (
            PluginFetchError,
            PluginContractViolation,
            FileNotFoundError,
        ) as exc:
            # Aggregate per-spec failures rather than first-miss-fail.
            # Wrap the reason for the operator-facing error message.
            missing.append(_MissingSpecRecord(
                spec=spec,
                reason=f"{type(exc).__name__}: {exc}".replace("\n", " "),
            ))
        except Exception as exc:  # noqa: BLE001
            # Unexpected error type — still aggregate; do not let one
            # surprise type prevent the operator from seeing the rest.
            from kgspin_core.surface.refusal import record_swallow
            record_swallow('preprocessing.pipeline.build_pipeline_from_specs', exc)
            missing.append(_MissingSpecRecord(
                spec=spec,
                reason=f"{type(exc).__name__}: {exc}".replace("\n", " "),
            ))

    if missing:
        raise PreprocessorResolutionError(
            missing_specs=[m.spec for m in missing],
            catalog_url=_catalog_url_for(fetcher),
            bundle_label=bundle_label,
            per_spec_reasons={
                (m.spec.name, m.spec.version): m.reason for m in missing
            },
        )

    chain_listing = ",".join(f"{p.name}@{p.version}" for p in resolved)
    logger.info(
        "preprocessor_chain_resolved bundle=%s plugins=[%s]",
        bundle_label, chain_listing,
    )
    return PreprocessorPipeline(
        plugins=tuple(resolved), bundle_label=bundle_label,
    )


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------


def coerce_preprocessor_specs(entries: Any, *, label: str = "unknown") -> list[PluginSpec]:
    """Coerce declared preprocessor entries to ``PluginSpec`` (fail loud).

    Accepts ``PluginSpec``, ``{name, version}`` mappings, objects exposing
    ``name``/``version``, and ``name@version`` strings (the genre's spelling).
    Any entry that cannot be coerced to a pinned ``{name, version}`` raises
    :class:`PreprocessorSpecError`, and **all** bad entries are aggregated
    into one error. The legacy BUNDLE read is gone (see
    :func:`build_pipeline_from_genre`).
    """
    raw = list(entries or [])
    specs: list[PluginSpec] = []
    invalid: list[tuple[Any, str]] = []
    for entry in raw:
        coerced = _coerce_one_preprocessor_entry(entry)
        if isinstance(coerced, PluginSpec):
            specs.append(coerced)
        else:
            invalid.append((entry, coerced))

    if invalid:
        raise PreprocessorSpecError(
            bundle_label=label,
            invalid_entries=invalid,
        )
    return specs


def _coerce_one_preprocessor_entry(entry: Any) -> PluginSpec | str:
    """Coerce a single declared preprocessor entry to a ``PluginSpec``.

    Returns the :class:`PluginSpec` on success, or a human-readable
    reason string on failure (the caller aggregates reasons into a
    :class:`PreprocessorSpecError`). Never silently skips.
    """
    if isinstance(entry, PluginSpec):
        return entry
    if isinstance(entry, str):
        # the genre's spelling: `name@version`; `@UNREGISTERED` is a declared
        # name with no minted registry version — not resolvable, so refused
        name, _, version = entry.partition("@")
        if not version or version.strip().upper() == "UNREGISTERED":
            return (f"{entry!r} declares no pinned registry version "
                    f"(`@UNREGISTERED` or none); a declared chain that cannot "
                    f"resolve is refused, never run as an empty chain")
        entry = {"name": name, "version": version}

    if isinstance(entry, dict):
        name = entry.get("name")
        version = entry.get("version")
    else:
        # Parsed kgspin_interface Preprocessor (pydantic) or any
        # object exposing name/version. Scalars (str/int) fall through
        # to None and fail loud below.
        name = getattr(entry, "name", None)
        version = getattr(entry, "version", None)

    if not isinstance(name, str) or not name.strip():
        return (
            f"missing or invalid 'name' (got entry {entry!r}); a preprocessor "
            f"entry must be a PluginSpec, a {{'name': ..., 'version': ...}} "
            f"dict, or an object exposing name/version"
        )
    if not isinstance(version, str) or not version.strip():
        return (
            f"preprocessor {name!r} declares no pinned 'version' "
            f"(got {version!r}); preprocessors are pinned by "
            f"{{name, version}} so train- and inference-time resolve the "
            f"identical admin-fetched source. Add e.g. `version: '1.0.0'`"
        )
    return PluginSpec(name=name, version=version)


def _genre_block(genre: Any, name: str) -> Any:
    """A top-level genre block from a ``NativeGenre`` or a raw mapping."""
    if genre is None:
        return None
    data = genre.as_service() if hasattr(genre, "as_service") else genre
    return data.get(name) if isinstance(data, dict) else None


def _genre_label(genre: Any) -> str:
    identity = _genre_block(genre, "identity") or {}
    return f"{identity.get('name') or 'genre'}@{identity.get('version') or 'unversioned'}"


def _catalog_url_for(fetcher: AdminPluginFetcher) -> str | None:
    base = getattr(fetcher, "admin_url", None)
    if not base:
        return None
    return f"{base.rstrip('/')}/plugins"


# ---------------------------------------------------------------------------
# Timeout enforcement
# ---------------------------------------------------------------------------


class _PreprocessorTimeout(BaseException):
    """Internal sentinel raised by the SIGALRM handler to signal a
    pipeline-level timeout. Caught by ``run_on_bytes`` and re-raised as
    the public :class:`PreprocessorExecutionError`.

    Extends :class:`BaseException` (not :class:`Exception`) so the
    permissive-on-failure ``except Exception`` block inside
    :func:`apply_document_preprocess_hooks` does not swallow it. Same
    pattern :class:`KeyboardInterrupt` uses for signal-derived control
    flow.
    """

    def __init__(self, timeout_seconds: float, plugin: str | None) -> None:
        self.timeout_seconds = timeout_seconds
        self.plugin = plugin
        super().__init__(
            f"preprocessor pipeline exceeded {timeout_seconds:.3f}s",
        )


@dataclass
class _CurrentPluginHolder:
    """Mutable holder so the SIGALRM handler can name which plugin was
    executing when the deadline tripped."""

    name: str | None = None


class _ExecutionTimeout:
    """Context manager that arms a SIGALRM-based deadline.

    Falls back to a no-op when:
      - ``timeout_seconds`` is ``None`` (caller opted out), or
      - the current thread is not the main thread (signals can only
        be installed from the main thread; worker-process deployment
        keeps preprocessing on the main thread, but unit
        tests sometimes run inside threads).

    On entry, records the previous handler so we restore it on exit.
    """

    def __init__(
        self,
        timeout_seconds: float | None,
        plugin_holder: _CurrentPluginHolder,
    ) -> None:
        self.timeout_seconds = timeout_seconds
        self.plugin_holder = plugin_holder
        self._installed = False
        self._previous_handler: Any = None
        self._previous_alarm: float = 0.0

    def __enter__(self) -> "_ExecutionTimeout":
        if self.timeout_seconds is None or self.timeout_seconds <= 0:
            return self
        if not _can_install_signal():
            return self
        self._previous_handler = signal.signal(
            signal.SIGALRM, self._on_timeout,
        )
        # setitimer accepts float seconds; signal.alarm only accepts
        # int. Use setitimer for sub-second resolution in tests.
        self._previous_alarm = signal.setitimer(
            signal.ITIMER_REAL, float(self.timeout_seconds),
        )[0]
        self._installed = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._installed:
            return
        # Disarm before restoring the handler so a stray SIGALRM doesn't
        # land in the original handler.
        signal.setitimer(signal.ITIMER_REAL, self._previous_alarm)
        signal.signal(signal.SIGALRM, self._previous_handler)
        self._installed = False

    def _on_timeout(self, signum, frame) -> None:  # noqa: ARG002
        raise _PreprocessorTimeout(
            timeout_seconds=float(self.timeout_seconds or 0.0),
            plugin=self.plugin_holder.name,
        )


def _can_install_signal() -> bool:
    """SIGALRM is POSIX-only and main-thread-only."""
    if not hasattr(signal, "SIGALRM"):
        return False
    try:
        import threading
        return threading.current_thread() is threading.main_thread()
    # ARCH: ABSENCE_PROBE — a broad except here IS the declared fallback
    except Exception:
        return False


def _dispatch_with_progress_tracking(
    plugins: list[RegisteredPlugin],
    raw_content: bytes,
    context: PluginContext,
    guard: _ExecutionTimeout,
) -> str:
    """Dispatch wrapper that updates ``guard.plugin_holder.name`` so the
    timeout handler can name the offending plugin.

    Empty plugin list short-circuits to the same UTF-8 decode behaviour
    as ``apply_document_preprocess_hooks``."""
    if not plugins:
        return raw_content.decode("utf-8", errors="replace")

    # Re-implement the chained-bytes loop here so we can update
    # plugin_holder.name between plugins; delegating to
    # apply_document_preprocess_hooks would hide that boundary.
    current: bytes = raw_content
    last_text: str | None = None
    for entry in plugins:
        guard.plugin_holder.name = f"{entry.name}@{entry.version}"
        # Hand off to the hub dispatcher for a single-element list so the
        # permissive-on-failure + REQ-001 semantics stay in
        # one place. Failures inside apply_document_preprocess_hooks are
        # caught + logged + skipped per that contract.
        out = apply_document_preprocess_hooks([entry], current, context)
        last_text = out
        current = out.encode("utf-8")
    guard.plugin_holder.name = None

    if last_text is None:
        return raw_content.decode("utf-8", errors="replace")
    return last_text
