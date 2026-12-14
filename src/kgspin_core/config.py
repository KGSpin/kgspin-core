"""Core runtime configuration surface.

One ``CoreSettings`` class declares every structural setting kgspin-core
reads. The operator configures it by editing ``config.yaml`` (gitignored)
generated on first run from the committed ``config.template.yaml``.

Source precedence (highest wins):

1. CLI flags — passed as ``cli_overrides`` to :func:`load_settings`.
2. Legacy env vars — the pre-ADR ``KGEN_*`` / ``KGSPIN_*`` / vendor
   ``*_MODEL`` / ``*_BASE_URL`` names, kept working through the alpha
   compatibility window. Each hit emits a ``DeprecationWarning`` on
   first observation in-process.
3. ``config.yaml`` — operator's per-deployment structural config.
4. ``config.template.yaml`` defaults — baseline shipped with the repo.

Secrets stay in env vars (``OPENAI_API_KEY``, ``GEMINI_API_KEY``,
``ANTHROPIC_API_KEY``, ``MISTRAL_API_KEY``). The ``KGSPIN_ADMIN_URL``
env var is also preserved as env-only: it is the per-deployment URL to
a sibling service, not kgspin-core's own structural config.

``KGSPIN_CORE_CONFIG`` overrides the config-file path. Without it, ``config.yaml`` is looked for in the
working directory, then at the top of the git worktree, then as ``~/.config/kgspin/core.yaml``
(:func:`resolve_config_path`).
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any, Literal, TypeVar

import yaml
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

CONFIG_FILENAME = "config.yaml"
TEMPLATE_FILENAME = "config.template.yaml"
CONFIG_PATH_ENV = "KGSPIN_CORE_CONFIG"
USER_CONFIG_FILENAME = "core.yaml"

_CHANGEME_RE = re.compile(r"^<CHANGE_ME(_[A-Z0-9_]+)?>$")

# Legacy env vars → dotted settings path. Preserved for one release
# window; removal is a separate post-alpha
# sprint. Secrets and ``KGSPIN_ADMIN_URL`` are NOT in this map — they
# remain direct env reads at their original call sites.
_LEGACY_ENV_MAP: dict[str, tuple[str, ...]] = {
    "KGSPIN_PLUGIN_CACHE_DIR": ("plugins", "cache_dir"),
    "KGEN_ENTITY_LISTS_PATH": ("entity_lists", "path"),
    "KGEN_DEV_MODE": ("features", "dev_mode"),
    "KGEN_LLM_BACKEND": ("llm", "default_backend"),
    "KGSPIN_PRIMARY_BACKEND": ("llm", "fleet_aliases", "primary"),
    "KGSPIN_FALLBACK_BACKEND": ("llm", "fleet_aliases", "fallback"),
    "KGSPIN_FAST_BACKEND": ("llm", "fleet_aliases", "fast"),
    "OLLAMA_BASE_URL": ("llm", "ollama", "base_url"),
    "OLLAMA_MODEL": ("llm", "ollama", "model"),
    "OPENAI_MODEL": ("llm", "openai", "model"),
    "ANTHROPIC_MODEL": ("llm", "anthropic", "model"),
    "GEMINI_MODEL": ("llm", "gemini", "model"),
    "MISTRAL_MODEL": ("llm", "mistral", "model"),
    "NEXA_BASE_URL": ("llm", "nexa", "base_url"),
    "NEXA_MODEL": ("llm", "nexa", "model"),
}

# Env names that carry bool values (see _parse_legacy_value / _serialize_env_value).
_BOOL_ENVS = frozenset({"KGEN_DEV_MODE"})


def dev_mode_enabled() -> bool:
    """Return True when ``features.dev_mode`` is on — canonical read.

    Wave-A (2026-04-22): consolidates the ad-hoc ``os.environ.get("KGEN_DEV_MODE", "") == "1"``
    reads inside extraction code onto a single helper that mirrors the
    ``_LEGACY_ENV_MAP`` interpretation (``"1" / "true" / "yes"`` are
    truthy). Callers who've already loaded a ``CoreSettings`` should
    read ``settings.features.dev_mode`` directly; this helper is for
    hot paths that don't want to pay the ``load_settings`` cost.
    """
    raw = os.environ.get("KGEN_DEV_MODE", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


class SchemaArchiveUnavailableError(RuntimeError):
    """The schema archive could not be resolved.

    Raised rather than skipping the gate. A version check that passes when it
    cannot find its own reference is not a check — that failure mode is exactly
    how ``bundle_schema_version: '3.1'`` came to be stamped on every bundle in
    the fleet while no document defined it.
    """


#: Env override for the immutable schema archive (one ``v<version>.yaml`` per
#: version). Deployment-supplied, because kgspin-core is the engine and carries
#: no consumer's directory layout.
SCHEMA_ARCHIVE_ENV = "KGSPIN_SCHEMA_ARCHIVE_DIR"

#: Development fallback: the sibling kgspin-blueprint checkout, which OWNS the
#: archive. Convenience for a local tree, never a deployment answer — a fleet
#: worker sets the env var. Resolution is reported by ``schema_archive_dir``'s
#: error message so a misconfiguration says which knob to set.
_SIBLING_ARCHIVE = ("..", "kgspin-blueprint", "references", "schemas")


def schema_archive_dir() -> "Path":
    """Resolve the schema archive directory, or fail loudly saying how to set it.

    Order: ``KGSPIN_SCHEMA_ARCHIVE_DIR`` → sibling kgspin-blueprint checkout.
    """
    from pathlib import Path

    raw = os.environ.get(SCHEMA_ARCHIVE_ENV, "").strip()
    if raw:
        candidate = Path(raw).expanduser()
        if candidate.is_dir():
            return candidate
        raise SchemaArchiveUnavailableError(
            f"{SCHEMA_ARCHIVE_ENV}={raw!r} is not a directory. It must point at "
            "the immutable schema archive (one v<version>.yaml per version), "
            "owned by kgspin-blueprint at references/schemas/."
        )

    # config.py -> kgspin_core -> src -> <repo root>
    repo_root = Path(__file__).resolve().parents[2]
    sibling = repo_root.joinpath(*_SIBLING_ARCHIVE)
    if sibling.is_dir():
        return sibling

    raise SchemaArchiveUnavailableError(
        "Cannot resolve the bundle-schema archive. Set "
        f"{SCHEMA_ARCHIVE_ENV} to the directory holding v<version>.yaml "
        "(kgspin-blueprint's references/schemas/). Tried: env var (unset), "
        f"sibling checkout {sibling}. The gate fails loudly rather than "
        "accepting an unverified bundle_schema_version."
    )


def entity_lists_path() -> str:
    """Return the configured entity-lists root directory — canonical read.

    Wave-A (2026-04-22): consolidates the ad-hoc
    ``os.environ.get('KGEN_ENTITY_LISTS_PATH', '')`` reads in
    extraction code onto a single helper.
    """
    return os.environ.get("KGEN_ENTITY_LISTS_PATH", "")


class ConfigBootstrapError(SystemExit):
    """Raised (as a SystemExit) when the operator must edit config.yaml.

    Carries exit code 1 so shells and orchestrators treat it as failure.
    """

    def __init__(self, message: str) -> None:
        super().__init__(1)
        self.message = message


_T = TypeVar("_T")


def _is_changeme(v: Any) -> bool:
    return isinstance(v, str) and bool(_CHANGEME_RE.match(v))


def _reject_changeme(field_name: str, value: _T) -> _T:
    if _is_changeme(value):
        raise ValueError(
            f"{field_name} is still the template placeholder {value!r}; "
            f"edit config.yaml and replace it with a real value."
        )
    if isinstance(value, list):
        for item in value:
            if _is_changeme(item):
                raise ValueError(
                    f"{field_name} still contains template placeholder "
                    f"{item!r}; edit config.yaml and replace it with a real value."
                )
    return value


# --------------------------- Submodels ---------------------------

# Vendor strings the factory in agents/backends/__init__.py accepts.
_SupportedBackend = Literal[
    "anthropic", "gemini", "ollama", "openai", "mistral", "nexa", "gliner"
]


class PluginsSettings(BaseModel):
    """AdminPluginFetcher disk-cache configuration."""

    # ``None`` falls back to ``~/.cache/kgspin/plugins`` inside the
    # fetcher. Kept optional so operators who accept the default do not
    # have to name a path.
    cache_dir: str | None = None

    model_config = {"extra": "forbid"}

    @field_validator("cache_dir")
    @classmethod
    def _check_cache_dir(cls, v: str | None) -> str | None:
        return _reject_changeme("plugins.cache_dir", v) if v is not None else v


class EntityListsSettings(BaseModel):
    """Entity-list lookup for bundle-scoped FastText snappers."""

    # Root directory for canonical entity lists referenced by bundles.
    # ``None`` means the extractor falls back to bundle-local paths
    # only, matching the pre-config default behaviour when
    # ``KGEN_ENTITY_LISTS_PATH`` is unset.
    path: str | None = None

    model_config = {"extra": "forbid"}

    @field_validator("path")
    @classmethod
    def _check_path(cls, v: str | None) -> str | None:
        return _reject_changeme("entity_lists.path", v) if v is not None else v


class FeatureSettings(BaseModel):
    """Feature flags (formerly ``KGEN_*`` env vars)."""

    dev_mode: bool = False

    model_config = {"extra": "forbid"}


class FleetAliases(BaseModel):
    """Abstract backend aliases for pipeline YAML ``backend:`` fields.

    Each resolves to a literal vendor name or ``None`` when unset (in
    which case alias-using pipelines raise
    :class:`FleetAliasResolutionError` at dispatch time, per
    T3).
    """

    primary: _SupportedBackend | None = None
    fallback: _SupportedBackend | None = None
    fast: _SupportedBackend | None = None

    model_config = {"extra": "forbid"}


class OllamaBackendSettings(BaseModel):
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:32b"

    model_config = {"extra": "forbid"}


class OpenAIBackendSettings(BaseModel):
    # API key is a secret; stays as ``OPENAI_API_KEY`` env. Only the
    # non-secret model identifier belongs in structural config.
    model: str = "gpt-4o-mini"

    model_config = {"extra": "forbid"}


class AnthropicBackendSettings(BaseModel):
    # ``ANTHROPIC_API_KEY`` stays as env (read by the SDK itself).
    model: str = "claude-sonnet-4-20250514"

    model_config = {"extra": "forbid"}


class GeminiBackendSettings(BaseModel):
    # ``GEMINI_API_KEY`` / ``GOOGLE_GENAI_API_KEY`` stay as env.
    model: str = "gemini-2.5-flash"

    model_config = {"extra": "forbid"}


class MistralBackendSettings(BaseModel):
    # ``MISTRAL_API_KEY`` stays as env.
    model: str = "mistral-large-latest"

    model_config = {"extra": "forbid"}


class NexaBackendSettings(BaseModel):
    base_url: str = "http://localhost:8000/v1"
    model: str = "model"

    model_config = {"extra": "forbid"}


class LLMSettings(BaseModel):
    """Backend selection, fleet aliases, and per-vendor non-secret defaults."""

    default_backend: _SupportedBackend = "gliner"
    fleet_aliases: FleetAliases = Field(default_factory=FleetAliases)
    ollama: OllamaBackendSettings = Field(default_factory=OllamaBackendSettings)
    openai: OpenAIBackendSettings = Field(default_factory=OpenAIBackendSettings)
    anthropic: AnthropicBackendSettings = Field(default_factory=AnthropicBackendSettings)
    gemini: GeminiBackendSettings = Field(default_factory=GeminiBackendSettings)
    mistral: MistralBackendSettings = Field(default_factory=MistralBackendSettings)
    nexa: NexaBackendSettings = Field(default_factory=NexaBackendSettings)

    model_config = {"extra": "forbid"}


class CoreSettings(BaseSettings):
    """Top-level kgspin-core runtime configuration.

    Populated by :func:`load_settings`; do not construct directly for
    production use — the loader is what implements the precedence.
    """

    plugins: PluginsSettings = Field(default_factory=PluginsSettings)
    entity_lists: EntityListsSettings = Field(default_factory=EntityListsSettings)
    features: FeatureSettings = Field(default_factory=FeatureSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)

    model_config = SettingsConfigDict(extra="forbid")


# --------------------------- Path resolution ---------------------------


def _repo_root() -> Path:
    """Return the repo root (contains config.template.yaml).

    ``src/kgspin_core/config.py`` → two ``parents`` up.
    """
    return Path(__file__).resolve().parents[2]


def user_config_path() -> Path:
    """The user-wide ``core.yaml``: ``$XDG_CONFIG_HOME/kgspin/core.yaml`` (default ``~/.config/kgspin/core.yaml``)."""
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".config"
    return base / "kgspin" / USER_CONFIG_FILENAME


def _foreign_config(path: Path) -> str | None:
    """Why ``path`` is not a kgspin ``config.yaml``, or None when it may be one.

    ``config.yaml`` is a common file name. A file found by looking around (not named with ``KGSPIN_CORE_CONFIG``)
    is taken as kgspin's only when it is a YAML mapping with at least one kgspin top-level key; a file with some
    kgspin keys is kgspin's, and a mistake in it is reported in full."""
    try:
        with open(path, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        return f"it cannot be read as YAML ({type(exc).__name__})"
    if data is None:
        return None   # empty: kgspin's defaults apply
    if not isinstance(data, dict):
        return f"its top level is a {type(data).__name__}, not a mapping"
    if data and not set(map(str, data)) & set(CoreSettings.model_fields):
        keys = ", ".join(sorted(map(str, data))[:5])
        return f"none of its top-level keys ({keys}) is a kgspin setting"
    return None


def resolve_config_path(explicit: Path | None = None) -> Path:
    """Compute where ``config.yaml`` lives for this process.

    Precedence: explicit arg > ``KGSPIN_CORE_CONFIG`` env > ``./config.yaml`` (cwd) > ``config.yaml`` at the top of
    the git worktree the command runs in > the user-wide ``core.yaml`` (:func:`user_config_path`). The first one
    that exists and may be used wins. When none exists the answer is ``./config.yaml``, where the first run copies
    the template.

    A ``config.yaml`` at the worktree top (also when the command runs there) is used only when it is a local file:
    one git tracks, another user owns, or group or others can write, is skipped with a warning (it could point the
    plugin cache somewhere unsafe). A ``config.yaml`` found by looking around that is plainly not kgspin's (no kgspin
    top-level key, or not a YAML mapping) is skipped with a warning too. When a skipped file holds the name a new
    config would be written to, the shipped template's defaults are used and nothing is written.
    """
    if explicit is not None:
        return explicit
    env_override = os.environ.get(CONFIG_PATH_ENV)
    if env_override:
        return Path(env_override)
    from kgspin_core.data_root import trusted_worktree_file, worktree_top
    here = Path.cwd() / CONFIG_FILENAME
    skipped_here = False
    if here.exists():
        warning = None
        top = worktree_top()
        if top is not None and top.resolve() == Path.cwd().resolve():
            trusted, warning = trusted_worktree_file(CONFIG_FILENAME)
            if trusted is None and warning is None:
                warning = f"ignoring {here}: it cannot be checked"
        if warning is None:
            why = _foreign_config(here)
            warning = f"ignoring {here}: {why}" if why else None
        if warning is None:
            return here
        logger.warning(warning)
        skipped_here = True
    else:
        top_file, warning = trusted_worktree_file(CONFIG_FILENAME)
        if warning:
            logger.warning(warning)
        if top_file is not None:
            why = _foreign_config(top_file)
            if why is None:
                return top_file
            logger.warning(f"ignoring {top_file}: {why}")
    user = user_config_path()
    if user.is_file():
        return user
    return resolve_template_path() if skipped_here else here


def resolve_template_path() -> Path:
    """The repo root's template in a source checkout; the copy shipped inside the package in a wheel install."""
    repo = _repo_root() / TEMPLATE_FILENAME
    return repo if repo.is_file() else Path(__file__).resolve().parent / TEMPLATE_FILENAME


# --------------------------- Bootstrap ---------------------------


def _scan_changeme_fields(data: dict[str, Any], prefix: str = "") -> list[str]:
    """Return the dotted field names that still hold ``<CHANGE_ME*>`` values."""
    hits: list[str] = []
    for key, value in data.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            hits.extend(_scan_changeme_fields(value, prefix=f"{dotted}."))
        elif isinstance(value, list):
            for item in value:
                if _is_changeme(item):
                    hits.append(dotted)
                    break
        elif _is_changeme(value):
            hits.append(dotted)
    return hits


def bootstrap_first_run(config_path: Path, template_path: Path) -> None:
    """Copy template to config_path; raise ConfigBootstrapError only when the copy has fields to fill.

    With ``<CHANGE_ME*>`` placeholders the guidance names each one and the command exits non-zero. With none
    (the shipped template) there is nothing to edit: one line on stderr says the file was created, and the
    command that triggered the bootstrap goes on to run.
    """
    template_path = template_path.resolve()
    if not template_path.exists():
        raise ConfigBootstrapError(
            f"config.template.yaml missing at {template_path}; "
            f"this is an install-integrity problem, not an operator error."
        )

    config_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(template_path, config_path)

    with open(config_path) as f:
        seeded = yaml.safe_load(f) or {}
    placeholders = _scan_changeme_fields(seeded)

    if not placeholders:
        print(f"Created {config_path} from {template_path.name} (no fields to fill in; "
              f"{CONFIG_PATH_ENV}=<path> keeps it elsewhere).", file=sys.stderr)
        return
    lines = [
        f"Created {config_path} from {template_path.name}.",
        "",
        "Edit the following fields before re-running:",
    ]
    for field in placeholders:
        lines.append(f"  - {field}: replace <CHANGE_ME*> placeholder with a real value")
    lines += [
        "",
        f"Override the config path by setting {CONFIG_PATH_ENV}=<path> if you",
        "want to keep config.yaml elsewhere.",
    ]
    raise ConfigBootstrapError("\n".join(lines))


# --------------------------- Loader ---------------------------


def _set_nested(target: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    """Set ``target[path[0]][path[1]]...[path[-1]] = value``, creating dicts along the way."""
    cursor = target
    for segment in path[:-1]:
        existing = cursor.get(segment)
        if not isinstance(existing, dict):
            existing = {}
            cursor[segment] = existing
        cursor = existing
    cursor[path[-1]] = value


def _parse_legacy_value(env_name: str, raw: str) -> Any:
    if env_name in _BOOL_ENVS:
        return raw == "1" or raw.lower() in ("true", "yes")
    # Backend-name vars normalise to lowercase so the settings-layer
    # Literal check matches the pre-config call-site behaviour.
    if env_name in {
        "KGEN_LLM_BACKEND",
        "KGSPIN_PRIMARY_BACKEND",
        "KGSPIN_FALLBACK_BACKEND",
        "KGSPIN_FAST_BACKEND",
    }:
        return raw.strip().lower()
    return raw


_warned_envs: set[str] = set()
# Wave-A (2026-04-22): guard the latch with a Lock since map-reduce
# workers may parallelize settings init across threads.
_warned_envs_lock = _threading_Lock = None


def _warn_legacy_env_once(env_name: str, dotted: str) -> None:
    global _warned_envs_lock
    if _warned_envs_lock is None:
        import threading
        _warned_envs_lock = threading.Lock()
    with _warned_envs_lock:
        if env_name in _warned_envs:
            return
        _warned_envs.add(env_name)
    message = (
        f"{env_name} is deprecated: set '{dotted}' in config.yaml instead. "
        f"The env var still wins for this release; support will be removed "
        f"after the alpha compatibility window."
    )
    # Emit both a DeprecationWarning (picked up by tests via pytest.warns and
    # by CI running with PYTHONWARNINGS=default) and a stderr line, because
    # Python's default warning filter silences DeprecationWarning outside of
    # __main__ — meaning ordinary operators running `kgspin` wouldn't see
    # anything without this extra line.
    warnings.warn(message, DeprecationWarning, stacklevel=3)
    sys.stderr.write(f"DEPRECATION: {message}\n")


def _apply_legacy_env_overrides(data: dict[str, Any]) -> dict[str, Any]:
    """Mutate ``data`` in place with any legacy-env-var values; warn once each."""
    for env_name, dotted_path in _LEGACY_ENV_MAP.items():
        raw = os.environ.get(env_name)
        if raw is None:
            continue
        value = _parse_legacy_value(env_name, raw)
        _warn_legacy_env_once(env_name, ".".join(dotted_path))
        _set_nested(data, dotted_path, value)
    return data


def load_settings(
    *,
    config_path: Path | None = None,
    template_path: Path | None = None,
    cli_overrides: dict[str, Any] | None = None,
) -> CoreSettings:
    """Load ``CoreSettings`` by the documented precedence.

    Args:
        config_path: override the resolved ``config.yaml`` path (tests).
        template_path: override the template path (tests).
        cli_overrides: nested dict of CLI-origin overrides, applied last
            so they win over every other source.
    """
    resolved_config = resolve_config_path(config_path)
    resolved_template = (template_path or resolve_template_path()).resolve()

    if not resolved_config.exists():
        bootstrap_first_run(resolved_config, resolved_template)

    with open(resolved_config) as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(
            f"{resolved_config}: top-level YAML must be a mapping, got "
            f"{type(data).__name__}"
        )

    _apply_legacy_env_overrides(data)

    if cli_overrides:
        for path_str, value in cli_overrides.items():
            _set_nested(data, tuple(path_str.split(".")), value)

    settings = CoreSettings.model_validate(data)
    _warn_on_default_models_in_prod(settings)
    return settings


# Map each backend sub-settings field to its class-level default model
# name + the legacy env var that overrides it. Kept in one table so
# adding a vendor only touches one place. The legacy env-var strings
# match the ``_LEGACY_ENV_MAP`` at the top of the module; each is
# already wired to push config values into the live env at startup via
# :func:`apply_settings_to_env`.
_BACKEND_DEFAULT_MODELS: tuple[tuple[str, str, str, str], ...] = (
    # (llm.<attr>, field on BackendSettings, default value, legacy env var)
    ("ollama", "model", "qwen2.5:32b", "OLLAMA_MODEL"),
    ("openai", "model", "gpt-4o-mini", "OPENAI_MODEL"),
    ("anthropic", "model", "claude-sonnet-4-20250514", "ANTHROPIC_MODEL"),
    ("gemini", "model", "gemini-2.5-flash", "GEMINI_MODEL"),
    ("mistral", "model", "mistral-large-latest", "MISTRAL_MODEL"),
    ("nexa", "model", "model", "NEXA_MODEL"),
)


def _is_prod_env() -> bool:
    """Return True when ``KGSPIN_ENV`` indicates a production deployment.

    Matches ``"prod"`` / ``"production"`` case-insensitively so the same
    rule fires regardless of whether the operator spells it long-form or
    short. Anything else (``"dev"``, ``"staging"``, ``"ci"``, unset) is
    silent — the whole point of this check is to keep the dev path
    quiet.
    """
    return os.environ.get("KGSPIN_ENV", "").strip().lower() in {"prod", "production"}


def _warn_on_default_models_in_prod(settings: CoreSettings) -> None:
    """Emit one WARN per backend still on its shipped default model
    when running in prod.

    The defaults are convenient for first-run dev but frequently wrong
    for prod (cost/latency/quality tuning is deployment-specific).
    Previously the pipeline would silently pick up whatever the repo
    happened to ship; this surface makes the choice explicit and
    points the operator at the exact knob — config key and env var —
    that silences the warning.
    """
    if not _is_prod_env():
        return

    for attr, field_name, default_value, env_var in _BACKEND_DEFAULT_MODELS:
        backend = getattr(settings.llm, attr, None)
        if backend is None:
            continue
        current = getattr(backend, field_name, None)
        if current != default_value:
            continue
        logger.warning(
            "Default model %r active for %r backend in prod; pin via "
            "config.yaml 'llm.%s.%s' or %s env var to silence this warning.",
            default_value, attr, attr, field_name, env_var,
        )


# --------------------------- Env-var bridge ---------------------------

# Mirror the legacy env-var names the rest of the codebase still reads
# (plugin_fetcher.py, agents/backends/*.py, agents/fleet_aliases.py,
# execution/extractor.py). Centralising the list here means the CLI
# entry point is the only place that knows how to push settings into the
# existing readers — scope for this sprint is to keep that refactor out
# of the boundary (admin's deviation #1).
_ENV_BRIDGE: dict[tuple[str, ...], str] = {
    ("plugins", "cache_dir"): "KGSPIN_PLUGIN_CACHE_DIR",
    ("entity_lists", "path"): "KGEN_ENTITY_LISTS_PATH",
    ("features", "dev_mode"): "KGEN_DEV_MODE",
    ("llm", "default_backend"): "KGEN_LLM_BACKEND",
    ("llm", "fleet_aliases", "primary"): "KGSPIN_PRIMARY_BACKEND",
    ("llm", "fleet_aliases", "fallback"): "KGSPIN_FALLBACK_BACKEND",
    ("llm", "fleet_aliases", "fast"): "KGSPIN_FAST_BACKEND",
    ("llm", "ollama", "base_url"): "OLLAMA_BASE_URL",
    ("llm", "ollama", "model"): "OLLAMA_MODEL",
    ("llm", "openai", "model"): "OPENAI_MODEL",
    ("llm", "anthropic", "model"): "ANTHROPIC_MODEL",
    ("llm", "gemini", "model"): "GEMINI_MODEL",
    ("llm", "mistral", "model"): "MISTRAL_MODEL",
    ("llm", "nexa", "base_url"): "NEXA_BASE_URL",
    ("llm", "nexa", "model"): "NEXA_MODEL",
}


def _get_nested(settings: CoreSettings, path: tuple[str, ...]) -> Any:
    cursor: Any = settings
    for segment in path:
        cursor = getattr(cursor, segment)
    return cursor


def _serialize_env_value(env_name: str, value: Any) -> str:
    if env_name in _BOOL_ENVS:
        return "1" if value else "0"
    return str(value)


def apply_settings_to_env(settings: CoreSettings) -> None:
    """Push settings values into legacy env vars the rest of the app reads.

    Only writes a var if it is NOT already set in the environment — the
    legacy env var, when already present, won out in :func:`load_settings`
    and was already merged into ``settings``; overwriting here would be
    redundant and would squash operator-set externals that were
    intentionally left out of config.yaml.

    ``None`` values are skipped (e.g. an unset fleet-alias shouldn't
    produce ``KGSPIN_PRIMARY_BACKEND=None`` for fleet_aliases.resolve()
    to misinterpret).
    """
    for path, env_name in _ENV_BRIDGE.items():
        if env_name in os.environ:
            continue
        value = _get_nested(settings, path)
        if value is None:
            continue
        os.environ[env_name] = _serialize_env_value(env_name, value)


__all__ = [
    "AnthropicBackendSettings",
    "CONFIG_FILENAME",
    "CONFIG_PATH_ENV",
    "ConfigBootstrapError",
    "CoreSettings",
    "EntityListsSettings",
    "FeatureSettings",
    "FleetAliases",
    "GeminiBackendSettings",
    "LLMSettings",
    "MistralBackendSettings",
    "NexaBackendSettings",
    "OllamaBackendSettings",
    "OpenAIBackendSettings",
    "PluginsSettings",
    "TEMPLATE_FILENAME",
    "apply_settings_to_env",
    "bootstrap_first_run",
    "load_settings",
    "resolve_config_path",
    "resolve_template_path",
]
