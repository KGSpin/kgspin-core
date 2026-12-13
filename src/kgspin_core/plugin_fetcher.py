"""Admin-API plugin fetcher + disk cache.

The fetcher is the client side of the Admin-as-Navigator architecture:
The admin service hosts every plugin ``.py`` and serves them over HTTP; this
module fetches on demand, caches to disk, verifies the cached file's
declared ``__version__`` matches the request version, and hands the
path to ``PluginRegistry`` for ``importlib`` loading.

Configuration:
    KGSPIN_ADMIN_URL          — required when bundle declares plugins.
                                HTTP URL root, e.g. http://localhost:8000
    KGSPIN_PLUGIN_CACHE_DIR   — optional, defaults to
                                ``<data root>/shared/cache/plugins/``
                                (``kgspin_core.data_root``; by default
                                ``~/kgspin-data``), created 0700 on first
                                use. A plugin cached at the old
                                ``~/.cache/kgspin/plugins/`` is still read
                                when it passes the same owner-only checks.

Trust model (1.0.0 scope):
    No TLS enforcement. No signature verification. Admin is assumed
    trusted (localhost / trusted-internal-network). CHANGELOG prose
    documents the limitation for enterprise deployment planning.
"""

from __future__ import annotations

import ast
import contextlib
import fcntl
import json
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError

logger = logging.getLogger(__name__)

# Dockerized map-reduce workers may run as users without a writable home directory. Prefer explicit config
# (``KGSPIN_PLUGIN_CACHE_DIR`` env / ``cache_dir`` ctor kwarg). The default is ``<data root>/shared/cache/plugins``
# (``kgspin_core.data_root``); with the built-in root unwritable, a folder named for the user in the temp folder
# (``<tmp>/kgspin-<uid>``), never a fixed shared name: a cached plugin is executed as it is, so another user must not
# be able to plant it. Nothing is created at import; the default folder is created 0700 (or checked to be this
# user's alone) on first use (``kgspin_core.private_dirs``), wherever the data root came from.
def _default_cache_dir() -> Path:
    from kgspin_core.data_root import shared_dir
    return shared_dir("cache") / "plugins"


def _legacy_cache_dir() -> Path:
    """Where plugins were cached before the data root. Read only, plugin by plugin, never written."""
    from kgspin_core.data_root import legacy_cache_root
    return legacy_cache_root() / "plugins"

from kgspin_core.http_config import HTTP_TIMEOUT_SECONDS as _HTTP_TIMEOUT_SECONDS


class PluginFetchError(Exception):
    """The admin API returned an error or was unreachable."""


class PluginVersionMismatchError(PluginFetchError):
    """Admin's response (or a cached file) declares a different version
    than the one requested. Signals a cache-or-admin inconsistency."""


@dataclass(frozen=True)
class PluginPayload:
    """A single plugin's code + metadata as returned by admin."""

    name: str
    version: str
    code: str


class AdminPluginFetcher:
    """HTTP + disk-cache plugin fetcher.

    Usage::

        fetcher = AdminPluginFetcher()  # reads env vars
        cached_path = fetcher.fetch("ixbrl_strip", "1.2.3")
        # ... pass to PluginRegistry.resolve(...) for importlib load

    The fetcher is cheap to construct; callers can build one per
    extraction run. Concurrent calls from multiple workers are
    coordinated via per-leaf-directory ``fcntl.flock``.
    """

    def __init__(
        self,
        admin_url: str | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.admin_url = admin_url or os.environ.get("KGSPIN_ADMIN_URL")
        env_cache = os.environ.get("KGSPIN_PLUGIN_CACHE_DIR")
        chosen = cache_dir or (Path(env_cache) if env_cache else None)
        #: the default folder is checked to be this user's alone before a cached plugin is read from it
        self._default_cache = chosen is None
        self.cache_dir = chosen or _default_cache_dir()

    # -- Public API --------------------------------------------------

    def fetch(self, name: str, version: str) -> Path:
        """Return the local cached ``.py`` path for ``(name, version)``.

        Fetches from admin on cache miss or version mismatch. Raises
        ``PluginFetchError`` if admin is unreachable AND the cache is
        empty.
        """
        leaf_dir = self._leaf_dir(name, version)
        cache_path = leaf_dir / "plugin.py"
        if self._default_cache:
            from kgspin_core.private_dirs import ensure_private_dir
            ensure_private_dir(self.cache_dir)
            if not cache_path.exists():
                old = self._legacy_cached(name, version)
                if old is not None:
                    return old

        if cache_path.exists():
            try:
                self._verify_cached_version(cache_path, version)
                return cache_path
            except PluginVersionMismatchError:
                logger.warning(
                    "plugin cache version mismatch: evicting %s (requested %s)",
                    cache_path,
                    version,
                )
                cache_path.unlink(missing_ok=True)

        # Cache miss or evicted — fetch from admin.
        payload = self._http_fetch(name, version)
        self._atomic_write(leaf_dir, cache_path, payload)
        return cache_path

    # -- Internals ---------------------------------------------------

    def _legacy_cached(self, name: str, version: str) -> Path | None:
        """The plugin cached at the old default location, when it is there, safe and the right version.

        Safe means what the default cache always required: every folder from the old cache root down is a plain
        folder this user alone can open, and the file is a plain file this user owns that nobody else can write.
        Anything else is skipped with a warning and the plugin is fetched again into the new location."""
        from kgspin_core.data_root import legacy_read
        from kgspin_core.private_dirs import is_owner_only

        old_root = _legacy_cache_dir()
        if old_root == self.cache_dir:
            return None
        old_leaf = old_root / name / version
        old_file = old_leaf / "plugin.py"
        if not old_file.exists():
            return None
        chain = (old_root, old_root / name, old_leaf, old_file)
        unsafe = [p for p in chain if not is_owner_only(p)]
        if unsafe:
            logger.warning("not reading the plugin cached at %s: %s is not this user's alone (or is a link); "
                           "fetching it again into %s", old_file, unsafe[0], self.cache_dir)
            return None
        try:
            self._verify_cached_version(old_file, version)
        except PluginVersionMismatchError as exc:
            logger.warning("not reading the plugin cached at %s: %s", old_file, exc)
            return None
        return legacy_read(self._leaf_dir(name, version) / "plugin.py", old_file)

    def _leaf_dir(self, name: str, version: str) -> Path:
        """Compute the nested cache directory for a plugin version.

        Layout:
            {cache_dir}/{name}/{version}/plugin.py
        """
        if "/" in name or ".." in name:
            raise ValueError(f"unsafe plugin name: {name!r}")
        if "/" in version or ".." in version:
            raise ValueError(f"unsafe plugin version: {version!r}")
        return self.cache_dir / name / version

    def _http_fetch(self, name: str, version: str) -> PluginPayload:
        if self.admin_url is None:
            # Raise the actionable
            # fallback error so CLI users get install instructions,
            # not a bare fetch error.
            from kgspin_core.exceptions import PipelineNotFoundError
            raise PipelineNotFoundError.for_plugin(
                name=name,
                version=version,
                admin_url=None,
                cache_dir=str(self.cache_dir),
            )

        url = f"{self.admin_url.rstrip('/')}/plugins/{name}/{version}"
        try:
            with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT_SECONDS) as resp:
                body = resp.read()
        except HTTPError as exc:
            raise PluginFetchError(
                f"admin returned HTTP {exc.code} for plugin "
                f"{name!r}@{version!r} at {url}: {exc.reason}"
            ) from exc
        except URLError as exc:
            # Admin unreachable + no cache = user needs actionable
            # instructions, not a raw connection error.
            from kgspin_core.exceptions import PipelineNotFoundError
            raise PipelineNotFoundError.for_plugin(
                name=name, version=version,
                admin_url=self.admin_url, cache_dir=str(self.cache_dir),
            ) from exc

        try:
            parsed = json.loads(body)
        except json.JSONDecodeError as exc:
            raise PluginFetchError(
                f"admin returned invalid JSON for plugin "
                f"{name!r}@{version!r}: {exc}"
            ) from exc

        for field in ("name", "version", "code"):
            if field not in parsed:
                raise PluginFetchError(
                    f"admin response missing required field {field!r} "
                    f"for plugin {name!r}@{version!r}"
                )

        if parsed["version"] != version:
            raise PluginVersionMismatchError(
                f"admin returned version {parsed['version']!r} for request "
                f"{name!r}@{version!r} — cache not populated to avoid "
                f"silent version drift"
            )
        if parsed["name"] != name:
            raise PluginFetchError(
                f"admin returned name {parsed['name']!r} for request "
                f"{name!r} — refusing to cache to avoid namespace collision"
            )

        return PluginPayload(
            name=parsed["name"], version=parsed["version"], code=parsed["code"],
        )

    def _atomic_write(
        self, leaf_dir: Path, cache_path: Path, payload: PluginPayload,
    ) -> None:
        if self._default_cache:
            from kgspin_core.private_dirs import ensure_private_dir
            ensure_private_dir(leaf_dir)
        else:
            leaf_dir.mkdir(parents=True, exist_ok=True)
        lock_path = leaf_dir / ".lock"
        with contextlib.ExitStack() as stack:
            lock_fd = stack.enter_context(open(lock_path, "a+"))
            try:
                fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX)
            except OSError as exc:  # pragma: no cover — macOS edge
                logger.warning(
                    "plugin cache lock acquisition failed for %s: %s "
                    "(proceeding without lock — concurrent writes may race)",
                    leaf_dir, exc,
                )

            # Recheck after lock: another worker may have populated
            # the cache while we waited.
            if cache_path.exists():
                try:
                    self._verify_cached_version(cache_path, payload.version)
                    return
                except PluginVersionMismatchError:
                    cache_path.unlink(missing_ok=True)

            tmp_path = cache_path.with_suffix(".py.tmp")
            tmp_path.write_text(payload.code, encoding="utf-8")
            # Best-effort sanity: cached file's __version__ must match.
            self._verify_cached_version(tmp_path, payload.version)
            tmp_path.replace(cache_path)

    def _verify_cached_version(
        self, path: Path, expected_version: str,
    ) -> None:
        """Parse the cached ``.py`` file and confirm its top-level
        ``__version__`` literal equals ``expected_version``.

        Uses ``ast`` (NOT ``exec``) so version verification can't be
        trapped by a plugin that runs side-effecting code at import.
        """
        try:
            source = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise PluginVersionMismatchError(
                f"cached plugin at {path} unreadable: {exc}"
            ) from exc

        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            raise PluginVersionMismatchError(
                f"cached plugin at {path} has a syntax error: {exc}"
            ) from exc

        declared: str | None = None
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == "__version__"
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                declared = node.value.value
                break

        if declared is None:
            raise PluginVersionMismatchError(
                f"cached plugin at {path} declares no top-level "
                f"__version__ literal (expected {expected_version!r})"
            )
        if declared != expected_version:
            raise PluginVersionMismatchError(
                f"cached plugin at {path} declares __version__="
                f"{declared!r} but requested {expected_version!r}"
            )
