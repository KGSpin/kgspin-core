"""Cache-root registry — logical name → root URI.

Every cache in the fleet asks for its root by LOGICAL NAME. Where those bytes
physically live is deployment configuration, resolved here:

    root = cache_roots.cache_root("webbodies")   # the caller's only knowledge

Resolution precedence, highest first:

1. ``KGSPIN_CACHE_ROOT_<NAME>`` — a per-cache override, e.g.
   ``KGSPIN_CACHE_ROOT_WEBBODIES=s3://<bucket>/<prefix>``. This is the seam
   that moves one cache to object storage without touching one line of code.
2. ``KGSPIN_CACHE_ROOT_DEFAULT`` — a root for ALL caches; each one gets the
   subdirectory ``<default>/<name>``.
3. The built-in default — ``file://~/.cache/kgspin/<name>``.

**With nothing set, (3) reproduces today's on-disk layout exactly.** Core's one
existing home-rooted cache is the plugin cache at ``~/.cache/kgspin/plugins``
(``plugin_fetcher._default_cache_dir``), and ``cache_root("plugins")`` resolves
to precisely that path — asserted by
``tests/storage/test_cache_roots.py::test_unset_default_is_byte_identical_to_plugin_fetcher``.

This sprint MIGRATES NOTHING. The registry is a new, additive resolution
surface; ``plugin_fetcher`` is deliberately left on its own code path, so the
default extraction pipeline reads and writes the same bytes from the same
paths as before, and the 11-doc golden gate is untouched by construction.

Note the ONE behavior the registry does not reproduce: ``plugin_fetcher``
probes its default directory for writability at import and silently falls back
to ``$TMPDIR`` for containerized workers with no writable home. The registry
does no filesystem I/O — resolution is pure, and a deployment with no writable
home sets ``KGSPIN_CACHE_ROOT_DEFAULT`` explicitly, which is the honest form of
the same fix.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from .errors import ObjectStoreError
from .object_store import join_uri, scheme_of

ENV_PREFIX = "KGSPIN_CACHE_ROOT_"
ENV_DEFAULT = f"{ENV_PREFIX}DEFAULT"

#: The built-in root, matching core's existing ``~/.cache/kgspin`` convention.
#: Rendered lazily (not as a module constant) because ``Path.home()`` must be
#: re-read per call for tests that relocate HOME.
DEFAULT_ROOT_SUBPATH = ".cache/kgspin"

#: A logical name is an opaque caller string, but it has to survive a round
#: trip through an environment-variable name, so it is constrained to the
#: characters that are legal there.
_VALID_NAME = re.compile(r"^[A-Za-z0-9_-]+$")


def env_var_for(name: str) -> str:
    """The env var that overrides the root for logical cache ``name``.

    ``"webbodies"`` → ``KGSPIN_CACHE_ROOT_WEBBODIES``;
    ``"grow-live"`` → ``KGSPIN_CACHE_ROOT_GROW_LIVE``.
    """
    return f"{ENV_PREFIX}{_normalize(name)}"


def default_root() -> str:
    """The root all unoverridden caches hang off.

    ``KGSPIN_CACHE_ROOT_DEFAULT`` if set, else ``file://~/.cache/kgspin``.
    """
    configured = os.environ.get(ENV_DEFAULT)
    if configured:
        return _validated(configured.rstrip("/"), ENV_DEFAULT)
    return (Path.home() / DEFAULT_ROOT_SUBPATH).as_uri()


def cache_root(name: str) -> str:
    """Resolve logical cache ``name`` to its root URI.

    The returned URI may be local or remote; callers route through
    ``object_store`` and never need to know which.
    """
    if not _VALID_NAME.match(name):
        raise ObjectStoreError(
            f"invalid cache name {name!r}: expected [A-Za-z0-9_-]+",
            context={"name": name},
        )
    override = os.environ.get(env_var_for(name))
    if override:
        return _validated(override.rstrip("/"), env_var_for(name))
    return join_uri(default_root(), name)


def resolve(name: str, *parts: str) -> str:
    """``cache_root(name)`` with ``parts`` joined onto it.

    The one call most bindings need: ``resolve("webbodies", doc_id + ".html")``.
    """
    return join_uri(cache_root(name), *parts)


def _normalize(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "_", name).upper()


def _validated(uri: str, env_name: str) -> str:
    """Fail loudly on an unroutable root the moment it is read.

    An operator who typo'd a scheme should learn about it at resolution, not
    three layers down inside a backend — or, worse, by having ``s4://bucket``
    silently interpreted as a relative local directory.
    """
    try:
        scheme_of(uri)
    except ObjectStoreError as exc:
        raise ObjectStoreError(
            f"{env_name} is not a routable root URI: {uri!r}",
            context={"env": env_name, "uri": uri},
        ) from exc
    return uri
