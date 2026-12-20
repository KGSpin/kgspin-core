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
3. The built-in default: ``file://<data root>/shared/cache/<name>``
   (``kgspin_core.data_root``; by default ``~/kgspin-data``).

The plugin cache is the named cache ``plugins``: ``cache_root("plugins")`` is the
folder ``plugin_fetcher`` uses by default.

Caches written before the data root existed live at ``~/.cache/kgspin/<name>``.
They are not moved. :func:`legacy_root` names that old root and
:func:`resolve_read` reads an item from it when the item is not yet at the new
location; writes always go to the new location.

Resolution touches no cache: it reads the data-root settings and checks
permissions on the root, and creates nothing.
"""

from __future__ import annotations

import os
import re

from .errors import ObjectStoreError
from .object_store import exists, join_uri, local_path, scheme_of, to_uri

ENV_PREFIX = "KGSPIN_CACHE_ROOT_"
ENV_DEFAULT = f"{ENV_PREFIX}DEFAULT"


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

    ``KGSPIN_CACHE_ROOT_DEFAULT`` if set, else ``file://<data root>/shared/cache``.
    """
    configured = os.environ.get(ENV_DEFAULT)
    if configured:
        return _validated(configured.rstrip("/"), ENV_DEFAULT)
    from kgspin_core.data_root import shared_dir
    return to_uri(shared_dir("cache"), resolve=False)


def legacy_root(name: str) -> str | None:
    """The old built-in root of cache ``name`` (``file://~/.cache/kgspin/<name>``), or None when an override
    variable decides where ``name`` lives (then there is no old default to read)."""
    if os.environ.get(env_var_for(name)) or os.environ.get(ENV_DEFAULT):
        return None
    from kgspin_core.data_root import legacy_cache_root
    old = legacy_cache_root() / name
    old_uri = to_uri(old, resolve=False)
    return None if old_uri == cache_root(name) else old_uri


def resolve_read(name: str, *parts: str) -> str:
    """The URI to READ item ``parts`` of cache ``name`` from: the new location when the item is there, else the old
    built-in location when the item is there (it was cached before the data root), else the new location.

    Decided item by item, so a new, still-empty cache folder never hides old items. Write with :func:`resolve`."""
    new = resolve(name, *parts)
    old_root = legacy_root(name)
    if old_root is None or exists(new):
        return new
    old = join_uri(old_root, *parts)
    if not exists(old):
        return new
    from kgspin_core.data_root import legacy_read
    return to_uri(legacy_read(local_path(new), local_path(old)), resolve=False)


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
