"""Core-level domain exceptions for V8 Control Plane.

Most of kgspin-core's extraction errors are raised from deep inside
the pipeline and inherit from stock Python exceptions. This module
hosts the short list of **user-facing** domain errors — the ones a
CLI user or downstream consumer is expected to see and act on.

See ``kgspin_interface.exceptions`` for cross-repo contract errors
(``ProtocolMismatchError``, ``FetchError`` hierarchy). Those are
shared; these are core-specific.
"""

from __future__ import annotations


class PipelineNotFoundError(Exception):
    """Raised when core cannot locate a resource the bundle references.

    Covers two flavors of "missing referenced resource":

    1. A named plugin the bundle declared (``ixbrl_strip``, etc.) is
       neither cached locally NOR fetchable from the admin service.
    2. A pipeline config referenced by ``pipeline_config_ref`` cannot
       be resolved through admin's Resource Registry.

    The message is the user-facing product: it names the missing
    resource, the paths / URLs core tried, and concrete next-step
    commands the operator can run (run the admin service, point
    ``--pipeline`` at a local YAML, etc.).
    """

    @classmethod
    def for_plugin(
        cls,
        name: str,
        version: str,
        admin_url: str | None,
        cache_dir: str,
    ) -> "PipelineNotFoundError":
        """Build a message for the 'plugin not fetchable' case."""
        admin_segment = (
            f"resource registry at {admin_url}"
            if admin_url
            else "resource registry (KGSPIN_ADMIN_URL not configured)"
        )
        return cls(
            f"Plugin {name!r}@{version!r} is not available.\n"
            f"  - Tried local cache: {cache_dir}/{name}/{version}/plugin.py\n"
            f"  - Tried admin fetch: {admin_segment}\n"
            f"To enable:\n"
            f"  (a) Start a local resource registry and set "
            f"KGSPIN_ADMIN_URL (e.g. export KGSPIN_ADMIN_URL="
            f"http://localhost:8000).\n"
            f"  (b) Or pre-populate the cache with a local copy of "
            f"{name}@{version}.py at the path above.\n"
            f"  (c) Or remove the plugin entry from the bundle's "
            f"per-hub list if it isn't needed for this extraction."
        )

