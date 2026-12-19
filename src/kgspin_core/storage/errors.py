"""Storage-layer exceptions.

Both object-store backends raise the SAME exception classes, so callers
never branch on the URI scheme to handle failures. This is the failure-mode
contract that makes ``file://`` → ``s3://`` a configuration change rather
than a code change:

    try:
        blob = object_store.get_bytes(uri)
    except ObjectNotFoundError:
        ...   # same handler whether uri was local or remote

All three subclass ``ObjectStoreError``, so a caller can catch any
object-store failure with one ``except``.
"""

from __future__ import annotations

from typing import Any


class ObjectStoreError(Exception):
    """Base class for every object-store failure.

    ``context`` holds structured triage detail (for example the URI); it is
    copied, and rendered in ``str(err)`` so logs show it.
    """

    def __init__(self, message: str = "", *, context: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.context: dict[str, Any] = dict(context) if context else {}

    def __str__(self) -> str:
        if not self.context:
            return str(self.message)
        return f"{self.message} | context={self.context!r}"


class ObjectNotFoundError(ObjectStoreError):
    """A read (or a delete of a required key) found no object at the URI."""


class ObjectStoreWriteError(ObjectStoreError):
    """A write failed — permissions, quota, transport, or a partial upload."""


class UnsupportedSchemeError(ObjectStoreError):
    """The URI carries a scheme no backend handles.

    Raised eagerly at routing time (not deep inside a backend) so an
    operator who typo'd a root URI sees the supported set immediately.
    """
