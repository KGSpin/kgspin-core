"""Storage-layer exceptions.

Both object-store backends raise the SAME exception classes, so callers
never branch on the URI scheme to handle failures. This is the failure-mode
contract that makes ``file://`` → ``s3://`` a configuration change rather
than a code change:

    try:
        blob = object_store.get_bytes(uri)
    except ObjectNotFoundError:
        ...   # same handler whether uri was local or remote

All three subclass ``KGSpinError`` (kgspin-errors), so a pipeline boundary
can swallow any kgspin-typed failure with one ``except``.
"""

from __future__ import annotations

from kgspin_errors import KGSpinError


class ObjectStoreError(KGSpinError):
    """Base class for every object-store failure."""


class ObjectNotFoundError(ObjectStoreError):
    """A read (or a delete of a required key) found no object at the URI."""


class ObjectStoreWriteError(ObjectStoreError):
    """A write failed — permissions, quota, transport, or a partial upload."""


class UnsupportedSchemeError(ObjectStoreError):
    """The URI carries a scheme no backend handles.

    Raised eagerly at routing time (not deep inside a backend) so an
    operator who typo'd a root URI sees the supported set immediately.
    """
