"""Pointer resolution utility for V8 Resource Registry.

Given a ``Pointer`` (discriminated union: FilePointer / HttpsPointer /
S3Pointer / CustomPointer) handed back from admin's Resource Registry,
``read_pointer`` resolves bytes. Admin never reads bytes — that's core's
job (or another consumer's).

Scope in 1.0.0-era:
- ``file://`` fully wired.
- ``https://`` fully wired (stdlib ``urllib``; no extra deps).
- ``s3://`` stubbed — ``NotImplementedError`` with Resource ID context.
- ``custom://`` stubbed — ``NotImplementedError`` with scheme + Resource ID.

Promote to a standalone ``kgspin-pointers`` package (or kgspin-interface
extension) when a second consumer duplicates this file — per the
scope decision for this utility.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path
from urllib.error import HTTPError, URLError

from kgspin_interface.resources import (
    CustomPointer,
    FilePointer,
    HttpsPointer,
    Pointer,
    S3Pointer,
)


from kgspin_core.http_config import HTTP_TIMEOUT_SECONDS as _HTTP_TIMEOUT_SECONDS


class PointerResolutionError(Exception):
    """Raised when a Pointer can't be resolved to bytes.

    Preserves the Resource ID (if provided) in the message so operators
    can trace which record triggered the failure. Distinct from
    ``NotImplementedError`` which signals "not-yet-implemented scheme" —
    PointerResolutionError is "implemented scheme, but this specific
    pointer failed."
    """


def read_pointer(
    pointer: Pointer,
    *,
    resource_id: str | None = None,
) -> bytes:
    """Resolve a ``Pointer`` to bytes.

    ``NotImplementedError`` messages MUST
    include the Resource ID being resolved so operators can diagnose
    which admin record triggered the unsupported-kind path.

    Args:
        pointer: the discriminated-union Pointer returned by
            ``ResourceRegistryClient.resolve_pointer(id)`` or attached
            to a ``Resource`` record.
        resource_id: optional — the admin Resource ID this pointer
            belongs to. Included in error messages for diagnosability.

    Returns:
        The bytes at the pointer's target.

    Raises:
        PointerResolutionError: the scheme is supported but resolution
            failed (missing file, HTTP 404 / 5xx / timeout).
        NotImplementedError: the scheme (``s3://`` / ``custom://``) is
            not yet wired in this release.
    """
    ctx = f" (resource_id={resource_id!r})" if resource_id else ""

    if isinstance(pointer, FilePointer):
        return _read_file(pointer, ctx)
    if isinstance(pointer, HttpsPointer):
        return _read_https(pointer, ctx)
    if isinstance(pointer, S3Pointer):
        raise NotImplementedError(
            f"s3:// pointers require boto3 support; currently stubbed"
            f"{ctx}. File a coord request to admin when a consumer "
            f"needs an S3 corpus — we'll wire boto3 at that point. "
            f"Pointer value: {pointer.value!r}."
        )
    if isinstance(pointer, CustomPointer):
        raise NotImplementedError(
            f"custom:// pointers require a consumer-specific dispatcher; "
            f"currently stubbed{ctx}. File a coord request with the "
            f"scheme you need and we'll design the dispatch. Pointer "
            f"value: {pointer.value!r}, scheme: {pointer.scheme!r}."
        )
    # Unreachable under normal discriminated-union validation, but
    # defensive — catches a runtime where someone hand-builds a pointer
    # subclass and skips the union machinery.
    raise PointerResolutionError(
        f"unknown Pointer subclass: {type(pointer).__name__}{ctx}"
    )


def _read_file(pointer: FilePointer, ctx: str) -> bytes:
    path = Path(pointer.value)
    try:
        return path.read_bytes()
    except FileNotFoundError as exc:
        raise PointerResolutionError(
            f"FilePointer target not found: {pointer.value!r}{ctx}. "
            f"Admin's registry may reference a path that was deleted "
            f"or moved without re-registration."
        ) from exc
    except OSError as exc:
        raise PointerResolutionError(
            f"FilePointer read failed for {pointer.value!r}{ctx}: "
            f"{exc}"
        ) from exc


def _read_https(pointer: HttpsPointer, ctx: str) -> bytes:
    url = pointer.value
    if not url.startswith("https://"):
        raise PointerResolutionError(
            f"HttpsPointer value must start with 'https://'; got "
            f"{url!r}{ctx}. Admin should have rejected this on write."
        )
    try:
        with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT_SECONDS) as resp:
            return resp.read()
    except HTTPError as exc:
        raise PointerResolutionError(
            f"HttpsPointer GET {url} returned HTTP {exc.code}{ctx}: "
            f"{exc.reason}"
        ) from exc
    except URLError as exc:
        raise PointerResolutionError(
            f"HttpsPointer GET {url} unreachable{ctx}: {exc.reason}"
        ) from exc
