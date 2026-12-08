"""S3-compatible backend for :mod:`kgspin_core.storage.object_store`.

**This is the ONLY module in kgspin-core permitted to import boto3**, and it is
imported lazily — only from the ``s3://`` branches of ``object_store``. A
file-only install therefore never imports boto3 and never needs it installed.
Both halves of that claim are enforced by
``tests/architecture/test_boto3_import_locality_20260712.py``.

The client is constructed with NO endpoint, NO region, and NO credentials in
code. boto3 sources all three from the standard environment chain
(``AWS_ENDPOINT_URL``, ``AWS_PROFILE``, ``AWS_ACCESS_KEY_ID`` /
``AWS_SECRET_ACCESS_KEY``, ``AWS_REGION``, instance metadata, …). Those are
the S3 PROTOCOL's standard env names, not a binding to one provider: setting
``AWS_ENDPOINT_URL`` to any S3-compatible endpoint routes every call there.
Which endpoint, which bucket, which prefix — all deployment env.

It *is* constructed with an explicit ``botocore.config.Config`` — connect and
read timeouts and a bounded, standard-mode retry policy. See
:func:`client_config` for the values, the env overrides, and what this bound
does and does not cover.

Errors are translated into the shared ``storage.errors`` classes so callers
handle a missing object identically on both backends.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import IO, Any

try:
    import boto3
    from boto3.exceptions import S3UploadFailedError
    from botocore.config import Config
    from botocore.exceptions import ClientError
except ImportError as exc:  # pragma: no cover — the file-only install path
    raise ImportError(
        "s3:// URIs require the optional 's3' extra: pip install 'kgspin-core[s3]'"
    ) from exc

from .errors import ObjectNotFoundError, ObjectStoreError, ObjectStoreWriteError

_S3_PREFIX = "s3://"

#: Seconds to wait for the TCP/TLS handshake. Deliberately well under botocore's
#: 60 s default: an endpoint that will not accept a connection is a fast, cheap
#: failure, and waiting a minute for it only widens the window in which a worker
#: thread sits parked holding a pool slot.
DEFAULT_CONNECT_TIMEOUT = 10.0

#: Seconds to wait for any single socket read. Matches botocore's own default —
#: what changes here is that it is now *explicit* and tunable, so a deployment
#: on a slow substrate raises it knowingly instead of discovering it.
DEFAULT_READ_TIMEOUT = 60.0

#: TOTAL attempts per request, the initial one included (``total_max_attempts``,
#: not ``max_attempts`` — the latter counts only the retries, and this number is
#: load-bearing for the worst-case bound below, so it may not be ambiguous).
DEFAULT_MAX_ATTEMPTS = 3

#: ``standard`` — the bounded, documented retry mode. botocore's ``legacy``
#: default retries a different (larger, service-model-defined) set of conditions
#: with its own attempt count: exactly the kind of unstated policy this removes.
RETRY_MODE = "standard"

ENV_CONNECT_TIMEOUT = "KGSPIN_S3_CONNECT_TIMEOUT"
ENV_READ_TIMEOUT = "KGSPIN_S3_READ_TIMEOUT"
ENV_MAX_ATTEMPTS = "KGSPIN_S3_MAX_ATTEMPTS"

#: Error codes an S3-compatible endpoint returns for "it isn't there". S3 uses
#: NoSuchKey on GET and 404/NotFound on HEAD; compatible implementations vary,
#: so we match the union rather than one vendor's spelling.
_NOT_FOUND_CODES = frozenset({"NoSuchKey", "NoSuchBucket", "NotFound", "404"})

#: What a MANAGED TRANSFER (``upload_file`` / ``upload_fileobj``) can raise.
#:
#: Not just ``ClientError``. boto3's transfer manager chunks a large object into
#: a multipart upload and, when any part fails, wraps the cause in
#: ``S3UploadFailedError`` — a ``Boto3Error``, NOT a ``botocore`` ``ClientError``.
#: Catching only ``ClientError`` here would let a failed multi-MB parquet upload
#: escape as a raw boto3 exception: callers who correctly handle
#: ``ObjectStoreWriteError`` would see an exception type they have never heard
#: of, and the "both backends raise the same classes" contract would hold for
#: every small write and break on exactly the large ones this exists for.
_TRANSFER_ERRORS = (ClientError, S3UploadFailedError)


def _tunable(env_var: str, default: float | int, cast: Any) -> Any:
    """Read a positive numeric tunable from the environment, or the default.

    Fails loudly on a malformed or non-positive value rather than falling back.
    A deployment that typed ``60s`` and silently got the default would believe
    it had tuned something it had not — and ``0`` (or a negative) is worse than
    a typo here: botocore reads a falsy timeout as *no* timeout, which is the
    exact unbounded state this bound exists to remove.
    """
    raw = os.environ.get(env_var)
    if raw is None or not raw.strip():
        return default
    try:
        value = cast(raw.strip())
    except ValueError as exc:
        raise ObjectStoreError(
            f"{env_var}={raw!r} is not a valid {cast.__name__}",
            context={"env_var": env_var},
        ) from exc
    if value <= 0:
        raise ObjectStoreError(
            f"{env_var}={raw!r} must be > 0 (a zero or negative bound is no bound)",
            context={"env_var": env_var},
        )
    return value


def client_config() -> Any:
    """The botocore ``Config`` every S3 client in core is built with.

    Without it, boto3 applies botocore's implicit defaults and a ``legacy``
    retry policy — an unstated network policy that a hung endpoint turns into a
    wedged worker (observed: a thread parked in ``sock_recv`` for 70+ minutes,
    holding its pool slot, raising nothing).

    Defaults, each overridable so a deployment on a slower substrate can tune
    without a code change:

    ==================================  ==========================
    ``KGSPIN_S3_CONNECT_TIMEOUT``       seconds, default ``10``
    ``KGSPIN_S3_READ_TIMEOUT``          seconds, default ``60``
    ``KGSPIN_S3_MAX_ATTEMPTS``          total attempts, default ``3``
    ==================================  ==========================

    **What this bounds, and what it does not.** These are *per-socket-operation*
    timeouts: they bound each connect and each read, not the request as a whole.
    A server that dribbles a byte inside every read window, or a retry chain that
    keeps restarting, satisfies every individual deadline while making no useful
    progress. The worst case is therefore roughly
    ``attempts × (connect + read) + backoff`` per request, not ``read_timeout``.
    That is why a consumer application should also carry a wall-clock deadline on its
    text-resolution reads: the two layers cover different failures, and neither
    subsumes the other.

    Read at construction time. The client is cached, so changing these vars in a
    live process has no effect until :func:`reset_client_cache`.
    """
    return Config(
        connect_timeout=_tunable(ENV_CONNECT_TIMEOUT, DEFAULT_CONNECT_TIMEOUT, float),
        read_timeout=_tunable(ENV_READ_TIMEOUT, DEFAULT_READ_TIMEOUT, float),
        retries={
            "total_max_attempts": _tunable(ENV_MAX_ATTEMPTS, DEFAULT_MAX_ATTEMPTS, int),
            "mode": RETRY_MODE,
        },
    )


@lru_cache(maxsize=1)
def client() -> Any:
    """The process-wide S3 client. Cached: boto3 client construction is slow
    (it parses botocore's JSON service model) and the client is thread-safe.

    Timeouts and retries come from :func:`client_config` — this is the ONLY
    client construction in core's object-store path, and
    ``tests/architecture/test_s3_client_timeout_config_20260731.py`` keeps it
    that way: any sibling client built without a ``config=`` fails that gate.
    """
    return boto3.client("s3", config=client_config())


def reset_client_cache() -> None:
    """Drop the cached client. Tests use this after changing the env chain (the
    AWS endpoint/credential vars, or the ``KGSPIN_S3_*`` timeout tunables, both
    of which are read once at construction); long-running processes never need
    it."""
    client.cache_clear()


def parse_uri(uri: str) -> tuple[str, str]:
    """Split ``s3://bucket/key`` into ``(bucket, key)``.

    An empty key is legal (``s3://bucket`` is the bucket root — a valid LIST
    prefix, though not a valid GET target).
    """
    if not uri.startswith(_S3_PREFIX):
        raise ObjectStoreError(f"not an s3 URI: {uri!r}", context={"uri": uri})
    rest = uri[len(_S3_PREFIX) :]
    bucket, _, key = rest.partition("/")
    if not bucket:
        raise ObjectStoreError(f"malformed s3 URI: {uri!r}", context={"uri": uri})
    return bucket, key


def _code(exc: ClientError) -> str:
    err = exc.response.get("Error", {}) if hasattr(exc, "response") else {}
    return str(err.get("Code", ""))


def _is_not_found(exc: ClientError) -> bool:
    return _code(exc) in _NOT_FOUND_CODES


def head_object(uri: str) -> bool:
    bucket, key = parse_uri(uri)
    if not key:
        return False
    try:
        client().head_object(Bucket=bucket, Key=key)
        return True
    except ClientError as exc:
        if _is_not_found(exc):
            return False
        raise ObjectStoreError(
            f"S3 HeadObject failed for {uri}: {exc}", context={"uri": uri}
        ) from exc


def get_object(uri: str) -> bytes:
    bucket, key = parse_uri(uri)
    try:
        response = client().get_object(Bucket=bucket, Key=key)
        body: bytes = response["Body"].read()
        return body
    except ClientError as exc:
        if _is_not_found(exc):
            raise ObjectNotFoundError(
                f"no object at {uri}", context={"uri": uri}
            ) from exc
        raise ObjectStoreError(
            f"S3 GetObject failed for {uri}: {exc}", context={"uri": uri}
        ) from exc


def open_object(uri: str) -> IO[bytes]:
    """Return the streaming body of an object — a read()-able file-like."""
    bucket, key = parse_uri(uri)
    try:
        response = client().get_object(Bucket=bucket, Key=key)
        stream: IO[bytes] = response["Body"]
        return stream
    except ClientError as exc:
        if _is_not_found(exc):
            raise ObjectNotFoundError(
                f"no object at {uri}", context={"uri": uri}
            ) from exc
        raise ObjectStoreError(
            f"S3 GetObject failed for {uri}: {exc}", context={"uri": uri}
        ) from exc


def put_object(uri: str, body: bytes) -> None:
    bucket, key = parse_uri(uri)
    try:
        client().put_object(Bucket=bucket, Key=key, Body=body)
    except ClientError as exc:
        raise ObjectStoreWriteError(
            f"S3 PutObject failed for {uri}: {exc}", context={"uri": uri}
        ) from exc


def upload_fileobj(uri: str, fileobj: IO[bytes]) -> None:
    """Upload from an open file-like. boto3's managed transfer chunks this into
    a multipart upload above its threshold, so multi-MB parquet never lands in
    memory whole."""
    bucket, key = parse_uri(uri)
    try:
        client().upload_fileobj(fileobj, bucket, key)
    except _TRANSFER_ERRORS as exc:
        raise ObjectStoreWriteError(
            f"S3 upload failed for {uri}: {exc}", context={"uri": uri}
        ) from exc


def upload_file(uri: str, src: Path) -> None:
    bucket, key = parse_uri(uri)
    try:
        client().upload_file(str(src), bucket, key)
    except _TRANSFER_ERRORS as exc:
        raise ObjectStoreWriteError(
            f"S3 upload failed for {uri}: {exc}", context={"uri": uri}
        ) from exc


def delete_object(uri: str, *, missing_ok: bool = True) -> bool:
    """Delete an object. Returns True if one was actually removed.

    S3 DELETE is idempotent — it reports success on a key that never existed —
    so both halves of the local backend's contract (a truthful ``existed``
    return, and ``missing_ok=False`` raising) need a HEAD first.
    """
    bucket, key = parse_uri(uri)
    existed = head_object(uri)
    if not existed and not missing_ok:
        raise ObjectNotFoundError(f"no object at {uri}", context={"uri": uri})
    try:
        client().delete_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        raise ObjectStoreWriteError(
            f"S3 DeleteObject failed for {uri}: {exc}", context={"uri": uri}
        ) from exc
    return existed


def _paginate(bucket: str, prefix: str, delimiter: str = "") -> list[dict[str, Any]]:
    """Walk every page of a LIST. Pagination is not optional: a dataset with a
    90-day window of 15-minute partitions blows past the 1000-key page cap."""
    kwargs: dict[str, Any] = {"Bucket": bucket, "Prefix": prefix}
    if delimiter:
        kwargs["Delimiter"] = delimiter
    try:
        paginator = client().get_paginator("list_objects_v2")
        return [page for page in paginator.paginate(**kwargs)]
    except ClientError as exc:
        raise ObjectStoreError(
            f"S3 ListObjectsV2 failed for s3://{bucket}/{prefix}: {exc}",
            context={"bucket_prefix": prefix},
        ) from exc


def _as_dir_prefix(key: str) -> str:
    """Normalize a key to a directory-style prefix (trailing ``/``, or empty).

    Without this, listing ``s3://b/data`` would also match ``data_backup/…`` —
    a prefix match is not a path match.
    """
    if not key:
        return ""
    return key if key.endswith("/") else key + "/"


def list_objects(prefix_uri: str) -> list[str]:
    """Every object under ``prefix_uri``, recursively, as full ``s3://`` URIs."""
    bucket, key = parse_uri(prefix_uri)
    prefix = _as_dir_prefix(key)
    out: list[str] = []
    for page in _paginate(bucket, prefix):
        for item in page.get("Contents", []):
            item_key = item["Key"]
            if item_key.endswith("/"):
                continue  # a zero-byte "directory marker", not an object
            out.append(f"{_S3_PREFIX}{bucket}/{item_key}")
    return sorted(out)


def list_children(prefix_uri: str) -> list[str]:
    """The immediate child names under ``prefix_uri`` — both the "directories"
    (``CommonPrefixes``) and the objects sitting directly at that level.

    A delimiter listing, so the cost is one page per ~1000 children rather
    than a full enumeration of every object beneath them.
    """
    bucket, key = parse_uri(prefix_uri)
    prefix = _as_dir_prefix(key)
    names: list[str] = []
    for page in _paginate(bucket, prefix, delimiter="/"):
        for entry in page.get("CommonPrefixes", []):
            names.append(entry["Prefix"][len(prefix) :].rstrip("/"))
        for item in page.get("Contents", []):
            names.append(item["Key"][len(prefix) :])
    return sorted(n for n in names if n and "/" not in n)
