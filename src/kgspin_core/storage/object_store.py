"""Object store — a minimal blob interface routed by URI scheme.

Five operations — ``get`` / ``put`` / ``list`` / ``exists`` / ``delete`` — over
two backends, chosen by inspecting the URI:

  * ``file://…`` (and bare paths) → the local filesystem, via ``pathlib``.
  * ``s3://bucket/key``          → any S3-compatible endpoint, via plain
    ``boto3`` honoring the STANDARD credential/endpoint env chain
    (``AWS_ENDPOINT_URL``, ``AWS_PROFILE``, ``AWS_ACCESS_KEY_ID``, …).

Pointing the fleet at a different S3-compatible provider is therefore an
ENV change, not a code change: this module names no provider, no endpoint,
no bucket, and no dataset. Those arrive as opaque caller strings.

``boto3`` is an OPTIONAL extra (``pip install kgspin-core[s3]``). It is
imported lazily, inside the ``s3://`` branches only — a file-only install
never imports it, and never needs it installed. Every ``boto3`` import in
core is confined to the sibling ``_s3`` module; the architecture gate
``tests/architecture/test_boto3_import_locality_20260712.py`` enforces both
halves of that claim.

Streaming
---------
Parquet partitions run to multiple MB, so the byte-oriented calls
(:func:`get_bytes` / :func:`put_bytes`) are joined by streaming ones that
never hold a whole object in memory: :func:`open_read`, :func:`open_write`,
:func:`download_to`, :func:`upload_from`.

Write atomicity
---------------
Local writes land on a temp file in the destination directory and are then
``os.replace``'d into place, so a concurrent reader sees either the old
bytes or the new bytes — never a half-written object. (S3 PUT is atomic
server-side; the streaming writer buffers to a temp file and uploads once,
on close.) This is what lets the hot-tier mirror populate itself under a
live reader without risking a partial read.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO

from .errors import ObjectNotFoundError, ObjectStoreWriteError, UnsupportedSchemeError

FILE_SCHEME = "file"
S3_SCHEME = "s3"

#: Every scheme this module routes. A URI with any other scheme is rejected
#: eagerly by :func:`scheme_of` rather than misread as a local relative path.
SUPPORTED_SCHEMES = frozenset({FILE_SCHEME, S3_SCHEME})

_FILE_PREFIX = f"{FILE_SCHEME}://"
_S3_PREFIX = f"{S3_SCHEME}://"


# ---------------------------------------------------------------------------
# URI helpers
# ---------------------------------------------------------------------------


def scheme_of(uri: str) -> str:
    """Return the backend scheme for ``uri``.

    A bare path (``/var/cache/x``, ``./x``, ``~/x``) is treated as ``file`` —
    the ergonomic default, and what makes an unset cache-root registry behave
    exactly like today's plain-``pathlib`` code.

    Raises ``UnsupportedSchemeError`` for a scheme we do not route (``gs://``,
    ``https://``, a typo'd ``s4://``), so an operator who fat-fingers a root
    URI in the env sees it immediately instead of getting a local directory
    literally named ``s4:``.
    """
    head, sep, _ = uri.partition("://")
    if not sep:
        return FILE_SCHEME
    if head in SUPPORTED_SCHEMES:
        return head
    raise UnsupportedSchemeError(
        f"unsupported URI scheme {head!r}",
        context={"uri": uri, "supported": sorted(SUPPORTED_SCHEMES)},
    )


def is_remote(uri: str) -> bool:
    """True when ``uri`` resolves to a backend that is not the local disk."""
    return scheme_of(uri) != FILE_SCHEME


def join_uri(root: str, *parts: str) -> str:
    """Join ``parts`` onto ``root`` with single ``/`` separators.

    Scheme-agnostic: works the same on ``s3://bucket/prefix`` and
    ``file:///var/cache``. Empty parts are dropped, so
    ``join_uri(root, "", "a")`` is ``join_uri(root, "a")``.
    """
    base = root.rstrip("/")
    suffix = "/".join(p.strip("/") for p in parts if p.strip("/"))
    return f"{base}/{suffix}" if suffix else base


def local_path(uri: str) -> Path:
    """Return the filesystem ``Path`` a ``file://`` URI (or bare path) names.

    ``~`` is expanded, so the ``file://~/.cache/kgspin`` env form works
    verbatim. A ``file://`` URI carries its path verbatim, never percent-encoded
    (:func:`to_uri`, :func:`join_uri` and :func:`list_uris` build it that way), so
    ``local_path(to_uri(p, resolve=False))`` is ``p`` for any absolute path ``p``; with resolution on (the default)
    it is ``p``'s resolved form (symlinks followed). Raises ``UnsupportedSchemeError`` on a remote URI — callers that
    genuinely need a local file for a remote object want :func:`download_to`.
    """
    if scheme_of(uri) != FILE_SCHEME:
        raise UnsupportedSchemeError(
            "local_path() requires a local URI; "
            "use download_to() to materialize a remote object",
            context={"uri": uri},
        )
    raw = uri[len(_FILE_PREFIX) :] if uri.startswith(_FILE_PREFIX) else uri
    return Path(raw).expanduser()


def to_uri(path: Path | str, *, resolve: bool = True) -> str:
    """Render a local path as an absolute ``file://`` URI: the path verbatim after the scheme, not
    percent-encoded, so it joins (:func:`join_uri`) and reads back (:func:`local_path`) by the same rule.

    ``resolve=True`` (the default) follows symlinks, giving the canonical path. ``resolve=False`` keeps the path
    as given (made absolute, symlinks not followed), so a folder reached through a link keeps the link's path."""
    expanded = Path(path).expanduser()
    return f"{_FILE_PREFIX}{expanded.resolve() if resolve else Path(os.path.abspath(expanded))}"


def _is_s3(uri: str) -> bool:
    """Route predicate. Every ``from . import _s3`` in this module sits behind
    this call, which is what keeps boto3 unimported on a file-only install."""
    return scheme_of(uri) == S3_SCHEME


# ---------------------------------------------------------------------------
# Byte-oriented operations
# ---------------------------------------------------------------------------


def exists(uri: str) -> bool:
    """True when an object exists at ``uri``."""
    if _is_s3(uri):
        from . import _s3

        return _s3.head_object(uri)
    return local_path(uri).is_file()


def get_bytes(uri: str) -> bytes:
    """Read the whole object at ``uri``. Raises ``ObjectNotFoundError``."""
    if _is_s3(uri):
        from . import _s3

        return _s3.get_object(uri)
    path = local_path(uri)
    try:
        return path.read_bytes()
    except FileNotFoundError as exc:
        raise ObjectNotFoundError(
            f"no object at {uri}", context={"uri": uri}
        ) from exc
    except IsADirectoryError as exc:
        raise ObjectNotFoundError(
            f"{uri} names a directory, not an object", context={"uri": uri}
        ) from exc


def put_bytes(uri: str, data: bytes) -> None:
    """Write ``data`` to ``uri``, creating parent directories as needed.

    Local writes are atomic (temp file + ``os.replace``).
    """
    if _is_s3(uri):
        from . import _s3

        _s3.put_object(uri, data)
        return
    path = local_path(uri)
    try:
        _atomic_write_bytes(path, data)
    except OSError as exc:
        raise ObjectStoreWriteError(
            f"local write failed for {uri}: {exc}", context={"uri": uri}
        ) from exc


def delete(uri: str, *, missing_ok: bool = True) -> bool:
    """Delete the object at ``uri``. Returns True if an object was removed.

    With ``missing_ok=False`` a missing object raises ``ObjectNotFoundError``
    (both backends — S3 DELETE is idempotent and reports nothing, so the
    backend probes first to honor the same contract).
    """
    if _is_s3(uri):
        from . import _s3

        removed = _s3.delete_object(uri, missing_ok=missing_ok)
        return removed
    path = local_path(uri)
    try:
        path.unlink()
        return True
    except FileNotFoundError as exc:
        if missing_ok:
            return False
        raise ObjectNotFoundError(
            f"no object at {uri}", context={"uri": uri}
        ) from exc
    except OSError as exc:
        raise ObjectStoreWriteError(
            f"local delete failed for {uri}: {exc}", context={"uri": uri}
        ) from exc


# ---------------------------------------------------------------------------
# Listing
# ---------------------------------------------------------------------------


def list_uris(prefix_uri: str) -> list[str]:
    """List every object under ``prefix_uri``, recursively, as full URIs.

    Sorted, so callers get a deterministic order on both backends. A prefix
    with nothing under it (or a local directory that does not exist) lists
    empty rather than raising — "no objects yet" is the normal cold-start
    state for a cache root, not an error.
    """
    if _is_s3(prefix_uri):
        from . import _s3

        return _s3.list_objects(prefix_uri)
    root = local_path(prefix_uri)
    if not root.is_dir():
        return []
    base = prefix_uri.rstrip("/")
    out = [
        join_uri(base, str(p.relative_to(root)))
        for p in root.rglob("*")
        if p.is_file()
    ]
    return sorted(out)


def list_children(prefix_uri: str) -> list[str]:
    """List the immediate child names under ``prefix_uri`` — objects AND prefixes.

    Names only, not URIs, because the caller that needs this is the freshness
    manifest, which maps child names back to partition ids. Both kinds are
    returned because both layouts are legal: a partition can be a directory
    (``2026-07-01/part-0.parquet``) or a single object
    (``2026-07-01.parquet``), and the mechanism must not care which the
    binding chose.

    On S3 this is a delimiter listing, so it costs one page per ~1000
    children instead of a full recursive enumeration of every object beneath
    them — the difference between one request and thousands on a 90-day
    dataset.
    """
    if _is_s3(prefix_uri):
        from . import _s3

        return _s3.list_children(prefix_uri)
    root = local_path(prefix_uri)
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir())


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


@contextmanager
def open_read(uri: str) -> Iterator[IO[bytes]]:
    """Stream an object for reading. Raises ``ObjectNotFoundError``."""
    if _is_s3(uri):
        from . import _s3

        body = _s3.open_object(uri)
        try:
            yield body
        finally:
            body.close()
        return
    path = local_path(uri)
    try:
        handle = path.open("rb")
    except FileNotFoundError as exc:
        raise ObjectNotFoundError(
            f"no object at {uri}", context={"uri": uri}
        ) from exc
    try:
        yield handle
    finally:
        handle.close()


@contextmanager
def open_write(uri: str) -> Iterator[IO[bytes]]:
    """Stream an object for writing; the object appears atomically on close.

    Local: writes to a temp file in the destination directory, then
    ``os.replace``. S3: buffers to a temp file, then a single (multipart, if
    large) upload on close. Either way an exception inside the ``with`` body
    leaves NO object behind — a failed gap-fill can never publish a truncated
    partition that a later manifest would then count as present.
    """
    if _is_s3(uri):
        from . import _s3

        with tempfile.NamedTemporaryFile(suffix=".part") as buf:
            yield buf
            buf.flush()
            buf.seek(0)
            _s3.upload_fileobj(uri, buf)
        return

    path = local_path(uri)
    try:
        _make_parent(path)
        tmp = tempfile.NamedTemporaryFile(
            dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False
        )
    except OSError as exc:
        raise ObjectStoreWriteError(
            f"local write failed for {uri}: {exc}", context={"uri": uri}
        ) from exc
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            yield tmp
        os.replace(tmp_path, path)
    except OSError as exc:
        tmp_path.unlink(missing_ok=True)
        raise ObjectStoreWriteError(
            f"local write failed for {uri}: {exc}", context={"uri": uri}
        ) from exc
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def download_to(uri: str, dest: Path) -> Path:
    """Materialize the object at ``uri`` as a local file at ``dest``.

    Streams; never holds the object in memory. ``dest`` appears atomically.
    Returns ``dest``.
    """
    dest = Path(dest).expanduser()
    with open_read(uri) as src, open_write(to_uri(dest)) as out:
        shutil.copyfileobj(src, out)
    return dest


def upload_from(src: Path, uri: str) -> None:
    """Write the local file ``src`` to ``uri``. Streams; memory-bounded."""
    src = Path(src).expanduser()
    if not src.is_file():
        raise ObjectNotFoundError(
            f"no local file to upload at {src}", context={"src": str(src)}
        )
    if _is_s3(uri):
        from . import _s3

        _s3.upload_file(uri, src)
        return
    with src.open("rb") as handle, open_write(uri) as out:
        shutil.copyfileobj(handle, out)


# ---------------------------------------------------------------------------
# Local internals
# ---------------------------------------------------------------------------


def _make_parent(path: Path) -> None:
    """Create ``path``'s folder; folders created under the kgspin data root are owner-only (mode 0700)."""
    from kgspin_core.data_root import make_dir
    make_dir(path.parent)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` via a same-directory temp file + rename.

    Same-directory matters: ``os.replace`` is only atomic within a filesystem,
    and ``$TMPDIR`` is frequently a different one.
    """
    _make_parent(path)
    tmp = tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", suffix=".part", delete=False
    )
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(data)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise
