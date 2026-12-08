"""ADR-079 T1 — the ``s3://`` backend, exercised against the in-memory fake.

These tests prove the seam and the adapter: that an ``s3://`` URI routes to the
S3 backend at all, that URIs map to (bucket, key) correctly, that boto3's error
codes translate into our shared exception classes, that LIST paginates, and
that streaming writes upload exactly once on close.

They run in a boto3-free venv (see ``conftest.fake_s3``). Verification against
REAL S3 semantics is the opt-in moto test's job — see
``test_object_store_s3_moto.py``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from _fake_s3 import FakeClientError, FakeS3Client, FakeS3UploadFailedError

from kgspin_core.storage import object_store as store
from kgspin_core.storage.errors import (
    ObjectNotFoundError,
    ObjectStoreError,
    ObjectStoreWriteError,
)

# ---------------------------------------------------------------------------
# URI parsing
# ---------------------------------------------------------------------------


def test_parse_uri(fake_s3: FakeS3Client) -> None:
    from kgspin_core.storage import _s3

    assert _s3.parse_uri("s3://bucket/a/b/c.parquet") == ("bucket", "a/b/c.parquet")
    assert _s3.parse_uri("s3://bucket") == ("bucket", "")  # bucket root: a LIST prefix


def test_parse_uri_rejects_malformed(fake_s3: FakeS3Client) -> None:
    from kgspin_core.storage import _s3

    with pytest.raises(ObjectStoreError):
        _s3.parse_uri("s3://")
    with pytest.raises(ObjectStoreError):
        _s3.parse_uri("file:///local")


# ---------------------------------------------------------------------------
# Round trips through the public (scheme-routed) API
# ---------------------------------------------------------------------------


def test_put_get_round_trip_routes_to_s3(fake_s3: FakeS3Client) -> None:
    store.put_bytes("s3://bucket/prefix/blob.bin", b"payload")

    assert fake_s3.objects == {("bucket", "prefix/blob.bin"): b"payload"}
    assert store.get_bytes("s3://bucket/prefix/blob.bin") == b"payload"
    assert store.exists("s3://bucket/prefix/blob.bin")


def test_exists_is_false_for_missing_key(fake_s3: FakeS3Client) -> None:
    assert not store.exists("s3://bucket/nope")


def test_get_missing_translates_to_object_not_found(fake_s3: FakeS3Client) -> None:
    """NoSuchKey → ObjectNotFoundError — the SAME class the local backend
    raises. This is what lets a caller handle a miss without branching on the
    scheme, which is the whole point of the abstraction."""
    with pytest.raises(ObjectNotFoundError):
        store.get_bytes("s3://bucket/nope")


def test_non_not_found_error_is_not_swallowed(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """AccessDenied must NOT be reported as "no such object".

    Mistranslating it would make a credentials/permissions outage look like an
    empty cache — and a reconciler would then cheerfully "fill" 90 partitions
    it cannot actually write.
    """

    def _denied(**_: object) -> None:
        raise FakeClientError("AccessDenied", "GetObject")

    monkeypatch.setattr(fake_s3, "get_object", _denied)

    with pytest.raises(ObjectStoreError) as caught:
        store.get_bytes("s3://bucket/blob")
    assert not isinstance(caught.value, ObjectNotFoundError)


def test_put_failure_translates_to_write_error(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    def _denied(**_: object) -> None:
        raise FakeClientError("AccessDenied", "PutObject")

    monkeypatch.setattr(fake_s3, "put_object", _denied)

    with pytest.raises(ObjectStoreWriteError):
        store.put_bytes("s3://bucket/blob", b"x")


def test_a_failed_managed_transfer_translates_to_write_error(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed MULTIPART upload must raise ``ObjectStoreWriteError``, not leak.

    ``upload_file`` goes through boto3's transfer manager, which wraps a failed
    part in ``S3UploadFailedError`` — a ``Boto3Error``, with NO relationship to
    botocore's ``ClientError``. An ``except ClientError`` around it catches
    nothing, so the failure would escape as a raw boto3 exception: the shared
    failure-mode contract would hold for every small ``put_bytes`` and break on
    exactly the multi-MB parquet uploads the streaming path exists for.

    (Caught in review. The fake's S3UploadFailedError is deliberately not a
    ClientError subclass, so this test fails against the pre-fix backend.)
    """

    def _transfer_failed(*_: object, **__: object) -> None:
        raise FakeS3UploadFailedError("Failed to upload part 3/47: connection reset")

    monkeypatch.setattr(fake_s3, "upload_file", _transfer_failed)

    src = Path(__file__)  # any real local file; the transfer dies before reading it
    with pytest.raises(ObjectStoreWriteError, match="S3 upload failed"):
        store.upload_from(src, "s3://bucket/data/big.parquet")


def test_a_failed_streaming_upload_translates_to_write_error(
    fake_s3: FakeS3Client, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same hole, the other managed-transfer entry point: ``open_write``'s
    upload-on-close goes through ``upload_fileobj``."""

    def _transfer_failed(*_: object, **__: object) -> None:
        raise FakeS3UploadFailedError("Failed to upload part 1/12: timeout")

    monkeypatch.setattr(fake_s3, "upload_fileobj", _transfer_failed)

    with pytest.raises(ObjectStoreWriteError, match="S3 upload failed"):
        with store.open_write("s3://bucket/data/stream.parquet") as out:
            out.write(b"x" * 1000)

    assert ("bucket", "data/stream.parquet") not in fake_s3.objects


def test_the_two_upload_error_hierarchies_are_unrelated(fake_s3: FakeS3Client) -> None:
    """The premise of the two tests above, asserted rather than assumed.

    If ``S3UploadFailedError`` were a ``ClientError`` subclass, the original
    ``except ClientError`` would have been sufficient and those tests would be
    proving nothing. It is not, and this pins that — in the fake AND, per boto3's
    own hierarchy, in the real client.
    """
    assert not issubclass(FakeS3UploadFailedError, FakeClientError)

    from kgspin_core.storage import _s3

    assert _s3.ClientError in _s3._TRANSFER_ERRORS
    assert _s3.S3UploadFailedError in _s3._TRANSFER_ERRORS


def test_delete_reports_whether_an_object_existed(fake_s3: FakeS3Client) -> None:
    """S3 DELETE is idempotent and reports nothing, so the backend HEADs first
    to honor the local backend's truthful ``existed`` return."""
    store.put_bytes("s3://bucket/blob", b"x")

    assert store.delete("s3://bucket/blob") is True
    assert store.delete("s3://bucket/blob") is False


def test_delete_missing_ok_false_raises(fake_s3: FakeS3Client) -> None:
    with pytest.raises(ObjectNotFoundError):
        store.delete("s3://bucket/nope", missing_ok=False)


# ---------------------------------------------------------------------------
# Listing — pagination and prefix discipline
# ---------------------------------------------------------------------------


def test_list_uris_paginates(fake_s3: FakeS3Client) -> None:
    """The fake pages at 2 keys; 5 objects therefore span 3 pages. An
    implementation that reads only the first page fails here."""
    for i in range(5):
        store.put_bytes(f"s3://bucket/data/obj-{i}.bin", b"x")

    listed = store.list_uris("s3://bucket/data")

    assert listed == [f"s3://bucket/data/obj-{i}.bin" for i in range(5)]


def test_list_uris_prefix_is_a_path_not_a_string_match(fake_s3: FakeS3Client) -> None:
    """Listing ``…/data`` must not sweep in ``…/data_backup/``.

    A raw S3 prefix match would: "data" is a string-prefix of "data_backup".
    The backend normalizes to a directory-style prefix to prevent it.
    """
    store.put_bytes("s3://bucket/data/keep.bin", b"x")
    store.put_bytes("s3://bucket/data_backup/stray.bin", b"x")

    assert store.list_uris("s3://bucket/data") == ["s3://bucket/data/keep.bin"]


def test_list_children_returns_dirs_and_objects(fake_s3: FakeS3Client) -> None:
    store.put_bytes("s3://bucket/root/2026-07-01/part-0.parquet", b"x")
    store.put_bytes("s3://bucket/root/2026-07-01/part-1.parquet", b"x")
    store.put_bytes("s3://bucket/root/2026-07-02/part-0.parquet", b"x")
    store.put_bytes("s3://bucket/root/2026-07-03.parquet", b"x")

    assert store.list_children("s3://bucket/root") == [
        "2026-07-01",
        "2026-07-02",
        "2026-07-03.parquet",
    ]


def test_list_children_uses_a_delimiter_listing(fake_s3: FakeS3Client) -> None:
    """Cost check: children must come from ONE delimiter listing, not from
    enumerating every object underneath them."""
    for day in range(1, 4):
        for part in range(50):
            store.put_bytes(f"s3://bucket/root/2026-07-{day:02d}/p-{part}.parquet", b"x")

    children = store.list_children("s3://bucket/root")

    assert children == ["2026-07-01", "2026-07-02", "2026-07-03"]


def test_list_on_empty_prefix_is_empty(fake_s3: FakeS3Client) -> None:
    assert store.list_uris("s3://bucket/nothing-here") == []
    assert store.list_children("s3://bucket/nothing-here") == []


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


def test_open_write_uploads_once_on_close(fake_s3: FakeS3Client) -> None:
    """The streaming writer buffers to a temp file and uploads on close — so a
    multi-MB parquet never lands in memory whole, and nothing is published
    until the writer completes."""
    with store.open_write("s3://bucket/stream.bin") as out:
        out.write(b"a" * 1000)
        assert ("bucket", "stream.bin") not in fake_s3.objects, "published mid-write"
        out.write(b"b" * 1000)

    assert fake_s3.objects[("bucket", "stream.bin")] == b"a" * 1000 + b"b" * 1000
    assert fake_s3.calls.count("upload_fileobj") == 1


def test_open_read_streams(fake_s3: FakeS3Client) -> None:
    store.put_bytes("s3://bucket/blob", b"streamed")

    with store.open_read("s3://bucket/blob") as handle:
        assert handle.read() == b"streamed"


def test_open_read_missing_raises_not_found(fake_s3: FakeS3Client) -> None:
    with pytest.raises(ObjectNotFoundError):
        with store.open_read("s3://bucket/nope"):
            pass  # pragma: no cover — open_read raises before the body runs


def test_upload_from_and_download_to_cross_the_backends(
    fake_s3: FakeS3Client, tmp_path: Path
) -> None:
    """The cross-backend path the hot tier depends on: local file → S3 → local
    file, streamed both ways."""
    src = tmp_path / "src.parquet"
    src.write_bytes(b"parquet-ish" * 5000)

    store.upload_from(src, "s3://bucket/data/part.parquet")
    dest = store.download_to("s3://bucket/data/part.parquet", tmp_path / "back.parquet")

    assert dest.read_bytes() == src.read_bytes()


def test_client_is_constructed_with_no_endpoint_or_credentials(
    fake_s3: FakeS3Client,
) -> None:
    """ADR-079's hard constraint, asserted structurally: the client is built as
    ``boto3.client("s3", …)`` — no endpoint_url=, no region, no keys in code. The
    endpoint and credentials come from the standard env chain, which is what
    makes swapping the provider an env change.

    The only keyword the constructor may carry is ``config=`` — the BUG-286
    timeout/retry Config, which is a *network policy* and says nothing about
    where the requests go or who they are signed by. Its own contents are pinned
    in ``test_s3_client_timeouts_20260731.py``.
    """
    import inspect

    from kgspin_core.storage import _s3

    source = inspect.getsource(_s3.client.__wrapped__)  # type: ignore[attr-defined]

    assert 'boto3.client("s3", config=' in source
    for forbidden in (
        "endpoint_url",
        "aws_access_key_id",
        "aws_secret_access_key",
        "region_name",
    ):
        assert forbidden not in source, f"{forbidden} must not be passed in code"
