"""The ``s3://`` backend against a REAL S3 implementation (moto).

SKIPPED BY DEFAULT, and that is deliberate — not laziness. boto3 is the
optional ``[s3]`` extra, and the strongest evidence for the hard
constraint ("file-only installs must not import boto3") is that the entire
suite passes in a venv with no boto3 in it. Installing moto into the dev deps
would put boto3 in every developer's environment and quietly retire that proof.

So the fake-client suite (``test_object_store_s3.py``) carries the everyday
coverage, and this file is the opt-in confirmatory instrument: it runs our
adapter against moto's real S3 semantics — real ``NoSuchKey`` shapes, real
pagination, real multipart upload through boto3's managed transfer.

To run it::

    uv pip install 'moto[s3]' boto3
    KGSPIN_S3_TEST=1 uv run pytest tests/storage/test_object_store_s3_moto.py

It also runs against a live S3-compatible endpoint (MinIO, or a real provider)
with no code change — export the standard env chain (``AWS_ENDPOINT_URL``,
``AWS_ACCESS_KEY_ID``, …), set ``KGSPIN_S3_LIVE_BUCKET`` to a scratch bucket,
and moto stays out of the way. That path is the end-to-end proof that the
provider is env, not code.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("KGSPIN_S3_TEST") != "1",
    reason=(
        "SKIPPED by default: needs the optional [s3] extra + moto, which the "
        "[dev] install does not include (boto3 is needed only for s3:// URLs). "
        "Set KGSPIN_S3_TEST=1 after `uv pip install 'moto[s3]' boto3` to run."
    ),
)

moto = pytest.importorskip("moto", reason="moto is not installed")
pytest.importorskip("boto3", reason="boto3 (the [s3] extra) is not installed")

_BUCKET = os.environ.get("KGSPIN_S3_LIVE_BUCKET", "kgspin-test-bucket")
_LIVE = bool(os.environ.get("KGSPIN_S3_LIVE_BUCKET"))


@pytest.fixture
def s3_root() -> object:
    """A usable ``s3://`` root: moto's mock by default, a live bucket if the
    operator pointed us at one."""
    import boto3

    from kgspin_core.storage import _s3

    _s3.reset_client_cache()

    if _LIVE:
        yield f"s3://{_BUCKET}/kgspin-adr079-test"
        return

    from moto import mock_aws

    with mock_aws():
        # Credentials must exist for boto3 to sign, but moto ignores them.
        os.environ.setdefault("AWS_ACCESS_KEY_ID", "testing")
        os.environ.setdefault("AWS_SECRET_ACCESS_KEY", "testing")
        os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
        boto3.client("s3").create_bucket(Bucket=_BUCKET)
        _s3.reset_client_cache()
        yield f"s3://{_BUCKET}/kgspin-adr079-test"

    _s3.reset_client_cache()


def test_round_trip(s3_root: str) -> None:
    from kgspin_core.storage import object_store as store

    uri = store.join_uri(s3_root, "round-trip.bin")
    store.put_bytes(uri, b"real-s3-payload")

    assert store.exists(uri)
    assert store.get_bytes(uri) == b"real-s3-payload"

    assert store.delete(uri) is True
    assert not store.exists(uri)


def test_missing_key_raises_object_not_found(s3_root: str) -> None:
    """Against REAL S3 error shapes, not our fake's."""
    from kgspin_core.storage import object_store as store
    from kgspin_core.storage.errors import ObjectNotFoundError

    with pytest.raises(ObjectNotFoundError):
        store.get_bytes(store.join_uri(s3_root, "definitely-not-here"))


def test_listing_paginates_past_one_page(s3_root: str) -> None:
    """S3 caps a LIST page at 1000 keys. Write 1001 and demand all of them."""
    from kgspin_core.storage import object_store as store

    root = store.join_uri(s3_root, "paged")
    for i in range(1001):
        store.put_bytes(store.join_uri(root, f"obj-{i:04d}.bin"), b"x")

    assert len(store.list_uris(root)) == 1001


def test_children_are_a_delimiter_listing(s3_root: str) -> None:
    from kgspin_core.storage import object_store as store

    root = store.join_uri(s3_root, "partitioned")
    store.put_bytes(store.join_uri(root, "2026-07-01/part-0.parquet"), b"x")
    store.put_bytes(store.join_uri(root, "2026-07-01/part-1.parquet"), b"x")
    store.put_bytes(store.join_uri(root, "2026-07-02/part-0.parquet"), b"x")

    assert store.list_children(root) == ["2026-07-01", "2026-07-02"]


def test_streaming_upload_and_download(s3_root: str, tmp_path: Path) -> None:
    """Exercises boto3's managed transfer (multipart above its threshold) —
    the path multi-MB parquet actually takes."""
    from kgspin_core.storage import object_store as store

    src = tmp_path / "big.parquet"
    src.write_bytes(b"x" * (8 * 1024 * 1024))  # 8MB

    store.upload_from(src, store.join_uri(s3_root, "big.parquet"))
    dest = store.download_to(store.join_uri(s3_root, "big.parquet"), tmp_path / "back.parquet")

    assert dest.stat().st_size == 8 * 1024 * 1024
    assert dest.read_bytes() == src.read_bytes()


def test_real_botocore_accepts_and_applies_the_timeout_config(s3_root: str) -> None:
    """The timeout Config against REAL botocore, not the fake.

    Two things only real botocore can prove, and both have bitten this kind of
    change before: that ``total_max_attempts`` is a key it actually accepts
    (an unknown retries key raises at construction, and a fake happily records
    anything), and that the values survive onto the constructed client's
    ``meta.config`` rather than being silently normalized away.
    """
    from kgspin_core.storage import _s3

    config = _s3.client_config()

    assert config.connect_timeout == _s3.DEFAULT_CONNECT_TIMEOUT
    assert config.read_timeout == _s3.DEFAULT_READ_TIMEOUT
    assert config.retries["total_max_attempts"] == _s3.DEFAULT_MAX_ATTEMPTS
    assert config.retries["mode"] == _s3.RETRY_MODE

    live = _s3.client().meta.config
    assert live.connect_timeout == _s3.DEFAULT_CONNECT_TIMEOUT
    assert live.read_timeout == _s3.DEFAULT_READ_TIMEOUT
    assert live.retries["total_max_attempts"] == _s3.DEFAULT_MAX_ATTEMPTS


def test_hot_tier_read_through_over_real_s3(s3_root: str, tmp_path: Path) -> None:
    """The full mechanism stack against real S3: remote archive + local mirror."""
    from kgspin_core.storage import object_store as store
    from kgspin_core.storage.hot_tier import HotTier, HotWindow

    key = "2026-07-10/part-0.parquet"
    store.put_bytes(store.join_uri(s3_root, key), b"remote-bytes")

    hot = HotTier(
        remote_root=s3_root,
        local_root=store.to_uri(tmp_path / "mirror"),
        window=HotWindow(partitions=("2026-07-10",)),
    )

    assert hot.get_bytes(key) == b"remote-bytes"
    assert (tmp_path / "mirror" / key).read_bytes() == b"remote-bytes"
