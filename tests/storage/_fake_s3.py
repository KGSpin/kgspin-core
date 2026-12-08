"""An in-memory stand-in for boto3's S3 client (ADR-079 storage suite).

Why a fake rather than moto:

* **boto3 is not installed in this repo's venv, by design.** It is the ``[s3]``
  extra. Adding moto to the dev deps would drag boto3 into every developer's
  environment and quietly destroy the strongest evidence we have for ADR-079's
  hard constraint — that the whole suite runs green with no boto3 anywhere.
  The fake lets the s3 backend be tested *in that same boto3-free venv*.
* It exercises the code we actually wrote: URI parsing, key mapping, the
  error-code translation table, delimiter listing, and **pagination** (it pages
  at 2 keys, so a single-page-assuming implementation fails here).

It does NOT verify our calls against real S3 semantics — that is what the
opt-in moto test (``test_object_store_s3_moto.py``) is for.
"""

from __future__ import annotations

import io
from collections.abc import Iterator
from typing import Any

#: Pages are deliberately tiny so any implementation that reads only the first
#: page of a LIST fails loudly instead of passing on small fixtures.
_PAGE_SIZE = 2


class FakeClientError(Exception):
    """Stands in for ``botocore.exceptions.ClientError``."""

    def __init__(self, code: str, operation: str = "Op") -> None:
        super().__init__(f"{operation} failed: {code}")
        self.response: dict[str, Any] = {"Error": {"Code": code}}


class FakeS3UploadFailedError(Exception):
    """Stands in for ``boto3.exceptions.S3UploadFailedError``.

    Deliberately NOT a subclass of :class:`FakeClientError` — mirroring the real
    class hierarchy, where ``S3UploadFailedError`` is a ``Boto3Error`` and has no
    relationship to botocore's ``ClientError``. That is precisely why an
    ``except ClientError`` around a managed transfer catches nothing when a
    multipart upload fails.
    """


class FakeConfig:
    """Stands in for ``botocore.config.Config`` (BUG-286).

    Mirrors the real class in the one respect the timeout tests read: every
    keyword becomes an attribute of the same name (``connect_timeout``,
    ``read_timeout``, ``retries``). Assertions written against those attributes
    therefore hold against real botocore too — which the opt-in moto test
    checks, so this fake cannot drift into agreeing with itself.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs: dict[str, Any] = dict(kwargs)
        for name, value in kwargs.items():
            setattr(self, name, value)


class FakeS3Client:
    """In-memory S3: ``{(bucket, key): bytes}``."""

    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.calls: list[str] = []
        #: How ``boto3.client(...)`` was called to obtain this client — the
        #: service name and the ``config=`` it was handed. Recorded so a test
        #: can assert the timeout Config actually reaches the constructor,
        #: not merely that a helper could build one.
        self.constructed_with: dict[str, Any] | None = None

    def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> dict[str, Any]:
        self.calls.append("put_object")
        self.objects[(Bucket, Key)] = bytes(Body)
        return {}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.calls.append("get_object")
        try:
            data = self.objects[(Bucket, Key)]
        except KeyError:
            raise FakeClientError("NoSuchKey", "GetObject") from None
        return {"Body": io.BytesIO(data)}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.calls.append("head_object")
        if (Bucket, Key) not in self.objects:
            raise FakeClientError("404", "HeadObject")
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.calls.append("delete_object")
        self.objects.pop((Bucket, Key), None)  # S3 DELETE is idempotent
        return {}

    def upload_fileobj(self, fileobj: Any, bucket: str, key: str) -> None:
        self.calls.append("upload_fileobj")
        self.objects[(bucket, key)] = fileobj.read()

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.calls.append("upload_file")
        with open(filename, "rb") as handle:
            self.objects[(bucket, key)] = handle.read()

    def get_paginator(self, operation: str) -> "FakePaginator":
        assert operation == "list_objects_v2"
        self.calls.append("get_paginator")
        return FakePaginator(self)


class FakePaginator:
    def __init__(self, client: FakeS3Client) -> None:
        self._client = client

    def paginate(
        self, *, Bucket: str, Prefix: str = "", Delimiter: str = ""
    ) -> Iterator[dict[str, Any]]:
        keys = sorted(
            key
            for (bucket, key) in self._client.objects
            if bucket == Bucket and key.startswith(Prefix)
        )
        contents: list[dict[str, Any]] = []
        common: list[str] = []
        for key in keys:
            rest = key[len(Prefix) :]
            if Delimiter and Delimiter in rest:
                child = Prefix + rest.split(Delimiter, 1)[0] + Delimiter
                if child not in common:
                    common.append(child)
            else:
                contents.append(
                    {"Key": key, "Size": len(self._client.objects[(Bucket, key)])}
                )

        emitted = False
        for start in range(0, max(len(contents), len(common)), _PAGE_SIZE):
            page: dict[str, Any] = {}
            chunk = contents[start : start + _PAGE_SIZE]
            prefix_chunk = common[start : start + _PAGE_SIZE]
            if chunk:
                page["Contents"] = chunk
            if prefix_chunk:
                page["CommonPrefixes"] = [{"Prefix": p} for p in prefix_chunk]
            if page:
                emitted = True
                yield page
        if not emitted:
            yield {}  # S3 returns an empty page, not zero pages
