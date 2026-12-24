"""Object storage through the S3 API: RustFS locally, AWS S3 in production (ADR-0011).

Two clients, because the same storage has two addresses. The services reach it as
``http://s3:9000`` inside the compose network; a browser can only open the public address.
A presigned URL is bound to its host (the host is part of what gets signed), so replacing
the address in a finished URL breaks the signature: such URLs are signed by a client that
has had the public address from the start. Signing is pure arithmetic, no request is made.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from birdsound_common.settings import S3Settings

if TYPE_CHECKING:
    from pydantic import HttpUrl
    from types_boto3_s3 import S3Client  # dev-only stubs, not needed at runtime

PRESIGN_TTL_S = 15 * 60  # docs/06-data-model.md
DEFAULT_CONTENT_TYPE = "application/octet-stream"


class StorageError(Exception):
    """The storage refused or did not answer; usually worth a retry."""


class ObjectNotFoundError(StorageError):
    """There is no object with this key; a retry will not help."""


@dataclass(frozen=True)
class StoredObject:
    key: str
    modified: datetime


def s3_client(settings: S3Settings, endpoint: "HttpUrl | None") -> "S3Client":
    """``endpoint=None`` = AWS itself, with the credentials of the instance role."""
    secret = settings.s3_secret_key
    return boto3.client(
        "s3",
        endpoint_url=None if endpoint is None else str(endpoint),
        region_name=settings.s3_region,
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=None if secret is None else secret.get_secret_value(),
        config=Config(
            signature_version="s3v4",
            # RustFS serves http://host/bucket/key; AWS wants http://bucket.host/key
            s3={"addressing_style": "virtual" if endpoint is None else "path"},
            connect_timeout=5,
            read_timeout=30,
            retries={"mode": "standard", "total_max_attempts": 3},
        ),
    )


@contextmanager
def _translated(action: str) -> Iterator[None]:
    """boto3 exceptions stay inside this module: callers only know StorageError."""
    try:
        yield
    except ClientError as error:
        code = error.response.get("Error", {}).get("Code", "unknown")
        kind = ObjectNotFoundError if code in ("NoSuchKey", "404") else StorageError
        raise kind(f"{action}: {code}") from error
    # upload_file/download_file wrap a failed request in Boto3Error; OSError is a local file
    except (BotoCoreError, boto3.exceptions.Boto3Error) as error:
        raise StorageError(f"{action}: {error}") from error


class ObjectStorage:
    """One bucket. Safe to share between threads, like the boto3 client it wraps."""

    def __init__(self, settings: S3Settings, bucket: str) -> None:
        self.bucket = bucket
        self.client = s3_client(settings, settings.s3_endpoint)
        public = settings.s3_public_endpoint
        self._signer = self.client if public is None else s3_client(settings, public)

    def put(self, key: str, data: bytes, *, content_type: str = DEFAULT_CONTENT_TYPE) -> None:
        with _translated(f"put {key}"):
            self.client.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)

    def put_file(self, key: str, path: Path, *, content_type: str = DEFAULT_CONTENT_TYPE) -> None:
        """Upload from disk, in parts when the file is big: it never has to fit in memory."""
        with _translated(f"put {key}"):
            self.client.upload_file(
                str(path), self.bucket, key, ExtraArgs={"ContentType": content_type}
            )

    def get(self, key: str) -> bytes:
        with _translated(f"get {key}"):
            return self.client.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def get_file(self, key: str, path: Path) -> None:
        with _translated(f"get {key}"):
            self.client.download_file(self.bucket, key, str(path))

    def check(self) -> None:
        """Raises ``StorageError`` unless the bucket exists and answers."""
        with _translated(f"check bucket {self.bucket}"):
            self.client.head_bucket(Bucket=self.bucket)

    def presign_get(self, key: str, *, ttl_s: int = PRESIGN_TTL_S) -> str:
        """A link that lets anyone who has it read this one object until it expires."""
        return self._signer.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=ttl_s
        )

    def newest(self, prefix: str) -> StoredObject | None:
        """The object written last among those whose key starts with ``prefix``."""
        with _translated(f"list {prefix}"):
            pages = self.client.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=prefix
            )
            found = [
                StoredObject(item["Key"], item["LastModified"])
                for page in pages
                for item in page.get("Contents", [])
            ]
        return max(found, key=lambda one: (one.modified, one.key), default=None)

    def delete_prefix(self, prefix: str) -> int:
        """Delete everything in the "folder" ``prefix``; returns how many objects there were.

        The trailing slash is required: S3 compares plain strings, so "recordings/1" also
        matches "recordings/10/...", and an empty prefix matches the whole bucket.
        """
        if not prefix.endswith("/") or prefix.startswith("/"):
            raise ValueError(f"not a folder: {prefix!r}, expected 'folder/'")
        deleted = 0
        with _translated(f"delete {prefix}"):
            # a page holds at most 1000 keys, exactly what one delete request accepts
            for page in self.client.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=prefix
            ):
                keys = [item["Key"] for item in page.get("Contents", [])]
                if not keys:
                    continue
                answer = self.client.delete_objects(
                    Bucket=self.bucket,
                    Delete={"Objects": [{"Key": key} for key in keys], "Quiet": True},
                )
                # the request itself succeeds even when some of the keys were not deleted
                if failed := answer.get("Errors"):
                    names = ", ".join(f"{e.get('Key')} ({e.get('Code')})" for e in failed)
                    raise StorageError(f"delete {prefix}: not deleted: {names}")
                deleted += len(keys)
        return deleted
