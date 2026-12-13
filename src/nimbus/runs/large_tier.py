"""The large tier: archives too big for the catalog go to S3-compatible storage (MinIO).

The settled design (2026-08-28): acquire into a local store, package one
``.nxs``, upload that ONE object, and let the catalog record hold its URI,
size and checksum. Write-through during acquisition was rejected: it puts the
network in the acquisition path. So this runs at deposit time, after the run
is archived, and a failure here never costs the acquisition.

Three rules, from the notes:

- **Always multipart.** S3 caps a single PUT at 5 GB (``EntityTooLarge``), and
  a single PUT and a multipart upload behave identically on a small test file
  -- they only diverge on real data. So every upload, of any size, goes
  through the one multipart path, and the tests assert that mechanism.
- **Our own SHA-256.** A multipart ETag is a hash of part hashes, not of the
  content, so it cannot verify the file. The SHA-256 is computed while the
  parts are read -- one pass over a multi-GB file -- and goes into the record.
- **No orphaned parts, no wrong object.** Any failure aborts the multipart
  upload; an object whose length does not match the file is deleted.

The client is anything with boto3's S3 method names (``create_multipart_upload``,
``upload_part``, ``complete_multipart_upload``, ``abort_multipart_upload``,
``head_object``); a real ``boto3`` client fits, and is imported only by
:func:`LargeTier.from_env` (``pip install nimbus[largetier]``).
"""

from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

ENDPOINT_ENV_VAR = "NIMBUS_LARGE_TIER_ENDPOINT"
BUCKET_ENV_VAR = "NIMBUS_LARGE_TIER_BUCKET"
#: Credentials come from the environment only, never configuration or source.
ACCESS_KEY_ENV_VAR = "NIMBUS_LARGE_TIER_ACCESS_KEY"
SECRET_KEY_ENV_VAR = "NIMBUS_LARGE_TIER_SECRET_KEY"

#: S3's limits: parts of at least 5 MiB (except the last), at most 10,000 parts.
MIN_PART_BYTES = 5 * 1024 ** 2
MAX_PARTS = 10_000
DEFAULT_PART_BYTES = 64 * 1024 ** 2


class ObjectStore(Protocol):
    def create_multipart_upload(self, **kwargs: Any) -> dict[str, Any]: ...

    def upload_part(self, **kwargs: Any) -> dict[str, Any]: ...

    def complete_multipart_upload(self, **kwargs: Any) -> dict[str, Any]: ...

    def abort_multipart_upload(self, **kwargs: Any) -> dict[str, Any]: ...

    def head_object(self, **kwargs: Any) -> dict[str, Any]: ...

    def delete_object(self, **kwargs: Any) -> dict[str, Any]: ...


@dataclass(frozen=True)
class UploadResult:
    uri: str
    bucket: str
    key: str
    size_bytes: int
    sha256: str
    parts: int
    part_bytes: int


@dataclass
class LargeTier:
    """A configured large tier: the client and the bucket it writes to."""

    client: ObjectStore
    bucket: str

    @classmethod
    def from_env(cls) -> LargeTier | None:
        """From the environment, or None when no large tier is configured."""
        endpoint = os.environ.get(ENDPOINT_ENV_VAR)
        bucket = os.environ.get(BUCKET_ENV_VAR)
        if not endpoint or not bucket:
            return None
        try:
            import boto3
        except ImportError as exc:
            raise ImportError(
                f"{ENDPOINT_ENV_VAR} is set but boto3 is not installed: "
                "pip install 'nimbus[largetier]'"
            ) from exc
        client = boto3.client(
            "s3", endpoint_url=endpoint,
            aws_access_key_id=os.environ.get(ACCESS_KEY_ENV_VAR),
            aws_secret_access_key=os.environ.get(SECRET_KEY_ENV_VAR),
        )
        return cls(client=client, bucket=bucket)

    def upload(self, path: str | Path, key: str, *,
               part_bytes: int = DEFAULT_PART_BYTES) -> UploadResult:
        return upload_multipart(self.client, self.bucket, key, path, part_bytes=part_bytes)


def object_key(sample_id: str, run_id: str, filename: str) -> str:
    """Where a run's file lives in the bucket: one prefix per sample, per run."""
    return f"{sample_id}/{run_id}/{filename}"


def part_size_for(size_bytes: int, part_bytes: int = DEFAULT_PART_BYTES) -> int:
    """The requested part size, grown in MiB steps if it would need >10,000 parts."""
    if part_bytes < MIN_PART_BYTES:
        raise ValueError(f"parts must be at least {MIN_PART_BYTES} bytes (S3's minimum)")
    if math.ceil(size_bytes / part_bytes) > MAX_PARTS:
        mib = 1024 ** 2
        part_bytes = math.ceil(size_bytes / MAX_PARTS / mib) * mib
    return part_bytes


def upload_multipart(client: ObjectStore, bucket: str, key: str, path: str | Path, *,
                     part_bytes: int = DEFAULT_PART_BYTES) -> UploadResult:
    """Upload one file as a multipart upload, hashing it on the way.

    The object's length is checked against the file after completion; any
    failure aborts the upload so no parts are left behind, and re-raises.
    """
    path = Path(path)
    size = path.stat().st_size
    part_bytes = part_size_for(size, part_bytes)
    started = client.create_multipart_upload(Bucket=bucket, Key=key,
                                             ContentType="application/x-hdf5")
    upload_id = started["UploadId"]
    digest = hashlib.sha256()
    parts: list[dict[str, Any]] = []
    try:
        with path.open("rb") as handle:
            number = 1
            while True:
                chunk = handle.read(part_bytes)
                if not chunk and parts:
                    break
                digest.update(chunk)
                reply = client.upload_part(Bucket=bucket, Key=key, PartNumber=number,
                                           UploadId=upload_id, Body=chunk)
                parts.append({"PartNumber": number, "ETag": reply["ETag"]})
                number += 1
                if len(chunk) < part_bytes:
                    break
        client.complete_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id,
                                         MultipartUpload={"Parts": parts})
        stored = int(client.head_object(Bucket=bucket, Key=key)["ContentLength"])
        if stored != size:
            # Completed, so abort no longer removes it: delete the wrong object
            # rather than leave something that looks like the archive.
            client.delete_object(Bucket=bucket, Key=key)
            raise OSError(f"s3://{bucket}/{key} held {stored} bytes; the file has {size}. "
                          "The object was deleted.")
    except BaseException:
        try:
            client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload_id)
        except Exception:  # noqa: BLE001 - the original failure is the one to report
            pass
        raise
    return UploadResult(uri=f"s3://{bucket}/{key}", bucket=bucket, key=key, size_bytes=size,
                        sha256=digest.hexdigest(), parts=len(parts), part_bytes=part_bytes)
