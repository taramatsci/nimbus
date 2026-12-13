"""The large-tier uploader: always multipart, our own checksum, nothing left behind.

The fake store enforces S3's rules (parts of at least 5 MiB except the last,
parts completed in order) so the tests check the *mechanism*: a single PUT and
a multipart upload look the same on a small file and only diverge on real data.
"""

from __future__ import annotations

import hashlib
import importlib.util

import pytest

from nimbus.runs import large_tier as lt

MIB = 1024 ** 2


class FakeS3:
    def __init__(self, fail_at_part=None, lie_about_length=False):
        self.calls = []
        self.objects = {}
        self.uploads = {}
        self.fail_at_part = fail_at_part
        self.lie_about_length = lie_about_length

    def create_multipart_upload(self, **kw):
        self.calls.append(("create", kw["Key"]))
        upload_id = f"u{len(self.uploads)}"
        self.uploads[upload_id] = {}
        return {"UploadId": upload_id}

    def upload_part(self, **kw):
        number, body = kw["PartNumber"], kw["Body"]
        self.calls.append(("part", number, len(body)))
        if number == self.fail_at_part:
            raise ConnectionError("network dropped")
        self.uploads[kw["UploadId"]][number] = body
        return {"ETag": hashlib.md5(body).hexdigest()}

    def complete_multipart_upload(self, **kw):
        parts = kw["MultipartUpload"]["Parts"]
        self.calls.append(("complete", [p["PartNumber"] for p in parts]))
        stored = self.uploads.pop(kw["UploadId"])
        numbers = [p["PartNumber"] for p in parts]
        assert numbers == sorted(numbers) == list(range(1, len(numbers) + 1))
        for n in numbers[:-1]:  # S3's EntityTooSmall
            assert len(stored[n]) >= lt.MIN_PART_BYTES, "a non-final part under 5 MiB"
        self.objects[kw["Key"]] = b"".join(stored[n] for n in numbers)
        return {"ETag": "multipart-etag-not-a-content-hash"}

    def abort_multipart_upload(self, **kw):
        self.calls.append(("abort", kw["UploadId"]))
        self.uploads.pop(kw["UploadId"], None)
        return {}

    def head_object(self, **kw):
        length = len(self.objects[kw["Key"]])
        return {"ContentLength": length + (1 if self.lie_about_length else 0)}

    def delete_object(self, **kw):
        self.calls.append(("delete", kw["Key"]))
        self.objects.pop(kw["Key"], None)
        return {}


def _file(tmp_path, size, name="acquisition.nxs"):
    path = tmp_path / name
    path.write_bytes(bytes(range(256)) * (size // 256) + b"\x07" * (size % 256))
    return path


def test_a_large_file_goes_up_in_ordered_parts_and_is_hashed_on_the_way(tmp_path):
    path = _file(tmp_path, 12 * MIB + 123)
    s3 = FakeS3()
    result = lt.upload_multipart(s3, "nimbus", "s/r/acquisition.nxs", path, part_bytes=5 * MIB)
    parts = [c for c in s3.calls if c[0] == "part"]
    assert [p[2] for p in parts] == [5 * MIB, 5 * MIB, 2 * MIB + 123]
    assert s3.calls[0] == ("create", "s/r/acquisition.nxs")
    assert ("complete", [1, 2, 3]) in s3.calls
    assert s3.objects["s/r/acquisition.nxs"] == path.read_bytes()
    # Our own checksum, not the multipart ETag.
    assert result.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result.uri == "s3://nimbus/s/r/acquisition.nxs"
    assert result.parts == 3 and result.size_bytes == path.stat().st_size


def test_a_small_file_still_takes_the_multipart_path(tmp_path):
    path = _file(tmp_path, 1000)
    s3 = FakeS3()
    result = lt.upload_multipart(s3, "nimbus", "k", path)
    assert [c[0] for c in s3.calls] == ["create", "part", "complete"]
    assert result.parts == 1


def test_a_failed_part_aborts_the_upload_and_leaves_nothing(tmp_path):
    path = _file(tmp_path, 11 * MIB)
    s3 = FakeS3(fail_at_part=2)
    with pytest.raises(ConnectionError):
        lt.upload_multipart(s3, "nimbus", "k", path, part_bytes=5 * MIB)
    assert any(c[0] == "abort" for c in s3.calls)
    assert not any(c[0] == "complete" for c in s3.calls)
    assert s3.uploads == {} and s3.objects == {}


def test_an_object_of_the_wrong_length_is_deleted(tmp_path):
    path = _file(tmp_path, 6 * MIB)
    s3 = FakeS3(lie_about_length=True)
    with pytest.raises(OSError, match="was deleted"):
        lt.upload_multipart(s3, "nimbus", "k", path, part_bytes=5 * MIB)
    assert ("delete", "k") in s3.calls and s3.objects == {}


def test_the_part_size_grows_past_ten_thousand_parts_and_never_shrinks_below_5_mib():
    assert lt.part_size_for(100 * MIB) == lt.DEFAULT_PART_BYTES
    huge = 2 * 1024 ** 4  # 2 TiB
    grown = lt.part_size_for(huge)
    assert -(-huge // grown) <= lt.MAX_PARTS and grown % MIB == 0
    with pytest.raises(ValueError, match="at least"):
        lt.part_size_for(10 * MIB, part_bytes=MIB)


def test_no_large_tier_without_its_endpoint_and_bucket(monkeypatch):
    monkeypatch.delenv(lt.ENDPOINT_ENV_VAR, raising=False)
    monkeypatch.delenv(lt.BUCKET_ENV_VAR, raising=False)
    assert lt.LargeTier.from_env() is None


@pytest.mark.skipif(importlib.util.find_spec("boto3") is not None, reason="boto3 installed")
def test_a_configured_tier_without_boto3_says_how_to_install_it(monkeypatch):
    monkeypatch.setenv(lt.ENDPOINT_ENV_VAR, "https://minio.invalid")
    monkeypatch.setenv(lt.BUCKET_ENV_VAR, "nimbus")
    with pytest.raises(ImportError, match=r"nimbus\[largetier\]"):
        lt.LargeTier.from_env()


# --- through the deposit -------------------------------------------------------------


def _big_run(tmp_path, monkeypatch):
    from nimbus.catalog.config import HOST_ENV_VAR
    from nimbus.runs import storage

    sys_path = __import__("sys").path
    sys_path.insert(0, str(__import__("pathlib").Path(__file__).parent))
    from test_storage import _deposit_fixture

    monkeypatch.delenv(HOST_ENV_VAR, raising=False)
    directory = _deposit_fixture(tmp_path)
    size = (directory / storage.ARCHIVE_NAME).stat().st_size
    from nimbus.catalog import config as catalog_config

    monkeypatch.setattr(catalog_config, "DEFAULT_UPLOAD_MAX_BYTES", size)
    return storage, directory


def test_an_archive_over_the_limit_goes_to_the_large_tier_with_its_checksum(tmp_path, monkeypatch):
    from nimbus.catalog import MemoryCatalog

    storage, directory = _big_run(tmp_path, monkeypatch)
    s3 = FakeS3()
    catalog = MemoryCatalog()
    outcome = storage.deposit_run(directory, sample_id="fkf-test-20260808-01", run_id="r1",
                                  backend=catalog, large_tier=lt.LargeTier(s3, "nimbus"))
    archive = directory / storage.ARCHIVE_NAME
    (attached,) = [a for a in catalog.attachments if a["external"]]
    assert attached["path"] == "s3://nimbus/fkf-test-20260808-01/r1/acquisition.nxs"
    assert attached["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert attached["size_bytes"] == archive.stat().st_size
    assert s3.objects["fkf-test-20260808-01/r1/acquisition.nxs"] == archive.read_bytes()
    assert outcome["archive"] == "external" and "uploaded to the large tier" in outcome["archive_note"]


def test_a_failed_large_tier_upload_falls_back_to_the_local_reference(tmp_path, monkeypatch):
    from nimbus.catalog import MemoryCatalog

    storage, directory = _big_run(tmp_path, monkeypatch)
    catalog = MemoryCatalog()
    with pytest.warns(RuntimeWarning, match="large-tier upload failed"):
        outcome = storage.deposit_run(
            directory, sample_id="fkf-test-20260808-01", run_id="r1", backend=catalog,
            large_tier=lt.LargeTier(FakeS3(fail_at_part=1), "nimbus"))
    assert outcome["error"] is None  # the deposit, and the run, still succeed
    (attached,) = [a for a in catalog.attachments if a["external"]]
    assert attached["path"] == str((directory / storage.ARCHIVE_NAME).resolve())
