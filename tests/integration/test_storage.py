"""P6-T2: the storage adapter against the local RustFS."""

import time
import uuid
from collections.abc import Iterator
from pathlib import Path

import httpx2
import pytest

from birdsound_common.settings import S3Settings, load_settings
from birdsound_common.storage import ObjectNotFoundError, ObjectStorage, StorageError

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def storage() -> ObjectStorage:
    settings = load_settings(S3Settings)
    assert settings.s3_endpoint is not None, "integration tests talk to the local RustFS"
    return ObjectStorage(settings, settings.s3_bucket_media)


@pytest.fixture
def folder(storage: ObjectStorage) -> Iterator[str]:
    folder = f"test/{uuid.uuid4()}/"
    yield folder
    storage.delete_prefix(folder)


def test_bytes_and_files_survive_the_round_trip(
    storage: ObjectStorage, folder: str, tmp_path: Path
) -> None:
    source, copy = tmp_path / "source.bin", tmp_path / "copy.bin"
    source.write_bytes(bytes(range(256)) * 40_000)  # 10 MB: boto3 sends it in parts
    storage.put(folder + "small", b"tit")
    storage.put_file(folder + "big", source)
    storage.get_file(folder + "big", copy)

    assert storage.get(folder + "small") == b"tit"
    assert copy.read_bytes() == source.read_bytes()


def test_missing_object(storage: ObjectStorage, folder: str, tmp_path: Path) -> None:
    with pytest.raises(ObjectNotFoundError):
        storage.get(folder + "nothing")
    with pytest.raises(ObjectNotFoundError):
        storage.get_file(folder + "nothing", tmp_path / "nothing")


def test_newest_is_the_one_written_last(storage: ObjectStorage, folder: str) -> None:
    assert storage.newest(folder) is None
    storage.put(folder + "b", b"old")
    time.sleep(1.1)  # S3 keeps whole seconds
    storage.put(folder + "a", b"new")
    newest = storage.newest(folder)
    assert newest is not None
    assert newest.key == folder + "a"


def test_presigned_url_opens_from_the_host(storage: ObjectStorage, folder: str) -> None:
    storage.put(folder + "a.mp3", b"song", content_type="audio/mpeg")
    url = storage.presign_get(folder + "a.mp3")
    answer = httpx2.get(url, timeout=5)

    assert (answer.status_code, answer.content) == (200, b"song")
    assert answer.headers["content-type"] == "audio/mpeg"
    # the bucket is private, and the link is good for this one object only
    assert httpx2.get(url.split("?")[0], timeout=5).status_code == 403
    assert httpx2.get(url.replace("a.mp3?", "b.mp3?"), timeout=5).status_code == 403


def test_presigned_url_is_bound_to_its_host(storage: ObjectStorage, folder: str) -> None:
    storage.put(folder + "a.mp3", b"song")
    url = storage.presign_get(folder + "a.mp3")

    assert httpx2.get(url.replace("localhost", "127.0.0.1"), timeout=5).status_code == 403


def test_delete_prefix_leaves_the_neighbours(storage: ObjectStorage, folder: str) -> None:
    for name in ("1/a", "1/b", "10/a"):
        storage.put(folder + name, b"x")

    assert storage.delete_prefix(folder + "1/") == 2
    assert storage.delete_prefix(folder + "1/") == 0
    assert storage.get(folder + "10/a") == b"x"


def test_wrong_bucket_is_an_error(storage: ObjectStorage) -> None:
    with pytest.raises(StorageError, match="NoSuchBucket"):
        ObjectStorage(load_settings(S3Settings), f"none-{uuid.uuid4()}").get("a")
