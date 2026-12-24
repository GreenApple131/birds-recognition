"""P6-T2: the storage adapter, the part that needs no server (signing happens locally)."""

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from botocore.stub import Stubber

from birdsound_common.settings import S3Settings, load_settings
from birdsound_common.storage import ObjectStorage, StorageError


@pytest.fixture
def settings(env_example: Path) -> S3Settings:
    return load_settings(S3Settings, _env_file=env_example)


def _with(settings: S3Settings, **changes: object) -> S3Settings:
    return S3Settings.model_validate(settings.model_dump() | changes)


def test_presigned_url_points_at_the_public_endpoint(settings: S3Settings) -> None:
    inside_compose = _with(
        settings, s3_endpoint="http://s3:9000", s3_public_endpoint="https://media.example.org"
    )
    url = urlsplit(ObjectStorage(inside_compose, "media").presign_get("a/b.mp3", ttl_s=60))

    assert (url.scheme, url.netloc, url.path) == ("https", "media.example.org", "/media/a/b.mp3")
    query = parse_qs(url.query)
    assert query["X-Amz-Expires"] == ["60"]
    assert query["X-Amz-SignedHeaders"] == ["host"]  # why the host cannot be swapped afterwards


def test_presigned_url_without_public_endpoint_uses_the_main_one(settings: S3Settings) -> None:
    storage = ObjectStorage(_with(settings, s3_public_endpoint=None), "media")

    assert storage.presign_get("a.mp3").startswith("http://localhost:9000/media/a.mp3?")


def test_aws_needs_no_endpoint(settings: S3Settings) -> None:
    on_aws = _with(settings, s3_endpoint=None, s3_public_endpoint=None, s3_region="eu-central-1")
    url = urlsplit(ObjectStorage(on_aws, "media").presign_get("a.mp3"))

    assert (url.netloc, url.path) == ("media.s3.eu-central-1.amazonaws.com", "/a.mp3")


@pytest.mark.parametrize("prefix", ["", "/", "recordings/1"])
def test_delete_prefix_refuses_a_prefix_that_is_not_a_folder(
    settings: S3Settings, prefix: str
) -> None:
    """ "recordings/1" would also delete "recordings/10/...", and "" the whole bucket."""
    with pytest.raises(ValueError, match="folder"):
        ObjectStorage(settings, "media").delete_prefix(prefix)


def test_partial_deletion_is_an_error(settings: S3Settings) -> None:
    """S3 answers 200 to a batch delete even when some keys stayed."""
    storage = ObjectStorage(settings, "media")
    with Stubber(storage.client) as stub:
        stub.add_response("list_objects_v2", {"Contents": [{"Key": "r/1/a"}, {"Key": "r/1/b"}]})
        stub.add_response("delete_objects", {"Errors": [{"Key": "r/1/b", "Code": "InternalError"}]})
        with pytest.raises(StorageError, match="r/1/b"):
            storage.delete_prefix("r/1/")


def test_server_errors_become_storage_errors(settings: S3Settings) -> None:
    storage = ObjectStorage(settings, "media")
    with Stubber(storage.client) as stub:
        stub.add_client_error("get_object", "AccessDenied", http_status_code=403)
        with pytest.raises(StorageError, match="AccessDenied"):
            storage.get("a.mp3")
