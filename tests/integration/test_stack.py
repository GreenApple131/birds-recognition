"""P0-T3: the compose stack is up and wired together. Run with `make up && make test-integration`.

Connections come from .env in the repository root (host addresses: localhost:5433, ...),
the same file compose was started with.
"""

import os
from typing import TYPE_CHECKING

import boto3
import httpx2
import pytest
from botocore.config import Config
from sqlalchemy import create_engine, text

from birdsound_common.settings import PostgresSettings, S3Settings, load_settings
from birdsound_db.connection import database_url

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client  # dev-only stubs, not needed at runtime

pytestmark = pytest.mark.integration

API_URL = os.environ.get(
    "API_URL", "http://localhost:8000"
)  # test-only knob, not a service setting


class StackSettings(PostgresSettings, S3Settings):
    s3_bucket_mlflow: str


@pytest.fixture(scope="module")
def settings() -> StackSettings:
    return load_settings(StackSettings)


@pytest.fixture(scope="module")
def s3(settings: StackSettings) -> "S3Client":
    assert settings.s3_endpoint is not None, "integration tests talk to the local RustFS"
    assert settings.s3_secret_key is not None
    return boto3.client(
        "s3",
        endpoint_url=str(settings.s3_endpoint),
        aws_access_key_id=settings.s3_access_key,
        aws_secret_access_key=settings.s3_secret_key.get_secret_value(),
        region_name=settings.s3_region,
        config=Config(s3={"addressing_style": "path"}),
    )


def test_api_health() -> None:
    response = httpx2.get(f"{API_URL}/health", timeout=5)

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_postgres_has_app_and_mlflow_databases(settings: StackSettings) -> None:
    engine = create_engine(database_url(settings))
    with engine.connect() as conn:
        databases = set(conn.scalars(text("SELECT datname FROM pg_database")))
    engine.dispose()

    assert {settings.postgres_db, "mlflow"} <= databases


def test_buckets_created(s3: "S3Client", settings: StackSettings) -> None:
    buckets = {b["Name"] for b in s3.list_buckets()["Buckets"]}
    expected = {settings.s3_bucket_media, settings.s3_bucket_models, settings.s3_bucket_mlflow}

    assert expected <= buckets


def test_models_bucket_is_versioned(s3: "S3Client", settings: StackSettings) -> None:
    versioning = s3.get_bucket_versioning(Bucket=settings.s3_bucket_models)

    assert versioning.get("Status") == "Enabled"
