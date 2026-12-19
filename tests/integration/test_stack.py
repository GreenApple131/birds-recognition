"""P0-T3: the compose stack is up and wired together. Run with `make up && make test-integration`.

Connection defaults mirror the dev defaults in infra/compose/compose.yml
(P0-T4 replaces them with settings read from .env).
"""

import os
from typing import TYPE_CHECKING

import boto3
import httpx2
import pytest
from botocore.config import Config
from sqlalchemy import create_engine, text

if TYPE_CHECKING:
    from types_boto3_s3 import S3Client  # dev-only stubs, not needed at runtime

pytestmark = pytest.mark.integration

API_URL = os.environ.get("API_URL", "http://localhost:8000")
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql+psycopg://birdsound:birdsound@localhost:5433/birdsound"
)
S3_ENDPOINT = os.environ.get("S3_PUBLIC_ENDPOINT", "http://localhost:9000")


@pytest.fixture(scope="module")
def s3() -> "S3Client":
    return boto3.client(
        "s3",
        endpoint_url=S3_ENDPOINT,
        aws_access_key_id=os.environ.get("S3_ACCESS_KEY", "birdsound"),
        aws_secret_access_key=os.environ.get("S3_SECRET_KEY", "birdsound-dev-secret"),
        region_name="us-east-1",
        config=Config(s3={"addressing_style": "path"}),
    )


def test_api_health() -> None:
    response = httpx2.get(f"{API_URL}/health", timeout=5)

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_postgres_has_app_and_mlflow_databases() -> None:
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        databases = set(conn.scalars(text("SELECT datname FROM pg_database")))
    engine.dispose()

    assert {"birdsound", "mlflow"} <= databases


def test_buckets_created(s3: "S3Client") -> None:
    buckets = {b["Name"] for b in s3.list_buckets()["Buckets"]}

    assert {"birdsound-media", "birdsound-models", "birdsound-mlflow"} <= buckets


def test_models_bucket_is_versioned(s3: "S3Client") -> None:
    assert s3.get_bucket_versioning(Bucket="birdsound-models").get("Status") == "Enabled"
