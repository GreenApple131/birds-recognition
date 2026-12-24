"""Fixtures for tests against the compose stack (`make up`), addresses from .env."""

import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from alembic import command
from fastapi.testclient import TestClient
from sqlalchemy import URL, create_engine, select, text

from birdsound_api.analyses import TaskQueue
from birdsound_api.main import create_app
from birdsound_api.services import Services
from birdsound_api.settings import ApiSettings
from birdsound_common.settings import PostgresSettings, load_settings
from birdsound_common.storage import ObjectStorage
from birdsound_db.connection import database_url
from birdsound_db.migrate import alembic_config
from birdsound_db.models import Analysis, ModelVersion, Recording
from birdsound_ml.data.species import load_species
from birdsound_ml.export.dummy import export_dummy
from birdsound_ml.export.register import register
from birdsound_worker.runtime import Runtime
from birdsound_worker.settings import WorkerSettings

TEST_REDIS_DB = 15  # the application uses 0


@pytest.fixture(scope="module")
def empty_database() -> Iterator[URL]:
    """A throw-away database next to the application's own; tests never touch the latter."""
    main = database_url(load_settings(PostgresSettings))
    name = f"test_{uuid.uuid4().hex[:8]}"
    # CREATE DATABASE cannot run inside a transaction
    admin = create_engine(main, isolation_level="AUTOCOMMIT")
    with admin.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{name}"'))
    yield main.set(database=name)
    with admin.connect() as connection:
        connection.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
    admin.dispose()


@pytest.fixture(scope="module")
def api_settings(empty_database: URL) -> ApiSettings:
    """The application in its own database and Redis namespace, with small limits."""
    command.upgrade(alembic_config(empty_database), "head")
    base = load_settings(ApiSettings, cookie_secure=False)
    return ApiSettings.model_validate(
        base.model_dump()
        | {
            "postgres_db": empty_database.database,
            "redis_url": str(base.redis_url).rsplit("/", 1)[0] + f"/{TEST_REDIS_DB}",
            "max_upload_bytes": 2 * 1024 * 1024,
            "cookie_secure": False,  # the test client speaks plain HTTP
            # the models bucket is versioned: deleted test models would stay there forever
            "s3_bucket_models": base.s3_bucket_media,
        }
    )


@pytest.fixture(scope="module")
def app_client(api_settings: ApiSettings) -> Iterator[TestClient]:
    with TestClient(create_app(api_settings)) as client:
        yield client
        services = _services(client)
        with services.sessions() as db:
            for recording_id in db.scalars(select(Recording.id)):
                services.media.delete_prefix(f"recordings/{recording_id}/")
            for analysis_id in db.scalars(select(Analysis.id)):
                services.media.delete_prefix(f"analyses/{analysis_id}/")
        services.redis.flushdb()


def _services(client: TestClient) -> Services:
    services = client.app.state.services  # type: ignore[attr-defined]
    assert isinstance(services, Services)
    return services


@pytest.fixture
def services(app_client: TestClient) -> Services:
    return _services(app_client)


@pytest.fixture
def client(app_client: TestClient, services: Services) -> TestClient:
    """Limits, stored answers, queue and cookies start from zero in every test."""
    services.redis.flushdb()
    app_client.cookies.clear()
    return app_client


@pytest.fixture(scope="module")
def dummy_model(
    app_client: TestClient, tmp_path_factory: pytest.TempPathFactory
) -> Iterator[ModelVersion]:
    """Random weights and a threshold of zero: every sound is every bird."""
    services = _services(app_client)
    settings = services.settings
    package: Path = tmp_path_factory.mktemp("package")
    version = f"dummy{uuid.uuid4().hex[:8]}-0.0.1"
    export_dummy(package, [s.code for s in load_species()], version=version, threshold=0.0)
    storage = ObjectStorage(settings, settings.s3_bucket_models)
    with services.sessions.begin() as db:
        model = register(package, db, storage, default=True)
    yield model
    storage.delete_prefix(f"models/{version}/")


@pytest.fixture(scope="module")
def worker(app_client: TestClient, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Runtime]:
    settings = app_client.app.state.services.settings  # type: ignore[attr-defined]
    cache = tmp_path_factory.mktemp("models")
    runtime = Runtime.connect(
        WorkerSettings.model_validate(settings.model_dump() | {"model_cache_dir": cache})
    )
    yield runtime
    runtime.close()


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[uuid.UUID]:
    """Published tasks. The queue of the running compose worker must not see them."""
    sent: list[uuid.UUID] = []
    monkeypatch.setattr(TaskQueue, "send_analysis", lambda _, analysis_id: sent.append(analysis_id))
    return sent


@pytest.fixture
def analysis_id(
    client: TestClient, sent: list[uuid.UUID], make_audio: Callable[..., Path]
) -> uuid.UUID:
    """A recording of 12 s, just uploaded and queued."""
    path = make_audio("tit.mp3", freq=4000, seconds=12.0)
    body = client.post("/api/v1/recordings", files={"file": ("tit.mp3", path.read_bytes())}).json()
    assert sent == [uuid.UUID(body["analysis_id"])]
    return sent[0]
