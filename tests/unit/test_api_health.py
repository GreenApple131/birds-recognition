"""P0-T3: the liveness endpoint used by the compose healthcheck."""

from pathlib import Path

from fastapi.testclient import TestClient

from birdsound_api.main import create_app
from birdsound_api.settings import ApiSettings
from birdsound_common.settings import load_settings


def test_health_returns_ok(env_example: Path) -> None:
    app = create_app(load_settings(ApiSettings, _env_file=env_example))

    response = TestClient(app).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
