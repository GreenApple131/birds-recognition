"""P0-T3: the liveness endpoint used by the compose healthcheck."""

from fastapi.testclient import TestClient

from birdsound_api.main import create_app


def test_health_returns_ok() -> None:
    response = TestClient(create_app()).get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
