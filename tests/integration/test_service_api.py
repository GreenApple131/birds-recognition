"""P6-T8: readiness and metrics."""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from birdsound_api.services import Services
from birdsound_common.storage import ObjectStorage, StorageError
from birdsound_db.models import ModelVersion

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("dummy_model")]


def test_ready(client: TestClient) -> None:
    answer = client.get("/ready")

    assert answer.status_code == 200
    checks = dict.fromkeys(("postgres", "redis", "storage", "model"), True)
    assert answer.json() == {"status": "ready", "checks": checks}


def test_not_ready_names_the_missing_part(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(_: ObjectStorage) -> None:
        raise StorageError("connection refused")

    monkeypatch.setattr(ObjectStorage, "check", broken)
    answer = client.get("/ready")

    assert answer.status_code == 503
    assert [name for name, fine in answer.json()["checks"].items() if not fine] == ["storage"]
    assert client.get("/health").status_code == 200
    # for the alert: Prometheus reads this and not the answer above
    metrics = client.get("/metrics").text
    assert 'birdsound_dependency_up{dependency="storage"} 0.0' in metrics
    assert 'birdsound_dependency_up{dependency="postgres"} 1.0' in metrics


def test_not_ready_without_a_model(
    client: TestClient, services: Services, dummy_model: ModelVersion
) -> None:
    def set_default(value: bool) -> None:
        with services.sessions.begin() as db:
            db.execute(update(ModelVersion).values(is_default=value))

    set_default(False)
    try:
        assert client.get("/ready").json()["checks"]["model"] is False
    finally:
        set_default(True)


def test_metrics_count_routes_not_paths(client: TestClient) -> None:
    client.get("/api/v1/recordings/42")
    client.get("/wp-admin.php")
    client.post("/api/v1/recordings")
    text = client.get("/metrics").text

    path = "/api/v1/recordings"
    assert f'route="{path}/{{recording_id}}",status="422"' in text
    assert "wp-admin" not in text
    assert 'route="unmatched",status="404"' in text
    assert 'birdsound_uploads_rejected_total{code="bad_request"}' in text
