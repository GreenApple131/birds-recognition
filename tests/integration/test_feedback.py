"""P7-T8: verdicts on detections."""

import csv
import io
import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select

from birdsound_api.services import Services
from birdsound_db.models import Feedback
from birdsound_ml.data.export_feedback import COLUMNS, write_csv
from birdsound_worker.analysis import run_analysis
from birdsound_worker.runtime import Runtime

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("dummy_model")]


@pytest.fixture
def detections(
    client: TestClient, worker: Runtime, analysis_id: uuid.UUID
) -> list[dict[str, object]]:
    """Detections of a finished analysis, each with the code of its species."""
    run_analysis(worker, analysis_id, "task")
    species = client.get(f"/api/v1/analyses/{analysis_id}").json()["result"]["species"]
    return [d | {"species": s["code"]} for s in species for d in s["detections"]]


def _count(services: Services, analysis_id: uuid.UUID) -> int:
    with services.sessions() as db:
        query = select(func.count()).where(Feedback.analysis_id == analysis_id)
        return db.scalars(query).one()


def test_second_verdict_replaces_the_first(
    client: TestClient,
    services: Services,
    analysis_id: uuid.UUID,
    detections: list[dict[str, object]],
) -> None:
    path = f"/api/v1/analyses/{analysis_id}/feedback"
    detection = detections[0]["id"]
    first = client.post(path, json={"detection_id": detection, "verdict": "correct"})
    assert first.status_code == 201
    other = {"detection_id": detection, "verdict": "other_species", "species_code": "pica_pica"}
    second = client.post(path, json=other)
    assert second.json()["id"] == first.json()["id"]
    assert _count(services, analysis_id) == 1
    for _ in range(2):  # about the whole analysis: also one per person
        missed = client.post(path, json={"verdict": "other_species", "species_code": "unknown"})
        assert missed.status_code == 201
    assert _count(services, analysis_id) == 2

    client.cookies.clear()  # another person has an opinion of their own
    client.post(path, json={"detection_id": detection, "verdict": "incorrect"})
    assert _count(services, analysis_id) == 3


def test_refused_feedback(
    client: TestClient, analysis_id: uuid.UUID, detections: list[dict[str, object]]
) -> None:
    path = f"/api/v1/analyses/{analysis_id}/feedback"
    detection = detections[0]["id"]
    for body, code in (
        ({"detection_id": 10**9, "verdict": "correct"}, "unknown_detection"),
        ({"verdict": "other_species", "species_code": "dodo"}, "unknown_species"),
        ({"verdict": "other_species"}, "unknown_species"),
        (
            {"detection_id": detection, "verdict": "correct", "species_code": "pica_pica"},
            "unknown_species",
        ),
        ({"verdict": "maybe"}, "validation_error"),
        ({"verdict": "correct", "comment": "x" * 501}, "validation_error"),
    ):
        answer = client.post(path, json=body)
        assert (answer.status_code, answer.json()["code"]) == (422, code), body
    missing = client.post(f"/api/v1/analyses/{uuid.uuid4()}/feedback", json={"verdict": "correct"})
    assert missing.status_code == 404


def test_buttons_remember_the_answer(
    client: TestClient, analysis_id: uuid.UUID, detections: list[dict[str, object]]
) -> None:
    client.cookies.clear()
    page = f"/analyses/{analysis_id}"
    form = {"detection_id": str(detections[0]["id"]), "verdict": "correct"}
    answer = client.post(f"{page}/feedback", data=form, headers={"HX-Request": "true"})
    assert answer.status_code == 200
    assert answer.text.count('aria-pressed="true"') == 1
    assert "Дякуємо" in answer.text
    assert client.cookies  # a new visitor gets a session: this is how the answer is found again
    html = client.get(page, headers={"Accept": "text/html"}).text
    assert html.count('aria-pressed="true"') == 1
    client.cookies.clear()
    assert 'aria-pressed="true"' not in client.get(page, headers={"Accept": "text/html"}).text


def test_export(
    client: TestClient,
    services: Services,
    analysis_id: uuid.UUID,
    detections: list[dict[str, object]],
) -> None:
    """DoD of P7-T8."""
    path = f"/api/v1/analyses/{analysis_id}/feedback"
    first, second = detections[0], detections[1]
    client.post(path, json={"detection_id": first["id"], "verdict": "correct"})
    client.post(
        path, json={"detection_id": second["id"], "verdict": "incorrect", "comment": "=1+1"}
    )
    client.post(path, json={"verdict": "other_species", "species_code": "pica_pica"})

    target = io.StringIO()
    with services.sessions() as db:
        write_csv(db, target)
    target.seek(0)
    rows = [r for r in csv.DictReader(target) if r["analysis_id"] == str(analysis_id)]
    assert tuple(rows[0]) == COLUMNS
    assert [r["verdict"] for r in rows] == ["correct", "incorrect", "other_species"]
    assert rows[0]["species_code"] == rows[0]["detected_species"] == first["species"]
    assert float(rows[0]["start_s"]) == first["start_s"]
    assert rows[1]["species_code"] == ""
    assert rows[1]["comment"] == "'=1+1"
    assert (rows[2]["detection_id"], rows[2]["species_code"]) == ("", "pica_pica")
    assert rows[0]["scores_key"] == f"analyses/{analysis_id}/scores.npz"
    assert rows[0]["model_version"]
    assert {r["is_anonymous"] for r in rows} == {"True"}
