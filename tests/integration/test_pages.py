"""P7: pages as a browser gets them, without the JavaScript."""

import json
import re
import uuid
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import update

from birdsound_api.services import Services
from birdsound_db.models import Analysis, AnalysisStatus, Recording, Species
from birdsound_ml.data.publish_examples import publish
from birdsound_ml.data.species import load_species
from birdsound_worker.analysis import run_analysis
from birdsound_worker.runtime import Runtime

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("dummy_model")]

BROWSER = {"Accept": "text/html,application/xhtml+xml"}
HTMX = {"HX-Request": "true"}
UPLOADS = "/api/v1/recordings"


def _set(services: Services, analysis_id: uuid.UUID, **values: object) -> None:
    with services.sessions.begin() as db:
        db.execute(update(Analysis).where(Analysis.id == analysis_id).values(**values))


def test_front_page_and_everything_it_loads(client: TestClient) -> None:
    page = client.get("/", headers=BROWSER)
    assert page.status_code == 200
    assert 'data-max-bytes="2097152"' in page.text  # the limit of this server, not of the docs
    for species in load_species():
        assert f"/species/{species.code}" in page.text
    for address in re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text):
        assert client.get(address).status_code == 200, address


def test_policy_lets_in_only_our_scripts_and_the_storage(
    client: TestClient, services: Services
) -> None:
    policy = client.get("/", headers=BROWSER).headers["content-security-policy"]
    storage = str(services.settings.s3_public_endpoint).rstrip("/")
    assert f"media-src 'self' blob: {storage}" in policy
    scripts = re.search(r"(script-src|default-src) ([^;]+)", policy)
    assert scripts is not None
    assert scripts[2] == "'self'"


def test_upload_from_the_page_leads_to_the_analysis(
    client: TestClient, sent: list[uuid.UUID], make_audio: Callable[..., Path]
) -> None:
    files = {"file": ("a.wav", make_audio("a.wav").read_bytes())}
    answer = client.post(UPLOADS, files=files, headers=HTMX)
    assert answer.status_code == 201
    assert answer.headers["hx-redirect"] == f"/analyses/{sent[0]}"


def test_refused_uploads_are_explained_in_ukrainian(
    client: TestClient, make_audio: Callable[..., Path]
) -> None:
    """DoD of P7-T1."""
    long = make_audio("long.mp3", seconds=660.0, sample_rate=8000, extra=["-b:a", "8k"])
    cases = {
        413: (b"\0" * (3 * 1024 * 1024), "Файл завеликий: можна до 2 МБ"),
        415: (b"hello", "Це не схоже на аудіо"),
        422: (long.read_bytes(), "Запис задовгий: можна до 10 хв"),
    }
    for status, (content, message) in cases.items():
        answer = client.post(UPLOADS, files={"file": ("a.mp3", content)}, headers=HTMX)
        assert answer.status_code == status
        assert answer.headers["content-type"].startswith("text/html")
        assert message in answer.text
        assert "<html" not in answer.text  # a fragment for the form


def test_waiting_page_replaces_only_its_changing_part(
    client: TestClient, services: Services, analysis_id: uuid.UUID
) -> None:
    address = f"/analyses/{analysis_id}"
    page = client.get(address, headers=BROWSER)
    assert "Запис у черзі" in page.text
    assert f'sse-connect="/api/v1/analyses/{analysis_id}/events"' in page.text

    _set(services, analysis_id, status=AnalysisStatus.PROCESSING, progress=0.4)
    part = client.get(address, headers=HTMX)
    assert part.headers["vary"] == "HX-Request"
    assert "<html" not in part.text
    assert "Слухаємо запис" in part.text
    assert 'value="40"' in part.text
    assert "every 3s" in part.text  # works without the event stream, too
    assert "sse-connect" not in part.text


def test_result_page(
    client: TestClient, services: Services, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    run_analysis(worker, analysis_id, "task")
    result = client.get(f"/api/v1/analyses/{analysis_id}").json()
    page = client.get(f"/analyses/{analysis_id}", headers=BROWSER).text

    assert "Чути 15 видів" in page  # the model of the tests hears every bird
    for species in result["result"]["species"]:
        assert species["name_uk"] in page.replace("&#39;", "'")
        for found in species["detections"]:
            assert f'data-start="{found["start_s"]}" data-end="{found["end_s"]}"' in page
    assert result["model_version"] in page
    assert "every 3s" not in page  # nothing left to wait for
    peaks = re.search(r'data-peaks="([\d,]+)"', page)
    assert peaks is not None
    assert max(map(int, peaks[1].split(","))) == 100
    positions = re.findall(r"left: ([\d.]+)%; width: ([\d.]+)%", page)
    assert positions
    assert all(float(left) + float(width) <= 100.01 for left, width in positions)


def test_result_in_3d(
    client: TestClient, services: Services, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    address = f"/analyses/{analysis_id}"
    for part in ("3d", "spectrogram.png"):  # nothing to draw yet
        assert client.get(f"{address}/{part}", headers=BROWSER).status_code == 404

    run_analysis(worker, analysis_id, "task")
    assert f'href="{address}/3d"' in client.get(address, headers=BROWSER).text
    page = client.get(f"{address}/3d", headers=BROWSER)
    assert page.status_code == 200
    assert f'src="{address}/spectrogram.png"' in page.text  # our own address, not the storage
    bands = re.search(r'data-band-hz="([^"]+)"', page.text)
    assert bands is not None
    frequencies = json.loads(bands[1])
    assert len(frequencies) == 128
    assert frequencies == sorted(frequencies)
    for script in re.findall(r'src="(/static/scene/[^"]+)"', page.text):
        assert client.get(script).status_code == 200, script

    picture = client.get(f"{address}/spectrogram.png")
    assert picture.content.startswith(b"\x89PNG")
    assert "private" in picture.headers["cache-control"]


def test_result_without_birds_and_failed_analysis(
    client: TestClient, services: Services, analysis_id: uuid.UUID
) -> None:
    _set(services, analysis_id, status=AnalysisStatus.DONE, progress=1.0)
    assert "Птахів не виявлено" in client.get(f"/analyses/{analysis_id}", headers=BROWSER).text

    _set(services, analysis_id, status=AnalysisStatus.FAILED, error_code="decode_error")
    page = client.get(f"/analyses/{analysis_id}", headers=BROWSER).text
    assert "Файл пошкоджений" in page
    assert "every 3s" not in page


def test_file_name_is_shown_as_text(
    client: TestClient, services: Services, analysis_id: uuid.UUID
) -> None:
    with services.sessions.begin() as db:
        db.execute(update(Recording).values(original_filename="<script>alert(1)</script>"))
    page = client.get(f"/analyses/{analysis_id}", headers=BROWSER).text
    assert "<script>alert" not in page
    assert "&lt;script&gt;alert" in page


def test_species_pages(client: TestClient) -> None:
    for species in load_species():
        page = client.get(f"/species/{species.code}", headers=BROWSER)
        assert page.status_code == 200
        assert species.latin in page.text
    assert client.get("/species", headers=BROWSER).text.count("<li ") == 15


def test_photos_are_credited_where_they_are_shown(client: TestClient) -> None:
    page = client.get("/species/corvus_cornix", headers=BROWSER).text
    # the author asks for exactly these words
    for part in (
        "Chuck Homler / FocusOnWildlife.Me",
        "CC BY-SA 4.0",
        "File:Hooded_Crow",
        "зменшено",
    ):
        assert part in page
    photo = re.search(r'src="(/static/species/corvus_cornix\.jpg[^"]*)"', page)
    assert photo is not None
    assert client.get(photo[1]).headers["content-type"] == "image/jpeg"

    everyone = client.get("/species", headers=BROWSER).text
    assert everyone.count("/static/species/") == len(load_species())
    assert "Wikimedia Commons" in everyone


def test_example_is_shown_only_with_its_whole_attribution(
    client: TestClient, services: Services, make_audio: Callable[..., Path], tmp_path: Path
) -> None:
    address = "/species/turdus_merula"
    assert "<audio" not in client.get(address, headers=BROWSER).text
    make_audio("a.mp3")
    row = {
        "species_code": "turdus_merula",
        "source_id": "XC1",
        "local_path": str(tmp_path / "a.mp3"),
        "url": "https://xeno-canto.org/1",
        "recordist": "Ada <b>",
        "license": "CC BY-NC-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
    }
    with services.sessions.begin() as db:
        publish(pd.DataFrame([row]), db, services.media)

    page = client.get(address, headers=BROWSER).text
    for part in ("<audio", "XC1", "Ada &lt;b&gt;", row["license"], row["license_url"], row["url"]):
        assert part in page
    example = client.get(f"/api/v1{address}").json()["example"]
    assert (example["recordist"], example["license_name"]) == (row["recordist"], row["license"])

    # in 3D it is a derived work: the same attribution, and it is said that something changed
    scene = client.get(f"{address}/3d", headers=BROWSER).text
    for part in (
        "<audio",
        "XC1",
        "Ada &lt;b&gt;",
        row["license_url"],
        row["url"],
        "Зміна",
        "Malene",
    ):
        assert part in scene
    assert f"{address}/3d" in page
    picture = client.get(f"{address}/spectrogram.png")
    assert picture.headers["content-type"] == "image/png"
    assert picture.content.startswith(b"\x89PNG")

    with services.sessions.begin() as db:
        db.execute(update(Species).values(example_recordist=None))
    assert "<audio" not in client.get(address, headers=BROWSER).text
    assert client.get(f"{address}/3d", headers=BROWSER).status_code == 404
    # not the whole folder: the real example of the running site lies in the same bucket
    for name in ("XC1.mp3", "XC1.png"):
        services.media.client.delete_object(
            Bucket=services.media.bucket, Key=f"species/turdus_merula/{name}"
        )


def test_species_api(client: TestClient) -> None:
    answer = client.get("/api/v1/species")
    assert len(answer.json()) == 15
    assert answer.headers["cache-control"] == "max-age=3600"
    assert client.get("/api/v1/species/pica_pica").json()["description_uk"]
    assert client.get("/api/v1/species/dodo").status_code == 404


def test_errors_are_pages_for_people_and_json_for_programs(client: TestClient) -> None:
    for address in ("/nowhere", "/species/dodo", f"/analyses/{uuid.uuid4()}"):
        page = client.get(address, headers=BROWSER)
        assert page.status_code == 404
        assert "Такої сторінки або запису немає" in page.text
        assert page.headers["x-request-id"] in page.text
        assert client.get(address).json()["code"] == "not_found"
    # the API answers with JSON even when its address is opened in a browser
    assert client.get(f"{UPLOADS}/{uuid.uuid4()}", headers=BROWSER).json()["code"] == "not_found"
