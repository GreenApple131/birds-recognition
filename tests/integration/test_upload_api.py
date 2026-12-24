"""P6-T3: acceptance criteria of F1 (docs/02-functional-spec.md) on real Postgres, Redis, S3."""

import uuid
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.exc import DataError

from birdsound_api.services import Services
from birdsound_common.storage import ObjectStorage, StorageError
from birdsound_db.models import Recording

pytestmark = pytest.mark.integration

AudioFactory = Callable[..., Path]
UPLOADS = "/api/v1/recordings"
# the analysis has its own tests
ONLY_STORE = {"auto_analyze": "false"}


def _count(services: Services) -> int:
    with services.sessions() as db:
        return db.scalar(select(func.count()).select_from(Recording)) or 0


def _file(path: Path) -> dict[str, tuple[str, bytes]]:
    return {"file": (path.name, path.read_bytes())}


def test_upload_is_stored_and_described(
    client: TestClient, services: Services, make_audio: AudioFactory
) -> None:
    path = make_audio("Ліс.mp3", seconds=3.0, channels=2)
    created = client.post(UPLOADS, data=ONLY_STORE, files=_file(path))
    body = created.json()

    assert created.status_code == 201
    assert (body["original_filename"], body["content_type"]) == ("Ліс.mp3", "audio/mpeg")
    assert (body["channels"], body["sample_rate"]) == (2, 44_100)
    assert body["duration_s"] == pytest.approx(3.0, abs=0.1)
    # the same description from the Location in the answer
    assert body.pop("analysis_id") is None
    assert client.get(created.headers["location"]).json() == body

    with services.sessions() as db:
        row = db.get_one(Recording, uuid.UUID(body["id"]))
    assert services.media.get(row.storage_key) == path.read_bytes()
    assert row.expires_at == row.created_at + timedelta(days=30)
    assert str(row.anon_session_id) == client.cookies["anon_session"]


@pytest.mark.parametrize("name", ["a.wav", "a.flac", "a.m4a", "a.webm", "a.ogg"])
def test_other_formats_are_accepted(
    client: TestClient, make_audio: AudioFactory, name: str
) -> None:
    extra = ["-c:a", "libopus"] if name in ("a.webm", "a.ogg") else []

    assert (
        client.post(
            UPLOADS, data=ONLY_STORE, files=_file(make_audio(name, extra=extra))
        ).status_code
        == 201
    )


def test_session_cookie_is_kept(client: TestClient, make_audio: AudioFactory) -> None:
    files = _file(make_audio("a.wav"))
    first = client.post(UPLOADS, data=ONLY_STORE, files=files)
    second = client.post(UPLOADS, data=ONLY_STORE, files=files)

    assert "HttpOnly" in first.headers["set-cookie"]
    assert "set-cookie" not in second.headers


def test_rejected_files_leave_nothing_behind(
    client: TestClient, services: Services, make_audio: AudioFactory, tmp_path: Path
) -> None:
    before = _count(services)
    text = tmp_path / "text.mp3"
    text.write_text("not a bird " * 100)
    long = make_audio("long.mp3", seconds=660.0, sample_rate=8000, extra=["-b:a", "8k"])
    big = tmp_path / "big.wav"
    big.write_bytes(b"0" * (3 * 1024 * 1024))

    for path, status, code in (
        (text, 415, "unsupported_media"),
        (long, 422, "duration_exceeded"),
        (big, 413, "file_too_large"),
    ):
        answer = client.post(UPLOADS, data=ONLY_STORE, files=_file(path))
        assert (answer.status_code, answer.json()["code"]) == (status, code)
    assert _count(services) == before


def test_repeated_request_creates_one_recording(
    client: TestClient, services: Services, make_audio: AudioFactory
) -> None:
    files, headers = _file(make_audio("a.wav")), {"Idempotency-Key": str(uuid.uuid4())}
    before = _count(services)
    first = client.post(UPLOADS, data=ONLY_STORE, files=files, headers=headers)
    client.cookies.clear()  # the answer was lost, and the cookie with it
    second = client.post(UPLOADS, data=ONLY_STORE, files=files, headers=headers)

    assert (first.status_code, second.status_code) == (201, 201)
    assert first.json() == second.json()
    assert _count(services) == before + 1


def test_same_key_with_another_file(client: TestClient, make_audio: AudioFactory) -> None:
    headers = {"Idempotency-Key": str(uuid.uuid4())}
    client.post(UPLOADS, data=ONLY_STORE, files=_file(make_audio("a.wav")), headers=headers)
    answer = client.post(
        UPLOADS, data=ONLY_STORE, files=_file(make_audio("b.wav", freq=500)), headers=headers
    )

    assert (answer.status_code, answer.json()["code"]) == (409, "idempotency_conflict")


def test_key_is_free_again_after_an_error(client: TestClient, tmp_path: Path) -> None:
    text = tmp_path / "text.mp3"
    text.write_text("not a bird " * 100)
    headers = {"Idempotency-Key": str(uuid.uuid4())}

    for _ in range(2):  # the second one is examined anew, not "in progress"
        assert (
            client.post(UPLOADS, data=ONLY_STORE, files=_file(text), headers=headers).status_code
            == 415
        )


def test_upload_limit(client: TestClient) -> None:
    answers = [client.post(UPLOADS) for _ in range(21)]

    assert {a.status_code for a in answers[:20]} == {400}  # no file, but the request counts
    assert (answers[20].status_code, answers[20].json()["code"]) == (429, "rate_limited")
    assert 0 < int(answers[20].headers["retry-after"]) <= 3601


def test_storage_failure(
    client: TestClient,
    services: Services,
    make_audio: AudioFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: object, **__: object) -> None:
        raise StorageError("put: connection refused")

    before = _count(services)
    monkeypatch.setattr(ObjectStorage, "put_file", broken)
    answer = client.post(UPLOADS, data=ONLY_STORE, files=_file(make_audio("a.wav")))

    assert (answer.status_code, answer.json()["code"]) == (503, "not_ready")
    assert "refused" not in answer.text
    assert _count(services) == before


def test_database_failure_removes_the_object(
    client: TestClient, make_audio: AudioFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nobody would ever find an object without a row."""
    deleted: list[str] = []
    delete_prefix = ObjectStorage.delete_prefix

    def spy(self: ObjectStorage, prefix: str) -> int:
        count = delete_prefix(self, prefix)
        deleted.append(f"{prefix}: {count}")
        return count

    monkeypatch.setattr(ObjectStorage, "delete_prefix", spy)
    monkeypatch.setattr(
        "birdsound_api.routers.recordings.clean_filename", lambda _: "NUL \x00 is refused"
    )
    with pytest.raises(DataError, match="NUL"):
        client.post(UPLOADS, data=ONLY_STORE, files=_file(make_audio("a.wav")))

    assert [entry.split(": ")[1] for entry in deleted] == ["1"]


def test_unknown_recording(client: TestClient) -> None:
    answer = client.get(f"{UPLOADS}/{uuid.uuid4()}")
    assert (answer.status_code, answer.json()["code"]) == (404, "not_found")

    malformed = client.get(f"{UPLOADS}/42")
    assert (malformed.status_code, malformed.json()["code"]) == (422, "validation_error")
