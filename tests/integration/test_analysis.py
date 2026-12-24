"""P6-T4, P6-T5: from the request to the detections. The worker code runs in this process,
without Celery: what matters is the state in Postgres, S3 and Redis after every step.
"""

import dataclasses
import io
import json
import uuid
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx2
import numpy as np
import pytest
from celery.exceptions import SoftTimeLimitExceeded
from fastapi.testclient import TestClient
from PIL import Image
from redis.asyncio import Redis
from sqlalchemy import delete, select, update

from audio_core.pipeline import Analyzer
from birdsound_api.analyses import TaskQueue
from birdsound_api.events import analysis_events
from birdsound_api.schemas import AnalysisOut
from birdsound_api.services import Services
from birdsound_common.storage import ObjectStorage, StorageError
from birdsound_db.analyses import event, event_channel
from birdsound_db.backup import PREFIX, key_for
from birdsound_db.models import Analysis, AnalysisStatus, Detection, ModelVersion, Recording
from birdsound_worker import purge, startup
from birdsound_worker.analysis import MAX_ATTEMPTS, Outcome, run_analysis
from birdsound_worker.backup_watch import watch_backups
from birdsound_worker.metrics import LAST_BACKUP
from birdsound_worker.model_store import ModelMismatchError
from birdsound_worker.purge import purge_expired
from birdsound_worker.reaper import reap
from birdsound_worker.runtime import Runtime

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("dummy_model")]

AudioFactory = Callable[..., Path]
UPLOADS = "/api/v1/recordings"


def _later() -> datetime:
    return datetime.now(UTC) + timedelta(hours=1)


def _state(client: TestClient, analysis_id: uuid.UUID) -> dict[str, object]:
    answer = client.get(f"/api/v1/analyses/{analysis_id}")
    assert answer.status_code == 200
    body: dict[str, object] = answer.json()
    return body


def _detections(services: Services, analysis_id: uuid.UUID) -> list[Detection]:
    with services.sessions() as db:
        query = select(Detection).where(Detection.analysis_id == analysis_id)
        return list(db.scalars(query))


def _set(services: Services, analysis_id: uuid.UUID, **values: object) -> None:
    with services.sessions.begin() as db:
        db.execute(update(Analysis).where(Analysis.id == analysis_id).values(**values))


# --- P6-T4: starting an analysis -----------------------------------------------------------


def test_upload_starts_the_analysis(
    client: TestClient, analysis_id: uuid.UUID, dummy_model: ModelVersion
) -> None:
    state = _state(client, analysis_id)

    assert (state["status"], state["progress"]) == ("queued", 0.0)
    assert (state["model_version"], state["error"]) == (dummy_model.version, None)


def test_second_analysis_waits_for_the_first(
    client: TestClient, analysis_id: uuid.UUID, worker: Runtime, sent: list[uuid.UUID]
) -> None:
    again = f"{UPLOADS}/{_state(client, analysis_id)['recording_id']}/analyses"
    refused = client.post(again)
    assert (refused.status_code, refused.json()["code"]) == (409, "analysis_in_progress")
    assert sent == [analysis_id]

    run_analysis(worker, analysis_id, "task")
    accepted = client.post(again)
    assert accepted.status_code == 202
    assert accepted.json()["status"] == "queued"
    assert client.get(accepted.headers["location"]).json()["id"] == accepted.json()["id"]


def test_wrong_requests(client: TestClient, analysis_id: uuid.UUID) -> None:
    recording = _state(client, analysis_id)["recording_id"]
    unknown = client.post(f"{UPLOADS}/{recording}/analyses", json={"model_version": "cnn-9.9.9"})
    assert (unknown.status_code, unknown.json()["code"]) == (422, "unknown_model_version")
    assert client.post(f"{UPLOADS}/{uuid.uuid4()}/analyses").status_code == 404
    assert client.get(f"/api/v1/analyses/{uuid.uuid4()}").status_code == 404


def test_reaper_publishes_what_the_api_could_not(
    client: TestClient,
    worker: Runtime,
    make_audio: AudioFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DoD of P6-T4: the broker is down right after the commit."""

    def broken(*_: object) -> None:
        raise ConnectionError("broker is down")

    monkeypatch.setattr(TaskQueue, "send_analysis", broken)
    files = {"file": ("a.wav", make_audio("a.wav").read_bytes())}
    created = client.post(UPLOADS, files=files)
    assert created.status_code == 201  # the file is safe, so it is not the client's problem
    analysis_id = uuid.UUID(created.json()["analysis_id"])
    assert _state(client, analysis_id)["status"] == "uploaded"

    published: list[uuid.UUID] = []
    reap(worker, published.append)
    assert analysis_id not in published  # maybe the api is just slow

    reap(worker, published.append, now=datetime.now(UTC) + timedelta(minutes=6))
    assert analysis_id in published
    assert _state(client, analysis_id)["status"] == "queued"


# --- P6-T5: the worker ---------------------------------------------------------------------


def test_analysis_saves_detections(
    client: TestClient, services: Services, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    listener = services.redis.pubsub(ignore_subscribe_messages=True)
    listener.subscribe(event_channel(analysis_id))
    listener.get_message(timeout=5)  # the confirmation

    assert run_analysis(worker, analysis_id, "task") is Outcome.DONE

    state = _state(client, analysis_id)
    assert (state["status"], state["progress"], state["error"]) == ("done", 1.0, None)
    found = _detections(services, analysis_id)
    assert len({d.species_id for d in found}) == 15  # the dummy hears everything
    assert all(0 <= d.start_s < d.end_s <= 12.1 for d in found)

    with services.sessions() as db:
        analysis = db.get_one(Analysis, analysis_id)
        assert analysis.recording.peak_dbfs == pytest.approx(-18, abs=1)  # ffmpeg's sine
        assert analysis.attempts == 1
        scores = np.load(io.BytesIO(services.media.get(analysis.scores_key or "")))
    assert scores["probabilities"].shape == (len(scores["starts_s"]), 15)

    events = []
    while (message := listener.get_message(timeout=0.5)) is not None:
        events.append(json.loads(message["data"]))
    listener.close()
    assert [events[0]["status"], events[-1]["status"]] == ["processing", "done"]
    progress = [e["progress"] for e in events]
    assert progress == sorted(progress)


def test_pictures_and_preview_for_the_page(
    client: TestClient, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    page = f"/api/v1/analyses/{analysis_id}"
    audio = f"{UPLOADS}/{_state(client, analysis_id)['recording_id']}/audio"
    assert client.get(f"{page}/spectrogram", follow_redirects=False).status_code == 404
    assert client.get(audio, follow_redirects=False).status_code == 404  # never the original

    run_analysis(worker, analysis_id, "task")
    spectrogram = AnalysisOut.model_validate(_state(client, analysis_id)).spectrogram
    assert spectrogram is not None
    redirect = client.get(spectrogram.url, follow_redirects=False)
    assert redirect.status_code == 307
    picture = httpx2.get(redirect.headers["location"], timeout=5)
    assert picture.headers["content-type"] == "image/png"
    width, height = Image.open(io.BytesIO(picture.content)).size
    assert height == 256
    assert width / spectrogram.px_per_second == pytest.approx(12.0, abs=0.12)
    preview = client.get(audio, follow_redirects=False).headers["location"]
    assert "/preview.mp3?" in preview
    assert httpx2.get(preview, timeout=5).headers["content-type"] == "audio/mpeg"


def test_message_delivered_twice(
    services: Services, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    assert run_analysis(worker, analysis_id, "task") is Outcome.DONE
    before = [d.id for d in _detections(services, analysis_id)]

    assert run_analysis(worker, analysis_id, "task") is Outcome.SKIPPED
    assert run_analysis(worker, analysis_id, "another") is Outcome.SKIPPED
    assert [d.id for d in _detections(services, analysis_id)] == before


def test_message_of_a_dead_worker(
    services: Services, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    """The process was killed in the middle; Celery delivers the same message once more."""
    _set(
        services,
        analysis_id,
        status=AnalysisStatus.PROCESSING,
        celery_task_id="task",
        attempts=1,
        started_at=datetime.now(UTC),
    )
    # a different message is not allowed to interfere with a live run
    assert run_analysis(worker, analysis_id, "another") is Outcome.SKIPPED
    assert run_analysis(worker, analysis_id, "task") is Outcome.DONE


def test_damaged_file_is_not_retried(
    client: TestClient, services: Services, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    """The header was fine for ffprobe, the content is not."""
    with services.sessions() as db:
        recording = db.scalars(select(Recording).join(Analysis).where(Analysis.id == analysis_id))
        key = recording.one().storage_key
    services.media.put(key, b"ID3" + b"\x00" * 5000)

    assert run_analysis(worker, analysis_id, "task") is Outcome.FAILED
    state = _state(client, analysis_id)
    assert (state["status"], state["error"]["code"]) == ("failed", "decode_error")  # type: ignore[index]
    with services.sessions() as db:
        assert db.get_one(Analysis, analysis_id).attempts == 1


def test_storage_outage_is_survived(
    client: TestClient, worker: Runtime, analysis_id: uuid.UUID, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object) -> None:
        raise StorageError("connection refused")

    with monkeypatch.context() as outage:
        outage.setattr(ObjectStorage, "get_file", broken)
        with pytest.raises(StorageError):  # tells Celery to retry
            run_analysis(worker, analysis_id, "task")
    assert _state(client, analysis_id)["status"] == "queued"

    assert run_analysis(worker, analysis_id, "task") is Outcome.DONE


def test_retries_end(
    client: TestClient,
    services: Services,
    worker: Runtime,
    analysis_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: object) -> None:
        raise StorageError("connection refused")

    monkeypatch.setattr(ObjectStorage, "get_file", broken)
    _set(services, analysis_id, attempts=MAX_ATTEMPTS - 1)

    assert run_analysis(worker, analysis_id, "task") is Outcome.FAILED
    assert _state(client, analysis_id)["error"]["code"] == "internal_error"  # type: ignore[index]


@pytest.mark.parametrize(
    ("error", "code"),
    [(SoftTimeLimitExceeded(), "timeout"), (RuntimeError("secret"), "internal_error")],
)
def test_other_failures(
    client: TestClient,
    worker: Runtime,
    analysis_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    code: str,
) -> None:
    def broken(*_: object, **__: object) -> None:
        raise error

    monkeypatch.setattr(Analyzer, "analyse_signal", broken)
    assert run_analysis(worker, analysis_id, "task") is Outcome.FAILED
    state = _state(client, analysis_id)
    assert state["error"]["code"] == code  # type: ignore[index]
    assert "secret" not in str(state)


def test_late_result_is_dropped(
    client: TestClient,
    services: Services,
    worker: Runtime,
    analysis_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reaper gave the analysis to somebody else while this process was thinking."""
    analyse = Analyzer.analyse_signal

    def slow(self: Analyzer, signal: np.ndarray, **_: object) -> object:
        _set(services, analysis_id, status=AnalysisStatus.UPLOADED, celery_task_id=None)
        return analyse(self, signal)

    monkeypatch.setattr(Analyzer, "analyse_signal", slow)
    assert run_analysis(worker, analysis_id, "task") is Outcome.SKIPPED
    assert _state(client, analysis_id)["status"] == "uploaded"
    assert _detections(services, analysis_id) == []


@pytest.mark.parametrize(
    ("status", "minutes", "attempts", "expected"),
    [
        (AnalysisStatus.PROCESSING, 5, 1, "processing"),  # may still be working
        (AnalysisStatus.PROCESSING, 11, 1, "queued"),
        (AnalysisStatus.PROCESSING, 11, MAX_ATTEMPTS, "failed"),
        (AnalysisStatus.QUEUED, 29, 0, "queued"),
        (AnalysisStatus.QUEUED, 31, 0, "failed"),
    ],
)
def test_reaper_on_stuck_analyses(
    client: TestClient,
    services: Services,
    worker: Runtime,
    analysis_id: uuid.UUID,
    status: AnalysisStatus,
    minutes: int,
    attempts: int,
    expected: str,
) -> None:
    now = datetime.now(UTC)
    since = now - timedelta(minutes=minutes)
    _set(
        services,
        analysis_id,
        status=status,
        attempts=attempts,
        created_at=since,
        queued_at=since,
        started_at=since if status is AnalysisStatus.PROCESSING else None,
    )
    published: list[uuid.UUID] = []
    reap(worker, published.append, now)

    assert _state(client, analysis_id)["status"] == expected
    assert (analysis_id in published) == (status.value != expected == "queued")


# --- P6-T7: the result and the event stream --------------------------------------------------


def test_result_is_grouped_by_species(
    client: TestClient, services: Services, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    assert _state(client, analysis_id)["result"] is None
    run_analysis(worker, analysis_id, "task")
    with services.sessions.begin() as db:  # known detections instead of random ones
        db.execute(delete(Detection).where(Detection.analysis_id == analysis_id))
        for species, start, end, confidence in (
            (2, 5.0, 10.0, 0.6),
            (1, 7.5, 12.0, 0.4),
            (2, 0.0, 2.5, 0.9),
        ):
            db.add(
                Detection(
                    analysis_id=analysis_id,
                    species_id=species,
                    start_s=start,
                    end_s=end,
                    confidence=confidence,
                )
            )
    result = AnalysisOut.model_validate(_state(client, analysis_id)).result

    assert result is not None
    assert (result.window_s, result.hop_s) == (5.0, 2.5)
    first, second = result.species
    assert (first.code, first.name_uk) == ("turdus_merula", "Чорний дрізд")
    assert first.max_confidence == pytest.approx(0.9)
    assert first.confidence_level == "high"
    assert first.total_duration_s == pytest.approx(7.5)
    assert [d.start_s for d in first.detections] == [0.0, 5.0]
    assert (second.code, second.confidence_level) == ("parus_major", "low")


def test_no_birds_is_a_result_too(
    client: TestClient, services: Services, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    run_analysis(worker, analysis_id, "task")
    with services.sessions.begin() as db:
        db.execute(delete(Detection).where(Detection.analysis_id == analysis_id))

    assert _state(client, analysis_id)["result"]["species"] == []  # type: ignore[index]


def test_stream_after_the_end_has_only_the_end(
    client: TestClient, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    run_analysis(worker, analysis_id, "task")
    answer = client.get(f"/api/v1/analyses/{analysis_id}/events")

    assert answer.headers["content-type"].startswith("text/event-stream")
    assert answer.text.count("event: status") == 1
    assert answer.text.endswith("event: end\ndata: {}\n\n")  # or browsers connect again
    assert '"status": "done"' in answer.text


def test_stream_of_unknown_analysis(client: TestClient) -> None:
    assert client.get(f"/api/v1/analyses/{uuid.uuid4()}/events").status_code == 404


@pytest.mark.anyio
@pytest.mark.parametrize("anyio_backend", ["asyncio"])
async def test_stream_follows_the_analysis(services: Services) -> None:
    """Pushed events, and one that got lost: the next ping finds the change in the database."""
    analysis_id = uuid.uuid4()
    states = [
        (AnalysisStatus.QUEUED, 0.0),
        (AnalysisStatus.PROCESSING, 0.3),
        (AnalysisStatus.DONE, 1.0),
    ]

    def read_state() -> tuple[AnalysisStatus, str]:
        status, progress = states[0]
        return status, event(analysis_id, status, progress)

    redis = Redis.from_url(str(services.settings.redis_url), decode_responses=True)
    stream = analysis_events(redis, analysis_id, read_state, ping_interval_s=0.3)
    assert '"queued"' in await anext(stream)
    states.pop(0)
    await redis.publish(event_channel(analysis_id), "changed")
    assert '"processing"' in await anext(stream)
    states.pop(0)  # without an event
    assert await anext(stream) == ": ping\n\n"
    assert '"done"' in await anext(stream)
    assert (await anext(stream)).startswith("event: end")
    with pytest.raises(StopAsyncIteration):
        await anext(stream)
    await redis.aclose()


# --- expired recordings ---------------------------------------------------------------------


def test_expired_recording_is_gone_and_then_purged(
    client: TestClient, services: Services, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    run_analysis(worker, analysis_id, "task")
    recording_id = uuid.UUID(str(_state(client, analysis_id)["recording_id"]))
    recording = f"{UPLOADS}/{recording_id}"
    assert purge_expired(worker) == 0
    with services.sessions.begin() as db:
        db.get_one(Recording, recording_id).expires_at = datetime.now(UTC)

    # invisible at once, whenever the clean-up comes
    for path in (recording, f"{recording}/audio", f"/api/v1/analyses/{analysis_id}"):
        assert client.get(path, follow_redirects=False).status_code == 404
    assert client.post(f"{recording}/analyses").status_code == 404

    # an analysis that started just before may still be writing its files
    assert purge_expired(worker) == 0
    assert purge_expired(worker, now=_later()) == 1
    with services.sessions() as db:
        assert db.get(Recording, recording_id) is None
        assert db.get(Analysis, analysis_id) is None
    for folder in (f"recordings/{recording_id}/", f"analyses/{analysis_id}/"):
        assert services.media.delete_prefix(folder) == 0  # nothing was left to delete


def test_purge_keeps_the_row_while_the_storage_is_down(
    client: TestClient,
    services: Services,
    worker: Runtime,
    analysis_id: uuid.UUID,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(*_: object) -> None:
        raise StorageError("connection refused")

    recording_id = uuid.UUID(str(_state(client, analysis_id)["recording_id"]))
    with services.sessions.begin() as db:
        db.get_one(Recording, recording_id).deleted_at = datetime.now(UTC)
    with monkeypatch.context() as outage:
        outage.setattr(ObjectStorage, "delete_prefix", broken)
        assert purge_expired(worker, now=_later()) == 0
    assert purge_expired(worker, now=_later()) == 1


def test_recording_that_is_gone_is_not_analysed(
    client: TestClient, services: Services, worker: Runtime, analysis_id: uuid.UUID
) -> None:
    recording_id = uuid.UUID(str(_state(client, analysis_id)["recording_id"]))
    with services.sessions.begin() as db:
        db.get_one(Recording, recording_id).deleted_at = datetime.now(UTC)
    # otherwise its files could appear after the purge, with no row that knows about them
    assert run_analysis(worker, analysis_id, "task") is Outcome.SKIPPED


def _expired_recording() -> Recording:
    return Recording(
        original_filename="old.mp3",
        storage_key="recordings/old/original.mp3",
        content_type="audio/mpeg",
        codec="mp3",
        size_bytes=1,
        duration_s=1.0,
        sample_rate=32000,
        channels=1,
        sha256="0" * 64,
        expires_at=datetime.now(UTC) - timedelta(days=1),
    )


def test_purge_gets_past_recordings_that_fail(
    services: Services, worker: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(purge, "BATCH", 2)
    with services.sessions.begin() as db:
        rows = [_expired_recording() for _ in range(5)]
        db.add_all(rows)
        db.flush()
        ids = sorted(row.id for row in rows)
    broken = {f"recordings/{recording_id}/" for recording_id in ids[:2]}
    delete_prefix = ObjectStorage.delete_prefix

    def sometimes(storage: ObjectStorage, prefix: str) -> int:
        if prefix in broken:
            raise StorageError("access denied")
        return delete_prefix(storage, prefix)

    with monkeypatch.context() as outage:
        outage.setattr(ObjectStorage, "delete_prefix", sometimes)
        assert purge_expired(worker) == 3
    assert purge_expired(worker) == 2


# --- the model -----------------------------------------------------------------------------


@pytest.fixture
def broken_registration(services: Services, dummy_model: ModelVersion) -> Iterator[None]:
    def config_hash(value: str) -> None:
        with services.sessions.begin() as db:
            db.execute(update(ModelVersion).values(config_hash=value))

    config_hash("f" * 64)
    yield
    config_hash(dummy_model.config_hash)


@pytest.mark.usefixtures("broken_registration")
def test_worker_refuses_a_mismatched_model(
    worker: Runtime, monkeypatch: pytest.MonkeyPatch
) -> None:
    fresh = Runtime.connect(worker.settings)
    monkeypatch.setattr(startup, "runtime", lambda: fresh)
    with pytest.raises(SystemExit, match="refusing to start"):
        startup.check_default_model()


def test_matching_model_passes_the_check(worker: Runtime, monkeypatch: pytest.MonkeyPatch) -> None:
    fresh = Runtime.connect(worker.settings)
    monkeypatch.setattr(startup, "runtime", lambda: fresh)
    startup.check_default_model()


def test_damaged_download_is_noticed(
    worker: Runtime, dummy_model: ModelVersion, tmp_path: Path
) -> None:
    settings = worker.settings.model_copy(update={"model_cache_dir": tmp_path})
    fresh = Runtime.connect(settings)
    wrong = ModelVersion(
        version=dummy_model.version,
        onnx_key=dummy_model.onnx_key,
        onnx_sha256="0" * 64,
        config_hash=dummy_model.config_hash,
        labels=dummy_model.labels,
    )
    with pytest.raises(ModelMismatchError, match="checksum"):
        fresh.models.fetch(wrong)
    assert list(tmp_path.iterdir()) == []


def test_the_message_carries_the_request_id(
    client: TestClient, services: Services, dummy_model: ModelVersion, make_audio: AudioFactory
) -> None:
    """Read straight from Redis: no worker listens to the queue of the tests."""
    file = {"file": ("a.wav", make_audio("a.wav", seconds=3.0).read_bytes())}
    answer = client.post("/api/v1/recordings", files=file, headers={"X-Request-ID": "abc-3"})
    assert answer.status_code == 201
    (message,) = services.redis.lrange("celery", 0, -1)
    assert json.loads(message)["headers"]["request_id"] == "abc-3"


def test_age_of_the_last_backup_is_known(worker: Runtime, services: Services) -> None:
    media = services.media
    settings = worker.settings.model_copy(update={"s3_bucket_backups": media.bucket})
    watching = dataclasses.replace(worker, settings=settings)
    LAST_BACKUP.set(0)
    try:
        watch_backups(watching)
        assert LAST_BACKUP._value.get() == 0  # none yet: no false age
        media.put(key_for(datetime.now(UTC)), b"dump")
        watch_backups(worker)  # without a bucket nobody looks
        assert LAST_BACKUP._value.get() == 0
        watch_backups(watching)
        assert LAST_BACKUP._value.get() == pytest.approx(datetime.now(UTC).timestamp(), abs=60)
    finally:
        media.delete_prefix(PREFIX)
