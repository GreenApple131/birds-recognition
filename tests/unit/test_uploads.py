"""P6-T3: receiving a file: limits, format checks, names. No infrastructure needed."""

import hashlib
import io
from collections.abc import Callable
from pathlib import Path

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from audio_core.io import probe
from birdsound_api.errors import ApiError, install_error_handlers
from birdsound_api.request_id import RequestIdMiddleware
from birdsound_api.uploads import (
    FORM_OVERHEAD_BYTES,
    check_audio,
    clean_filename,
    file_from,
    read_form,
    stored_on_disk,
)

AudioFactory = Callable[..., Path]
MB = 1024 * 1024


@pytest.fixture
def client() -> TestClient:
    app = FastAPI()
    app.add_middleware(RequestIdMiddleware)
    install_error_handlers(app)

    @app.post("/upload")
    async def upload(request: Request) -> dict[str, object]:
        file = file_from(await read_form(request, max_bytes=MB))
        with stored_on_disk(file.file, max_bytes=MB) as stored:
            return {"size": stored.size_bytes, "sha256": stored.sha256}

    @app.get("/bug")
    def bug() -> None:
        raise RuntimeError("secret detail")

    return TestClient(app, raise_server_exceptions=False)


def test_file_is_stored_and_hashed(client: TestClient) -> None:
    data = bytes(range(256)) * 100
    answer = client.post("/upload", files={"file": ("a.mp3", data)})

    assert answer.json() == {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def test_declared_size_is_refused_before_reading(client: TestClient) -> None:
    answer = client.post("/upload", files={"file": ("a.mp3", b"0" * (2 * MB))})

    assert (answer.status_code, answer.json()["code"]) == (413, "file_too_large")
    assert answer.headers["content-type"] == "application/problem+json"
    assert answer.headers["connection"] == "close"


def test_file_slightly_over_the_limit(client: TestClient) -> None:
    """Within the allowance for the form, so only the exact size of the file reveals it."""
    answer = client.post("/upload", files={"file": ("a.mp3", b"0" * (MB + 1))})

    assert answer.status_code == 413


@pytest.mark.anyio
async def test_endless_body_is_cut_off_at_the_limit() -> None:
    """No Content-Length: the reader must stop by itself, not when the client does."""
    sent = 0
    head = b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.mp3"\r\n\r\n'

    async def receive() -> dict[str, object]:
        nonlocal sent
        body = head if sent == 0 else b"0" * 65_536
        sent += len(body)
        assert sent < 10 * MB, "still reading"
        return {"type": "http.request", "body": body, "more_body": True}

    request = Request(
        {
            "type": "http",
            "method": "POST",
            "headers": [(b"content-type", b"multipart/form-data; boundary=x")],
        },
        receive,
    )
    with pytest.raises(ApiError) as error:
        await read_form(request, max_bytes=MB)

    assert error.value.status == 413
    assert sent <= MB + FORM_OVERHEAD_BYTES + 65_536


@pytest.mark.parametrize("send", [{"data": {"file": "text"}}, {"files": {"other": b"x"}}, {}])
def test_missing_file_is_a_bad_request(client: TestClient, send: dict[str, object]) -> None:
    answer = client.post("/upload", **send)  # type: ignore[arg-type]

    assert (answer.status_code, answer.json()["code"]) == (400, "bad_request")


def test_malformed_multipart_is_a_bad_request(client: TestClient) -> None:
    headers = {"content-type": "multipart/form-data"}  # no boundary
    answer = client.post("/upload", content=b"garbage", headers=headers)

    assert (answer.status_code, answer.json()["code"]) == (400, "bad_request")


def test_bug_does_not_leak_its_message(client: TestClient) -> None:
    answer = client.get("/bug", headers={"X-Request-ID": "abc-1"})

    assert (answer.status_code, answer.json()["code"]) == (500, "internal_error")
    assert answer.json()["request_id"] == "abc-1"
    assert "secret" not in answer.text


def test_request_id_is_returned_unless_suspicious(client: TestClient) -> None:
    assert client.get("/none", headers={"X-Request-ID": "abc-1"}).headers["x-request-id"] == "abc-1"
    odd = client.get("/none", headers={"X-Request-ID": "a b" * 100})
    assert len(odd.headers["x-request-id"]) == 32
    assert (odd.status_code, odd.json()["code"]) == (404, "not_found")


# --- what is inside the file ---------------------------------------------------------------


def _check(path: Path) -> object:
    return check_audio(path, min_duration_s=1.0, max_duration_s=600.0)


@pytest.mark.parametrize(
    ("name", "content_type", "codec"),
    [
        ("a.wav", "audio/wav", "pcm_s16le"),
        ("a.mp3", "audio/mpeg", "mp3"),
        ("a.ogg", "audio/ogg", "vorbis"),
        ("a.flac", "audio/flac", "flac"),
        ("a.m4a", "audio/mp4", "aac"),
        ("a.webm", "audio/webm", "opus"),
    ],
)
def test_supported_formats(
    make_audio: AudioFactory, name: str, content_type: str, codec: str
) -> None:
    extra = {"a.ogg": ["-c:a", "vorbis", "-strict", "-2"], "a.webm": ["-c:a", "libopus"]}
    channels = 2 if name == "a.ogg" else 1  # ffmpeg's own vorbis encoder is stereo only
    path = make_audio(name, seconds=2.0, channels=channels, extra=extra.get(name, []))
    # the extension must not matter
    audio = check_audio(path.rename(path.with_suffix(".bin")), min_duration_s=1, max_duration_s=600)

    assert (audio.content_type, audio.codec) == (content_type, codec)
    assert (audio.channels, audio.extension) == (channels, name.split(".")[1])
    assert audio.duration_s == pytest.approx(2.0, abs=0.1)


def test_text_renamed_to_mp3(tmp_path: Path) -> None:
    path = tmp_path / "song.mp3"
    path.write_text("tit tit tit " * 1000)
    with pytest.raises(ApiError) as error:
        _check(path)

    assert (error.value.status, error.value.code) == (415, "unsupported_media")
    assert str(tmp_path) not in (error.value.detail or "")


def test_codec_outside_the_list(make_audio: AudioFactory) -> None:
    with pytest.raises(ApiError) as error:
        _check(make_audio("a.wav", extra=["-c:a", "adpcm_ms"]))

    assert error.value.code == "unsupported_media"


@pytest.mark.parametrize(
    ("seconds", "code"), [(660.0, "duration_exceeded"), (0.5, "duration_too_short")]
)
def test_duration_limits(make_audio: AudioFactory, seconds: float, code: str) -> None:
    with pytest.raises(ApiError) as error:
        _check(make_audio("a.flac", seconds=seconds, sample_rate=8000))

    assert (error.value.status, error.value.code) == (422, code)


@pytest.fixture
def without_duration(make_audio: AudioFactory) -> Callable[[float], Path]:
    """WebM written as a live stream, like MediaRecorder does it: no duration in the header."""

    def make(seconds: float) -> Path:
        extra = ["-c:a", "libopus", "-live", "1"]
        return make_audio("live.webm", seconds=seconds, sample_rate=48_000, extra=extra)

    return make


def test_browser_recording_without_duration_is_measured(
    without_duration: Callable[[float], Path],
) -> None:
    path = without_duration(3.0)
    assert probe(path).duration_s is None  # otherwise this test checks nothing
    audio = check_audio(path, min_duration_s=1, max_duration_s=5)
    assert audio.duration_s == pytest.approx(3.0, abs=0.1)

    with pytest.raises(ApiError) as error:
        check_audio(without_duration(8.0), min_duration_s=1, max_duration_s=5)
    assert error.value.code == "duration_exceeded"


@pytest.mark.parametrize(
    ("given", "kept"),
    [
        ("Ліс вранці.mp3", "Ліс вранці.mp3"),
        ("../../etc/passwd", "passwd"),
        ("C:\\Users\\me\\bird.wav", "bird.wav"),
        ("a\x00b\r\n.mp3", "ab.mp3"),  # Postgres refuses NUL in text
        ("x" * 1000, "x" * 255),
        ("", "recording"),
        (None, "recording"),
    ],
)
def test_clean_filename(given: str | None, kept: str) -> None:
    assert clean_filename(given) == kept


def test_stored_file_is_removed(tmp_path: Path) -> None:
    with stored_on_disk(io.BytesIO(b"abc"), max_bytes=10) as stored:
        assert stored.path.read_bytes() == b"abc"
    assert not stored.path.exists()
