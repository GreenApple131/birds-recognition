"""From the body of ``POST /recordings`` to a checked file on disk.

Nothing here trusts the client: not Content-Length, not the declared type, not the file name,
not the duration in the file header (the worker checks it once more on decoded samples).
"""

import hashlib
import re
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO

from starlette.datastructures import FormData, UploadFile
from starlette.requests import Request
from starlette.types import Message

from audio_core.io import (
    TARGET_SAMPLE_RATE,
    AudioError,
    AudioInfo,
    AudioTooLong,
    UnsupportedMedia,
    decode,
    probe,
)
from birdsound_api.errors import ApiError

# boundaries, part headers and the small form fields around the file
FORM_OVERHEAD_BYTES = 64 * 1024
MAX_FILENAME_LENGTH = 255
_CHUNK = 1024 * 1024

# ffprobe's container name → (media type for the browser, extension of the stored object)
_CONTAINERS = {
    "wav": ("audio/wav", "wav"),
    "mp3": ("audio/mpeg", "mp3"),
    "ogg": ("audio/ogg", "ogg"),
    "flac": ("audio/flac", "flac"),
    "aac": ("audio/aac", "aac"),
    "mov,mp4,m4a,3gp,3g2,mj2": ("audio/mp4", "m4a"),
    "matroska,webm": ("audio/webm", "webm"),
}
_CODECS = {"mp3", "aac", "vorbis", "opus", "flac"}  # and every pcm_*


@dataclass(frozen=True)
class CheckedAudio:
    """What the server found in the file."""

    content_type: str
    extension: str
    codec: str
    sample_rate: int
    channels: int
    duration_s: float


@dataclass(frozen=True)
class StoredUpload:
    path: Path
    size_bytes: int
    sha256: str


def too_large(max_bytes: int) -> ApiError:
    return ApiError(
        413,
        "file_too_large",
        "File is too large",
        f"The limit is {max_bytes // 1024**2} MB.",
        # the rest of the body is still on its way: do not read it as the next request
        headers={"Connection": "close"},
    )


async def read_form(request: Request, *, max_bytes: int) -> FormData:
    """Parse multipart, and stop reading as soon as the body is over the limit.

    Starlette writes the file part to disk while the body arrives, before a handler with an
    ``UploadFile`` parameter even starts, and has no limit for it: a client could fill the
    disk. Hence a counter between the server and the parser. Content-Length only makes the
    refusal faster; a chunked request does not have it.
    """
    limit = max_bytes + FORM_OVERHEAD_BYTES
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        raise too_large(max_bytes)

    received = 0

    async def counted_receive() -> Message:
        nonlocal received
        message = await request.receive()
        received += len(message.get("body", b""))
        if received > limit:
            raise too_large(max_bytes)
        return message

    return await Request(request.scope, counted_receive).form(max_files=1, max_fields=10)


def file_from(form: FormData) -> UploadFile:
    file = form.get("file")
    if not isinstance(file, UploadFile):
        raise ApiError(400, "bad_request", "Field 'file' with an audio file is required")
    return file


def flag_from(form: FormData, name: str, *, default: bool) -> bool:
    value = form.get(name)
    if value is None:
        return default
    known = {"true": True, "1": True, "on": True, "false": False, "0": False, "off": False}
    if not isinstance(value, str) or value.lower() not in known:
        raise ApiError(400, "bad_request", f"Field '{name}' must be true or false")
    return known[value.lower()]


@contextmanager
def stored_on_disk(source: BinaryIO, *, max_bytes: int) -> Iterator[StoredUpload]:
    """Copy to a named file (ffprobe opens files by name), hashing on the way."""
    digest, size = hashlib.sha256(), 0
    with NamedTemporaryFile(prefix="upload-") as target:
        source.seek(0)
        while chunk := source.read(_CHUNK):
            digest.update(chunk)
            size += len(chunk)
            target.write(chunk)
        target.flush()
        if size > max_bytes:  # slipped through on the allowance for the form
            raise too_large(max_bytes)
        yield StoredUpload(Path(target.name), size, digest.hexdigest())


def check_audio(path: Path, *, min_duration_s: float, max_duration_s: float) -> CheckedAudio:
    """Format and length according to ffprobe; the extension and the declared type are ignored."""
    try:
        info = probe(path)
        if info.container not in _CONTAINERS:
            raise UnsupportedMedia(f"container {info.container} is not supported")
        if not (info.codec in _CODECS or info.codec.startswith("pcm_")):
            raise UnsupportedMedia(f"codec {info.codec} is not supported")
        duration_s = _duration(path, info, max_duration_s)
    except AudioTooLong as error:
        raise _too_long(f"It is longer than the limit of {max_duration_s:g} s.") from error
    except AudioError as error:
        # the reason comes from ffmpeg and names a temporary file: not for the client
        raise ApiError(
            415,
            "unsupported_media",
            "This is not a supported audio file",
            "Supported: WAV, MP3, OGG, FLAC, M4A, WebM.",
        ) from error
    if duration_s > max_duration_s:
        raise _too_long(f"Duration {duration_s:.1f} s exceeds the limit of {max_duration_s:g} s.")
    if duration_s < min_duration_s:
        raise ApiError(
            422,
            "duration_too_short",
            "Recording is too short",
            f"Duration {duration_s:.1f} s is below the minimum of {min_duration_s:g} s.",
        )
    content_type, extension = _CONTAINERS[info.container]
    return CheckedAudio(
        content_type=content_type,
        extension=extension,
        codec=info.codec,
        sample_rate=info.sample_rate,
        channels=info.channels,
        duration_s=duration_s,
    )


def _duration(path: Path, info: AudioInfo, max_duration_s: float) -> float:
    if info.duration_s is not None:
        return info.duration_s
    # a recording made in the browser: MediaRecorder writes WebM without a duration
    return decode(path, max_duration_s=max_duration_s).size / TARGET_SAMPLE_RATE


def _too_long(detail: str) -> ApiError:
    return ApiError(422, "duration_exceeded", "Recording is too long", detail)


def clean_filename(name: str | None) -> str:
    """The name is only shown back to its owner; the object key is made of UUIDs."""
    last = re.split(r"[/\\]", name or "")[-1]
    printable = "".join(c for c in last if c.isprintable()).strip()
    return printable[:MAX_FILENAME_LENGTH] or "recording"
