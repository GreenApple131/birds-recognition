"""Audio decoding through the ffmpeg CLI: the one decoder and resampler for training and serving.

Different libraries decode the same MP3 to a different number of samples and resample with
different filters, so a second code path would be training/serving skew (ADR-0010).

Uploaded files are untrusted. ffmpeg guesses the format from the content, and formats such as
playlists make it open other files and URLs, hence the demuxer and protocol whitelists.
"""

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

TARGET_SAMPLE_RATE = 32_000

# Demuxer names as ffmpeg spells them; "matroska,webm" is the browser's MediaRecorder
_DEMUXERS = "wav,mp3,ogg,flac,aac,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm"
_INPUT_LIMITS = ["-protocol_whitelist", "file", "-format_whitelist", _DEMUXERS]


class AudioError(Exception):
    """Base class: this audio cannot be used, and retrying will not help."""


class UnsupportedMedia(AudioError):
    """ffprobe does not recognise the file as audio in a supported container."""


class DecodeError(AudioError):
    """The file was accepted, but decoding it failed."""


class AudioTooLong(AudioError):
    """The recording is longer than the caller allows."""


@dataclass(frozen=True)
class AudioInfo:
    """What the container claims about its first audio stream."""

    container: str
    codec: str
    sample_rate: int
    channels: int
    duration_s: float | None  # browser recordings (WebM) often do not carry it


def probe(path: Path, *, timeout_s: float = 10.0) -> AudioInfo:
    """Read stream properties without decoding. The content decides, not the extension."""
    _require_file(path)
    command = ["ffprobe", "-v", "error", *_INPUT_LIMITS, "-of", "json"]
    command += ["-show_format", "-show_streams", "-select_streams", "a:0", _url(path)]
    try:
        result = subprocess.run(
            command, capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout_s
        )
    except subprocess.TimeoutExpired as exc:
        raise UnsupportedMedia(f"ffprobe timed out after {timeout_s} s") from exc
    if result.returncode != 0:
        raise UnsupportedMedia(_reason(result.stderr))
    report: dict[str, Any] = json.loads(result.stdout)
    if not report.get("streams"):
        raise UnsupportedMedia("no audio stream in the file")
    stream, container = report["streams"][0], report["format"]
    duration = stream.get("duration") or container.get("duration")
    return AudioInfo(
        container=container["format_name"],
        codec=stream.get("codec_name", "unknown"),
        sample_rate=int(stream["sample_rate"]),
        channels=int(stream["channels"]),
        duration_s=None if duration is None else float(duration),
    )


def decode(
    path: Path,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    max_duration_s: float | None = None,
    timeout_s: float = 60.0,
) -> npt.NDArray[np.float32]:
    """Decode to mono float32 PCM at ``sample_rate``.

    ``max_duration_s`` is enforced on the decoded samples, because the duration in the header
    can be absent or false: a small crafted file must not expand to gigabytes in memory.
    """
    _require_file(path)
    command = ["ffmpeg", "-v", "error", "-nostdin", *_INPUT_LIMITS, "-i", _url(path)]
    # A bare `-ac 1` averages the channels of integer sources but sums them with a gain of
    # 0.707 for float ones (MP3, AAC): the same stereo recording would be 3 dB louder as MP3
    # than as WAV. rematrix_maxval=1 makes it the average for both.
    # Small frames first: a FLAC of 8 KB may declare a rate of 20 Hz and hold frames of half an
    # hour, and resampling one such frame takes gigabytes before any output limit applies.
    to_mono = f"asetnsamples=n=256:p=0,aresample={sample_rate}:ochl=mono:rematrix_maxval=1.0"
    command += ["-map", "0:a:0", "-af", to_mono, "-ac", "1", "-ar", str(sample_rate)]
    if max_duration_s is not None:
        # Cap the bytes that ffmpeg writes. `-t` trusts the timestamps in the file, and a
        # filter such as atrim starts counting again whenever the file changes its format.
        # One second extra shows that the limit is exceeded.
        command += ["-fs", str(round((max_duration_s + 1.0) * sample_rate) * 4)]
    command += ["-f", "f32le", "-"]
    try:
        result = subprocess.run(
            command, capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout_s
        )
    except subprocess.TimeoutExpired as exc:
        raise DecodeError(f"ffmpeg timed out after {timeout_s} s") from exc
    if result.returncode != 0:
        raise DecodeError(_reason(result.stderr))
    signal = np.frombuffer(result.stdout, dtype="<f4").astype(np.float32)
    if signal.size == 0:
        raise DecodeError("the file contains no decodable audio")
    # Lossy codecs pad the end by up to a few frames: do not reject a recording for that
    if max_duration_s is not None and signal.size > (max_duration_s + 0.1) * sample_rate:
        raise AudioTooLong(f"the recording is longer than {max_duration_s} s")
    return signal


def make_preview(path: Path, target: Path, *, timeout_s: float = 60.0) -> None:
    """A small mono MP3 that every browser can play, whatever was uploaded.

    Without the tags of the original: phones write the place of the recording into them.
    """
    _require_file(path)
    command = ["ffmpeg", "-v", "error", "-nostdin", "-y", *_INPUT_LIMITS, "-i", _url(path)]
    command += ["-map", "0:a:0", "-map_metadata", "-1", "-map_chapters", "-1"]
    command += ["-ac", "1", "-ar", "44100", "-b:a", "96k", "-f", "mp3", _url(target)]
    try:
        result = subprocess.run(
            command, capture_output=True, stdin=subprocess.DEVNULL, timeout=timeout_s
        )
    except subprocess.TimeoutExpired as exc:
        raise DecodeError(f"ffmpeg timed out after {timeout_s} s") from exc
    if result.returncode != 0:
        raise DecodeError(_reason(result.stderr))


def _require_file(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)


def _url(path: Path) -> str:
    """``file:`` keeps names such as ``-y.mp3`` or ``http:x.mp3`` from being interpreted."""
    return f"file:{path}"


def _reason(stderr: bytes) -> str:
    lines = stderr.decode("utf-8", errors="replace").strip().splitlines()
    return lines[-1] if lines else "ffmpeg gave no reason"
