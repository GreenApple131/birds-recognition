"""audio_core.io: the one decoder for training and serving (ADR-0010)."""

import subprocess
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from audio_core.io import AudioTooLong, DecodeError, UnsupportedMedia, decode, probe

REAL_RUN = subprocess.run
FORMATS = ["a.wav", "a.mp3", "a.m4a", "a.ogg", "a.flac"]


def dominant_hz(signal: np.ndarray, sample_rate: int) -> float:
    spectrum = np.abs(np.fft.rfft(signal * np.hanning(len(signal))))
    return float(np.argmax(spectrum) * sample_rate / len(signal))


@pytest.mark.parametrize("name", FORMATS)
def test_every_supported_format_decodes_to_the_same_tone(make_audio, name: str) -> None:
    signal = decode(make_audio(name, freq=1000))
    assert signal.dtype == np.float32
    assert signal.ndim == 1
    assert dominant_hz(signal, 32_000) == pytest.approx(1000, abs=2)
    # Lossy codecs may add up to a frame or two of padding, never a noticeable amount
    assert len(signal) == pytest.approx(64_000, abs=3_000)


def test_resampling_keeps_the_duration(make_audio) -> None:
    signal = decode(make_audio("a.wav", seconds=2.0, sample_rate=44_100))
    assert abs(len(signal) - 64_000) <= 1


@pytest.mark.parametrize("codec", ["pcm_f32le", "pcm_s16le"])
def test_stereo_is_mixed_down_to_the_average_of_the_channels(tmp_path: Path, codec: str) -> None:
    path = tmp_path / "stereo.wav"
    # left = +0.5, right = -0.1: any "take the first channel" shortcut gives 0.5
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "aevalsrc=0.5|-0.1:s=32000:d=1"]
    command += ["-c:a", codec, str(path)]
    subprocess.run(command, check=True)
    assert decode(path) == pytest.approx(np.full(32_000, 0.2), abs=1e-4)


def test_frequencies_above_nyquist_are_removed_not_folded(make_audio) -> None:
    """18 kHz cannot exist at 32 kHz; without an anti-aliasing filter it would appear at 14 kHz."""
    inside = decode(make_audio("in.wav", freq=10_000))[4_000:-4_000]
    outside = decode(make_audio("out.wav", freq=18_000))[4_000:-4_000]
    assert np.sqrt(np.mean(outside**2)) < 1e-3 * np.sqrt(np.mean(inside**2))


@pytest.mark.parametrize("name", FORMATS)
def test_probe_reports_the_source_properties(make_audio, name: str) -> None:
    info = probe(make_audio(name, seconds=2.0, sample_rate=48_000, channels=2))
    assert info.sample_rate == 48_000
    assert info.channels == 2
    assert info.duration_s == pytest.approx(2.0, abs=0.1)


def test_probe_reports_codec_and_container(make_audio) -> None:
    info = probe(make_audio("a.m4a"))
    assert info.codec == "aac"
    assert "m4a" in info.container.split(",")


def test_text_renamed_to_mp3_is_unsupported(tmp_path: Path) -> None:
    path = tmp_path / "notes.mp3"
    path.write_text("this is not audio\n" * 100)
    with pytest.raises(UnsupportedMedia):
        probe(path)


def test_video_without_sound_is_unsupported(tmp_path: Path) -> None:
    path = tmp_path / "silent.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:duration=1", str(path)],
        check=True,
    )
    with pytest.raises(UnsupportedMedia, match="no audio"):
        probe(path)


def test_playlist_cannot_pull_in_other_files(make_audio, tmp_path: Path) -> None:
    """An uploaded playlist would make ffmpeg open any file (or URL) that it names."""
    playlist = tmp_path / "evil.m3u8"
    segment = make_audio("private.ts", extra=["-c:a", "aac"])
    playlist.write_text(
        "#EXTM3U\n#EXT-X-TARGETDURATION:2\n#EXTINF:2.0,\n" + str(segment) + "\n#EXT-X-ENDLIST\n"
    )
    with pytest.raises(UnsupportedMedia):
        probe(playlist)
    with pytest.raises(DecodeError):
        decode(playlist)


def test_recognised_but_damaged_file_is_a_decode_error(make_audio) -> None:
    path = make_audio("a.flac")
    stream_info = path.read_bytes()[:42]  # "fLaC" + STREAMINFO: ffprobe is happy with this
    path.write_bytes(stream_info + b"\x00" * 5_000)
    with pytest.raises(DecodeError):
        decode(path)


def test_missing_file_is_reported_as_such(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        probe(tmp_path / "nope.wav")
    with pytest.raises(FileNotFoundError):
        decode(tmp_path / "nope.wav")


def test_recording_over_the_limit_is_rejected(make_audio) -> None:
    path = make_audio("a.wav", seconds=3.0)
    with pytest.raises(AudioTooLong):
        decode(path, max_duration_s=2.0)
    assert len(decode(path, max_duration_s=3.0)) == 96_000


def frozen_clock(tmp_path: Path, make_audio) -> Path:
    """Every packet claims to start at zero, so a limit on timestamps is never reached."""
    path = tmp_path / "frozen_clock.mkv"
    command = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=30"]
    command += ["-af", "asetpts=0", "-c:a", "pcm_s16le", str(path)]
    subprocess.run(command, check=True)
    return path


def changing_sample_rate(tmp_path: Path, make_audio) -> Path:
    """Each switch makes ffmpeg rebuild its filters, which resets any counter inside them."""
    parts = [
        make_audio(f"{rate}.mp3", seconds=1.5, sample_rate=rate, extra=["-write_xing", "0"])
        for rate in (44_100, 48_000)
    ]
    path = tmp_path / "patchwork.mp3"
    path.write_bytes(b"".join(part.read_bytes() for part in parts) * 10)
    return path


def slow_flac(tmp_path: Path, make_audio) -> Path:
    """8 KB that declare 20 Hz: each frame lasts 27 minutes and resamples to 200 MB."""
    wav, path = tmp_path / "slow.wav", tmp_path / "slow.flac"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(20)
        f.writeframes(b"\x00\x10" * 60_000)
    command = ["ffmpeg", "-v", "error", "-i", str(wav), "-c:a", "flac"]
    command += ["-frame_size", "32768", "-strict", "-2", str(path)]
    subprocess.run(command, check=True)
    return path


@pytest.mark.parametrize("craft", [frozen_clock, changing_sample_rate, slow_flac])
def test_crafted_file_cannot_get_past_the_limit(tmp_path: Path, make_audio, craft) -> None:
    path = craft(tmp_path, make_audio)
    # The point is memory: ffmpeg must stop at the limit, not hand over everything first
    outputs: list[bytes] = []

    def recording_run(*args, **kwargs):
        result = REAL_RUN(*args, **kwargs)
        outputs.append(result.stdout)
        return result

    with patch("audio_core.io.subprocess.run", recording_run), pytest.raises(AudioTooLong):
        decode(path, max_duration_s=2.0)
    assert len(outputs[0]) <= 2_000_000  # the limit is 0.4 MB, one small frame may overshoot it


def test_hung_decoder_is_killed(make_audio) -> None:
    with pytest.raises(DecodeError, match="timed out"):
        decode(make_audio("a.wav", seconds=60), timeout_s=0.001)
