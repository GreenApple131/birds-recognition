"""P6-T6: the picture of a recording and the MP3 copy."""

import io
import json
import re
import subprocess
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from audio_core.config import PreprocessingConfig
from audio_core.features import FeatureExtractor, overview
from audio_core.io import decode, make_preview
from audio_core.mel import band_frequencies
from audio_core.spectrogram import _COLOURS, draw_spectrogram

AudioFactory = Callable[..., Path]
CONFIG = PreprocessingConfig()
RATE = CONFIG.sample_rate
ROOT = Path(__file__).parents[2]


def _noise(seconds: float) -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.normal(0, 0.05, round(seconds * RATE)).astype(np.float32)


def test_overview_equals_the_features_of_the_model() -> None:
    signal = _noise(CONFIG.window_s)
    whole = overview(signal, CONFIG, max_columns=10_000).decibels
    window = FeatureExtractor(CONFIG)(signal[None])[0, 0].numpy()

    np.testing.assert_allclose(whole, window[:, : whole.shape[1]], atol=1e-3)


def test_blocks_leave_no_seams() -> None:
    """Computed in blocks of 10 s, a steady tone must look the same at their borders."""
    t = np.arange(25 * RATE) / RATE
    tone = (0.1 * np.sin(2 * np.pi * 4000 * t)).astype(np.float32)
    loudest = overview(tone, CONFIG, max_columns=10_000).decibels.max(axis=0)

    assert np.ptp(loudest[10:-10]) < 0.01


def test_short_chirp_survives_the_shrinking() -> None:
    signal = (_noise(600) * 0.01).astype(np.float32)
    at = round(300.0 * RATE)
    signal[at : at + 1600] += np.sin(2 * np.pi * 5000 * np.arange(1600) / RATE)
    picture = overview(signal, CONFIG, max_columns=1000)
    column = int(picture.decibels.max(axis=0).argmax())

    assert column / picture.columns_per_s == pytest.approx(300, abs=1 / picture.columns_per_s)


@pytest.mark.parametrize("seconds", [1.0, 41.3, 600.0])
def test_png_size_and_scale(seconds: float) -> None:
    """DoD: at most 4000 px and 2 MB for ten minutes, the scale is right within 1 %. Noise is
    the worst case for compression."""
    png, px_per_second = draw_spectrogram(_noise(seconds), CONFIG)
    image = Image.open(io.BytesIO(png))

    assert image.height == 256
    assert image.width <= 4000
    assert image.width / px_per_second == pytest.approx(seconds, rel=0.01)
    assert len(png) <= 2 * 1024 * 1024


def test_high_frequencies_are_on_top() -> None:
    t = np.arange(2 * RATE) / RATE
    tone = np.sin(2 * np.pi * 12_000 * t).astype(np.float32)
    image = Image.open(io.BytesIO(draw_spectrogram(tone, CONFIG).png)).convert("L")
    rows = np.asarray(image).mean(axis=1)

    assert rows.argmax() < 40


@pytest.mark.parametrize("hz", [500, 1000, 4000, 8000, 12_000])
def test_axis_marks_a_tone_where_the_picture_shows_it(hz: int) -> None:
    t = np.arange(RATE) / RATE
    tone = np.sin(2 * np.pi * hz * t).astype(np.float32)
    band = overview(tone, CONFIG, max_columns=1000).decibels.mean(axis=1).argmax()

    frequencies = np.array(band_frequencies(CONFIG))
    assert len(frequencies) == CONFIG.n_mels
    assert np.abs(frequencies - hz).argmin() == band


def test_scene_reads_the_loudness_back_from_the_colours() -> None:
    """scene/scene.js takes the height from red + green + blue, so the sum must only grow."""
    script = (ROOT / "apps/web/static/scene/scene.js").read_text(encoding="utf-8")
    found = re.search(r"const COLOURS = (\[.*?\]);", script, re.DOTALL)
    assert found is not None
    colours = json.loads(re.sub(r",\s*\]$", "]", found[1]))
    assert colours == [list(colour) for colour in _COLOURS]
    sums = [sum(colour) for colour in colours]
    assert sums == sorted(set(sums))


def test_silence_is_drawn_too() -> None:
    assert draw_spectrogram(np.zeros(RATE, dtype=np.float32), CONFIG).png


def test_preview_is_mp3_without_tags(make_audio: AudioFactory, tmp_path: Path) -> None:
    extra = ["-metadata", "title=my garden", "-metadata", "location=+50.45+30.52/"]
    source = make_audio("a.m4a", seconds=3.0, channels=2, extra=extra)
    target = tmp_path / "preview.mp3"
    make_preview(source, target)

    command = ["ffprobe", "-v", "error", "-of", "json", "-show_format", str(target)]
    report = json.loads(subprocess.run(command, capture_output=True, check=True).stdout)["format"]
    assert report["format_name"] == "mp3"
    assert not {"title", "location"} & set(report.get("tags", {}))
    assert decode(target).size / RATE == pytest.approx(3.0, abs=0.1)
