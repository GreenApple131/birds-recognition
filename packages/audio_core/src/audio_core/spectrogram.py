"""Spectrogram of a recording as a PNG for the pages: flat (P6-T6) and in 3D (P7-T9)."""

import io
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from PIL import Image

from audio_core.config import PreprocessingConfig
from audio_core.features import overview

HEIGHT_PX = 256
MAX_WIDTH_PX = 4000
RANGE_DB = 70.0
# The brightest colour is not the maximum: one click of the microphone would darken all the rest
TOP_PERCENTILE = 99.9

# static/scene/scene.js holds the same colours: it reads the loudness back from the picture.
# Black → purple → orange → pale yellow, brightness grows evenly ("magma" of matplotlib)
_COLOURS = (
    (0, 0, 4),
    (28, 16, 68),
    (79, 18, 123),
    (129, 37, 129),
    (181, 54, 122),
    (229, 80, 100),
    (251, 135, 97),
    (254, 194, 135),
    (252, 253, 191),
)


class Spectrogram(NamedTuple):
    png: bytes
    px_per_second: float  # places detections over the picture


def draw_spectrogram(signal: npt.NDArray[np.float32], config: PreprocessingConfig) -> Spectrogram:
    """No axes: the page draws them, in its own font and at its own zoom."""
    picture = overview(signal, config, max_columns=MAX_WIDTH_PX)
    top = float(np.percentile(picture.decibels, TOP_PERCENTILE))
    share = np.clip((picture.decibels - top) / RANGE_DB + 1.0, 0.0, 1.0)
    # high frequencies on top; one byte per pixel, an index into the palette
    pixels = np.round(share[::-1] * 255).astype(np.uint8)
    image = Image.fromarray(pixels).convert("L")
    image = image.resize((image.width, HEIGHT_PX), Image.Resampling.NEAREST)
    image.putpalette(_palette())
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return Spectrogram(buffer.getvalue(), picture.columns_per_s)


def _palette() -> list[int]:
    positions = np.linspace(0, 255, len(_COLOURS))
    channels = [np.interp(np.arange(256), positions, c) for c in zip(*_COLOURS, strict=True)]
    return [int(v) for v in np.round(np.stack(channels, axis=1)).ravel()]
