"""One look for every figure in ml/reports/ and the notebooks."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.image import AxesImage
from PIL import Image

from audio_core.config import PreprocessingConfig
from birdsound_ml.data.window_selection import mel_centres_hz
from birdsound_ml.paths import REPORTS_DIR

FIGURES_DIR = REPORTS_DIR / "figures"

# Colour-blind safe in this order. A colour belongs to the entity, never to its rank.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
SPLIT_COLOURS = {"train": BLUE, "val": ORANGE, "test": AQUA}
# Loudness maps to lightness evenly, so equal steps in dB look like equal steps
SPECTROGRAM_CMAP = "magma"


def use_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 110,
            "savefig.bbox": "tight",
            "figure.constrained_layout.use": True,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.titlelocation": "left",
            "axes.titleweight": "bold",
            "axes.labelcolor": MUTED,
            "axes.edgecolor": GRID,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.axisbelow": True,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": INK,
            "lines.linewidth": 1.8,
            "legend.frameon": False,
        }
    )


def save(figure: Figure, name: str, *, dpi: int = 110, directory: Path = FIGURES_DIR) -> Path:
    """Write a PNG with a palette of 256 colours: a third of the size, and git keeps it all."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.png"
    figure.savefig(path, dpi=dpi)
    with Image.open(path) as image:
        small = image.convert("RGB").quantize(256)
    small.save(path, optimize=True)
    return path


def show_mel(
    ax: Axes,
    feature: npt.NDArray[np.floating],
    config: PreprocessingConfig,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
    ticks_hz: tuple[int, ...] = (500, 1000, 2000, 4000, 8000),
) -> AxesImage:
    """Draw ``[mel, time]`` with frequencies in kHz on the mel-spaced axis."""
    seconds = feature.shape[1] * config.hop_length / config.sample_rate
    image = ax.imshow(
        feature,
        origin="lower",
        aspect="auto",
        cmap=SPECTROGRAM_CMAP,
        extent=(0, seconds, -0.5, feature.shape[0] - 0.5),
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    centres = mel_centres_hz(config)
    ax.set_yticks(
        np.interp(ticks_hz, centres, np.arange(len(centres))), [f"{f / 1000:g}" for f in ticks_hz]
    )
    ax.grid(visible=False)
    return image
