"""Pictures for docs/12-how-the-model-works.md, drawn from one real recording.

uv run python -m birdsound_ml.training.model_figures
"""

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.patches import Rectangle

from audio_core.config import PreprocessingConfig
from audio_core.features import FeatureExtractor
from audio_core.io import decode
from audio_core.windows import make_windows
from birdsound_ml.config import load_preprocessing
from birdsound_ml.data.manifest import audio_path, load_recordings
from birdsound_ml.plotting import save, show_mel, use_style

# Licence without "ND": the figures are derived works and the repository is public
SOURCE_ID, START_S = "XC130201", 40.0
QUIETER_DB = 25


def receptive_field(blocks: int) -> int:
    """Side of the input square that one output cell sees after ``blocks`` conv + pool pairs."""
    size, step = 1, 1
    for _ in range(blocks):
        size += 2 * step  # a 3x3 convolution adds one cell on each side
        size += step  # pooling joins two neighbours
        step *= 2  # and doubles the distance between cells
    return size


def draw_receptive_fields(
    feature: npt.NDArray[np.floating], config: PreprocessingConfig
) -> plt.Figure:
    figure, ax = plt.subplots(figsize=(8, 3.6))
    show_mel(ax, feature, config, vmin=-60, vmax=0)
    seconds_per_frame = config.hop_length / config.sample_rate
    # In a row over the song, each square around the same height
    for block, centre_s in enumerate((0.45, 1.05, 1.75, 2.75), start=1):
        side = receptive_field(block)
        width = side * seconds_per_frame
        corner = (centre_s - width / 2, 78 - side / 2)
        ax.add_patch(Rectangle(corner, width, side, fill=False, edgecolor="white", linewidth=1.8))
        ax.annotate(
            f"блок {block}\n{side}×{side}",
            (centre_s, 78 + side / 2),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            color="white",
            fontsize=8,
        )
    ax.set(xlabel="час, с", ylabel="частота, кГц")
    ax.set_title("Скільки спектрограми бачить одна клітинка після кожного блоку")
    return figure


def draw_peak_subtraction(
    signal: npt.NDArray[np.float32], config: PreprocessingConfig
) -> plt.Figure:
    quieter = signal * 10 ** (-QUIETER_DB / 20)
    before = FeatureExtractor(config)(np.stack([signal, quieter])).numpy()[:, 0]
    after = before - before.max(axis=(1, 2), keepdims=True)
    figure, axes = plt.subplots(2, 2, figsize=(8, 4.6), sharex=True, sharey=True)
    columns = ("Запис як є", f"Той самий запис, тихіший на {QUIETER_DB} дБ")
    rows = (("до: дБ від сталого рівня", before), ("після: дБ від піка вікна", after))
    for axes_row, (label, features) in zip(axes, rows, strict=True):
        for ax, feature, title in zip(axes_row, features, columns, strict=True):
            low, high = float(features.max()) - 70, float(features.max())
            image = show_mel(ax, feature, config, vmin=low, vmax=high)
            if label.startswith("до"):
                ax.set_title(title)
            else:
                ax.set_xlabel("час, с")
        axes_row[0].set_ylabel("частота, кГц")
        figure.colorbar(image, ax=axes_row, label=label)
    return figure


def main() -> int:
    use_style()
    config = load_preprocessing()
    row = load_recordings().set_index("source_id").loc[SOURCE_ID]
    if "ND" in row["license"]:
        raise ValueError(f"{SOURCE_ID}: the licence does not allow derived works")
    windows, starts = make_windows(decode(audio_path(str(row["local_path"]))), config)
    signal = windows[int(np.abs(starts - START_S).argmin())]
    feature = FeatureExtractor(config)(signal[None]).numpy()[0, 0]
    print(save(draw_receptive_fields(feature - feature.max(), config), "model_1_receptive_field"))
    print(save(draw_peak_subtraction(signal, config), "model_2_peak"))
    print("credit:", row["attribution"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
