"""How the quality falls when the background gets louder (P4-T2).

    uv run python -m birdsound_ml.evaluation.robustness ml/runs/<id> [ml/runs/<id> ...]

Every validation window is mixed with a random noise window of the same split at a given SNR,
always the same one, so that all models hear the same. Thresholds come from the clean windows:
a deployed model does not know how noisy the next recording is.

Output: ``ml/reports/robustness.csv`` and ``ml/reports/figures/robustness.png``.
"""

import argparse
import logging
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch

from audio_core.config import PreprocessingConfig
from audio_core.features import normalise
from birdsound_ml.data.feature_cache import open_cache
from birdsound_ml.data.manifest import load_noise, load_recordings
from birdsound_ml.data.species import load_species
from birdsound_ml.evaluation.metrics import (
    macro_average_precision,
    per_class_scores,
    pick_thresholds,
)
from birdsound_ml.paths import REPORTS_DIR
from birdsound_ml.plotting import AQUA, BLUE, INK, ORANGE, YELLOW, save, use_style
from birdsound_ml.training.augment import mix_background
from birdsound_ml.training.checkpoint import load_checkpoint
from birdsound_ml.training.config import load_train_config
from birdsound_ml.training.dataset import CachedWindowDataset
from birdsound_ml.training.device import default_device
from birdsound_ml.training.loop import Batch, Predictions, batches, predict

SNR_DB = (20.0, 10.0, 5.0, 0.0, -5.0)
TABLE = REPORTS_DIR / "robustness.csv"
SEED = 0

logger = logging.getLogger(__name__)


def noisy(
    loader: Iterable[Batch],
    noise: torch.Tensor,
    config: PreprocessingConfig,
    snr_db: float | None,
) -> Iterator[Batch]:
    """Model input from raw decibels. ``None``: nothing is added."""
    random = torch.Generator().manual_seed(SEED)
    for features, target, mask in loader:
        picks = torch.randint(len(noise), (len(features),), generator=random)
        if snr_db is not None:
            snr = torch.full((len(features),), snr_db)
            features = mix_background(features, noise[picks].float(), snr)
        yield normalise(features, config), target, mask


def scores(results: Sequence[Predictions]) -> pd.DataFrame:
    """One row per element of ``results``; the first one is clean and gives the thresholds."""
    clean = results[0]
    thresholds = pick_thresholds(clean.probabilities, clean.targets, clean.masks)
    return pd.DataFrame(
        {
            "macro_f1": per_class_scores(r.probabilities, r.targets, r.masks, thresholds).macro_f1,
            "macro_map": macro_average_precision(r.probabilities, r.targets, r.masks),
        }
        for r in results
    )


def measure(run_dir: Path, *, device: str) -> pd.DataFrame:
    checkpoint = load_checkpoint(run_dir / "best.pt")
    train_config = load_train_config(run_dir / "config.yaml")
    config = checkpoint.preprocessing
    cache = open_cache(
        load_recordings(), load_noise(), load_species(), config, train_config.strategy
    )
    dataset = CachedWindowDataset(cache, checkpoint.labels, "val", raw=True)
    noise = dataset.noise_bank()
    model = checkpoint.model.to(device)
    levels = (None, *SNR_DB)
    results = [
        predict(
            model, noisy(batches(dataset, 64), noise, config, snr), checkpoint.objective, device
        )
        for snr in levels
    ]
    table = scores(results)
    table.insert(0, "name", train_config.name)
    table.insert(1, "snr_db", ["clean" if snr is None else f"{snr:g}" for snr in levels])
    return table


def draw(table: pd.DataFrame) -> plt.Figure:
    figure, ax = plt.subplots(figsize=(6.2, 3.6))
    colours = (BLUE, ORANGE, AQUA, YELLOW, INK)
    for colour, (name, rows) in zip(colours, table.groupby("name", sort=False), strict=False):
        ax.plot(range(len(rows)), rows["macro_f1"], "o-", color=colour, label=name, markersize=5)
    ticks = list(dict.fromkeys(table["snr_db"]))
    ax.set_xticks(range(len(ticks)), ["без шуму" if t == "clean" else f"{t} дБ" for t in ticks])
    ax.set(
        title="Що додає фоновий шум",
        xlabel="наскільки птах гучніший за доданий шум (SNR)",
        ylabel="macro-F1 на val (вікна)",
        ylim=(0, 1),
    )
    ax.legend()
    return figure


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Quality against the level of added noise")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parts = []
    for run_dir in args.runs:
        parts.append(measure(run_dir, device=args.device))
        logger.info("%s\n%s", run_dir.name, parts[-1].round(3).to_string(index=False))
    table = pd.concat(parts, ignore_index=True)
    table.round(4).to_csv(TABLE, index=False)
    use_style()
    save(draw(table), "robustness")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
