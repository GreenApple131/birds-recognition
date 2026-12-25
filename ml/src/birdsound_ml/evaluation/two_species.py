"""Does a model hear two birds that sing at the same time? (P4-T6, ADR-0005)

    uv run python -m birdsound_ml.evaluation.two_species ml/runs/<id> [ml/runs/<id> ...]

Two validation windows of different species are mixed at equal energy; every model hears the
same pairs. Real recordings cannot answer this question: their background species are listed,
but often too quiet to hear. Thresholds come from the windows as they are, before mixing.
"""

import argparse
import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from audio_core.features import normalise
from birdsound_ml.data.feature_cache import open_cache
from birdsound_ml.data.manifest import load_noise, load_recordings
from birdsound_ml.data.species import load_species
from birdsound_ml.evaluation.metrics import pick_thresholds
from birdsound_ml.training.augment import mix_background
from birdsound_ml.training.checkpoint import load_checkpoint
from birdsound_ml.training.config import load_train_config
from birdsound_ml.training.dataset import CachedWindowDataset
from birdsound_ml.training.device import default_device
from birdsound_ml.training.loop import Batch, batches, predict

PAIRS = 2000
SEED = 0

logger = logging.getLogger(__name__)


def pick_pairs(species: torch.Tensor, count: int, *, seed: int) -> tuple[torch.Tensor, ...]:
    """Indices of two windows with different species; ``-1`` marks windows without a bird."""
    random = torch.Generator().manual_seed(seed)
    birds = torch.nonzero(species >= 0).flatten()
    draws = birds[torch.randint(len(birds), (count * 20, 2), generator=random)]
    different = draws[species[draws[:, 0]] != species[draws[:, 1]]][:count]
    return different[:, 0], different[:, 1]


def found_together(
    mixed: npt.NDArray[np.floating],
    alone: npt.NDArray[np.floating],
    species: npt.NDArray[np.integer],
    first: npt.NDArray[np.integer],
    second: npt.NDArray[np.integer],
    thresholds: npt.NDArray[np.floating],
) -> dict[str, float]:
    """Shares of pairs in which both, one or none of the two species passes its threshold."""
    rows = np.arange(len(mixed))
    a, b = species[first], species[second]
    hits = (mixed[rows, a] >= thresholds[a]).astype(int) + (mixed[rows, b] >= thresholds[b])
    known = (alone[first, a] >= thresholds[a]) & (alone[second, b] >= thresholds[b])
    return {
        "both": float((hits == 2).mean()),
        "one": float((hits == 1).mean()),
        "none": float((hits == 0).mean()),
        "both_if_each_known_alone": float((hits[known] == 2).mean()),
    }


def measure(run_dir: Path, *, device: str) -> dict[str, object]:
    checkpoint = load_checkpoint(run_dir / "best.pt")
    train_config = load_train_config(run_dir / "config.yaml")
    config = checkpoint.preprocessing
    cache = open_cache(
        load_recordings(), load_noise(), load_species(), config, train_config.strategy
    )
    dataset = CachedWindowDataset(cache, checkpoint.labels, "val", raw=True)
    features, targets, masks = (torch.cat(p) for p in zip(*batches(dataset, 64), strict=True))
    has_bird = targets.sum(1) > 0
    species = torch.where(has_bird, targets.argmax(1), -1)
    first, second = pick_pairs(species, PAIRS, seed=SEED)

    def windows() -> Iterator[Batch]:
        for part in torch.arange(len(features)).split(64):
            yield normalise(features[part].float(), config), targets[part], masks[part]

    def mixes() -> Iterator[Batch]:
        for i, j in zip(first.split(64), second.split(64), strict=True):
            both = mix_background(features[i].float(), features[j].float(), torch.zeros(len(i)))
            yield normalise(both, config), targets[i], masks[i]

    model = checkpoint.model.to(device)
    clean = predict(model, windows(), checkpoint.objective, device)
    mixed = predict(model, mixes(), checkpoint.objective, device)
    thresholds = pick_thresholds(clean.probabilities, clean.targets, clean.masks)
    shares = found_together(
        mixed.probabilities,
        clean.probabilities,
        species.numpy(),
        first.numpy(),
        second.numpy(),
        np.asarray(thresholds),
    )
    return {"name": train_config.name, **shares}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Two species in one window")
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    table = pd.DataFrame([measure(run, device=args.device) for run in args.runs])
    print(table.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
