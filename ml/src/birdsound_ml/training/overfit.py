"""Can the model learn one batch by heart? The cheapest test that training works at all.

    uv run python -m birdsound_ml.training.overfit [--steps 300] [--device mps]

64 real windows, the same in every step. If the loss does not reach ~0, the bug is in the
model, the loss, the labels or the optimiser: there is no point in training for hours.
"""

import argparse
import logging
import time

import torch
from torch.utils.data import DataLoader

from birdsound_ml.config import load_preprocessing
from birdsound_ml.data.feature_cache import DEFAULT_STRATEGY, open_cache
from birdsound_ml.data.manifest import load_noise, load_recordings
from birdsound_ml.data.species import load_species
from birdsound_ml.training.dataset import CachedWindowDataset, balanced_sampler
from birdsound_ml.training.loss import masked_bce
from birdsound_ml.training.model import BirdCNN

logger = logging.getLogger(__name__)

TARGET_LOSS = 0.01

type Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def overfit_batch(
    model: torch.nn.Module, batch: Batch, *, steps: int, target_loss: float = TARGET_LOSS
) -> list[float]:
    """Train on one batch until ``target_loss`` or for ``steps``. Returns the loss per step."""
    features, target, mask = batch
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    model.train()
    losses: list[float] = []
    while len(losses) < steps and (not losses or losses[-1] >= target_loss):
        optimizer.zero_grad()
        loss = masked_bce(model(features), target, mask)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Overfit one batch of real windows (P3-T2)")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    torch.manual_seed(42)
    species = load_species()
    cache = open_cache(
        load_recordings(), load_noise(), species, load_preprocessing(), DEFAULT_STRATEGY
    )
    dataset = CachedWindowDataset(cache, [s.code for s in species], "train")
    loader = DataLoader(dataset, batch_size=64, sampler=balanced_sampler(dataset, 64))
    features, target, mask = (part.to(args.device) for part in next(iter(loader)))

    started = time.monotonic()
    losses = overfit_batch(
        BirdCNN(len(species)).to(args.device), (features, target, mask), steps=args.steps
    )
    for step in sorted({1, 10, 25, 50, 100, 200, len(losses)}):
        if step <= len(losses):
            logger.info("step %3d: loss %.4f", step, losses[step - 1])
    passed = losses[-1] < TARGET_LOSS
    logger.info(
        "%s in %.0f s on %s", "OK" if passed else "FAILED", time.monotonic() - started, args.device
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
