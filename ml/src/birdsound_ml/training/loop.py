"""The training loop (P3-T3): AdamW + OneCycle, early stopping on validation macro-mAP.

Everything about a run lands in its directory, with or without MLflow:
    config.yaml     the full TrainConfig
    meta.json       code, data and preprocessing versions, the result
    history.jsonl   one line per epoch
    best.pt         checkpoint of the best epoch
    last.pt         state after the last epoch, only while the run is unfinished: calling
                    ``train`` again with the same directory continues from it
"""

import json
import logging
import math
import random
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import DataLoader

from birdsound_ml.data.feature_cache import FeatureCache
from birdsound_ml.evaluation.metrics import macro_average_precision
from birdsound_ml.training.augment import Augmenter
from birdsound_ml.training.checkpoint import save_checkpoint
from birdsound_ml.training.config import TrainConfig, load_train_config, save_train_config
from birdsound_ml.training.dataset import CachedWindowDataset, balanced_sampler
from birdsound_ml.training.loss import Objective
from birdsound_ml.training.model import build_model, head_parameters
from birdsound_ml.training.progress import Progress, Stateful, load_progress, save_progress
from birdsound_ml.training.provenance import provenance

logger = logging.getLogger(__name__)

type Batch = tuple[torch.Tensor, torch.Tensor, torch.Tensor]
type Batches = DataLoader[Batch]


@dataclass(frozen=True)
class TrainResult:
    best_epoch: int
    best_score: float  # validation macro-mAP over windows


@dataclass(frozen=True)
class Predictions:
    """Model outputs for a whole split, ``[windows, classes]``."""

    logits: npt.NDArray[np.float32]
    targets: npt.NDArray[np.float32]
    masks: npt.NDArray[np.float32]
    objective: Objective

    @property
    def probabilities(self) -> npt.NDArray[np.float32]:
        result: npt.NDArray[np.float32] = self.objective.probabilities(
            torch.from_numpy(self.logits)
        ).numpy()
        return result

    @property
    def loss(self) -> float:
        parts = (torch.from_numpy(a) for a in (self.logits, self.targets, self.masks))
        return self.objective.loss(*parts).item()


def train(
    config: TrainConfig,
    cache: FeatureCache,
    codes: list[str],
    *,
    device: str,
    run_dir: Path,
    workers: int = 0,
) -> TrainResult:
    """Train one model, or finish an interrupted run if ``run_dir`` holds one.

    On the CPU the same config and data give the same numbers, with or without a pause.
    """
    state_file = run_dir / "last.pt"
    unfinished = state_file.exists()
    now = provenance(cache, device)
    if unfinished:
        meta = _meta_to_continue(run_dir, config, now)
    else:
        run_dir.mkdir(parents=True)
        save_train_config(config, run_dir / "config.yaml")
        meta = now
        _write_json(run_dir / "meta.json", meta)

    seed_everything(config.seed, device)
    train_set = CachedWindowDataset(cache, codes, "train", raw=True)
    val_loader = batches(CachedWindowDataset(cache, codes, "val"), config.batch_size)
    draws = torch.Generator().manual_seed(config.seed)
    samples = config.samples_per_epoch or len(train_set)
    sampler = balanced_sampler(train_set, samples, noise_share=config.noise_share, generator=draws)
    train_loader: Batches = DataLoader(
        train_set,
        config.batch_size,
        sampler=sampler,
        num_workers=workers,
        persistent_workers=workers > 0,
        drop_last=samples >= config.batch_size,  # BatchNorm is noisy on a tiny last batch
    )

    # Background comes from train noise only: from val or test it would leak into training
    noise = train_set.noise_bank().to(device) if config.augment.noise_probability > 0 else None
    augment = Augmenter(config.augment, cache.config, seed=config.seed, noise=noise)

    objective = Objective(config.objective)
    model = build_model(config.model, objective.outputs(len(codes))).to(device)
    groups = _parameter_groups(model, config)
    optimizer = torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[group["lr"] for group in groups],
        total_steps=config.epochs * len(train_loader),
        pct_start=config.warmup,
    )

    def save_best() -> None:
        save_checkpoint(run_dir / "best.pt", model, config.model, cache.config, codes, objective)

    parts: dict[str, Stateful] = {"model": model, "optimizer": optimizer, "schedule": schedule}
    generators = [draws, augment.random]
    done = Progress()
    if unfinished:
        done = load_progress(state_file, parts, generators, device)
        logger.info("continuing after epoch %d", done.epoch)
        _forget_epochs_after(done.epoch, run_dir / "history.jsonl")
        meta.setdefault("continued", []).append(
            {"after_epoch": done.epoch, **{key: now[key] for key in ("git_sha", "git_dirty")}}
        )
        _write_json(run_dir / "meta.json", meta)
        if done.best_epoch == done.epoch:
            save_best()  # the interruption may have come between the two files

    for epoch in range(done.epoch + 1, config.epochs + 1):
        if epoch - 1 - done.best_epoch >= config.patience:
            logger.info("no better epoch in the last %d: stopping", config.patience)
            break
        epoch_started = time.monotonic()
        train_loss = _train_epoch(
            model, train_loader, augment, objective, optimizer, schedule, device
        )
        predictions = predict(model, val_loader, objective, device)
        score = macro_average_precision(
            predictions.probabilities, predictions.targets, predictions.masks
        )
        seconds = time.monotonic() - epoch_started
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": predictions.loss,
            "val_macro_map": score,
            "lr": schedule.get_last_lr()[-1],
            "seconds": round(seconds, 1),
        }
        with (run_dir / "history.jsonl").open("a", encoding="utf-8") as history:
            history.write(json.dumps(record) + "\n")
        logger.info(
            "epoch %2d: train loss %.4f, val loss %.4f, val macro-mAP %.4f, %.0f s",
            *(record[k] for k in ("epoch", "train_loss", "val_loss", "val_macro_map", "seconds")),
        )
        better = score > done.best_score
        done = Progress(
            epoch=epoch,
            best_epoch=epoch if better else done.best_epoch,
            best_score=float(score) if better else done.best_score,
            seconds=done.seconds + seconds,
        )
        save_progress(state_file, done, parts, generators, device)
        if better:
            save_best()

    meta |= {
        "best_epoch": done.best_epoch,
        "best_val_macro_map": done.best_score,
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "minutes": round(done.seconds / 60, 1),
    }
    _write_json(run_dir / "meta.json", meta)
    state_file.unlink()
    return TrainResult(done.best_epoch, done.best_score)


def _meta_to_continue(run_dir: Path, config: TrainConfig, now: dict[str, Any]) -> dict[str, Any]:
    """The record of the interrupted run; an error if the rest would not be the same run."""
    if load_train_config(run_dir / "config.yaml") != config:
        raise ValueError(f"{run_dir.name} was started with other settings")
    meta: dict[str, Any] = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    if any(meta[key] != now[key] for key in ("config_hash", "index_hash")):
        raise ValueError(f"{run_dir.name} was started on other data")
    return meta


def _forget_epochs_after(epoch: int, history: Path) -> None:
    """An epoch can be in the history without its state: it will be trained again."""
    lines = history.read_text(encoding="utf-8").splitlines(keepends=True)
    history.write_text("".join(lines[:epoch]), encoding="utf-8")


def seed_everything(seed: int, device: str) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Some GPU operations have no deterministic version: warn there, insist on the CPU
    torch.use_deterministic_algorithms(True, warn_only=device != "cpu")


def batches(dataset: CachedWindowDataset, batch_size: int) -> Batches:
    """All windows once, in the order of the index. Read by the main process: a second set of
    workers would hold another 0.6 GB for the whole training."""
    return DataLoader(dataset, batch_size)


@torch.inference_mode()
def predict(
    model: torch.nn.Module, loader: Iterable[Batch], objective: Objective, device: str
) -> Predictions:
    model.eval()
    logits, targets, masks = [], [], []
    for features, target, mask in loader:
        logits.append(model(features.to(device)).cpu())
        targets.append(target)
        masks.append(mask)
    return Predictions(
        torch.cat(logits).numpy(), torch.cat(targets).numpy(), torch.cat(masks).numpy(), objective
    )


def _parameter_groups(model: torch.nn.Module, config: TrainConfig) -> list[dict[str, Any]]:
    """Pretrained layers may learn slower than the new head, so as not to forget what they know."""
    trainable = [p for p in model.parameters() if p.requires_grad]
    if config.backbone_lr is None:
        return [{"params": trainable, "lr": config.lr}]
    head = {id(p) for p in head_parameters(model)}
    return [
        {"params": [p for p in trainable if id(p) not in head], "lr": config.backbone_lr},
        {"params": [p for p in trainable if id(p) in head], "lr": config.lr},
    ]


def _train_epoch(
    model: torch.nn.Module,
    loader: Batches,
    augment: Augmenter,
    objective: Objective,
    optimizer: torch.optim.Optimizer,
    schedule: torch.optim.lr_scheduler.LRScheduler,
    device: str,
) -> float:
    model.train()
    losses = []
    for batch in loader:
        features, target, mask = augment(*(part.to(device) for part in batch))
        optimizer.zero_grad()
        loss = objective.loss(model(features), target, mask)
        loss.backward()
        optimizer.step()
        schedule.step()
        losses.append(loss.detach())  # .item() here would make the GPU wait on every step
    mean = torch.stack(losses).mean().item()
    if not math.isfinite(mean):
        raise FloatingPointError("the training loss is not finite: lower the learning rate")
    return mean


def _write_json(path: Path, content: dict[str, Any]) -> None:
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")
