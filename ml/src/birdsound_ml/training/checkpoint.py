"""A checkpoint is self-contained: weights, architecture, preprocessing and label order.

Weights alone are useless in another process: with other preprocessing or another order of
species the model still runs and is silently wrong.
"""

from dataclasses import dataclass
from pathlib import Path

import torch

from audio_core.config import PreprocessingConfig
from birdsound_ml.training.config import ModelConfig
from birdsound_ml.training.model import BirdCNN


@dataclass(frozen=True)
class Checkpoint:
    model: BirdCNN  # in evaluation mode, on the CPU
    preprocessing: PreprocessingConfig
    labels: list[str]  # position = model output


def build_model(config: ModelConfig, num_classes: int) -> BirdCNN:
    return BirdCNN(num_classes, channels=config.channels, dropout=config.dropout)


def save_checkpoint(
    path: Path,
    model: BirdCNN,
    model_config: ModelConfig,
    preprocessing: PreprocessingConfig,
    labels: list[str],
) -> None:
    content = {
        "weights": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
        "model": model_config.model_dump(mode="json"),
        "preprocessing": preprocessing.model_dump(mode="json"),
        "labels": labels,
    }
    # Written aside and renamed: an interrupted save must not destroy the best epoch so far
    temporary = path.with_name(path.name + ".tmp")
    torch.save(content, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path) -> Checkpoint:
    # weights_only: a pickle from elsewhere could otherwise run any code
    content = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ModelConfig.model_validate(content["model"]), len(content["labels"]))
    model.load_state_dict(content["weights"])
    model.eval()
    preprocessing = PreprocessingConfig.model_validate(content["preprocessing"])
    return Checkpoint(model, preprocessing, content["labels"])
