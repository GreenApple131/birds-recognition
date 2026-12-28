"""A checkpoint is self-contained: weights, architecture, preprocessing and label order.

Weights alone are useless in another process: with other preprocessing or another order of
species the model still runs and is silently wrong.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from audio_core.config import PreprocessingConfig
from birdsound_ml.training.config import ModelConfig
from birdsound_ml.training.loss import Objective
from birdsound_ml.training.model import build_model


@dataclass(frozen=True)
class Checkpoint:
    model: torch.nn.Module  # in evaluation mode, on the CPU
    architecture: str
    preprocessing: PreprocessingConfig
    labels: list[str]  # position = model output
    objective: Objective


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    model_config: ModelConfig,
    preprocessing: PreprocessingConfig,
    labels: list[str],
    objective: Objective,
) -> None:
    content = {
        "weights": {name: tensor.cpu() for name, tensor in model.state_dict().items()},
        "model": model_config.model_dump(mode="json"),
        "preprocessing": preprocessing.model_dump(mode="json"),
        "labels": labels,
        "objective": objective.kind,
    }
    save_atomically(content, path)


def save_atomically(content: dict[str, Any], path: Path) -> None:
    """Written aside and renamed: an interrupted save must not destroy the previous file."""
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        torch.save(content, file)
        file.flush()
        os.fsync(file.fileno())  # else a power cut may leave the new name with no content
    temporary.replace(path)


def load_checkpoint(path: Path) -> Checkpoint:
    # weights_only: a pickle from elsewhere could otherwise run any code
    content = torch.load(path, map_location="cpu", weights_only=True)
    objective = Objective(content.get("objective", "multilabel"))  # absent in the first runs
    outputs = objective.outputs(len(content["labels"]))
    config = ModelConfig.model_validate(content["model"])
    model = build_model(config, outputs, pretrained=False)  # the weights come from the file
    model.load_state_dict(content["weights"])
    model.eval()
    preprocessing = PreprocessingConfig.model_validate(content["preprocessing"])
    return Checkpoint(model, config.architecture, preprocessing, content["labels"], objective)
