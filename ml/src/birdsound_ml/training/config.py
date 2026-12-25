"""One training run as a YAML file: ml/configs/train/<name>.yaml."""

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

from audio_core.config import PreprocessingConfig


class ModelConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # birdcnn is ours, from scratch. The others come from timm, pretrained on ImageNet photos
    architecture: Literal["birdcnn", "efficientnet_b0", "resnet18"] = "birdcnn"
    channels: tuple[int, ...] = (32, 64, 128, 256)  # birdcnn only
    # avgmax adds the strongest moment of the window to its average
    pooling: Literal["avg", "avgmax"] = "avg"
    dropout: float = Field(default=0.3, ge=0, lt=1)
    frozen_backbone: bool = False  # train only the last layer of a pretrained model


class AugmentConfig(BaseModel):
    """All off by default: the baseline sees the windows as they are."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    time_shift_s: float = Field(default=0.0, ge=0)
    time_masks: int = Field(default=0, ge=0)
    time_width: int = Field(default=40, gt=0)  # frames of 10 ms
    freq_masks: int = Field(default=0, ge=0)
    freq_width: int = Field(default=16, gt=0)  # mel bands
    noise_probability: float = Field(default=0.0, ge=0, le=1)
    noise_snr_db: tuple[float, float] = (0.0, 20.0)
    mixup_alpha: float = Field(default=0.0, ge=0)
    # A second window sounds at the same time, loud enough to be heard
    overlap_probability: float = Field(default=0.0, ge=0, le=1)
    overlap_snr_db: tuple[float, float] = (-6.0, 6.0)


class TrainConfig(BaseModel):
    """Defaults are the baseline (docs/04-ml-design.md). An experiment lists only its changes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")  # also the name of the run directory
    seed: int = 42
    # Data: which feature cache, and changes to ml/configs/preprocessing.yaml
    strategy: Literal["S0", "S1", "S1K8", "S2", "S3"] = "S1"
    preprocessing: dict[str, Any] = Field(default_factory=dict)
    noise_share: float = Field(default=0.2, ge=0, lt=1)
    samples_per_epoch: int | None = Field(default=None, gt=0)  # None: as many as train windows

    model: ModelConfig = ModelConfig()
    objective: Literal["multilabel", "multiclass"] = "multilabel"
    augment: AugmentConfig = AugmentConfig()

    batch_size: int = Field(default=64, gt=1)
    epochs: int = Field(default=30, gt=0)
    patience: int = Field(default=5, gt=0)  # epochs without a better validation score
    lr: float = Field(default=1e-3, gt=0)  # the peak of the OneCycle schedule
    backbone_lr: float | None = Field(default=None, gt=0)  # pretrained layers; None: lr
    weight_decay: float = Field(default=1e-2, ge=0)
    warmup: float = Field(default=0.1, gt=0, lt=1)  # share of all steps


def load_train_config(path: Path) -> TrainConfig:
    return TrainConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def save_train_config(config: TrainConfig, path: Path) -> None:
    body = yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False)
    path.write_text(body, encoding="utf-8")


def override_preprocessing(
    base: PreprocessingConfig, changes: dict[str, Any]
) -> PreprocessingConfig:
    """``base`` with ``changes`` and without statistics: ``open_cache`` fits them again."""
    values = {k: v for k, v in base.model_dump().items() if not k.startswith("norm_")}
    return PreprocessingConfig.model_validate(values | changes)
