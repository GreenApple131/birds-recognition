"""The models: BirdCNN from scratch (P3-T2) and pretrained networks from timm (P4-T4).

How BirdCNN works, with pictures: docs/12-how-the-model-works.md.
"""

import itertools

import timm
import torch
from torch import nn

from birdsound_ml.training.config import ModelConfig


class BirdCNN(nn.Module):
    """``[batch, 1, mel, time]`` to ``[batch, classes]`` logits.

    Four blocks look for larger and larger patterns in the spectrogram; global average pooling
    then asks how much of each pattern the window holds, wherever in the window it is.
    """

    def __init__(
        self,
        num_classes: int,
        *,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        dropout: float = 0.3,
        pooling: str = "avg",
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*(_block(a, b) for a, b in itertools.pairwise((1, *channels))))
        self.pool = nn.AdaptiveAvgPool2d(1) if pooling == "avg" else AvgMaxPool()
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels[-1], num_classes)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.head(self.pool(self.blocks(features)))
        return logits


class AvgMaxPool(nn.Module):
    """Average plus maximum over the whole map: a call of 0.3 s is lost in the average of 5 s,
    but not in the maximum. Their sum keeps the size of the last layer."""

    def forward(self, maps: torch.Tensor) -> torch.Tensor:
        return maps.mean(dim=(2, 3), keepdim=True) + maps.amax(dim=(2, 3), keepdim=True)


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel_size=3, padding=1),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


def build_model(config: ModelConfig, outputs: int, *, pretrained: bool = True) -> nn.Module:
    """``pretrained=False`` skips the download when a checkpoint brings its own weights."""
    if config.architecture == "birdcnn":
        return BirdCNN(
            outputs, channels=config.channels, dropout=config.dropout, pooling=config.pooling
        )
    # in_chans=1: timm sums the weights of the three colour channels of the first layer
    model: nn.Module = timm.create_model(
        config.architecture,
        pretrained=pretrained,
        in_chans=1,
        num_classes=outputs,
        drop_rate=config.dropout,
        global_pool=config.pooling,  # timm halves the sum of avg and max; the head makes up for it
    )
    return FrozenBackbone(model) if config.frozen_backbone else model


class FrozenBackbone(nn.Module):
    """A pretrained model in which only the last layer learns."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        head = {id(p) for p in head_parameters(model)}
        for parameter in model.parameters():
            parameter.requires_grad = id(parameter) in head

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.model(features)
        return logits

    def train(self, mode: bool = True) -> "FrozenBackbone":
        """BatchNorm of frozen layers must stay in evaluation mode: in training mode it would
        go on updating its statistics, and the "frozen" features would drift."""
        super().train(mode)
        for module in self.model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self


def head_parameters(model: nn.Module) -> list[nn.Parameter]:
    """The new last layer: it starts from random weights, unlike the pretrained rest."""
    if isinstance(model, FrozenBackbone):
        return head_parameters(model.model)
    if isinstance(model, BirdCNN):
        return list(model.parameters())  # everything is new
    head: nn.Module = model.get_classifier()  # type: ignore[operator]
    return list(head.parameters())
