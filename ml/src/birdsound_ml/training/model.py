"""BirdCNN: the network built from scratch (P3-T2).

How it works, with pictures: docs/12-how-the-model-works.md.
"""

import itertools

import torch
from torch import nn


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
    ) -> None:
        super().__init__()
        self.blocks = nn.Sequential(*(_block(a, b) for a, b in itertools.pairwise((1, *channels))))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(channels[-1], num_classes)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        logits: torch.Tensor = self.head(self.pool(self.blocks(features)))
        return logits


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel_size=3, padding=1),
        nn.BatchNorm2d(outputs),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )
