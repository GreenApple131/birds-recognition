"""The state of an unfinished training, saved after every epoch.

``best.pt`` is enough to use a model but not to train it further: the optimizer keeps two
running averages per weight, the learning rate depends on the step, and the random generators
decide which windows come next. With all of them restored the continued run gives the same
numbers as one that was never interrupted (exactly on the CPU).
"""

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import torch

from birdsound_ml.training.checkpoint import save_atomically


class Stateful(Protocol):
    """The model, the optimizer, the schedule."""

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state_dict: dict[str, Any], /) -> Any: ...


@dataclass(frozen=True)
class Progress:
    epoch: int = 0  # finished epochs
    best_epoch: int = 0
    best_score: float = float("-inf")
    seconds: float = 0.0  # of training, without the pauses


def save_progress(
    path: Path,
    progress: Progress,
    parts: Mapping[str, Stateful],
    generators: Sequence[torch.Generator],
    device: str,
) -> None:
    content = {
        "progress": asdict(progress),
        "parts": {name: part.state_dict() for name, part in parts.items()},
        "generators": [generator.get_state() for generator in generators],
        "random": torch.get_rng_state(),
        "device_random": _device_module(device).get_rng_state() if device != "cpu" else None,
    }
    save_atomically(content, path)


def load_progress(
    path: Path,
    parts: Mapping[str, Stateful],
    generators: Sequence[torch.Generator],
    device: str,
) -> Progress:
    """Put the saved state into ``parts`` and ``generators``."""
    content = torch.load(path, map_location="cpu", weights_only=True)
    for name, part in parts.items():
        part.load_state_dict(content["parts"][name])
    for generator, state in zip(generators, content["generators"], strict=True):
        generator.set_state(state)
    torch.set_rng_state(content["random"])
    # None: the run was started on the CPU and goes on elsewhere
    if device != "cpu" and content["device_random"] is not None:
        _device_module(device).set_rng_state(content["device_random"])
    return Progress(**content["progress"])


def _device_module(device: str) -> Any:
    """torch.mps or torch.cuda: dropout draws from the generator of the device."""
    return torch.get_device_module(device)
