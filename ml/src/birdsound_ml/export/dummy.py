"""A package with random weights: the service can be built before the model is good (P5-T0).

    uv run python -m birdsound_ml.export.dummy ml/models/dummy-0.0.1

Everything about it is real except the birds: same input, same labels, same checks.
"""

import argparse
from pathlib import Path

import torch

from audio_core.config import PreprocessingConfig
from audio_core.model_package import ModelConfig
from birdsound_ml.export.to_onnx import export_package
from birdsound_ml.training.checkpoint import Checkpoint
from birdsound_ml.training.loss import Objective
from birdsound_ml.training.model import BirdCNN

VERSION = "dummy-0.0.1"


def export_dummy(
    directory: Path, labels: list[str], *, version: str = VERSION, threshold: float = 0.5
) -> ModelConfig:
    torch.manual_seed(0)
    preprocessing = PreprocessingConfig().with_normalisation(mean=-47.0, std=17.0)
    model = BirdCNN(len(labels), channels=(4, 8)).eval()
    checkpoint = Checkpoint(model, "birdcnn", preprocessing, labels, Objective())
    return export_package(
        checkpoint, directory, version=version, thresholds=dict.fromkeys(labels, threshold)
    )


def main() -> None:
    from birdsound_ml.data.species import load_species

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(export_dummy(args.directory, [s.code for s in load_species()]).version)


if __name__ == "__main__":
    main()
