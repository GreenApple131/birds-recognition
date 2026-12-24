"""Export a checkpoint to ``model.onnx`` + ``config.json`` (P5-T1).

    uv run python -m birdsound_ml.export.to_onnx ml/runs/<id> cnn-0.1.0

Preprocessing stays outside the graph (ADR-0003): the service runs the same ``audio_core``
code as training, and ``config_hash`` proves that its parameters are the same too.
"""

import argparse
import json
import shutil
from importlib.metadata import version
from pathlib import Path

import onnx
import torch

from audio_core.model_package import CONFIG_FILE, MODEL_FILE, ModelConfig
from audio_core.postprocess import PostprocessConfig
from birdsound_ml.paths import MODELS_DIR
from birdsound_ml.training.checkpoint import Checkpoint, load_checkpoint

OPSET = 18


def export_package(
    checkpoint: Checkpoint,
    directory: Path,
    *,
    version: str,
    thresholds: dict[str, float],
    temperature: float = 1.0,
    postprocess: PostprocessConfig | None = None,
) -> ModelConfig:
    if checkpoint.objective.kind != "multilabel":
        raise ValueError("the service expects independent outputs, one per species")
    directory.mkdir(parents=True, exist_ok=True)
    # The config first: if it is inconsistent, there is nothing to export
    config = ModelConfig(
        version=version,
        architecture=checkpoint.architecture,
        labels=checkpoint.labels,
        thresholds=thresholds,
        preprocessing=checkpoint.preprocessing,
        config_hash=checkpoint.preprocessing.config_hash,
        postprocess=postprocess or PostprocessConfig(),
        temperature=temperature,
        audio_core_version=_audio_core_version(),
    )
    # Two examples, not one: a dimension of size 1 could be frozen as a constant
    example = torch.zeros(2, *checkpoint.preprocessing.feature_shape)
    path = directory / MODEL_FILE
    program = torch.onnx.export(
        checkpoint.model.cpu().eval(),
        (example,),
        input_names=["features"],
        output_names=["logits"],
        dynamic_shapes=({0: torch.export.Dim("batch")},),
        opset_version=OPSET,
        dynamo=True,
        verbose=False,
    )
    if program is None:
        raise RuntimeError("the exporter returned nothing")
    program.save(path, external_data=False)
    onnx.checker.check_model(onnx.load(path), full_check=True)
    (directory / CONFIG_FILE).write_text(config.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return config


def _audio_core_version() -> str:
    return version("audio-core")


def package_run(run_dir: Path, directory: Path, *, version: str) -> ModelConfig:
    """Package the best epoch of an evaluated run, with the thresholds of its evaluation."""
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    config = export_package(
        load_checkpoint(run_dir / "best.pt"),
        directory,
        version=version,
        thresholds=metrics["thresholds"],
    )
    shutil.copy(run_dir / "metrics.json", directory / "metrics.json")
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Make a model package from a training run")
    parser.add_argument("run_dir", type=Path, help="evaluated run: make report RUN=...")
    parser.add_argument("version", help="e.g. cnn-0.1.0")
    args = parser.parse_args()
    directory = MODELS_DIR / args.version
    package_run(args.run_dir, directory, version=args.version)
    print(directory)


if __name__ == "__main__":
    main()
