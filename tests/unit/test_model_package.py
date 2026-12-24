"""The model package (model.onnx + config.json) and the pipeline that serves it."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from audio_core.config import PreprocessingConfig
from audio_core.features import FeatureExtractor, normalise
from audio_core.io import AudioTooLong, decode
from audio_core.model_package import ModelConfig, load_model_config
from audio_core.pipeline import Analyzer
from audio_core.windows import make_windows
from birdsound_ml.export.to_onnx import export_package
from birdsound_ml.training.checkpoint import Checkpoint
from birdsound_ml.training.loss import Objective
from birdsound_ml.training.model import BirdCNN

PREPROCESSING = PreprocessingConfig().with_normalisation(mean=-47.0, std=17.0)
LABELS = ["parus_major", "pica_pica", "corvus_cornix"]


@pytest.fixture(scope="module")
def checkpoint() -> Checkpoint:
    torch.manual_seed(0)
    return Checkpoint(
        BirdCNN(3, channels=(4, 8)).eval(), "birdcnn", PREPROCESSING, LABELS, Objective()
    )


@pytest.fixture(scope="module")
def package(checkpoint: Checkpoint, tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("package")
    export_package(
        checkpoint, directory, version="cnn-0.0.1", thresholds=dict.fromkeys(LABELS, 0.3)
    )
    return directory


# --- Export and parity ---


@pytest.mark.parametrize("batch", [1, 5])
def test_onnx_gives_the_same_logits_for_any_batch(
    package: Path, checkpoint: Checkpoint, batch: int
) -> None:
    x = torch.randn(batch, 1, 128, 501)
    with torch.inference_mode():
        expected = checkpoint.model(x).sigmoid().numpy()
    actual = Analyzer(package).predict(x.numpy())
    assert actual.shape == (batch, 3)
    np.testing.assert_allclose(actual, expected, atol=1e-5)


def test_package_is_two_files(package: Path) -> None:
    """The exporter likes to put the weights into a second file; a lost one breaks the model."""
    assert sorted(p.name for p in package.iterdir()) == ["config.json", "model.onnx"]


def test_no_traces_of_the_computer_in_the_file(package: Path) -> None:
    content = (package / "model.onnx").read_bytes()
    assert str(Path.home()).encode() not in content
    assert b".py" not in content


def test_config_describes_the_model(package: Path) -> None:
    config = load_model_config(package / "config.json")
    assert (config.version, config.architecture) == ("cnn-0.0.1", "birdcnn")
    assert config.labels == LABELS
    assert config.preprocessing == PREPROCESSING
    assert config.config_hash == PREPROCESSING.config_hash


# --- Refusing a wrong package ---


def test_changed_preprocessing_is_noticed(package: Path, tmp_path: Path) -> None:
    content = json.loads((package / "config.json").read_text())
    content["preprocessing"]["fmin"] = 50.0
    content["preprocessing"] |= {"norm_mean": None, "norm_std": None, "norm_input_hash": None}
    (tmp_path / "config.json").write_text(json.dumps(content))
    with pytest.raises(ValidationError, match="config_hash"):
        load_model_config(tmp_path / "config.json")


@pytest.mark.parametrize(
    "change",
    [
        {"thresholds": {"parus_major": 0.5}},  # two species without a threshold
        {"labels": ["a", "a", "b"]},
        {"audio_core_version": "99.0.0"},
        {"version": "../evil"},
    ],
)
def test_inconsistent_config_is_rejected(package: Path, change: dict[str, object]) -> None:
    content = json.loads((package / "config.json").read_text()) | change
    with pytest.raises(ValidationError):
        ModelConfig.model_validate(content)


def test_model_with_another_number_of_outputs_is_rejected(package: Path, tmp_path: Path) -> None:
    content = json.loads((package / "config.json").read_text())
    content["labels"] = LABELS[:2]
    content["thresholds"] = dict.fromkeys(LABELS[:2], 0.3)
    (tmp_path / "config.json").write_text(json.dumps(content))
    (tmp_path / "model.onnx").write_bytes((package / "model.onnx").read_bytes())
    with pytest.raises(ValueError, match="outputs"):
        Analyzer(tmp_path)


# --- The whole path ---


def test_analysis_of_a_file_equals_the_steps_of_training(
    package: Path, checkpoint: Checkpoint, make_audio
) -> None:
    path = make_audio("a.wav", freq=3000, seconds=12.0)
    result = Analyzer(package).analyse(path)
    windows, starts = make_windows(decode(path), PREPROCESSING)
    features = normalise(FeatureExtractor(PREPROCESSING)(windows), PREPROCESSING)
    with torch.inference_mode():
        expected = checkpoint.model(features).sigmoid().numpy()
    np.testing.assert_allclose(result.probabilities, expected, atol=1e-4)
    assert result.starts_s.tolist() == starts.tolist()
    assert result.duration_s == pytest.approx(12.0)
    for detection in result.detections:
        assert detection.end_s <= 12.0


def test_silence_has_no_birds(package: Path, make_audio) -> None:
    config = load_model_config(package / "config.json")
    assert min(config.thresholds.values()) > 0
    result = Analyzer(package).analyse(make_audio("s.wav", freq=0, seconds=6.0))
    assert result.probabilities.max() == 0
    assert result.detections == []


def test_too_long_recording_is_refused(package: Path, make_audio) -> None:
    with pytest.raises(AudioTooLong):
        Analyzer(package).analyse(make_audio("l.wav", seconds=8.0), max_duration_s=5.0)
