"""Evaluation: every metric against numbers worked out by hand or by scikit-learn."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support
from torch.utils.data import Dataset

from audio_core.config import PreprocessingConfig
from audio_core.features import FeatureExtractor, normalise
from audio_core.io import decode
from audio_core.postprocess import PostprocessConfig, smooth
from audio_core.windows import make_windows
from birdsound_ml.data.feature_cache import Recording
from birdsound_ml.evaluation.inference import predict_recordings, recording_loader
from birdsound_ml.evaluation.metrics import (
    calibration,
    confusion_matrix,
    false_alarm_rate,
    per_class_scores,
    pick_thresholds,
    top_k_accuracy,
)
from birdsound_ml.training.loss import Objective

ONES = np.ones((4, 2))


# --- Precision, recall, F1 ---


def test_per_class_scores_by_hand() -> None:
    probabilities = np.array([[0.9, 0.2], [0.8, 0.7], [0.3, 0.6], [0.1, 0.9]])
    targets = np.array([[1, 0], [0, 1], [1, 0], [0, 1]])
    scores = per_class_scores(probabilities, targets, ONES, np.array([0.5, 0.65]))
    # Class 0: found one of two, and one false alarm. Class 1: both found, nothing else
    assert scores.precision.tolist() == [0.5, 1.0]
    assert scores.recall.tolist() == [0.5, 1.0]
    assert scores.f1.tolist() == [0.5, 1.0]
    assert scores.support.tolist() == [2, 2]
    assert scores.macro_f1 == 0.75


def test_per_class_scores_equal_scikit_learn() -> None:
    rng = np.random.default_rng(0)
    probabilities = rng.random((300, 5))
    targets = rng.integers(0, 2, (300, 5)).astype(float)
    scores = per_class_scores(probabilities, targets, np.ones((300, 5)), np.full(5, 0.4))
    predicted = probabilities >= 0.4
    precision, recall, f1, _ = precision_recall_fscore_support(targets, predicted, average=None)
    np.testing.assert_allclose(scores.precision, precision)
    np.testing.assert_allclose(scores.recall, recall)
    np.testing.assert_allclose(scores.f1, f1)
    assert scores.macro_f1 == pytest.approx(f1_score(targets, predicted, average="macro"))


def test_unknown_labels_are_neither_hits_nor_false_alarms() -> None:
    probabilities = np.array([[0.9, 0.9], [0.1, 0.9]])
    targets = np.array([[1, 0], [0, 1]])
    masks = np.array([[1, 0], [1, 1]])
    scores = per_class_scores(probabilities, targets, masks, np.array([0.5, 0.5]))
    assert scores.precision.tolist() == [1.0, 1.0]


# --- Thresholds ---


def test_threshold_maximises_f1() -> None:
    probabilities = np.repeat([[0.1], [0.2], [0.7], [0.8]], 10, axis=0)
    targets = np.repeat([[0], [0], [1], [1]], 10, axis=0)
    (threshold,) = pick_thresholds(probabilities, targets, np.ones((40, 1)))
    # Everything from 0.25 to 0.7 is perfect: the middle is the safest choice for new data
    assert threshold == pytest.approx(0.45, abs=0.051)


def test_rare_class_keeps_the_default_threshold() -> None:
    probabilities = np.linspace(0, 1, 40)[:, None]
    targets = (probabilities > 0.8).astype(int)
    assert targets.sum() < 10
    assert pick_thresholds(probabilities, targets, np.ones((40, 1))).tolist() == [0.5]


# --- Top-k, confusion, noise, calibration ---


def test_top_k_accuracy_counts_examples_with_one_species() -> None:
    probabilities = np.array([[0.9, 0.5, 0.1], [0.4, 0.3, 0.6], [0.2, 0.3, 0.9], [0.9, 0.9, 0.9]])
    targets = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0], [0, 0, 0]])
    assert top_k_accuracy(probabilities, targets, 1) == pytest.approx(1 / 3)
    assert top_k_accuracy(probabilities, targets, 2) == pytest.approx(2 / 3)


def test_confusion_matrix_rows_are_the_truth() -> None:
    probabilities = np.array([[0.9, 0.1], [0.2, 0.8], [0.3, 0.7], [0.1, 0.2]])
    targets = np.array([[1, 0], [1, 0], [0, 1], [0, 0]])
    assert confusion_matrix(probabilities, targets).tolist() == [[1, 1], [0, 1]]


def test_false_alarm_rate_is_measured_on_noise_only() -> None:
    probabilities = np.array([[0.9, 0.9], [0.6, 0.1], [0.1, 0.1], [0.4, 0.4]])
    targets = np.array([[1, 0], [0, 0], [0, 0], [0, 0]])
    assert false_alarm_rate(probabilities, targets, np.array([0.5, 0.5])) == pytest.approx(1 / 3)


def test_calibration_error_by_hand() -> None:
    # Ten times "80 %", right in five of them; ten times "30 %", right in three
    probabilities = np.repeat([[0.8, 0.0], [0.3, 0.0]], 10, axis=0)
    targets = np.zeros((20, 2))
    targets[:5, 0] = 1
    targets[10:13, 0] = 1
    result = calibration(probabilities, targets, np.ones((20, 2)))
    assert result.error == pytest.approx(0.5 * 0.3 + 0.5 * 0.0)
    assert result.count.sum() == 20


def test_calibration_leaves_out_examples_whose_top_species_is_unknown() -> None:
    probabilities = np.array([[0.9, 0.1], [0.9, 0.1]])
    targets = np.array([[1, 0], [0, 1]])
    masks = np.array([[1, 1], [0, 1]])
    assert calibration(probabilities, targets, masks).count.sum() == 1


# --- Whole recordings ---


class Loudest(torch.nn.Module):
    """A stand-in model: its two outputs are statistics of the window."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.stack([x.mean(dim=(1, 2, 3)), x.std(dim=(1, 2, 3))], dim=1)


def test_recordings_go_through_the_same_steps_as_in_the_service(make_audio) -> None:
    config = PreprocessingConfig().with_normalisation(mean=-40.0, std=20.0)
    paths: list[Path] = [
        make_audio("a.wav", freq=2000, seconds=12.0),
        make_audio("b.wav", freq=5000, seconds=3.0),
    ]
    recordings = [
        Recording("A", paths[0], "", ("low",), ("high",), "val", is_noise=False),
        Recording("B", paths[1], "", (), (), "val", is_noise=True),
    ]
    result = predict_recordings(
        Loudest(), Objective(), recordings, config, ["low", "high"], device="cpu"
    )
    assert result.windows["source_id"].tolist() == ["A"] * 4 + ["B"]
    assert result.windows["start_s"].tolist() == [0.0, 2.5, 5.0, 7.5, 0.0]
    assert result.targets.tolist() == [[1, 0], [0, 0]]
    assert result.masks.tolist() == [[1, 0], [1, 1]]

    windows, _ = make_windows(decode(paths[0]), config)
    features = normalise(FeatureExtractor(config)(windows), config)
    expected = Loudest()(features).sigmoid().numpy()
    np.testing.assert_allclose(result.window_probabilities[:4], expected, rtol=1e-5)
    best = smooth(expected, PostprocessConfig().smoothing_windows).max(axis=0)
    np.testing.assert_allclose(result.probabilities[0], best, rtol=1e-5)
    assert isinstance(result.windows, pd.DataFrame)


class _Helpers(Dataset[int]):
    """How many helper processes of torch the worker has when it is asked for its first item."""

    def __len__(self) -> int:
        return 1

    def __getitem__(self, _: int) -> int:
        command = ["pgrep", "-P", str(os.getpid()), "torch_shm"]
        found = subprocess.run(command, capture_output=True, text=True, check=False)
        return len(found.stdout.split())


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS has the helper process")
def test_the_helper_of_torch_starts_before_the_first_ffmpeg(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Started together with an ffmpeg, it made an evaluation hang forever."""
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))  # the worker imports this file
    loader = recording_loader(_Helpers(), workers=1)
    assert list(loader) == [1]
