"""P5-T2, P5-T4 in miniature: a tiny model and synthetic windows, for CI."""

from pathlib import Path

import numpy as np
import pytest
import torch

from audio_core.config import PreprocessingConfig
from birdsound_ml.export.to_onnx import export_package
from birdsound_ml.export.verify import (
    Parity,
    Variant,
    compare,
    onnx_predictor,
    quantise,
    report,
    torch_predictor,
)
from birdsound_ml.training.checkpoint import Checkpoint
from birdsound_ml.training.loss import Objective
from birdsound_ml.training.model import BirdCNN

X = np.random.default_rng(0).normal(size=(16, 1, 128, 501)).astype(np.float32)


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> tuple[Checkpoint, Path]:
    torch.manual_seed(0)
    directory = tmp_path_factory.mktemp("package")
    checkpoint = Checkpoint(
        BirdCNN(3, channels=(4, 8)).eval(),
        "birdcnn",
        PreprocessingConfig().with_normalisation(mean=-47.0, std=17.0),
        ["a", "b", "c"],
        Objective(),
    )
    thresholds = dict.fromkeys("abc", 0.5)
    export_package(checkpoint, directory, version="tiny-0.0.1", thresholds=thresholds)
    return checkpoint, directory / "model.onnx"


def test_export_keeps_the_model(exported: tuple[Checkpoint, Path]) -> None:
    checkpoint, path = exported

    assert compare(torch_predictor(checkpoint.model)(X), onnx_predictor(path, 1)(X)).passed


def test_a_different_model_does_not_pass(exported: tuple[Checkpoint, Path]) -> None:
    logits = onnx_predictor(exported[1], 1)(X)

    assert not compare(logits, logits + 0.01).passed
    assert compare(logits, logits[:, ::-1]).same_top1 < 1


def test_quantised_models_run(exported: tuple[Checkpoint, Path], tmp_path: Path) -> None:
    fp32 = onnx_predictor(exported[1], 1)(X)
    for path in quantise(exported[1], tmp_path, X).values():
        logits = onnx_predictor(path, 1)(X)
        assert logits.shape == fp32.shape
        assert not np.array_equal(logits, fp32)
        np.testing.assert_allclose(logits, fp32, atol=0.5)


@pytest.mark.parametrize(
    ("minute_ms", "f1", "verdict"),
    [(50.0, 0.80, "беремо"), (90.0, 0.80, "лишаємо"), (50.0, 0.70, "лишаємо")],
)
def test_int8_only_when_worth_it(minute_ms: float, f1: float, verdict: str) -> None:
    fp32 = Variant("ORT fp32", 1, 1.6, (5, 6), (100, 110), 0.80, 0.8)
    int8 = Variant("ORT int8 static", 1, 0.5, (3, 4), (minute_ms, 60), f1, 0.8)

    assert verdict in report("x", Parity(200, 1e-6, 1.0), [fp32, int8])


def test_the_fastest_good_variant_wins() -> None:
    fp32 = Variant("ORT fp32", 1, 1.6, (5, 6), (100, 110), 0.80, 0.8)
    slower = Variant("ORT int8 dynamic", 1, 0.5, (3, 4), (60, 60), 0.80, 0.8)
    faster = Variant("ORT int8 static", 1, 0.5, (3, 4), (40, 40), 0.80, 0.8)

    assert "беремо ORT int8 static" in report("x", Parity(200, 1e-6, 1.0), [fp32, slower, faster])
