"""P4-T5: the reference uses the same windows, labels and post-processing as our model."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from audio_core.config import PreprocessingConfig
from birdsound_ml.data.feature_cache import Recording
from birdsound_ml.evaluation.compare import Run, compare, mistakes
from birdsound_ml.evaluation.perch import (
    Embeddings,
    _find,
    embed,
    fit,
    predict,
    predict_recordings,
    scale,
)


def _recording(source_id: str, path: Path = Path()) -> Recording:
    return Recording(
        source_id=source_id,
        path=path,
        sha256="",
        labels=("x",),
        secondary=(),
        split="train",
        is_noise=False,
    )


def test_every_window_is_equally_loud_and_silence_stays() -> None:
    windows = np.array([[0.0, 0.5, -1.0], [0.0, 0.001, 0.0], [0.0, 0.0, 0.0]])
    assert np.abs(scale(windows)).max(axis=1) == pytest.approx([0.25, 0.25, 0.0])


class _LoudestSample:
    """Instead of 409 MB of Perch: an "embedding" with one number."""

    def run(self, _: list[str], inputs: dict[str, Any]) -> list[Any]:
        assert inputs["inputs"].shape == (1, 160_000)
        return [np.abs(inputs["inputs"]).max(axis=1, keepdims=True)]


def test_only_the_wanted_windows(make_audio: Any) -> None:
    path: Path = make_audio("a.wav", seconds=12.0)
    recording = _recording("XC1", path)
    config = PreprocessingConfig()
    model: Any = _LoudestSample()
    everything = embed(model, [recording], config, None)
    some = embed(model, [recording], config, {"XC1": {2.5}})
    assert len(everything.vectors) > 2
    assert some.starts_s.tolist() == [2.5]
    assert some.source_ids.tolist() == ["XC1"]
    assert everything.vectors[0, 0] == pytest.approx(0.25, abs=1e-3)


def test_unknown_labels_do_not_teach() -> None:
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(400, 4))
    targets = (vectors[:, :1] > 0).astype(np.float32)
    masks = np.ones_like(targets)
    spoiled = targets.copy()
    spoiled[:150] = 1 - spoiled[:150]
    masks[:150] = 0
    weights = fit(vectors, spoiled, masks, alpha=1.0)
    assert ((predict(vectors, weights) > 0.5) == targets).mean() > 0.95


def test_the_answer_about_a_recording_is_its_best_moment() -> None:
    vectors = np.array([[2.0], [-1.0], [2.0], [2.0]])
    embeddings = Embeddings(vectors, np.array(["b", "a", "b", "b"]), np.array([0, 0, 2.5, 5]))
    heard = predict_recordings(
        embeddings, np.array([[1.0, 0.0]]), [_recording("a"), _recording("b")], ["x"]
    )
    expected = 1 / (1 + np.exp([1.0, -2.0]))
    assert heard.probabilities[:, 0] == pytest.approx(expected)
    assert heard.targets[:, 0].tolist() == [1, 1]


def test_windows_of_the_cache_are_found_by_their_start() -> None:
    embeddings = Embeddings(np.zeros((3, 1)), np.array(["a", "b", "b"]), np.array([0, 0, 2.5]))
    index = pd.DataFrame({"source_id": ["b", "a"], "start_s": [2.5, 0.0]})
    assert _find(embeddings, index).tolist() == [2, 0]


def test_shared_mistakes_are_counted() -> None:
    ids = np.array(["1", "2", "3", "4"])
    targets = np.array([[1, 0], [1, 0], [0, 1], [0, 0]], dtype=np.float32)
    ours = Run({"a": 0.5, "b": 0.9}, ids, np.array([1, 0, 0, 0]), targets)
    other = Run({"a": 0.8, "b": 0.8}, ids, np.array([1, 1, 1, 1]), targets)
    assert mistakes(ours).tolist() == [True, False, True, False]  # noise has no species to miss
    text = compare(ours, other, ["А", "Б"], ["a", "b"])
    assert "| А | 0.50 | 0.80 | -0.30 |" in text
    assert "| А → Б | 1 | 1 |" in text
