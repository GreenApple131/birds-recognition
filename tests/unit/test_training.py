"""Training: configs, the loop, checkpoints and run records, on a tiny synthetic dataset."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from pydantic import ValidationError
from sklearn.metrics import average_precision_score

from audio_core.config import PreprocessingConfig
from birdsound_ml.data.feature_cache import FeatureCache
from birdsound_ml.evaluation.metrics import average_precisions, macro_average_precision
from birdsound_ml.paths import CONFIGS_DIR
from birdsound_ml.training import loop
from birdsound_ml.training.checkpoint import load_checkpoint
from birdsound_ml.training.config import TrainConfig, load_train_config, override_preprocessing
from birdsound_ml.training.loop import train
from birdsound_ml.training.loss import Objective

CODES = ["low", "high"]
CONFIG = TrainConfig.model_validate(
    {"name": "tiny", "model": {"channels": [4, 8]}, "batch_size": 8, "epochs": 4, "lr": 0.01}
)


@pytest.fixture
def cache(tmp_path: Path) -> FeatureCache:
    """Two "species" that differ in the frequency of a bright band; noise has no band."""
    rng = np.random.default_rng(0)
    directory = tmp_path / "cache"
    directory.mkdir()
    rows = []
    for i in range(72):
        label = ("low", "high", "noise")[i % 3]
        feature = rng.normal(-40, 3, (16, 32))
        if label != "noise":
            feature[slice(2, 5) if label == "low" else slice(10, 13)] += 30
        np.save(directory / f"{i}.npy", feature.astype(np.float16))
        rows.append(
            {
                "file": f"{i}.npy",
                "source_id": f"r{i}",
                "start_s": 0.0,
                "labels": [] if label == "noise" else [label],
                "secondary": [],
                "split": "train" if i < 48 else "val",
                "sha256": str(i),
            }
        )
    config = PreprocessingConfig().with_normalisation(mean=-20.0, std=10.0)
    return FeatureCache(directory, pd.DataFrame(rows), config)


# --- Metrics ---


def test_average_precision_skips_unknown_labels() -> None:
    probabilities = np.array([[0.9], [0.8], [0.7], [0.1]])
    targets = np.array([[1.0], [0.0], [1.0], [0.0]])
    masks = np.array([[1.0], [0.0], [1.0], [1.0]])
    # The false alarm at 0.8 is on a window where the truth is unknown
    assert average_precisions(probabilities, targets, masks).tolist() == [1.0]


def test_macro_average_precision_weighs_species_equally() -> None:
    rng = np.random.default_rng(0)
    probabilities = rng.random((200, 2))
    targets = np.zeros((200, 2))
    targets[:100, 0] = 1
    targets[:3, 1] = 1
    expected = np.mean(
        [average_precision_score(targets[:, i], probabilities[:, i]) for i in (0, 1)]
    )
    result = macro_average_precision(probabilities, targets, np.ones((200, 2)))
    assert result == pytest.approx(expected)


def test_species_without_a_positive_is_an_error_not_a_zero() -> None:
    with pytest.raises(ValueError, match="no positive"):
        macro_average_precision(np.ones((3, 1)), np.zeros((3, 1)), np.ones((3, 1)))


# --- Configs ---


@pytest.mark.parametrize(
    "path", sorted((CONFIGS_DIR / "train").glob("*.yaml")), ids=lambda p: p.stem
)
def test_every_committed_config_is_valid(path: Path) -> None:
    config = load_train_config(path)
    assert config.name == path.stem
    override_preprocessing(PreprocessingConfig(), config.preprocessing)


def test_typo_in_a_config_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({"name": "x", "learning_rate": 1.0})


def test_overriding_preprocessing_drops_the_old_statistics() -> None:
    base = PreprocessingConfig().with_normalisation(mean=-40.0, std=20.0)
    changed = override_preprocessing(base, {"subtract_peak": False})
    assert (changed.subtract_peak, changed.norm_mean) == (False, None)


# --- The loop ---


def test_model_learns_and_the_best_epoch_is_kept(cache: FeatureCache, tmp_path: Path) -> None:
    result = train(CONFIG, cache, CODES, device="cpu", run_dir=tmp_path / "run")
    assert result.best_score > 0.95
    history = [json.loads(line) for line in (tmp_path / "run/history.jsonl").open()]
    assert [h["epoch"] for h in history] == list(range(1, len(history) + 1))
    assert max(h["val_macro_map"] for h in history) == result.best_score
    assert history[result.best_epoch - 1]["val_macro_map"] == result.best_score


def test_two_runs_with_one_seed_are_identical_and_another_seed_is_not(
    cache: FeatureCache, tmp_path: Path
) -> None:
    def history(name: str, config: TrainConfig) -> list[float]:
        train(config, cache, CODES, device="cpu", run_dir=tmp_path / name)
        lines = (tmp_path / name / "history.jsonl").read_text().splitlines()
        return [json.loads(line)["val_loss"] for line in lines]

    first = history("a", CONFIG)
    torch.rand(5)  # whatever ran before must not matter
    assert history("b", CONFIG) == first
    assert history("c", CONFIG.model_copy(update={"seed": 1})) != first


def test_model_learns_with_every_augmentation_at_once(cache: FeatureCache, tmp_path: Path) -> None:
    augment = {
        "time_shift_s": 0.1,
        "time_masks": 1,
        "time_width": 4,
        "freq_masks": 1,
        "freq_width": 2,
        "noise_probability": 0.5,
        "mixup_alpha": 0.4,
    }
    config = TrainConfig.model_validate(CONFIG.model_dump() | {"augment": augment, "epochs": 8})
    assert train(config, cache, CODES, device="cpu", run_dir=tmp_path / "r").best_score > 0.95


def test_training_stops_when_validation_stops_improving(
    cache: FeatureCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    scores = iter([0.5, 0.7, 0.6, 0.6, 0.9])
    monkeypatch.setattr(
        "birdsound_ml.training.loop.macro_average_precision", lambda *_: next(scores)
    )
    config = CONFIG.model_copy(update={"epochs": 5, "patience": 2})
    result = train(config, cache, CODES, device="cpu", run_dir=tmp_path / "run")
    assert (result.best_epoch, result.best_score) == (2, 0.7)
    assert len((tmp_path / "run/history.jsonl").read_text().splitlines()) == 4


def test_checkpoint_restores_the_model_with_its_preprocessing(
    cache: FeatureCache, tmp_path: Path
) -> None:
    train(CONFIG, cache, CODES, device="cpu", run_dir=tmp_path / "run")
    restored = load_checkpoint(tmp_path / "run/best.pt")
    assert restored.labels == CODES
    assert restored.preprocessing == cache.config
    assert not restored.model.training
    x = torch.randn(2, 1, 16, 32)
    again = load_checkpoint(tmp_path / "run/best.pt")
    torch.testing.assert_close(restored.model(x), again.model(x))


def test_run_directory_records_where_the_model_came_from(
    cache: FeatureCache, tmp_path: Path
) -> None:
    train(CONFIG, cache, CODES, device="cpu", run_dir=tmp_path / "run")
    assert load_train_config(tmp_path / "run/config.yaml") == CONFIG
    meta = json.loads((tmp_path / "run/meta.json").read_text())
    assert meta["config_hash"] == cache.config.config_hash
    for key in ("git_sha", "git_dirty", "index_hash", "manifests", "test_split_hash", "device"):
        assert key in meta


# --- Continuing an interrupted run ---


def _train_until(
    function: str, call: int, config: TrainConfig, cache: FeatureCache, run_dir: Path
) -> None:
    """The laptop goes off when the loop calls ``function`` for the ``call``-th time."""
    original, calls = getattr(loop, function), iter(range(1, 1000))

    def interrupted(*args: object) -> object:
        if next(calls) == call:
            raise KeyboardInterrupt
        return original(*args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(loop, function, interrupted)
        with pytest.raises(KeyboardInterrupt):
            train(config, cache, CODES, device="cpu", run_dir=run_dir)


def _history(run_dir: Path) -> list[dict[str, float]]:
    lines = [json.loads(line) for line in (run_dir / "history.jsonl").read_text().splitlines()]
    return [{k: v for k, v in line.items() if k != "seconds"} for line in lines]


@pytest.mark.parametrize(
    ("function", "call"),
    [
        ("macro_average_precision", 3),  # in the middle of epoch 3
        ("save_progress", 3),  # epoch 3 is in the history, but its state is not saved
    ],
)
def test_continued_run_equals_an_uninterrupted_one(
    cache: FeatureCache,
    tmp_path: Path,
    function: str,
    call: int,
) -> None:
    # Every source of randomness is on: sampler, dropout, augmentations
    augment = {"time_shift_s": 0.1, "time_masks": 1, "time_width": 4, "mixup_alpha": 0.4}
    config = TrainConfig.model_validate(CONFIG.model_dump() | {"augment": augment})
    whole = train(config, cache, CODES, device="cpu", run_dir=tmp_path / "whole")

    _train_until(function, call, config, cache, tmp_path / "cut")
    torch.rand(5)  # another process has another random state
    assert train(config, cache, CODES, device="cpu", run_dir=tmp_path / "cut") == whole

    assert _history(tmp_path / "cut") == _history(tmp_path / "whole")
    expected = load_checkpoint(tmp_path / "whole/best.pt").model.state_dict()
    for name, tensor in load_checkpoint(tmp_path / "cut/best.pt").model.state_dict().items():
        assert torch.equal(tensor, expected[name]), name


def test_continued_run_says_so_and_leaves_no_state_behind(
    cache: FeatureCache, tmp_path: Path
) -> None:
    _train_until("macro_average_precision", 3, CONFIG, cache, tmp_path / "run")
    assert (tmp_path / "run/last.pt").exists()
    train(CONFIG, cache, CODES, device="cpu", run_dir=tmp_path / "run")
    assert not (tmp_path / "run/last.pt").exists()  # three times the size of the model
    meta = json.loads((tmp_path / "run/meta.json").read_text())
    assert [part["after_epoch"] for part in meta["continued"]] == [2]


def test_best_model_is_not_lost_between_the_two_files(
    cache: FeatureCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = CONFIG.model_copy(update={"patience": 1})
    scores = iter([0.9, 0.1])
    monkeypatch.setattr(loop, "macro_average_precision", lambda *_: next(scores))
    # Epoch 1 stays the best, and its state is saved, but best.pt is not
    _train_until("save_checkpoint", 1, config, cache, tmp_path / "run")
    assert not (tmp_path / "run/best.pt").exists()
    assert train(config, cache, CODES, device="cpu", run_dir=tmp_path / "run").best_epoch == 1
    assert load_checkpoint(tmp_path / "run/best.pt").labels == CODES


def test_stopping_early_is_not_forgotten_by_an_interruption(
    cache: FeatureCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = CONFIG.model_copy(update={"patience": 1})
    scores = iter([0.7, 0.6, 0.9])
    monkeypatch.setattr(loop, "macro_average_precision", lambda *_: next(scores))
    # epoch 2 was the last one, the result is not written
    _train_until("_write_json", 2, config, cache, tmp_path / "run")
    assert train(config, cache, CODES, device="cpu", run_dir=tmp_path / "run").best_epoch == 1


def test_run_is_not_continued_with_other_settings_or_data(
    cache: FeatureCache, tmp_path: Path
) -> None:
    _train_until("macro_average_precision", 2, CONFIG, cache, tmp_path / "run")
    other = CONFIG.model_copy(update={"lr": 0.5})
    with pytest.raises(ValueError, match="other settings"):
        train(other, cache, CODES, device="cpu", run_dir=tmp_path / "run")
    fewer = FeatureCache(cache.directory, cache.index.iloc[3:], cache.config)
    with pytest.raises(ValueError, match="other data"):
        train(CONFIG, fewer, CODES, device="cpu", run_dir=tmp_path / "run")


def test_finished_run_is_never_overwritten(cache: FeatureCache, tmp_path: Path) -> None:
    train(CONFIG, cache, CODES, device="cpu", run_dir=tmp_path / "run")
    with pytest.raises(FileExistsError):
        train(CONFIG, cache, CODES, device="cpu", run_dir=tmp_path / "run")


# --- Multi-class variant (P4-T6) ---


def test_multiclass_gives_noise_an_output_but_reports_only_species() -> None:
    objective = Objective("multiclass")
    assert objective.outputs(15) == 16
    logits = torch.zeros(2, 4)
    logits[0, 3] = 10  # certain of noise
    probabilities = objective.probabilities(logits)
    assert probabilities.shape == (2, 3)
    assert probabilities[0].max() < 0.01
    assert probabilities[1].tolist() == pytest.approx([0.25] * 3)


def test_multiclass_loss_is_cross_entropy_without_the_unknown_classes() -> None:
    logits = torch.tensor([[1.0, 2.0, 0.5, 0.0], [0.0, 1.0, 3.0, 2.0]])
    target = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    mask = torch.tensor([[1.0, 0.0, 1.0], [1.0, 1.0, 1.0]])
    # Window 0: species 1 may sound too, so it is no competitor. Window 1 is noise, class 3
    first = -torch.log_softmax(torch.tensor([1.0, 0.5, 0.0]), 0)[0]
    second = -torch.log_softmax(logits[1], 0)[3]
    loss = Objective("multiclass").loss(logits, target, mask)
    assert loss.item() == pytest.approx(((first + second) / 2).item())


def test_multiclass_model_learns_and_survives_the_checkpoint(
    cache: FeatureCache, tmp_path: Path
) -> None:
    config = CONFIG.model_copy(update={"objective": "multiclass", "epochs": 8})
    assert train(config, cache, CODES, device="cpu", run_dir=tmp_path / "r").best_score > 0.95
    restored = load_checkpoint(tmp_path / "r/best.pt")
    assert restored.objective.outputs(2) == 3
    assert restored.model(torch.randn(1, 1, 16, 32)).shape == (1, 3)
