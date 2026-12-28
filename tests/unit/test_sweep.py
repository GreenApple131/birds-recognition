"""The table of experiments."""

import json
from pathlib import Path

import pandas as pd

from birdsound_ml.training.config import TrainConfig, save_train_config
from birdsound_ml.training.sweep import add_row, changes, earlier_run, result_row


def test_changes_name_only_what_differs_from_the_baseline() -> None:
    assert changes(TrainConfig(name="baseline")) == ""
    config = TrainConfig.model_validate(
        {"name": "x", "seed": 1, "augment": {"time_masks": 2}, "preprocessing": {"n_mels": 64}}
    )
    assert changes(config) == "seed=1, preprocessing.n_mels=64, augment.time_masks=2"


def test_row_uses_validation_and_never_the_test_split(tmp_path: Path) -> None:
    save_train_config(TrainConfig(name="x"), tmp_path / "config.yaml")
    meta = {"best_epoch": 7, "minutes": 30.5, "git_sha": "0123456789"}
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    metrics = {"val": {"recording_macro_f1": 0.71234567}, "test": {"recording_macro_f1": 0.1}}
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    row = result_row(tmp_path)
    assert (row["recording_macro_f1"], row["best_epoch"], row["git_sha"]) == (0.7123, 7, "0123456")


def test_evaluating_a_run_again_replaces_its_row(tmp_path: Path) -> None:
    table = tmp_path / "t.csv"
    add_row({"name": "a", "run": "a-1", "score": 0.5}, table)
    add_row({"name": "b", "run": "b-1", "score": 0.6}, table)
    add_row({"name": "a", "run": "a-1", "score": 0.7}, table)
    assert pd.read_csv(table).set_index("run")["score"].to_dict() == {"b-1": 0.6, "a-1": 0.7}


def _run_dir(root: Path, name: str, config: TrainConfig, meta: dict[str, object]) -> Path:
    directory = root / name
    directory.mkdir()
    save_train_config(config, directory / "config.yaml")
    (directory / "meta.json").write_text(json.dumps(meta))
    return directory


def test_sweep_continues_the_newest_run_that_can_be_continued(tmp_path: Path) -> None:
    config = TrainConfig(name="x")
    assert earlier_run(config, tmp_path) is None
    _run_dir(tmp_path, "x-20260101-000000", config, {})  # stopped before its state was saved
    assert earlier_run(config, tmp_path) is None
    interrupted = _run_dir(tmp_path, "x-20260102-000000", config, {})
    (interrupted / "last.pt").touch()
    assert earlier_run(config, tmp_path) == interrupted
    # Trained to the end, but the evaluation was interrupted
    trained = _run_dir(tmp_path, "x-20260103-000000", config, {"best_epoch": 3})
    assert earlier_run(config, tmp_path) == trained


def test_sweep_does_not_continue_a_run_of_another_config(tmp_path: Path) -> None:
    changed = _run_dir(tmp_path, "x-20260101-000000", TrainConfig(name="x", seed=1), {})
    longer_name = _run_dir(tmp_path, "x-aug-20260101-000000", TrainConfig(name="x-aug"), {})
    for directory in (changed, longer_name):
        (directory / "last.pt").touch()
    assert earlier_run(TrainConfig(name="x"), tmp_path) is None
