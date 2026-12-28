"""Run a list of experiments one after another (phase 4).

    uv run python -m birdsound_ml.training.sweep ml/configs/train/a.yaml ml/configs/train/b.yaml

Each experiment is trained, evaluated on the validation split (never on test) and added to
``ml/reports/experiments.csv``. A config that is already in the table is skipped, so an
interrupted sweep continues where it stopped, and a run stopped halfway goes on after its last
finished epoch. A feature cache that a config needs and that does not exist yet is built first.
"""

import argparse
import json
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

from birdsound_ml.paths import REPORTS_DIR, RUNS_DIR
from birdsound_ml.training.config import TrainConfig, load_train_config, override_preprocessing

logger = logging.getLogger(__name__)

TABLE = REPORTS_DIR / "experiments.csv"
EVALUATION_LIMIT_S = 1800  # it takes minutes; one that hangs must not stop the night in silence
MIN_FREE_BYTES = 3_000_000_000  # swap grows on the same disk


def changes(config: TrainConfig) -> str:
    """What differs from the baseline, e.g. ``augment.time_masks=2``."""
    mine, base = (
        _flat(config.model_dump(mode="json")),
        _flat(TrainConfig(name="baseline").model_dump(mode="json")),
    )
    return ", ".join(f"{k}={v}" for k, v in mine.items() if k != "name" and base.get(k) != v)


def result_row(run_dir: Path) -> dict[str, object]:
    """One line of the table from the files of a finished and evaluated run."""
    config = load_train_config(run_dir / "config.yaml")
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    metrics = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))["val"]
    return {
        "name": config.name,
        "run": run_dir.name,
        "changes": changes(config),
        **{key: round(value, 4) for key, value in metrics.items()},
        "best_epoch": meta["best_epoch"],
        "minutes": meta["minutes"],
        "git_sha": (meta["git_sha"] or "")[:7],
    }


def add_row(row: dict[str, object], table: Path = TABLE) -> None:
    """Add the run, or replace its earlier evaluation."""
    old = pd.read_csv(table) if table.exists() else pd.DataFrame(columns=list(row))
    new = pd.concat([old[old["run"] != row["run"]], pd.DataFrame([row])], ignore_index=True)
    new.to_csv(table, index=False)


def earlier_run(config: TrainConfig, runs_dir: Path = RUNS_DIR) -> Path | None:
    """The newest run of exactly this config that can be continued or only lacks evaluation."""
    for run_dir in sorted(runs_dir.glob(f"{config.name}-*"), reverse=True):
        if not (run_dir / "meta.json").exists():
            continue
        if load_train_config(run_dir / "config.yaml") != config:
            continue
        if (run_dir / "last.pt").exists() or _is_trained(run_dir):
            return run_dir
    return None


def _is_trained(run_dir: Path) -> bool:
    return "best_epoch" in json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))


def _flat(values: dict[str, object], prefix: str = "") -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in values.items():
        result |= (
            _flat(value, f"{prefix}{key}.") if isinstance(value, dict) else {prefix + key: value}
        )
    return result


def _run(config_path: Path) -> None:
    """In separate processes: each one returns its memory to the system when it ends."""
    config = load_train_config(config_path)
    python = [sys.executable, "-m"]
    subprocess.run(
        [*python, "birdsound_ml.training.sweep", "--cache", str(config_path)], check=True
    )
    run_dir = earlier_run(config)
    if run_dir is None or not _is_trained(run_dir):
        what = [str(config_path)] if run_dir is None else ["--resume", str(run_dir)]
        train = [*python, "birdsound_ml.training.train", *what, "--no-mlflow"]
        subprocess.run(train, check=True)
        run_dir = earlier_run(config)
    evaluate = [*python, "birdsound_ml.training.sweep", "--evaluate", str(run_dir)]
    subprocess.run(evaluate, check=True, timeout=EVALUATION_LIMIT_S)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and compare a list of configs")
    parser.add_argument("configs", nargs="*", type=Path)
    parser.add_argument("--evaluate", type=Path, help="only evaluate this finished run")
    parser.add_argument("--cache", type=Path, help="only make sure this config has its cache")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.cache:
        from birdsound_ml.config import load_preprocessing
        from birdsound_ml.data.feature_cache import ensure_cache
        from birdsound_ml.data.manifest import load_noise, load_recordings
        from birdsound_ml.data.species import load_species

        config = load_train_config(args.cache)
        preprocessing = override_preprocessing(load_preprocessing(), config.preprocessing)
        cache = ensure_cache(
            load_recordings(), load_noise(), load_species(), preprocessing, config.strategy
        )
        logger.info("cache %s: %d windows", cache.directory.name, len(cache.index))
        return 0

    if args.evaluate:
        from birdsound_ml.evaluation.report import evaluate_run
        from birdsound_ml.training.device import default_device

        evaluate_run(args.evaluate, test=False, device=default_device(), workers=3)
        add_row(result_row(args.evaluate))
        return 0

    for path in args.configs:
        name = load_train_config(path).name
        done = set(pd.read_csv(TABLE)["name"]) if TABLE.exists() else set()
        if name in done:
            logger.info("%s is already in the table", name)
            continue
        if shutil.disk_usage(REPORTS_DIR).free < MIN_FREE_BYTES:
            logger.error("less than %.0f GB free on the disk: stopping", MIN_FREE_BYTES / 1e9)
            return 1
        _run(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
