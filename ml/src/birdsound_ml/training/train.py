"""Train a model from a config file (P3-T3).

    uv run python -m birdsound_ml.training.train ml/configs/train/baseline.yaml [--device cpu]
    uv run python -m birdsound_ml.training.train --resume ml/runs/<id>

The result is ``ml/runs/<name>-<time>/``. It is copied to MLflow if the server answers
(``make up-ml``); if not, ``birdsound_ml.training.tracking`` copies it later.
"""

import argparse
import logging
from datetime import datetime
from pathlib import Path

from birdsound_common.settings import load_settings
from birdsound_ml.config import load_preprocessing
from birdsound_ml.data.feature_cache import open_cache
from birdsound_ml.data.manifest import load_noise, load_recordings
from birdsound_ml.data.species import load_species
from birdsound_ml.paths import RUNS_DIR
from birdsound_ml.settings import TrackingSettings
from birdsound_ml.training.config import load_train_config, override_preprocessing
from birdsound_ml.training.device import default_device
from birdsound_ml.training.loop import train
from birdsound_ml.training.tracking import is_available, log_run

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train a model (P3-T3)")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("config", nargs="?", type=Path)
    what.add_argument("--resume", type=Path, help="finish this interrupted run")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--workers", type=int, default=2, help="processes that read the cache")
    parser.add_argument("--no-mlflow", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_train_config(args.resume / "config.yaml" if args.resume else args.config)
    species = load_species()
    cache = open_cache(
        load_recordings(),
        load_noise(),
        species,
        override_preprocessing(load_preprocessing(), config.preprocessing),
        config.strategy,
    )
    run_dir = args.resume or RUNS_DIR / f"{config.name}-{datetime.now():%Y%m%d-%H%M%S}"
    logger.info("%s on %s", run_dir.name, args.device)
    result = train(
        config,
        cache,
        [s.code for s in species],
        device=args.device,
        run_dir=run_dir,
        workers=args.workers,
    )
    logger.info("best epoch %d: val macro-mAP %.4f", result.best_epoch, result.best_score)
    if args.no_mlflow:
        return 0
    uri = str(load_settings(TrackingSettings).mlflow_tracking_uri)
    if is_available(uri):
        log_run(run_dir, uri)
    else:
        logger.warning(
            "MLflow does not answer; later: python -m birdsound_ml.training.tracking %s", run_dir
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
