"""Copy a finished run directory to MLflow (ADR-0007).

    uv run python -m birdsound_ml.training.tracking ml/runs/<id> [...]
    uv run python -m birdsound_ml.training.tracking ml/runs/<id> --package ml/models/<version>

Training itself only writes files, so it needs no server: a run made offline (Kaggle, a plane,
Docker switched off) is copied later by the same code. Copying again only refreshes the
evaluation (``metrics.json``), which appears after the training.
"""

import argparse
import json
import logging
import urllib.request
from pathlib import Path
from typing import Any

import mlflow
import yaml
from mlflow.entities import Metric

from birdsound_common.settings import load_settings
from birdsound_ml.settings import TrackingSettings

logger = logging.getLogger(__name__)

EXPERIMENT = "birdsound"
REGISTERED_MODEL = "birdsound"


def is_available(tracking_uri: str) -> bool:
    """Ask first: the MLflow client retries a dead server for minutes."""
    try:
        with urllib.request.urlopen(f"{tracking_uri.rstrip('/')}/health", timeout=3) as response:
            return bool(response.status == 200)
    except OSError:
        return False


def log_run(run_dir: Path, tracking_uri: str) -> str:
    """Upload parameters, metrics per epoch and files. Returns the MLflow run id."""
    client = mlflow.MlflowClient(tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT)
    experiment_id = experiment.experiment_id if experiment else client.create_experiment(EXPERIMENT)
    known = client.search_runs(
        [experiment_id], f"tags.run_dir = '{run_dir.name}' and attributes.status = 'FINISHED'"
    )
    if known:
        run_id = str(known[0].info.run_id)
        _log_evaluation(client, run_id, run_dir)
        return run_id

    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    meta = json.loads((run_dir / "meta.json").read_text(encoding="utf-8"))
    run_id = str(client.create_run(experiment_id, run_name=run_dir.name).info.run_id)
    try:
        client.set_tag(run_id, "run_dir", run_dir.name)
        results = {k: meta.pop(k) for k in ("best_val_macro_map", "best_epoch") if k in meta}
        for key, value in _flatten(config | {"meta": meta}).items():
            client.log_param(run_id, key, value)
        client.log_batch(run_id, metrics=_history(run_dir))
        for key, value in results.items():
            client.log_metric(run_id, key, value)
        client.log_artifacts(run_id, str(run_dir))
        _log_evaluation(client, run_id, run_dir)
    except BaseException:
        client.set_terminated(run_id, "FAILED")
        raise
    client.set_terminated(run_id)
    return run_id


def register_package(package: Path, run_id: str, tracking_uri: str) -> str:
    """Add a model package to the MLflow Registry, linked to its run. Returns its number there.

    The service does not read the Registry: it takes models from the database and S3
    (``birdsound_ml.export.register``). Here one can see which run a released model came from.
    """
    client = mlflow.MlflowClient(tracking_uri)
    if not client.search_registered_models(f"name = '{REGISTERED_MODEL}'"):
        client.create_registered_model(REGISTERED_MODEL)
    for known in client.search_model_versions(f"name = '{REGISTERED_MODEL}'"):
        if known.tags.get("version") == package.name:
            return str(known.version)
    client.log_artifacts(run_id, str(package), package.name)
    created = client.create_model_version(
        REGISTERED_MODEL,
        source=f"{client.get_run(run_id).info.artifact_uri}/{package.name}",
        run_id=run_id,
        tags={"version": package.name},
    )
    return str(created.version)


def _log_evaluation(client: mlflow.MlflowClient, run_id: str, run_dir: Path) -> None:
    path = run_dir / "metrics.json"
    if not path.exists():
        return
    client.log_artifact(run_id, str(path))
    for key, value in _flatten(json.loads(path.read_text(encoding="utf-8"))).items():
        client.log_metric(run_id, key, value)


def _history(run_dir: Path) -> list[Metric]:
    metrics = []
    for line in (run_dir / "history.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        epoch = record.pop("epoch")
        metrics += [Metric(key, value, 0, epoch) for key, value in record.items()]
    return metrics


def _flatten(values: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in values.items():
        if isinstance(value, dict) and value:
            flat |= _flatten(value, f"{prefix}{key}.")
        else:
            flat[prefix + key] = value
    return flat


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Copy run directories to MLflow")
    parser.add_argument("run_dirs", nargs="+", type=Path)
    parser.add_argument("--package", type=Path, help="model made from the (single) run")
    args = parser.parse_args(argv)
    if args.package and len(args.run_dirs) != 1:
        parser.error("--package needs exactly one run")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uri = str(load_settings(TrackingSettings).mlflow_tracking_uri)
    for run_dir in args.run_dirs:
        run_id = log_run(run_dir, uri)
        logger.info("%s -> run %s", run_dir.name, run_id)
        if args.package:
            number = register_package(args.package, run_id, uri)
            logger.info("%s -> registry version %s", args.package.name, number)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
