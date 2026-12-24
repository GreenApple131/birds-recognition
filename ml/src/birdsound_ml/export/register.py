"""Give the service a model: files → object storage, description → ``model_versions``.

    uv run python -m birdsound_ml.export.register ml/models/cnn-0.1.0 --default

A registered version never changes. Old analyses refer to it, and workers keep it on disk; new
weights are a new version. Registering the same package again is allowed and does nothing new.
"""

import argparse
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.orm import Session

from audio_core.model_package import CONFIG_FILE, MODEL_FILE, load_model_config
from birdsound_common.settings import PostgresSettings, S3Settings, load_settings
from birdsound_common.storage import ObjectStorage
from birdsound_db.connection import make_engine
from birdsound_db.models import ModelVersion, Species

METRICS_FILE = "metrics.json"

logger = logging.getLogger(__name__)


class RegisterSettings(PostgresSettings, S3Settings):
    pass


def register(
    directory: Path,
    db: Session,
    storage: ObjectStorage,
    *,
    default: bool = False,
    mlflow_run_id: str | None = None,
) -> ModelVersion:
    """The caller commits. Files go first: a row must not point at a missing model."""
    config = load_model_config(directory / CONFIG_FILE)
    known = set(db.scalars(select(Species.code)))
    if unknown := [label for label in config.labels if label not in known]:
        raise ValueError(f"species missing in the database: {', '.join(unknown)}")

    sha256 = hashlib.sha256((directory / MODEL_FILE).read_bytes()).hexdigest()
    folder = f"models/{config.version}"
    model = db.scalars(
        select(ModelVersion).where(ModelVersion.version == config.version)
    ).one_or_none()
    if model is None:
        metrics_path = directory / METRICS_FILE
        metrics: dict[str, Any] = (
            json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        )
        for file in sorted(directory.iterdir()):
            storage.put_file(f"{folder}/{file.name}", file)
        model = ModelVersion(
            version=config.version,
            architecture=config.architecture,
            onnx_key=f"{folder}/{MODEL_FILE}",
            onnx_sha256=sha256,
            config_hash=config.config_hash,
            preprocessing_config=config.preprocessing.model_dump(mode="json"),
            labels=config.labels,
            thresholds=config.thresholds,
            metrics=metrics,
            mlflow_run_id=mlflow_run_id,
        )
        db.add(model)
        logger.info("registered %s", config.version)
    elif (model.onnx_sha256, model.config_hash) != (sha256, config.config_hash):
        raise ValueError(f"{config.version} is registered with other content: use a new version")
    if default:
        # the old one first: the database allows only one default at any moment
        db.execute(update(ModelVersion).values(is_default=False))
        db.flush()
        model.is_default = True
        logger.info("%s is now the default model", config.version)
    db.flush()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path, help="package made by birdsound_ml.export")
    parser.add_argument("--default", action="store_true", help="use it for new analyses")
    parser.add_argument("--mlflow-run-id")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    settings = load_settings(RegisterSettings)
    engine = make_engine(settings)
    storage = ObjectStorage(settings, settings.s3_bucket_models)
    with Session(engine) as db, db.begin():
        register(
            args.directory, db, storage, default=args.default, mlflow_run_id=args.mlflow_run_id
        )
    engine.dispose()


if __name__ == "__main__":
    main()
