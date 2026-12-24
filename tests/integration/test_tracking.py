"""Copying a run to a real MLflow server (``make up-ml``)."""

import json
import uuid
from pathlib import Path

import mlflow
import pytest

from birdsound_common.settings import load_settings
from birdsound_ml.settings import TrackingSettings
from birdsound_ml.training import tracking
from birdsound_ml.training.config import TrainConfig, save_train_config

pytestmark = pytest.mark.integration


@pytest.fixture
def uri(monkeypatch: pytest.MonkeyPatch) -> str:
    uri = str(load_settings(TrackingSettings).mlflow_tracking_uri)
    if not tracking.is_available(uri):
        pytest.skip("MLflow is not running: make up-ml")
    monkeypatch.setattr(tracking, "EXPERIMENT", "integration-test")
    monkeypatch.setattr(tracking, "REGISTERED_MODEL", "integration-test")
    return uri


def test_a_run_is_copied_once_with_everything(uri: str, tmp_path: Path) -> None:
    run_dir = tmp_path / f"tiny-{uuid.uuid4().hex[:8]}"
    run_dir.mkdir()
    save_train_config(TrainConfig(name="tiny"), run_dir / "config.yaml")
    meta = {"git_sha": "abc", "manifests": {"noise": "123"}, "best_val_macro_map": 0.5}
    (run_dir / "meta.json").write_text(json.dumps(meta))
    epochs = [{"epoch": i, "val_macro_map": i / 10} for i in (1, 2)]
    (run_dir / "history.jsonl").write_text("\n".join(map(json.dumps, epochs)) + "\n")

    run_id = tracking.log_run(run_dir, uri)

    client = mlflow.MlflowClient(uri)
    run = client.get_run(run_id)
    assert run.info.status == "FINISHED"
    assert run.data.params["lr"] == "0.001"
    assert run.data.params["model.dropout"] == "0.3"
    assert run.data.params["meta.manifests.noise"] == "123"
    assert run.data.metrics["best_val_macro_map"] == 0.5
    curve = client.get_metric_history(run_id, "val_macro_map")
    assert [(m.step, m.value) for m in curve] == [(1, 0.1), (2, 0.2)]
    assert {f.path for f in client.list_artifacts(run_id)} >= {"config.yaml", "history.jsonl"}

    # The evaluation comes later and joins the same run
    (run_dir / "metrics.json").write_text(json.dumps({"val": {"recording_macro_f1": 0.7}}))
    assert tracking.log_run(run_dir, uri) == run_id
    assert client.get_run(run_id).data.metrics["val.recording_macro_f1"] == 0.7

    # A package made from the run: one version in the registry, however often it is copied
    package = tmp_path / "tiny-0.1.0"
    package.mkdir()
    (package / "model_card.md").write_text("# tiny")
    number = tracking.register_package(package, run_id, uri)
    assert tracking.register_package(package, run_id, uri) == number
    version = client.get_model_version(tracking.REGISTERED_MODEL, number)
    assert version.run_id == run_id
    assert [f.path for f in client.list_artifacts(run_id, "tiny-0.1.0")] == [
        "tiny-0.1.0/model_card.md"
    ]
    client.delete_registered_model(tracking.REGISTERED_MODEL)
    client.delete_run(run_id)


def test_dead_server_is_noticed_quickly() -> None:
    assert not tracking.is_available("http://localhost:1/")
