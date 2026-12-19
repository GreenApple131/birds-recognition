"""P0-T3: worker heartbeat and the beat healthcheck."""

import logging
import os
import time
from pathlib import Path

import pytest

from birdsound_worker import healthcheck
from birdsound_worker.celery_app import HEARTBEAT_INTERVAL_S, app
from birdsound_worker.tasks import heartbeat


def test_beat_schedules_heartbeat() -> None:
    entry = app.conf.beat_schedule["heartbeat"]

    assert entry["task"] == heartbeat.name
    assert entry["schedule"] == HEARTBEAT_INTERVAL_S


def test_heartbeat_logs(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO):
        heartbeat.run()

    assert "heartbeat" in caplog.text


def test_beat_healthcheck_tolerates_missed_heartbeats() -> None:
    assert healthcheck.BEAT_MAX_AGE_S >= 2 * HEARTBEAT_INTERVAL_S


def test_beat_dead_without_liveness_file(tmp_path: Path) -> None:
    assert not healthcheck.beat_is_alive(tmp_path / "missing")


def test_beat_alive_with_fresh_file(tmp_path: Path) -> None:
    path = tmp_path / "alive"
    path.touch()

    assert healthcheck.beat_is_alive(path, max_age_s=90)


def test_beat_dead_with_stale_file(tmp_path: Path) -> None:
    path = tmp_path / "alive"
    path.touch()
    stale = time.time() - 120
    os.utime(path, (stale, stale))

    assert not healthcheck.beat_is_alive(path, max_age_s=90)


def test_healthcheck_cli_rejects_unknown_target() -> None:
    assert healthcheck.main(["worker"]) == 2
