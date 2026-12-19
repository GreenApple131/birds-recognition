"""Celery application shared by the worker and beat containers.

- worker: ``celery -A birdsound_worker.celery_app worker``
- beat:   ``celery -A birdsound_worker.celery_app beat``

Reliability settings for real analysis tasks (acks_late, time limits, prefetch,
visibility timeout) come with the analysis task in P6, see docs/10-ops-and-deploy.md.
"""

import logging
import os
import shutil
from typing import Any

from celery import Celery
from celery.signals import beat_init, before_task_publish, worker_ready

from birdsound_worker.healthcheck import BEAT_LIVENESS_FILE

HEARTBEAT_INTERVAL_S = 30.0

logger = logging.getLogger(__name__)

app = Celery(
    "birdsound",
    broker=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),  # P0-T4: pydantic-settings
    include=["birdsound_worker.tasks"],
)
app.conf.update(
    timezone="UTC",
    task_ignore_result=True,  # no result backend: analysis state lives in Postgres (P6)
    broker_connection_retry_on_startup=True,
    beat_schedule={
        "heartbeat": {
            "task": "birdsound_worker.tasks.heartbeat",
            "schedule": HEARTBEAT_INTERVAL_S,
            # a heartbeat that waited in the queue longer than one interval is useless
            "options": {"expires": HEARTBEAT_INTERVAL_S},
        },
    },
)


def _touch_beat_liveness_file(**_: Any) -> None:
    BEAT_LIVENESS_FILE.touch()


@beat_init.connect
def _enable_beat_liveness_file(**_: Any) -> None:
    """Runs only in the beat process: from now on every publish proves beat is alive."""
    _touch_beat_liveness_file()
    before_task_publish.connect(_touch_beat_liveness_file, weak=False)


@worker_ready.connect
def _log_runtime(**_: Any) -> None:
    """Log what the image actually contains: a wrong torch build shows up on the first start."""
    import torch  # heavy import, needed by the worker only (not by beat or `inspect ping`)

    logger.info(
        "worker ready: torch=%s cuda=%s threads=%d ffmpeg=%s",
        torch.__version__,
        torch.cuda.is_available(),
        torch.get_num_threads(),
        shutil.which("ffmpeg"),
    )
