"""Celery application factory, shared by the worker and beat containers.

The CLI entry point (``celery -A birdsound_worker.celery_app``) lives in ``celery_app``:
importing this module reads no environment, so tests build the app from their own settings.

What the reliability settings mean together: docs/10-ops-and-deploy.md.
"""

import logging
import shutil
import sys
from typing import Any

from celery import Celery
from celery.schedules import crontab
from celery.signals import (
    beat_init,
    before_task_publish,
    setup_logging,
    worker_init,
    worker_process_init,
    worker_ready,
)

from birdsound_common.logs import configure_logging
from birdsound_worker import runtime
from birdsound_worker.healthcheck import BEAT_LIVENESS_FILE
from birdsound_worker.settings import WorkerSettings

HEARTBEAT_INTERVAL_S = 30.0
REAPER_INTERVAL_S = 60.0
# By the clock and not "every 3600 s": an interval starts anew with every restart of beat, so
# with restarts more often than once an hour these tasks would never run.
PURGE_SCHEDULE = crontab(minute=17)
BACKUP_WATCH_SCHEDULE = crontab(minute=47)
HOUR_S = 3600.0
SOFT_TIME_LIMIT_S = 300  # the task gets an exception and marks the analysis as failed
TIME_LIMIT_S = 360  # the process is killed; the reaper finishes the paperwork
# Redis hands a message out again when it is not acknowledged for this long. It must be longer
# than any task, or a second worker starts on a file the first one is still busy with.
VISIBILITY_TIMEOUT_S = 3600

logger = logging.getLogger(__name__)


def create_celery_app(settings: WorkerSettings) -> Celery:
    runtime.configure(settings)
    app = Celery(
        "birdsound",
        broker=str(settings.redis_url),
        include=["birdsound_worker.tasks"],
    )
    app.conf.update(
        timezone="UTC",
        task_ignore_result=True,  # no result backend: analysis state lives in Postgres (P6)
        broker_connection_retry_on_startup=True,
        # a message is acknowledged after the task, not before: a killed worker loses nothing
        task_acks_late=True,
        task_reject_on_worker_lost=True,
        worker_prefetch_multiplier=1,  # long tasks: do not reserve one that others could start
        task_soft_time_limit=SOFT_TIME_LIMIT_S,
        task_time_limit=TIME_LIMIT_S,
        broker_transport_options={"visibility_timeout": VISIBILITY_TIMEOUT_S},
        worker_max_tasks_per_child=100,  # whatever leaks in native libraries is freed
        worker_proc_alive_timeout=60,  # a new process loads the model before it reports back
        beat_schedule={
            "heartbeat": {
                "task": "birdsound_worker.tasks.heartbeat",
                "schedule": HEARTBEAT_INTERVAL_S,
                # a heartbeat that waited in the queue longer than one interval is useless
                "options": {"expires": HEARTBEAT_INTERVAL_S},
            },
            "reap-stuck-analyses": {
                "task": "birdsound_worker.tasks.reap_stuck_analyses",
                "schedule": REAPER_INTERVAL_S,
                "options": {"expires": REAPER_INTERVAL_S},
            },
            "purge-expired-recordings": {
                "task": "birdsound_worker.tasks.purge_expired_recordings",
                "schedule": PURGE_SCHEDULE,
                "options": {"expires": HOUR_S},
            },
            "watch-backups": {
                "task": "birdsound_worker.tasks.watch_backups",
                "schedule": BACKUP_WATCH_SCHEDULE,
                "options": {"expires": HOUR_S},
            },
        },
    )
    return app


# Signal handlers are global (not bound to one app): connected once, at import.


@setup_logging.connect
def _configure_logging(**_: Any) -> None:
    """With a receiver for this signal Celery leaves logging alone."""
    service = "beat" if "beat" in sys.argv else "worker"
    configure_logging(service, runtime.current_settings().log_format)


def _touch_beat_liveness_file(**_: Any) -> None:
    BEAT_LIVENESS_FILE.touch()


@beat_init.connect
def _enable_beat_liveness_file(**_: Any) -> None:
    """Runs only in the beat process: from now on every publish proves beat is alive."""
    _touch_beat_liveness_file()
    before_task_publish.connect(_touch_beat_liveness_file, weak=False)


@worker_init.connect
def _check_default_model(**_: Any) -> None:
    """Before the first task: a worker with a wrong model must not start (P6-T5)."""
    from birdsound_worker.startup import check_default_model

    check_default_model()


@worker_process_init.connect
def _load_default_model(**_: Any) -> None:
    """Otherwise the first visitor would wait for it."""
    from birdsound_worker.startup import load_default_model

    load_default_model()


@worker_ready.connect
def _serve_metrics(**_: Any) -> None:
    """In the parent, which outlives its children and can see the numbers of all of them."""
    from birdsound_worker.metrics import serve_metrics

    current = runtime.runtime()
    serve_metrics(current.settings.worker_metrics_port, current.redis)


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
