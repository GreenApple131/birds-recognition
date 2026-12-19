"""Celery tasks. The analysis task arrives in P6; for now only the heartbeat."""

import os

from celery.utils.log import get_task_logger

from birdsound_worker.celery_app import app

logger = get_task_logger(__name__)


@app.task(name="birdsound_worker.tasks.heartbeat")
def heartbeat() -> None:
    """Scheduled by beat: a log line proves the whole chain beat → Redis → worker works."""
    logger.info("heartbeat: worker alive (pid=%d)", os.getpid())
