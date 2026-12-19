"""Celery tasks. The analysis task arrives in P6; for now only the heartbeat.

``shared_task`` binds tasks to whichever app is current instead of importing the
module-level ``app``: this module stays importable without configuration.
"""

import os

from celery import shared_task
from celery.utils.log import get_task_logger

logger = get_task_logger(__name__)


@shared_task(name="birdsound_worker.tasks.heartbeat")
def heartbeat() -> None:
    """Scheduled by beat: a log line proves the whole chain beat → Redis → worker works."""
    logger.info("heartbeat: worker alive (pid=%d)", os.getpid())
