"""Celery tasks: thin wrappers, the work is in ``analysis`` and ``reaper``.

``shared_task`` binds tasks to whichever app is current instead of importing the
module-level ``app``: this module stays importable without configuration.
"""

import logging
import os
import uuid
from typing import Any

from celery import shared_task
from structlog.contextvars import bound_contextvars

from birdsound_db.analyses import ANALYZE_TASK
from birdsound_worker.runtime import runtime

logger = logging.getLogger(__name__)


@shared_task(name="birdsound_worker.tasks.heartbeat")
def heartbeat() -> None:
    """Scheduled by beat: a log line proves the whole chain beat → Redis → worker works."""
    logger.info("heartbeat: worker alive (pid=%d)", os.getpid())


@shared_task(name=ANALYZE_TASK, bind=True)
def analyze_recording(self: Any, analysis_id: str) -> None:
    # heavy imports (torch, onnxruntime): beat imports this module too, and never analyses
    from birdsound_worker.analysis import RETRY_DELAYS_S, TRANSIENT, run_analysis

    context = {"analysis_id": analysis_id}
    if request_id := (self.request.headers or {}).get("request_id"):
        context["request_id"] = request_id
    try:
        with bound_contextvars(**context):
            run_analysis(runtime(), uuid.UUID(analysis_id), self.request.id)
    except TRANSIENT as error:
        # Reached with attempts left, or when even the failure could not be written down (the
        # database is down). Then the retries end here, and the reaper picks the row up later.
        attempt = min(self.request.retries, len(RETRY_DELAYS_S) - 1)
        raise self.retry(
            exc=error, countdown=RETRY_DELAYS_S[attempt], max_retries=len(RETRY_DELAYS_S)
        ) from error


@shared_task(name="birdsound_worker.tasks.purge_expired_recordings")
def purge_expired_recordings() -> None:
    from birdsound_worker.purge import purge_expired

    purge_expired(runtime())


@shared_task(name="birdsound_worker.tasks.watch_backups")
def watch_backups() -> None:
    from birdsound_worker import backup_watch

    backup_watch.watch_backups(runtime())


@shared_task(name="birdsound_worker.tasks.reap_stuck_analyses")
def reap_stuck_analyses() -> None:
    from birdsound_worker.reaper import reap

    reap(runtime(), lambda analysis_id: analyze_recording.delay(str(analysis_id)))
