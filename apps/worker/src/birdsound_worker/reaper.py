"""Every minute: find analyses that got stuck, and move them on.

Between the commit of a row and the message in Redis there is a gap in which a process can
die; Redis keeps the queue in memory only; a worker can be killed. None of this raises an
error anywhere, the analysis just stays as it is. Its age tells.
"""

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta

from redis.exceptions import RedisError
from sqlalchemy import select, update

from birdsound_db.analyses import enqueue, event, event_channel
from birdsound_db.models import Analysis, AnalysisStatus
from birdsound_worker.analysis import MAX_ATTEMPTS
from birdsound_worker.runtime import Runtime

UPLOADED_FOR = timedelta(minutes=5)
QUEUED_FOR = timedelta(minutes=30)
PROCESSING_FOR = timedelta(minutes=10)  # more than the hard time limit of the task

logger = logging.getLogger(__name__)


def reap(
    runtime: Runtime, send: Callable[[uuid.UUID], object], now: datetime | None = None
) -> dict[str, int]:
    """Returns how many analyses were published again and how many were given up."""
    now = now or datetime.now(UTC)
    overdue = Analysis.started_at < now - PROCESSING_FOR
    processing = Analysis.status == AnalysisStatus.PROCESSING
    with runtime.sessions.begin() as db:
        db.execute(
            update(Analysis)
            .where(processing, overdue, Analysis.attempts < MAX_ATTEMPTS)
            .values(status=AnalysisStatus.UPLOADED, progress=0.0, celery_task_id=None)
        )
        waited = (Analysis.status == AnalysisStatus.QUEUED) & (
            Analysis.queued_at < now - QUEUED_FOR
        )
        given_up = db.scalars(
            update(Analysis)
            .where((processing & overdue) | waited)
            .values(
                status=AnalysisStatus.FAILED,
                error_code="timeout",
                error_message="The analysis took too long.",
                finished_at=now,
            )
            .returning(Analysis.id)
        ).all()
        lost = db.scalars(
            select(Analysis.id)
            .where(
                Analysis.status == AnalysisStatus.UPLOADED,
                Analysis.created_at < now - UPLOADED_FOR,
            )
            .order_by(Analysis.created_at)
        ).all()
    for analysis_id in given_up:
        try:
            message = event(analysis_id, AnalysisStatus.FAILED, 0.0)
            runtime.redis.publish(event_channel(analysis_id), message)
        except RedisError:
            logger.warning("analysis %s: event not published", analysis_id)
    published = sum(enqueue(runtime.sessions, analysis_id, send) for analysis_id in lost)
    if given_up or lost:
        logger.warning("reaper: %d published again, %d given up", published, len(given_up))
    return {"published": published, "given_up": len(given_up)}
