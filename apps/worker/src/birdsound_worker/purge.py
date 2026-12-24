"""Once an hour: remove recordings that are expired or were deleted by their owner."""

import logging
import time
import uuid
from datetime import UTC, datetime, timedelta

from sqlalchemy import delete, or_, select

from birdsound_common.storage import StorageError
from birdsound_db.models import Analysis, Recording
from birdsound_worker.runtime import Runtime

BATCH = 100
# No analysis starts on a recording that is gone (``analysis._claim``). One that had started
# before may still write files, but not for longer than the hard time limit of the task.
GRACE = timedelta(minutes=10)
TIME_BUDGET_S = 240.0  # less than the soft time limit; the rest waits for the next hour

logger = logging.getLogger(__name__)


def purge_expired(runtime: Runtime, now: datetime | None = None) -> int:
    """Objects first, then rows (docs/06-data-model.md): a file without a row would stay in the
    storage forever, while a row whose files are gone is simply tried again next time.
    """
    gone_before = (now or datetime.now(UTC)) - GRACE
    deadline = time.monotonic() + TIME_BUDGET_S
    purged = 0
    last: uuid.UUID | None = None
    while batch := _next_batch(runtime, gone_before, last):
        for recording_id in batch:
            if time.monotonic() > deadline:
                logger.warning("out of time after %d purged recordings", purged)
                return purged
            purged += _purge(runtime, recording_id)
        last = batch[-1]
    if purged:
        logger.info("purged %d recordings", purged)
    return purged


def _next_batch(runtime: Runtime, gone_before: datetime, last: uuid.UUID | None) -> list[uuid.UUID]:
    """Continues after ``last``, so recordings that cannot be purged do not block the others."""
    query = select(Recording.id).where(
        or_(Recording.deleted_at <= gone_before, Recording.expires_at <= gone_before)
    )
    if last is not None:
        query = query.where(Recording.id > last)
    with runtime.sessions() as db:
        return list(db.scalars(query.order_by(Recording.id).limit(BATCH)))


def _purge(runtime: Runtime, recording_id: uuid.UUID) -> bool:
    with runtime.sessions.begin() as db:
        analyses = db.scalars(select(Analysis.id).where(Analysis.recording_id == recording_id))
        folders = [f"analyses/{analysis_id}/" for analysis_id in analyses]
        try:
            for folder in (*folders, f"recordings/{recording_id}/"):
                runtime.media.delete_prefix(folder)
        except StorageError as error:
            logger.warning("recording %s not purged: %s", recording_id, error)
            return False
        db.execute(delete(Recording).where(Recording.id == recording_id))
    return True
