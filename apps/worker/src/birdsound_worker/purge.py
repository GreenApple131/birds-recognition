"""Once an hour: remove recordings that are expired or were deleted by their owner."""

import logging
from datetime import UTC, datetime

from sqlalchemy import delete, or_, select

from birdsound_common.storage import StorageError
from birdsound_db.models import Analysis, Recording
from birdsound_worker.runtime import Runtime

BATCH = 100

logger = logging.getLogger(__name__)


def purge_expired(runtime: Runtime, now: datetime | None = None) -> int:
    """Objects first, then rows (docs/06-data-model.md): a file without a row would stay in the
    storage forever, while a row whose files are gone is simply tried again next time.
    """
    now = now or datetime.now(UTC)
    with runtime.sessions() as db:
        gone = db.scalars(
            select(Recording.id)
            .where(or_(Recording.deleted_at.is_not(None), Recording.expires_at <= now))
            .order_by(Recording.created_at)
            .limit(BATCH)
        ).all()
    purged = 0
    for recording_id in gone:
        with runtime.sessions.begin() as db:
            query = select(Analysis.id).where(Analysis.recording_id == recording_id)
            folders = [f"analyses/{analysis_id}/" for analysis_id in db.scalars(query)]
            try:
                for folder in (*folders, f"recordings/{recording_id}/"):
                    runtime.media.delete_prefix(folder)
            except StorageError as error:
                logger.warning("recording %s not purged: %s", recording_id, error)
                continue
            db.execute(delete(Recording).where(Recording.id == recording_id))
            purged += 1
    if purged:
        logger.info("purged %d recordings", purged)
    return purged
