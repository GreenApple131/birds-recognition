"""State changes of an analysis that api and worker have in common (figure 6, docs/03).

Every change is one ``UPDATE ... WHERE status = <expected>``. Reading the status, deciding in
Python and writing it back would let two processes decide at the same time.
"""

import json
import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime

from sqlalchemy import select, update
from sqlalchemy.orm import Session, sessionmaker

from birdsound_db.models import Analysis, AnalysisStatus, ModelVersion

# The api sends the task by name: importing the worker would bring torch into its image.
ANALYZE_TASK = "birdsound_worker.tasks.analyze_recording"

logger = logging.getLogger(__name__)


def event_channel(analysis_id: uuid.UUID) -> str:
    """Redis pub/sub channel: the worker reports here, the api forwards to the browser."""
    return f"analysis:{analysis_id}"


def event(analysis_id: uuid.UUID, status: AnalysisStatus, progress: float) -> str:
    return json.dumps(
        {"analysis_id": str(analysis_id), "status": status.value, "progress": round(progress, 3)}
    )


def find_model(db: Session, version: str | None = None) -> ModelVersion | None:
    """An active model: the given version, or the default one."""
    query = select(ModelVersion).where(ModelVersion.is_active)
    if version is None:
        return db.scalars(query.where(ModelVersion.is_default)).one_or_none()
    return db.scalars(query.where(ModelVersion.version == version)).one_or_none()


def enqueue(
    sessions: sessionmaker[Session],
    analysis_id: uuid.UUID,
    send: Callable[[uuid.UUID], object],
) -> bool:
    """Publish the task of a committed analysis: ``uploaded`` → ``queued``.

    Call it after the commit: a worker could otherwise look for a row that is not there yet.
    The price is a gap: the process may die, or Redis refuse, between the two steps. Then the
    analysis stays ``uploaded``, and the reaper publishes it again. For the same reason a
    failure here is not an error of the request.
    """
    try:
        send(analysis_id)
    except Exception:
        logger.warning("analysis %s not queued, left to the reaper", analysis_id, exc_info=True)
        return False
    with sessions.begin() as db:
        db.execute(
            update(Analysis)
            # a fast worker may have started, or even finished, by now
            .where(Analysis.id == analysis_id, Analysis.status == AnalysisStatus.UPLOADED)
            .values(status=AnalysisStatus.QUEUED, queued_at=datetime.now(UTC))
        )
    return True
