"""Which rows exist for a visitor: not the deleted ones, and not the expired ones either.

The clean-up task removes both later. Until it comes, they must already be gone from the outside.
"""

import uuid
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from birdsound_api.errors import not_found
from birdsound_db.models import Analysis, Recording


def visible_recording(db: Session, recording_id: uuid.UUID) -> Recording:
    recording = db.get(Recording, recording_id)
    if recording is None or not _exists(recording):
        raise not_found("Recording")
    return recording


def visible_analysis(db: Session, analysis_id: uuid.UUID) -> Analysis:
    analysis = db.get(Analysis, analysis_id)
    if analysis is None or not _exists(analysis.recording):
        raise not_found("Analysis")
    return analysis


def _exists(recording: Recording) -> bool:
    expired = recording.expires_at is not None and recording.expires_at <= datetime.now(UTC)
    return recording.deleted_at is None and not expired
