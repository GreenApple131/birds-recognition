"""Which rows exist for a visitor: not the deleted, the expired, or those of another user.

All of them are "not found": "forbidden" would tell that they exist. The clean-up task removes
deleted and expired ones later; until it comes, they must already be gone from the outside.
"""

import uuid
from datetime import UTC, datetime

from sqlalchemy.orm import Session

from birdsound_api.auth import Viewer
from birdsound_api.errors import not_found
from birdsound_db.models import Analysis, Recording


def visible_recording(db: Session, recording_id: uuid.UUID, viewer: Viewer | None) -> Recording:
    recording = db.get(Recording, recording_id)
    if recording is None or not _exists_for(viewer, recording):
        raise not_found("Recording")
    return recording


def visible_analysis(db: Session, analysis_id: uuid.UUID, viewer: Viewer | None) -> Analysis:
    analysis = db.get(Analysis, analysis_id)
    if analysis is None or not _exists_for(viewer, analysis.recording):
        raise not_found("Analysis")
    return analysis


def is_owner(recording: Recording, viewer: Viewer | None, anon_session: uuid.UUID | None) -> bool:
    """Knowing the address is enough to look at an anonymous recording, but not to delete it."""
    if recording.user_id is not None:
        return viewer is not None and viewer.id == recording.user_id
    return anon_session is not None and anon_session == recording.anon_session_id


def _exists_for(viewer: Viewer | None, recording: Recording) -> bool:
    if recording.deleted_at is not None:
        return False
    if recording.expires_at is not None and recording.expires_at <= datetime.now(UTC):
        return False
    return recording.user_id is None or (viewer is not None and viewer.id == recording.user_id)
