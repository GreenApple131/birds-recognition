"""What people think of the answers (F8). Material for the next dataset, after a review."""

import uuid

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from birdsound_api.auth import Viewer
from birdsound_api.errors import ApiError
from birdsound_api.schemas import FeedbackCreate, FeedbackOut
from birdsound_db.models import Analysis, Detection, Feedback, FeedbackVerdict, Species

UNKNOWN = "unknown"  # another bird, but the person does not know which


def save_feedback(
    db: Session,
    analysis: Analysis,
    body: FeedbackCreate,
    viewer: Viewer | None,
    anon_session: uuid.UUID,
) -> FeedbackOut:
    """One verdict per person and detection: a second one replaces the first."""
    if body.detection_id is not None:
        detection = db.get(Detection, body.detection_id)
        if detection is None or detection.analysis_id != analysis.id:
            raise ApiError(422, "unknown_detection", "This analysis has no such detection")
    owner = {"user_id": viewer.id} if viewer else {"anon_session_id": anon_session}
    column = Feedback.user_id if viewer else Feedback.anon_session_id
    answer = {
        "verdict": body.verdict,
        "species_id": _species_id(db, body),
        "comment": body.comment,
    }
    saved = db.scalars(
        insert(Feedback)
        .values(analysis_id=analysis.id, detection_id=body.detection_id, **owner, **answer)
        .on_conflict_do_update(
            index_elements=[Feedback.analysis_id, Feedback.detection_id, column],
            index_where=column.is_not(None),
            set_=answer | {"updated_at": func.now()},
        )
        .returning(Feedback)
        .execution_options(populate_existing=True)
    ).one()
    result = FeedbackOut(id=saved.id, created_at=saved.created_at, **body.model_dump())
    db.commit()
    return result


def feedback_of(
    db: Session, analysis: Analysis, viewer: Viewer | None, anon_session: uuid.UUID | None
) -> dict[int | None, FeedbackOut]:
    """The earlier verdicts of this person, by detection."""
    if viewer is None and anon_session is None:
        return {}
    owner = Feedback.user_id == viewer.id if viewer else Feedback.anon_session_id == anon_session
    rows = db.execute(
        select(Feedback, Species.code)
        .outerjoin(Species, Feedback.species_id == Species.id)
        .where(Feedback.analysis_id == analysis.id, owner)
    )
    found = {}
    for row, code in rows.all():
        other = row.verdict is FeedbackVerdict.OTHER_SPECIES
        found[row.detection_id] = FeedbackOut(
            id=row.id,
            created_at=row.created_at,
            detection_id=row.detection_id,
            verdict=row.verdict,
            species_code=(code or UNKNOWN) if other else None,
            comment=row.comment,
        )
    return found


def _species_id(db: Session, body: FeedbackCreate) -> int | None:
    if (body.verdict is FeedbackVerdict.OTHER_SPECIES) != (body.species_code is not None):
        raise ApiError(
            422, "unknown_species", "species_code belongs to the verdict other_species, only to it"
        )
    if body.species_code in (None, UNKNOWN):
        return None
    species_id = db.scalars(
        select(Species.id).where(Species.code == body.species_code)
    ).one_or_none()
    if species_id is None:
        raise ApiError(422, "unknown_species", "No such species")
    return species_id
