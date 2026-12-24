"""Analyses of a user, newest first, page by page (F7)."""

import base64
import binascii
import uuid
from datetime import datetime

from sqlalchemy import func, select, tuple_
from sqlalchemy.orm import Session, joinedload

from birdsound_api.auth import Viewer
from birdsound_api.errors import ApiError
from birdsound_api.schemas import AnalysisListItem, HistoryOut
from birdsound_db.models import Analysis, Detection, Recording, Species

MAX_PAGE = 100
TOP_SPECIES = 3


def history_page(db: Session, viewer: Viewer, *, limit: int, cursor: str | None) -> HistoryOut:
    """A page starts after the last row of the previous one, not after a number of rows.

    With OFFSET a new analysis would push every row down by one: the last row of page 1 would
    appear on page 2 again. The id is in the cursor because two rows may have the same time.
    """
    query = (
        select(Analysis)
        .join(Analysis.recording)
        .options(joinedload(Analysis.recording))
        .where(Recording.user_id == viewer.id, Recording.deleted_at.is_(None))
        .order_by(Analysis.created_at.desc(), Analysis.id.desc())
        .limit(limit + 1)  # one more tells whether there is a next page
    )
    if cursor is not None:
        query = query.where(tuple_(Analysis.created_at, Analysis.id) < tuple_(*_decode(cursor)))
    rows = list(db.scalars(query))
    page = rows[:limit]
    top = _top_species(db, [analysis.id for analysis in page])
    return HistoryOut(
        items=[
            AnalysisListItem(
                id=analysis.id,
                recording_id=analysis.recording_id,
                original_filename=analysis.recording.original_filename,
                duration_s=analysis.recording.duration_s,
                status=analysis.status,
                top_species=top.get(analysis.id, []),
                created_at=analysis.created_at,
            )
            for analysis in page
        ],
        next_cursor=_encode(page[-1]) if len(rows) > limit else None,
    )


def _top_species(db: Session, analyses: list[uuid.UUID]) -> dict[uuid.UUID, list[str]]:
    """One query for the whole page instead of one per row."""
    query = (
        select(Detection.analysis_id, Species.code)
        .join(Detection.species)
        .where(Detection.analysis_id.in_(analyses))
        .group_by(Detection.analysis_id, Species.code)
        .order_by(func.max(Detection.confidence).desc(), Species.code)
    )
    top: dict[uuid.UUID, list[str]] = {}
    for analysis_id, code in db.execute(query).all():
        codes = top.setdefault(analysis_id, [])
        if len(codes) < TOP_SPECIES:
            codes.append(code)
    return top


def _encode(analysis: Analysis) -> str:
    text = f"{analysis.created_at.isoformat()}|{analysis.id}"
    return base64.urlsafe_b64encode(text.encode()).decode()


def _decode(cursor: str) -> tuple[datetime, uuid.UUID]:
    try:
        created_at, analysis_id = base64.urlsafe_b64decode(cursor).decode().split("|")
        moment = datetime.fromisoformat(created_at)
        if moment.tzinfo is None:
            raise ValueError("no time zone")
        return moment, uuid.UUID(analysis_id)
    except (binascii.Error, ValueError) as error:
        raise ApiError(400, "bad_request", "The cursor is not valid") from error
