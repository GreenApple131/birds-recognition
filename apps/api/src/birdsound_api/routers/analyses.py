"""``/api/v1/analyses`` and ``/api/v1/recordings/{id}/analyses``: start a run, follow it."""

import uuid
from typing import Any

from fastapi import APIRouter, Depends, Response, status
from fastapi.responses import RedirectResponse, StreamingResponse

from birdsound_api.access import visible_analysis, visible_recording
from birdsound_api.analyses import new_analysis, require_model, result_of
from birdsound_api.auth import ViewerDep
from birdsound_api.errors import not_found
from birdsound_api.events import State, analysis_events
from birdsound_api.feedback import save_feedback
from birdsound_api.idempotency import IdempotencyKey, once
from birdsound_api.rate_limit import limit_requests
from birdsound_api.schemas import AnalysisCreate, AnalysisOut, FeedbackCreate, FeedbackOut
from birdsound_api.services import AnonSessionDep, DbDep, ServicesDep
from birdsound_db.analyses import enqueue, event

router = APIRouter(prefix="/api/v1", tags=["analyses"], dependencies=[Depends(limit_requests)])


@router.post("/recordings/{recording_id}/analyses", status_code=status.HTTP_202_ACCEPTED)
def start_analysis(
    recording_id: uuid.UUID,
    response: Response,
    services: ServicesDep,
    db: DbDep,
    viewer: ViewerDep,
    body: AnalysisCreate | None = None,
    idempotency_key: IdempotencyKey = None,
) -> AnalysisOut:
    version = (body or AnalysisCreate()).model_version

    def create() -> dict[str, Any]:
        visible_recording(db, recording_id, viewer)
        analysis = new_analysis(db, recording_id, require_model(db, version))
        db.commit()
        enqueue(services.sessions, analysis.id, services.queue.send_analysis)
        db.refresh(analysis)
        return AnalysisOut.of(analysis).model_dump(mode="json")

    fingerprint = f"{recording_id}:{version}"
    answer = AnalysisOut.model_validate(
        once(services.redis, "analysis", idempotency_key, fingerprint, create)
    )
    response.headers["Location"] = f"{router.prefix}/analyses/{answer.id}"
    return answer


@router.get("/analyses/{analysis_id}")
def get_analysis(analysis_id: uuid.UUID, db: DbDep, viewer: ViewerDep) -> AnalysisOut:
    analysis = visible_analysis(db, analysis_id, viewer)
    return AnalysisOut.of(analysis, result_of(db, analysis))


@router.get("/analyses/{analysis_id}/events", response_class=StreamingResponse)
def follow_analysis(
    analysis_id: uuid.UUID, services: ServicesDep, viewer: ViewerDep
) -> StreamingResponse:
    """``text/event-stream`` with ``event: status``, from the current state to the last one."""

    def read_state() -> State:
        # a session of its own for every look: a stream lasts minutes, and one that kept its
        # connection would soon leave none for the other requests
        with services.sessions() as db:
            analysis = visible_analysis(db, analysis_id, viewer)
            return analysis.status, event(analysis.id, analysis.status, analysis.progress)

    read_state()  # an unknown id must be a 404, not an open stream with an error in it
    return StreamingResponse(
        analysis_events(services.async_redis, analysis_id, read_state),
        media_type="text/event-stream",
        # neither a cache nor a buffering proxy may hold events back
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.get("/analyses/{analysis_id}/spectrogram", status_code=307, response_class=RedirectResponse)
def get_spectrogram(
    analysis_id: uuid.UUID, db: DbDep, services: ServicesDep, viewer: ViewerDep
) -> str:
    key = visible_analysis(db, analysis_id, viewer).spectrogram_key
    if key is None:
        raise not_found("Spectrogram")
    return services.media.presign_get(key)


@router.post("/analyses/{analysis_id}/feedback", status_code=status.HTTP_201_CREATED)
def give_feedback(
    analysis_id: uuid.UUID,
    body: FeedbackCreate,
    db: DbDep,
    viewer: ViewerDep,
    anon_session: AnonSessionDep,
) -> FeedbackOut:
    """Sending it again replaces the earlier verdict, so no Idempotency-Key is needed."""
    analysis = visible_analysis(db, analysis_id, viewer)
    return save_feedback(db, analysis, body, viewer, anon_session)
