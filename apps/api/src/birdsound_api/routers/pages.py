"""HTML pages. The data comes from the same functions as the JSON of the API."""

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from birdsound_api.access import is_owner, visible_analysis
from birdsound_api.analyses import result_of
from birdsound_api.auth import MIN_PASSWORD_LENGTH, ViewerDep
from birdsound_api.feedback import feedback_of, save_feedback
from birdsound_api.history import history_page
from birdsound_api.messages import analysis_message
from birdsound_api.rate_limit import limit_requests
from birdsound_api.rendering import is_htmx
from birdsound_api.routers.species import active_species, species_detail
from birdsound_api.schemas import AnalysisOut, FeedbackCreate
from birdsound_api.services import AnonSessionDep, DbDep, KnownSessionDep, ServicesDep
from birdsound_db.models import FeedbackVerdict

HISTORY_ROWS = 20

router = APIRouter(
    include_in_schema=False,
    default_response_class=HTMLResponse,
    dependencies=[Depends(limit_requests)],
)


@router.get("/")
def upload_page(services: ServicesDep, db: DbDep, viewer: ViewerDep) -> HTMLResponse:
    return services.pages.render(
        "upload.html", viewer=viewer, settings=services.settings, all_species=active_species(db)
    )


@router.get("/analyses/{analysis_id}")
def analysis_page(
    request: Request,
    analysis_id: uuid.UUID,
    services: ServicesDep,
    db: DbDep,
    viewer: ViewerDep,
    anon_session: KnownSessionDep,
) -> HTMLResponse:
    """The page, or for htmx only its changing part: progress first, the result in the end."""
    analysis = visible_analysis(db, analysis_id, viewer)
    view = AnalysisOut.of(analysis, result_of(db, analysis))
    return services.pages.render(
        "fragments/analysis.html" if is_htmx(request) else "analysis.html",
        viewer=viewer,
        may_delete=is_owner(analysis.recording, viewer, anon_session),
        analysis=view,
        recording=analysis.recording,
        feedback=feedback_of(db, analysis, viewer, anon_session),
        failure=analysis_message(view.error.code) if view.error else None,
        all_species=active_species(db),
    )


@router.post("/analyses/{analysis_id}/feedback")
def feedback_form(
    response: Response,
    analysis_id: uuid.UUID,
    services: ServicesDep,
    db: DbDep,
    viewer: ViewerDep,
    anon_session: AnonSessionDep,
    verdict: Annotated[FeedbackVerdict, Form()],
    detection_id: Annotated[int | None, Form()] = None,
    species_code: Annotated[str | None, Form()] = None,
) -> HTMLResponse:
    """The same as ``POST /api/v1/analyses/{id}/feedback`` for a form; answers with the form."""
    analysis = visible_analysis(db, analysis_id, viewer)
    body = FeedbackCreate(detection_id=detection_id, verdict=verdict, species_code=species_code)
    given = save_feedback(db, analysis, body, viewer, anon_session)
    page = services.pages.render(
        "fragments/feedback.html",
        analysis_id=analysis_id,
        detection_id=detection_id,
        given=given,
        all_species=active_species(db),
    )
    # FastAPI adds the cookies of the dependencies only to answers that it builds itself
    page.headers.raw.extend(response.headers.raw)
    return page


@router.get("/species")
def species_list_page(services: ServicesDep, db: DbDep, viewer: ViewerDep) -> HTMLResponse:
    return services.pages.render("species_list.html", viewer=viewer, all_species=active_species(db))


@router.get("/species/{code}")
def species_page(code: str, services: ServicesDep, db: DbDep, viewer: ViewerDep) -> HTMLResponse:
    species = species_detail(db, services.media, code)
    return services.pages.render("species.html", viewer=viewer, species=species)


@router.get("/login")
def login_page(services: ServicesDep, viewer: ViewerDep) -> Response:
    if viewer is not None:
        return RedirectResponse("/history", status_code=303)
    return services.pages.render("login.html", viewer=None, min_password_length=MIN_PASSWORD_LENGTH)


@router.get("/history")
def history(
    request: Request,
    services: ServicesDep,
    db: DbDep,
    viewer: ViewerDep,
    cursor: str | None = None,
) -> Response:
    """The page, or for htmx only the next rows of the table."""
    if viewer is None:
        return RedirectResponse("/login", status_code=303)
    return services.pages.render(
        "fragments/history_rows.html" if is_htmx(request) else "history.html",
        viewer=viewer,
        history=history_page(db, viewer, limit=HISTORY_ROWS, cursor=cursor),
        names={species.code: species.name_uk for species in active_species(db)},
    )
