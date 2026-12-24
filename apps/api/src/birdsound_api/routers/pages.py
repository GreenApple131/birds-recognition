"""HTML pages. The data comes from the same functions as the JSON of the API."""

import uuid

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse

from birdsound_api.access import visible_analysis
from birdsound_api.analyses import result_of
from birdsound_api.messages import analysis_message
from birdsound_api.rate_limit import limit_requests
from birdsound_api.rendering import is_htmx
from birdsound_api.routers.species import active_species, species_detail
from birdsound_api.schemas import AnalysisOut
from birdsound_api.services import DbDep, ServicesDep

router = APIRouter(
    include_in_schema=False,
    default_response_class=HTMLResponse,
    dependencies=[Depends(limit_requests)],
)


@router.get("/")
def upload_page(services: ServicesDep, db: DbDep) -> HTMLResponse:
    return services.pages.render(
        "upload.html", settings=services.settings, all_species=active_species(db)
    )


@router.get("/analyses/{analysis_id}")
def analysis_page(
    request: Request, analysis_id: uuid.UUID, services: ServicesDep, db: DbDep
) -> HTMLResponse:
    """The page, or for htmx only its changing part: progress first, the result in the end."""
    analysis = visible_analysis(db, analysis_id)
    view = AnalysisOut.of(analysis, result_of(db, analysis))
    return services.pages.render(
        "fragments/analysis.html" if is_htmx(request) else "analysis.html",
        analysis=view,
        recording=analysis.recording,
        failure=analysis_message(view.error.code) if view.error else None,
        all_species=active_species(db),
    )


@router.get("/species")
def species_list_page(services: ServicesDep, db: DbDep) -> HTMLResponse:
    return services.pages.render("species_list.html", all_species=active_species(db))


@router.get("/species/{code}")
def species_page(code: str, services: ServicesDep, db: DbDep) -> HTMLResponse:
    species = species_detail(db, services.media, code)
    return services.pages.render("species.html", species=species)
