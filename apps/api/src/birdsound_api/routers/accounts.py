"""``/api/v1/auth`` and ``/api/v1/me``: accounts and the history of a user."""

import hashlib
import uuid
from collections.abc import Callable
from typing import Annotated

from fastapi import APIRouter, Depends, Form, Query, Request, Response, status
from sqlalchemy.orm import Session

from birdsound_api import auth
from birdsound_api.auth import RequiredViewerDep, ViewerDep
from birdsound_api.history import MAX_PAGE, history_page
from birdsound_api.rate_limit import client_address, count_request, limit_requests
from birdsound_api.rendering import is_htmx
from birdsound_api.schemas import AccountOut, HistoryOut
from birdsound_api.services import DbDep, KnownSessionDep, Services, ServicesDep
from birdsound_db.models import User

LOGIN_WINDOW_S = 15 * 60
LOGINS_PER_ADDRESS = 30
LOGINS_PER_EMAIL = 10

Email = Annotated[str, Form(max_length=1000)]
Password = Annotated[str, Form(max_length=1000)]

router = APIRouter(prefix="/api/v1", tags=["accounts"], dependencies=[Depends(limit_requests)])


@router.post(
    "/auth/register",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(auth.own_pages_only)],
)
def register(
    request: Request,
    response: Response,
    services: ServicesDep,
    db: DbDep,
    anon_session: KnownSessionDep,
    email: Email,
    password: Password,
) -> AccountOut:
    return _enter(request, response, services, db, anon_session, email, password, auth.register)


@router.post("/auth/login", dependencies=[Depends(auth.own_pages_only)])
def login(
    request: Request,
    response: Response,
    services: ServicesDep,
    db: DbDep,
    anon_session: KnownSessionDep,
    email: Email,
    password: Password,
) -> AccountOut:
    return _enter(request, response, services, db, anon_session, email, password, auth.authenticate)


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(response: Response, _: ViewerDep) -> None:
    auth.log_out(response)
    response.headers["HX-Redirect"] = "/"


@router.get("/me")
def me(viewer: RequiredViewerDep) -> AccountOut:
    return AccountOut.model_validate(viewer)


@router.get("/me/analyses")
def my_analyses(
    viewer: RequiredViewerDep,
    db: DbDep,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE)] = 20,
    cursor: str | None = None,
) -> HistoryOut:
    return history_page(db, viewer, limit=limit, cursor=cursor)


def _enter(
    request: Request,
    response: Response,
    services: Services,
    db: Session,
    anon_session: uuid.UUID | None,
    email: str,
    password: str,
    find_user: Callable[[Session, str, str], User],
) -> AccountOut:
    """Both limits are needed: many passwords for one account, one password for many accounts."""
    account = hashlib.sha256(email.strip().lower().encode()).hexdigest()  # no emails in Redis
    for name, who, limit in (
        ("login", client_address(request), LOGINS_PER_ADDRESS),
        ("account", account, LOGINS_PER_EMAIL),
    ):
        count_request(services.redis, name, who, limit=limit, window_s=LOGIN_WINDOW_S)
    user = find_user(db, email, password)
    auth.adopt_recordings(db, user, anon_session)
    db.commit()
    viewer = auth.log_in(response, user, services.settings)
    if is_htmx(request):
        response.headers["HX-Redirect"] = "/history"
    return AccountOut.model_validate(viewer)
