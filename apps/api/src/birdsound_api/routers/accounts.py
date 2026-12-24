"""``/api/v1/auth`` and ``/api/v1/me``: accounts and the history of a user."""

import hashlib
import uuid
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
LOGINS_PER_ACCOUNT_AND_ADDRESS = 10
LOGINS_PER_ACCOUNT = 200
# also slows down asking which emails have an account (ADR-0009)
REGISTRATIONS_PER_ADDRESS = 10  # an hour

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
    count_request(
        services.redis,
        "register",
        client_address(request),
        limit=REGISTRATIONS_PER_ADDRESS,
        window_s=3600,
    )
    user = auth.register(db, email, password)
    return _enter(request, response, services, db, anon_session, user)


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
    _limit_guessing(services, client_address(request), email)
    user = auth.authenticate(db, email, password)
    return _enter(request, response, services, db, anon_session, user)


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


def _limit_guessing(services: Services, address: str, email: str) -> None:
    """Many passwords for one account, one password for many accounts, many computers at once.

    The low limit belongs to the pair of account and address: if it belonged to the account
    alone, anybody could lock its owner out by typing wrong passwords.
    """
    account = hashlib.sha256(email.strip().lower().encode()).hexdigest()  # no emails in Redis
    for name, who, limit in (
        ("login", address, LOGINS_PER_ADDRESS),
        ("login-pair", f"{account}:{address}", LOGINS_PER_ACCOUNT_AND_ADDRESS),
        ("login-account", account, LOGINS_PER_ACCOUNT),
    ):
        count_request(services.redis, name, who, limit=limit, window_s=LOGIN_WINDOW_S)


def _enter(
    request: Request,
    response: Response,
    services: Services,
    db: Session,
    anon_session: uuid.UUID | None,
    user: User,
) -> AccountOut:
    auth.adopt_recordings(db, user, anon_session)
    db.commit()
    viewer = auth.log_in(response, user, services.settings)
    if is_htmx(request):
        response.headers["HX-Redirect"] = "/history"
    return AccountOut.model_validate(viewer)
