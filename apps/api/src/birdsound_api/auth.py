"""Accounts: passwords, the login cookie, and who is asking (ADR-0009).

The cookie holds a signed token (JWT) with the id of the user. Browsers attach cookies to
every request to our address, including one that a page of somebody else has started. So a
request that changes something must also carry a token which only our own pages know (CSRF).
``ViewerDep`` checks it: a handler that knows the user is protected without further code.
"""

import hashlib
import hmac
import re
import uuid
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated
from urllib.parse import urlsplit

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, Request, Response
from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from birdsound_api.errors import ApiError
from birdsound_api.services import SESSION_COOKIE, ServicesDep
from birdsound_api.settings import ApiSettings
from birdsound_db.models import Recording, User

ACCESS_COOKIE = "access_token"
TOKEN_TTL = timedelta(days=30)
CSRF_HEADER = "X-CSRF-Token"
MIN_PASSWORD_LENGTH = 10
MAX_PASSWORD_LENGTH = 200  # hashing a megabyte would be free work for an attacker
MAX_EMAIL_LENGTH = 254

_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")
_ALGORITHM = "HS256"
# 19 MiB, 2 passes: the OWASP minimum for argon2id. Every login holds this memory for a moment.
_hasher = PasswordHasher(time_cost=2, memory_cost=19 * 1024, parallelism=1)
_NOBODY = _hasher.hash("no such user")


@dataclass(frozen=True)
class Viewer:
    """The logged-in user of this request."""

    id: uuid.UUID
    email: str
    csrf_token: str


# --- accounts ------------------------------------------------------------------------------


def register(db: Session, email: str, password: str) -> User:
    email = email.strip()
    if not _is_email(email):
        raise ApiError(422, "invalid_email", "This is not an email address")
    if not MIN_PASSWORD_LENGTH <= len(password) <= MAX_PASSWORD_LENGTH:
        raise ApiError(
            422,
            "invalid_password",
            "The password does not fit",
            f"From {MIN_PASSWORD_LENGTH} to {MAX_PASSWORD_LENGTH} characters.",
        )
    user = User(id=uuid.uuid4(), email=email, password_hash=_hasher.hash(password), is_active=True)
    db.add(user)
    try:
        db.flush()
    except IntegrityError as error:
        raise ApiError(409, "email_taken", "This email already has an account") from error
    return user


def _is_email(text: str) -> bool:
    """Only a letter to the address could tell more.

    ASCII only: Python and Postgres disagree on the lower case of some other letters, and the
    limit on login attempts must count the same account that the database finds.
    """
    fits = len(text) <= MAX_EMAIL_LENGTH and text.isascii() and text.isprintable()
    return fits and _EMAIL.fullmatch(text) is not None


def authenticate(db: Session, email: str, password: str) -> User:
    """One answer for a wrong email and a wrong password, and after the same time.

    Otherwise anybody could find out who has an account here.
    """
    email = email.strip()
    user = None
    if _is_email(email):
        user = db.scalars(select(User).where(User.email == email)).one_or_none()
    matches = False
    with suppress(VerificationError, InvalidHashError):
        matches = _hasher.verify(user.password_hash if user else _NOBODY, password[:1000])
    if user is None or not matches or not user.is_active:
        raise ApiError(401, "wrong_credentials", "Wrong email or password")
    return user


def adopt_recordings(db: Session, user: User, anon_session: uuid.UUID | None) -> None:
    """What this browser has uploaded before the login now belongs to the user, for good."""
    if anon_session is None:
        return
    db.execute(
        update(Recording)
        .where(
            Recording.anon_session_id == anon_session,
            Recording.user_id.is_(None),
            Recording.deleted_at.is_(None),
            or_(Recording.expires_at.is_(None), Recording.expires_at > datetime.now(UTC)),
        )
        .values(user_id=user.id, expires_at=None)
        .execution_options(synchronize_session=False)
    )


# --- the cookie ----------------------------------------------------------------------------


def log_in(response: Response, user: User, settings: ApiSettings) -> Viewer:
    token_id, now = uuid.uuid4().hex, datetime.now(UTC)
    token = jwt.encode(
        {"sub": str(user.id), "jti": token_id, "iat": now, "exp": now + TOKEN_TTL},
        settings.auth_secret.get_secret_value(),
        algorithm=_ALGORITHM,
    )
    response.set_cookie(
        ACCESS_COOKIE,
        token,
        max_age=int(TOKEN_TTL.total_seconds()),
        httponly=True,  # no script can read it, not even an injected one
        samesite="lax",
        secure=settings.cookie_secure,
    )
    return Viewer(user.id, user.email, _csrf_token(token_id, settings))


def log_out(response: Response) -> None:
    """The anonymous session goes too: the next person at this computer starts a new one."""
    response.delete_cookie(ACCESS_COOKIE)
    response.delete_cookie(SESSION_COOKIE)


def _csrf_token(token_id: str, settings: ApiSettings) -> str:
    """Bound to one login: a token of another account does not fit."""
    secret = settings.auth_secret.get_secret_value().encode()
    return hmac.new(secret, f"csrf:{token_id}".encode(), hashlib.sha256).hexdigest()


# --- dependencies --------------------------------------------------------------------------


def _viewer(request: Request, services: ServicesDep) -> Viewer | None:
    """``None``: nobody is logged in, or the cookie is expired, forged, of a closed account."""
    try:
        claims = jwt.decode(
            request.cookies.get(ACCESS_COOKIE, ""),
            services.settings.auth_secret.get_secret_value(),
            algorithms=[_ALGORITHM],
            options={"require": ["sub", "jti", "exp"]},
        )
        user_id = uuid.UUID(claims["sub"])
    except (jwt.InvalidTokenError, ValueError):
        return None
    # a session of its own: an upload or an event stream would keep a shared one for minutes
    with services.sessions() as db:
        user = db.get(User, user_id)
    if user is None or not user.is_active:
        return None
    csrf_token = _csrf_token(claims["jti"], services.settings)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        sent = request.headers.get(CSRF_HEADER, "")
        if not hmac.compare_digest(sent.encode(), csrf_token.encode()):
            raise ApiError(403, "csrf_failed", f"The {CSRF_HEADER} header is missing or wrong")
    return Viewer(user.id, user.email, csrf_token)


def _required_viewer(viewer: "ViewerDep") -> Viewer:
    if viewer is None:
        raise ApiError(401, "unauthorized", "Log in first")
    return viewer


def own_pages_only(request: Request) -> None:
    """For the login itself, when there is no session yet that a CSRF token could belong to.

    Without it another site could log a visitor into an account of its owner, and would then
    see what the visitor uploads. Browsers always say where a POST comes from.
    """
    origin = request.headers.get("origin")
    if origin is not None and urlsplit(origin).netloc != request.headers.get("host"):
        raise ApiError(403, "csrf_failed", "The request comes from another site")


ViewerDep = Annotated[Viewer | None, Depends(_viewer)]
RequiredViewerDep = Annotated[Viewer, Depends(_required_viewer)]
