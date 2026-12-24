"""Errors as RFC 9457 ``application/problem+json`` (docs/05-api-spec.md).

One format for every error, including those raised by the framework: a client switches on
``code``, and ``request_id`` leads from a complaint to the log line. Pages get the same errors
as HTML in Ukrainian.
"""

import logging
from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from redis.exceptions import RedisError
from sqlalchemy.exc import OperationalError
from starlette.exceptions import HTTPException

from birdsound_api.messages import error_message
from birdsound_api.rendering import is_htmx, wants_page
from birdsound_common.storage import StorageError

TYPE_PREFIX = "https://birdsound.example/errors/"

logger = logging.getLogger(__name__)


class ApiError(Exception):
    """An error the client gets to see. Anything else that escapes a handler is a bug (500)."""

    def __init__(
        self,
        status: int,
        code: str,
        title: str,
        detail: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(f"{status} {code}: {detail or title}")
        self.status = status
        self.code = code
        self.title = title
        self.detail = detail
        self.headers = headers


def not_found(what: str) -> ApiError:
    return ApiError(404, "not_found", f"{what} not found")


def _problem(
    request: Request,
    error: ApiError,
    *,
    errors: Sequence[Mapping[str, Any]] | None = None,
) -> Response:
    if is_htmx(request) or wants_page(request):
        return _for_people(request, error)
    body: dict[str, Any] = {
        "type": TYPE_PREFIX + error.code,
        "title": error.title,
        "status": error.status,
        "code": error.code,
        "instance": request.url.path,
        "request_id": getattr(request.state, "request_id", None),
    }
    if error.detail is not None:
        body["detail"] = error.detail
    if errors is not None:
        body["errors"] = errors
    return JSONResponse(
        body,
        status_code=error.status,
        headers=dict(error.headers or {}),
        media_type="application/problem+json",
    )


def _for_people(request: Request, error: ApiError) -> Response:
    services = request.app.state.services
    headers = dict(error.headers or {})
    retry_after_s = int(headers.get("Retry-After", 0))
    page: Response = services.pages.render(
        "fragments/error.html" if is_htmx(request) else "error.html",
        status=error.status,
        headers=headers,
        viewer=None,
        message=error_message(error.code, services.settings, retry_after_s=retry_after_s),
        request_id=getattr(request.state, "request_id", None),
    )
    return page


async def _api_error(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, ApiError)
    return _problem(request, exc)


async def _http_exception(request: Request, exc: Exception) -> Response:
    """Raised by the framework: unknown path, wrong method, malformed multipart."""
    assert isinstance(exc, HTTPException)
    codes = {400: "bad_request", 404: "not_found", 405: "method_not_allowed"}
    code = codes.get(exc.status_code, f"http_{exc.status_code}")
    return _problem(request, ApiError(exc.status_code, code, str(exc.detail), headers=exc.headers))


async def _validation_error(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, RequestValidationError)
    # without "input" and "ctx": no echo of what was sent, and both may not be serialisable
    errors = [{"loc": e["loc"], "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
    return _problem(
        request, ApiError(422, "validation_error", "Request is not valid"), errors=errors
    )


async def _dependency_down(request: Request, exc: Exception) -> Response:
    """Postgres, Redis or S3 did not answer. What exactly happened is for the log only."""
    logger.error("dependency failed: %s: %s", type(exc).__name__, exc)
    error = ApiError(
        503, "not_ready", "Service is temporarily unavailable", headers={"Retry-After": "5"}
    )
    return _problem(request, error)


async def _bug(request: Request, exc: Exception) -> Response:
    """Starlette re-raises the exception after this answer, so the server logs a traceback."""
    return _problem(request, ApiError(500, "internal_error", "Something went wrong"))


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(HTTPException, _http_exception)
    app.add_exception_handler(RequestValidationError, _validation_error)
    for down in (OperationalError, RedisError, StorageError):
        app.add_exception_handler(down, _dependency_down)
    app.add_exception_handler(Exception, _bug)
