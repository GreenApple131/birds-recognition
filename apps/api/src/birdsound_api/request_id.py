"""``X-Request-ID``: one id for a request in the answer, in the errors and in the logs."""

import re
import uuid

from starlette.datastructures import Headers, MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from structlog.contextvars import bind_contextvars, clear_contextvars

HEADER = "X-Request-ID"
# whatever a client sends ends up in the logs: no line breaks, no megabytes
_ACCEPTED = re.compile(r"[A-Za-z0-9_-]{1,64}")


class RequestIdMiddleware:
    """Plain ASGI: Starlette's BaseHTTPMiddleware would sit between the client and SSE."""

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        given = Headers(scope=scope).get(HEADER, "")
        request_id = given if _ACCEPTED.fullmatch(given) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        # Not taken back at the end: uvicorn logs the traceback of a bug after this middleware.
        # The next request on the connection starts by clearing it.
        clear_contextvars()
        bind_contextvars(request_id=request_id)

        async def send_with_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)[HEADER] = request_id
            await send(message)

        await self.app(scope, receive, send_with_id)
