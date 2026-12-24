"""Metrics of the api (docs/10-ops-and-deploy.md)."""

import time

from prometheus_client import Counter, Histogram
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from birdsound_common.metrics import DURATION_BUCKETS_S

REQUESTS = Counter("birdsound_http_requests_total", "Requests", ["route", "method", "status"])
REQUEST_DURATION = Histogram(
    "birdsound_http_request_duration_seconds",
    "Time until the last byte of the answer",
    ["route"],
    buckets=DURATION_BUCKETS_S,
)
UPLOADS_REJECTED = Counter("birdsound_uploads_rejected_total", "Refused uploads", ["code"])


class MetricsMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started, status = time.perf_counter(), 500

        async def send_and_note(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_and_note)
        finally:
            # The template, "/recordings/{recording_id}": every path as a label of its own would
            # make a new time series per recording. Scanners try thousands of paths, too.
            route = getattr(scope.get("route"), "path", "unmatched")
            REQUESTS.labels(route, scope["method"], status).inc()
            REQUEST_DURATION.labels(route).observe(time.perf_counter() - started)
