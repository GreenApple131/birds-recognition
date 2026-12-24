"""``/health``, ``/ready``, ``/metrics``: for machines that look after the service."""

import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Literal

from fastapi import APIRouter, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel
from sqlalchemy import text

from birdsound_api.services import Services, ServicesDep
from birdsound_common.metrics import service_registry
from birdsound_db.analyses import find_model

logger = logging.getLogger(__name__)

router = APIRouter(tags=["service"])


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ReadyResponse(BaseModel):
    status: Literal["ready", "not_ready"]
    checks: dict[str, bool]


@router.get("/health")
def health() -> HealthResponse:
    """Liveness: the process serves HTTP. It looks at nothing else on purpose: whoever restarts
    unhealthy containers would restart the api again and again because of a stopped database.
    """
    return HealthResponse()


@router.get("/ready", responses={503: {"model": ReadyResponse}})
def ready(response: Response, services: ServicesDep) -> ReadyResponse:
    """Readiness: everything an upload needs is there. Tells which part is missing."""
    checks: dict[str, Callable[[], object]] = {
        "postgres": lambda: _query(services),
        "redis": services.redis.ping,
        "storage": services.media.check,
        "model": lambda: _model(services),
    }
    with ThreadPoolExecutor(len(checks)) as pool:  # side by side: each may wait for a timeout
        results = dict(zip(checks, pool.map(_passes, checks, checks.values()), strict=True))
    if not all(results.values()):
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadyResponse(status="not_ready", checks=results)
    return ReadyResponse(status="ready", checks=results)


@router.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """For Prometheus inside the network; the public proxy does not forward it (P8)."""
    return Response(generate_latest(service_registry()), media_type=CONTENT_TYPE_LATEST)


def _passes(name: str, check: Callable[[], object]) -> bool:
    try:
        check()
    except Exception as error:
        logger.warning("not ready, %s: %s", name, error)
        return False
    return True


def _query(services: Services) -> None:
    with services.sessions() as db:
        db.execute(text("SELECT 1"))


def _model(services: Services) -> None:
    with services.sessions() as db:
        if find_model(db) is None:
            raise LookupError("no default model")
