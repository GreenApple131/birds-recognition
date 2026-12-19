"""FastAPI application factory: ``uvicorn birdsound_api.main:create_app --factory``.

A factory instead of a module-level ``app``: importing the module reads no environment,
so tests pass their own settings and a missing variable fails the server start, not an import.
"""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from birdsound_api import __version__
from birdsound_api.settings import ApiSettings
from birdsound_common.settings import load_settings


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    settings = settings or load_settings(ApiSettings)
    app = FastAPI(title="BirdSound ID", version=__version__)
    app.state.settings = settings  # routers read it through a dependency (P6)

    @app.get("/health", tags=["service"])
    def health() -> HealthResponse:
        """Liveness: the process serves HTTP. Dependencies are checked by ``/ready`` (P6)."""
        return HealthResponse()

    return app
