"""FastAPI application: ``uvicorn birdsound_api.main:app``."""

from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel

from birdsound_api import __version__


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


def create_app() -> FastAPI:
    app = FastAPI(title="BirdSound ID", version=__version__)

    @app.get("/health", tags=["service"])
    def health() -> HealthResponse:
        """Liveness: the process serves HTTP. Dependencies are checked by ``/ready`` (P6)."""
        return HealthResponse()

    return app


app = create_app()
