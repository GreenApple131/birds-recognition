"""FastAPI application factory: ``uvicorn birdsound_api.main:create_app --factory``.

A factory instead of a module-level ``app``: importing the module reads no environment,
so tests pass their own settings and a missing variable fails the server start, not an import.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from birdsound_api import __version__
from birdsound_api.errors import install_error_handlers
from birdsound_api.metrics import MetricsMiddleware
from birdsound_api.request_id import RequestIdMiddleware
from birdsound_api.routers import accounts, analyses, pages, recordings, service, species
from birdsound_api.services import Services
from birdsound_api.settings import ApiSettings
from birdsound_common.settings import load_settings


def create_app(settings: ApiSettings | None = None) -> FastAPI:
    services = Services.connect(settings or load_settings(ApiSettings))

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        await services.close()

    app = FastAPI(title="BirdSound ID", version=__version__, lifespan=lifespan)
    app.state.services = services
    app.add_middleware(MetricsMiddleware)
    app.add_middleware(RequestIdMiddleware)
    install_error_handlers(app)
    app.include_router(service.router)
    app.include_router(recordings.router)
    app.include_router(analyses.router)
    app.include_router(species.router)
    app.include_router(accounts.router)
    app.include_router(pages.router)
    app.mount("/static", StaticFiles(directory=services.pages.static_dir), name="static")

    return app
