"""What handlers work with: connections shared by all requests, and per-request helpers."""

import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Annotated, Self

from fastapi import Depends, Request, Response
from redis import Redis
from redis.asyncio import Redis as AsyncRedis
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from birdsound_api.analyses import TaskQueue
from birdsound_api.rendering import Pages
from birdsound_api.settings import ApiSettings
from birdsound_common.storage import ObjectStorage
from birdsound_db.connection import make_engine

SESSION_COOKIE = "anon_session"
SESSION_MAX_AGE_S = 365 * 24 * 3600


@dataclass(frozen=True)
class Services:
    """Created once per process. Nothing connects until the first use."""

    settings: ApiSettings
    engine: Engine
    sessions: sessionmaker[Session]
    redis: "Redis"
    async_redis: "AsyncRedis"  # for event streams, which wait for minutes
    media: ObjectStorage
    queue: TaskQueue
    pages: Pages

    @classmethod
    def connect(cls, settings: ApiSettings) -> Self:
        engine = make_engine(settings)
        media = ObjectStorage(settings, settings.s3_bucket_media)
        return cls(
            settings=settings,
            engine=engine,
            # objects stay readable after commit: handlers build the answer from them
            sessions=sessionmaker(engine, expire_on_commit=False),
            redis=Redis.from_url(
                str(settings.redis_url),
                decode_responses=True,
                socket_connect_timeout=2,
                socket_timeout=2,
            ),
            async_redis=AsyncRedis.from_url(
                str(settings.redis_url), decode_responses=True, socket_connect_timeout=2
            ),
            media=media,
            queue=TaskQueue(settings),
            pages=Pages(settings.web_dir, media_url=media.presign_get("any")),
        )

    async def close(self) -> None:
        await self.async_redis.aclose()
        self.queue.close()
        self.redis.close()
        self.engine.dispose()


def _services(request: Request) -> Services:
    services = request.app.state.services
    assert isinstance(services, Services)
    return services


ServicesDep = Annotated[Services, Depends(_services)]


def _db(services: ServicesDep) -> Iterator[Session]:
    """A session per request; whatever the handler did not commit is rolled back."""
    with services.sessions() as session:
        yield session


DbDep = Annotated[Session, Depends(_db)]


def known_session(request: Request) -> uuid.UUID | None:
    """Without starting a session for a visitor who only looks around."""
    try:
        return uuid.UUID(request.cookies.get(SESSION_COOKIE, ""))
    except ValueError:
        return None


def _anon_session(request: Request, response: Response, services: ServicesDep) -> uuid.UUID:
    """Random id of this browser (ADR-0009): links its recordings to an account later on.

    Whoever has it can delete those recordings or add them to an account, hence httponly.
    """
    known = known_session(request)
    if known is not None:
        return known
    session_id = uuid.uuid4()
    response.set_cookie(
        SESSION_COOKIE,
        str(session_id),
        max_age=SESSION_MAX_AGE_S,
        httponly=True,
        samesite="lax",
        secure=services.settings.cookie_secure,
    )
    return session_id


KnownSessionDep = Annotated[uuid.UUID | None, Depends(known_session)]
AnonSessionDep = Annotated[uuid.UUID, Depends(_anon_session)]
