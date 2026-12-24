"""Connections and models of one worker process.

Celery forks its processes. A database connection or an ONNX Runtime session created before
the fork would be shared by parent and children and break in ways that are hard to trace, so
every process builds its own on first use.
"""

import os
from dataclasses import dataclass
from typing import Self

from redis import Redis
from sqlalchemy import Engine
from sqlalchemy.orm import Session, sessionmaker

from birdsound_common.storage import ObjectStorage
from birdsound_db.connection import make_engine
from birdsound_worker.model_store import ModelStore
from birdsound_worker.settings import WorkerSettings


@dataclass(frozen=True)
class Runtime:
    settings: WorkerSettings
    engine: Engine
    sessions: sessionmaker[Session]
    redis: "Redis"
    media: ObjectStorage
    models: ModelStore

    @classmethod
    def connect(cls, settings: WorkerSettings) -> Self:
        engine = make_engine(settings)
        return cls(
            settings=settings,
            engine=engine,
            sessions=sessionmaker(engine, expire_on_commit=False),
            redis=Redis.from_url(
                str(settings.redis_url), socket_connect_timeout=2, socket_timeout=2
            ),
            media=ObjectStorage(settings, settings.s3_bucket_media),
            models=ModelStore(
                ObjectStorage(settings, settings.s3_bucket_models),
                settings.model_cache_dir,
                threads=settings.ort_intra_op_threads,
            ),
        )

    def close(self) -> None:
        self.redis.close()
        self.engine.dispose()


_settings: WorkerSettings | None = None
_runtimes: dict[int, Runtime] = {}  # by process id: a forked child does not see its own here


def configure(settings: WorkerSettings) -> None:
    """Called by the app factory; opens nothing."""
    global _settings
    _settings = settings


def current_settings() -> WorkerSettings:
    if _settings is None:
        raise RuntimeError("create_celery_app() has not run in this process")
    return _settings


def runtime() -> Runtime:
    pid = os.getpid()
    if pid not in _runtimes:
        _runtimes[pid] = Runtime.connect(current_settings())
    return _runtimes[pid]
