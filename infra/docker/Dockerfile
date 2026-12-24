# syntax=docker/dockerfile:1
#
# One Dockerfile, two images: `api` and `worker` (beat, migrate and s3-init reuse them).
# Build context = repository root. Built by compose (infra/compose/compose.yml):
#   docker compose -f infra/compose/compose.yml build
# Manually:
#   docker build -f infra/docker/Dockerfile --target worker --build-arg APP=worker -t birdsound-worker .
#
# Stages: uv (tool) → builder (venv with only APP's dependencies) → runtime (python + ffmpeg)
#         → api | worker (runtime + venv). Build tools, uv and its cache never reach the final image.

ARG PYTHON_IMAGE=python:3.13-slim-trixie

FROM ghcr.io/astral-sh/uv:0.14.0 AS uv

# ---------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS builder

COPY --from=uv /uv /usr/local/bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PYTHON=/usr/local/bin/python3.13 \
    UV_PROJECT_ENVIRONMENT=/opt/venv

WORKDIR /src

# Which workspace member to install: api | worker (directory under apps/, package birdsound-$APP).
ARG APP

# 1) Third-party dependencies only. This layer depends on lock + manifests, not on source code,
#    so editing Python files does not re-download torch. uv needs every member's pyproject.toml
#    to understand the workspace, even those it will not install.
COPY pyproject.toml uv.lock ./
COPY apps/api/pyproject.toml apps/api/
COPY apps/worker/pyproject.toml apps/worker/
COPY packages/audio_core/pyproject.toml packages/audio_core/
COPY packages/common/pyproject.toml packages/common/
COPY packages/db/pyproject.toml packages/db/
COPY ml/pyproject.toml ml/
RUN --mount=type=cache,target=/root/.cache/uv \
    test -n "$APP" && \
    uv sync --frozen --no-dev --no-install-workspace --package "birdsound-$APP"

# 2) Workspace code: shared packages + the app. --no-editable copies them into site-packages,
#    so the runtime image needs the venv only, not /src.
COPY packages/ packages/
COPY apps/${APP}/ apps/${APP}/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package "birdsound-$APP"

# ---------------------------------------------------------------------------
FROM ${PYTHON_IMAGE} AS runtime

# ffmpeg/ffprobe decode and validate audio (ADR-0010): the worker decodes, the api probes uploads.
# Its version is part of the preprocessing contract, so it comes from the pinned Debian release.
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --create-home --home-dir /home/app app \
    && install -d -o app -g app /tmp/prometheus

ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PROMETHEUS_MULTIPROC_DIR=/tmp/prometheus

WORKDIR /home/app
LABEL org.opencontainers.image.source="https://github.com/GreenApple131/birds-recognition"

# ---------------------------------------------------------------------------
FROM runtime AS api

# Owned by root, run as app: the code cannot modify itself.
COPY --from=builder /opt/venv /opt/venv
COPY apps/web/ /opt/web/
ENV WEB_DIR=/opt/web
USER app
EXPOSE 8000
# --factory: uvicorn calls create_app() in each worker process (settings load there)
CMD ["uvicorn", "birdsound_api.main:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

# ---------------------------------------------------------------------------
FROM runtime AS worker

COPY --from=builder /opt/venv /opt/venv
USER app
CMD ["celery", "-A", "birdsound_worker.celery_app", "worker", "--loglevel=INFO", "--concurrency=2"]
