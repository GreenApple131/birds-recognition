# BirdSound ID

Вебзастосунок для розпізнавання птахів за аудіо (за функціоналом схожий на Merlin Sound ID), побудований з нуля: від мел-спектрограм і власної CNN до продакшн-сервісу на FastAPI. Навчальний і портфоліо-проєкт.

> Статус: **фаза 0 — фундамент**. План і архітектура — у [docs/](docs/README.md).

## Структура

```
apps/api/          FastAPI (birdsound_api) + серверний UI
apps/worker/       Celery worker (birdsound_worker): інференс
apps/web/          Jinja2-шаблони і статика
packages/audio_core/  спільний pre/postprocessing для навчання і сервісу
packages/db/       SQLAlchemy-моделі та Alembic-міграції (birdsound_db)
ml/                офлайн ML-пайплайн (birdsound_ml), маніфести, ноутбуки, звіти
infra/             Docker, compose, Prometheus, Grafana
tests/             unit / integration / e2e / load
docs/              документація, ADR
```

## Швидкий старт (WSL / Linux)

Потрібно: [uv](https://docs.astral.sh/uv/), git; для сервісів — Docker Engine і make.

```bash
uv python install 3.13
uv sync
uv run pytest
```

## Документація

Почніть з [docs/README.md](docs/README.md): бачення, архітектура, ML-дизайн, роадмапа і детальний план задач.
