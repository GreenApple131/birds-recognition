# BirdSound ID

[![CI](https://github.com/GreenApple131/birds-recognition/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/GreenApple131/birds-recognition/actions/workflows/ci.yml)

Вебзастосунок для розпізнавання птахів за аудіо (за функціоналом схожий на Merlin Sound ID), побудований з нуля: від мел-спектрограм і власної CNN до продакшн-сервісу на FastAPI. Навчальний і портфоліо-проєкт.

> Статус: сайт працює локально, модель покращується. Що зроблено і що далі — [ROADMAP.md](ROADMAP.md), план і архітектура — [docs/](docs/README.md).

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

## Швидкий старт

Потрібно: [uv](https://docs.astral.sh/uv/), git, make, Docker (на Mac — Docker Desktop; ~8 ГБ вільного диска для образів).

```bash
uv python install 3.13
make install             # uv sync + git-хуки pre-commit
make lint && make test   # лінтери, типи, юніт-тести

cp .env.example .env     # локальна конфігурація (dev-значення; .env не комітиться)
make up                  # api, worker, beat, postgres, redis, s3 (RustFS); чекає, доки все healthy
curl localhost:8000/health
make test-integration    # тести проти запущеного стеку
make logs S=worker       # heartbeat кожні 30 с
make down
```

| Сервіс | Адреса на хості |
|---|---|
| API | http://localhost:8000 (`/docs` — OpenAPI) |
| S3 API / консоль RustFS | http://localhost:9000 / http://localhost:9001 |
| Postgres | `localhost:5433` |
| MLflow (`make up-ml`) | http://localhost:5001 |
| Prometheus / Grafana (`make up-obs`) | http://localhost:9090 / http://localhost:3000 |

Деталі — у [docs/10-ops-and-deploy.md](docs/10-ops-and-deploy.md#локальне-середовище-docker-compose).

## Моніторинг

`make up-obs` піднімає Prometheus і Grafana з готовим дашбордом: запити, черга, тривалість кожної стадії аналізу, розподіл впевненості моделі.

![Дашборд Grafana](docs/images/grafana-overview.png)

## Документація

Почніть з [docs/README.md](docs/README.md): бачення, архітектура, ML-дизайн, роадмапа і детальний план задач.
