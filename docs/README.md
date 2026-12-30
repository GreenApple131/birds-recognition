# BirdSound ID — документація

> **Мета документа:** навігація по документації і порядок читання. · **Для кого:** автор, рев'юер портфоліо, будь-хто, хто вперше відкриває репо. · **Пов'язані документи:** усі нижче

**BirdSound ID** — вебзастосунок для розпізнавання птахів за аудіо (аналог Merlin Sound ID), побудований з нуля: від мел-спектрограм і власної CNN до продакшн-сервісу на FastAPI. 15 поширених видів України, асинхронний аналіз, таймлайн детекцій. Проєкт навчальний і портфоліо водночас.

## Як читати

| Якщо ви… | Читайте |
|---|---|
| Вперше тут | [01-vision](01-vision.md) → [03-architecture](03-architecture.md) → [07-roadmap](07-roadmap.md) |
| Хочете знати, що вже зроблено і що далі | [ROADMAP](../ROADMAP.md) — живий файл прогресу |
| Автор, починаю роботу | [08-detailed-plan](08-detailed-plan.md) (беклог) + [open-questions](open-questions.md) |
| Хочете зрозуміти, як працює модель | [12-how-the-model-works](12-how-the-model-works.md) — без попередніх знань |
| Цікавить ML | [04-ml-design](04-ml-design.md) — головний навчальний документ |
| Рев'юер коду / інфри | [05-api-spec](05-api-spec.md), [06-data-model](06-data-model.md), [09-testing-and-quality](09-testing-and-quality.md), [10-ops-and-deploy](10-ops-and-deploy.md), [adr/](adr/) |

## Документи

| Документ | Зміст |
|---|---|
| [00-current-state](00-current-state.md) | Стан репо і середовища на старті |
| [01-vision](01-vision.md) | Проблема, цілі, не-цілі, користувачі, метрики успіху |
| [02-functional-spec](02-functional-spec.md) | Функції MVP / v1 / stretch, user stories, крайові випадки, критерії приймання |
| [03-architecture](03-architecture.md) | Компоненти, принцип спільного `audio_core`, структура репо, 8 діаграм |
| [04-ml-design](04-ml-design.md) | Дані, ліцензії, weak labels, спліт, DSP, аугментації, моделі, оцінка, агрегація, ONNX |
| [05-api-spec](05-api-spec.md) | REST/SSE/WS-контракти, Pydantic-схеми, помилки, ліміти |
| [06-data-model](06-data-model.md) | ER-діаграма, індекси, ключі S3, ретеншн |
| [07-roadmap](07-roadmap.md) | 10 фаз з навчальними цілями, артефактами, віхами |
| [08-detailed-plan](08-detailed-plan.md) | 69 задач з DoD, залежностями, чекпоінтами; діаграма залежностей |
| [09-testing-and-quality](09-testing-and-quality.md) | Тестова стратегія, ML-тести, регресійний гейт моделі, CI |
| [10-ops-and-deploy](10-ops-and-deploy.md) | Compose, AWS, секрети, бекапи, метрики, алерти, оновлення моделі |
| [11-risks](11-risks.md) | 18 ризиків з мітигацією |
| [12-how-the-model-works](12-how-the-model-works.md) | Простими словами: датасет, спектрограма, архітектура `BirdCNN`, навчання |
| [13-demo-video](13-demo-video.md) | Демо-відео: де лежить відеоряд, як озвучити, сценарій, опис із ліцензіями |
| [glossary](glossary.md) | Терміни UA/EN |
| [open-questions](open-questions.md) | Відкриті питання і прийняті припущення |

### ADR

| # | Рішення |
|---|---|
| [0001](adr/0001-task-queue-celery.md) | Черга задач — Celery |
| [0002](adr/0002-frontend-htmx-jinja.md) | Фронтенд — Jinja2 + HTMX |
| [0003](adr/0003-onnx-runtime-inference.md) | Інференс — ONNX Runtime (препроцесинг поза графом) |
| [0004](adr/0004-inference-in-worker.md) | Інференс у worker-і, не окремий сервіс |
| [0005](adr/0005-multilabel-vs-multiclass.md) | Multi-label (sigmoid + BCE) |
| [0006](adr/0006-sample-rate-and-window.md) | 32 кГц, вікно 5 с, hop 2.5 с |
| [0007](adr/0007-experiment-tracking-mlflow.md) | MLflow; маніфести в git замість DVC |
| [0008](adr/0008-aws-deploy-target.md) | AWS: EC2 + compose + S3 |
| [0009](adr/0009-auth-anonymous-mvp.md) | Анонімний MVP, акаунти у v1 |
| [0010](adr/0010-audio-decoding-ffmpeg.md) | Декодування через ffmpeg |
| [0011](adr/0011-local-s3-rustfs.md) | Локальне S3 — RustFS замість MinIO |

### Діаграми

| # | Діаграма | Де |
|---|---|---|
| 1–8 | System context, containers, sequence upload, sequence live, ML-пайплайн, state аналізу, фідбек-петля, deployment | [03-architecture](03-architecture.md#діаграми) |
| 9 | Агрегація інференсу | [04-ml-design](04-ml-design.md#інференс-і-агрегація) |
| 10 | ER-діаграма | [06-data-model](06-data-model.md#er-діаграма) |
| 11 | Залежності фаз | [08-detailed-plan](08-detailed-plan.md#діаграма-залежностей) |
| 12 | CI-пайплайн | [09-testing-and-quality](09-testing-and-quality.md#ci-github-actions) |

## Що далі робити руками

1. **Встановити uv, ffmpeg і Docker-рантайм** (на Mac: `brew install uv ffmpeg` + Docker Desktop, див. [Q-26](open-questions.md)), поставити Python 3.13 через `uv python install 3.13` — без цього фаза 0 не стартує. Інструкція для першого запуску — у кореневому `CLAUDE.md`.
2. **Зареєструватися на xeno-canto**, підтвердити email і взяти API-ключ; прочитати документацію API v3 і закрити [Q-01](open-questions.md).
3. **Створити GitHub-репозиторій** (публічний — для GHCR і портфоліо) і виконати P0-T1 (`git init`, структура, `.gitignore`).
4. **Пройти чекліст [08-detailed-plan](08-detailed-plan.md) фази 0–1** і завести задачі як GitHub Issues (ID задачі = заголовок issue).
5. ~~Створити акаунт Kaggle~~ — не потрібно: готові мережі донавчаються на M2 ([Q-07](open-questions.md)).
6. **Вести `docs/learning-log.md`** — короткі відповіді на навчальні чекпоінти кожної задачі (матеріал для README і співбесід).
7. **Навесні** записати 30–60 власних записів птахів на телефон для «польового» тест-набору ([Q-17](open-questions.md)).
