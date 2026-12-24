# 09. Тестування і якість

> **Мета документа:** описати тестову стратегію для коду і ML, правила CI і критерії «модель можна випускати». · **Для кого:** автор. · **Пов'язані документи:** [08-detailed-plan](08-detailed-plan.md), [04-ml-design](04-ml-design.md), [02-functional-spec](02-functional-spec.md#спільні-крайові-випадки), [10-ops-and-deploy](10-ops-and-deploy.md)

## Піраміда тестів

| Рівень | Що | Інструменти | Де запускається | Час |
|---|---|---|---|---|
| Юніт | `audio_core`, `postprocess`, схеми, сервіси api без I/O | pytest, hypothesis | pre-commit (швидкі), CI `unit` | < 2 хв |
| ML | overfit, паритет ONNX, детермінізм, витік спліту, регресія метрик | pytest + маркер `ml` | CI (мініатюрні версії) + вручну перед реєстрацією моделі | < 5 хв у CI |
| Інтеграційні | api + worker + Postgres + Redis + RustFS | pytest + docker compose | CI `integration` | < 8 хв |
| E2E | повний флоу через HTTP | pytest + маркер `e2e` | CI `integration`, перед деплоєм | < 3 хв |
| Навантажувальні | upload + аналіз під навантаженням | locust | вручну, фаза 8 | — |
| UI | критерії приймання F1–F9 | ручний чекліст + тести рендерингу шаблонів | перед релізом | — |

## Юніт-тести

### `audio_core` — детерміновані синтетичні фікстури

Фікстури **генеруються в тестах** (numpy або ffmpeg у `conftest.py`) — реальне аудіо в репо не кладемо.

| Тест | Вхід | Очікування |
|---|---|---|
| Декодування форматів | синус 1 кГц, 2 с у WAV/MP3/M4A/OGG/FLAC | довжина 64 000 ± 1 (MP3/AAC — ± 1 кадр енкодера, допуск задокументовано), пік спектра в 1 кГц ± 1 FFT-бін |
| Моно / ресемплінг | стерео 44.1 кГц | 1 канал, 32 кГц, амплітуда в межах ± 1 dB |
| Пік у мел-біні | синуси 1/2/4/8 кГц | `argmax` по частоті = бін, розрахований через `hz_to_mel` (± 1 бін) |
| Чирп | лінійний 1 → 8 кГц | бін піку монотонно не спадає в часі |
| Тиша | нулі | після dB — константа `-top_db` відносно `ref`; після нормалізації — без NaN/Inf |
| Вікна | 12.3 с, 5/2.5 | старти `[0, 2.5, 5, 7.5]`, останнє вікно з паддингом |
| Короткий запис | 1.2 с | одне вікно з паддингом |
| Паритет librosa ↔ torchaudio | 3 фікстури | 0.002 дБ біля піка і до 0.012 дБ на 80 дБ нижче |
| Паритет PCEN | 3 фікстури | відносна похибка ≤ 1e-3 |
| `config_hash` | конфіг з переставленими ключами | однаковий хеш; зміна будь-якого поля → інший хеш |

### `postprocess` — property-based (hypothesis)

Для довільних матриць ймовірностей `[n_windows, 15]` і тривалості: інтервали в `[0, duration_s]`; `start_s < end_s`; інтервали одного виду не перетинаються і відсортовані; `max_confidence` ≥ поріг класу; нульова матриця → порожній результат.

### api / worker

Pydantic-схеми (серіалізація прикладів з [05-api-spec](05-api-spec.md)), класифікація помилок worker-а (транзієнтна vs перманентна), формування problem+json, курсор пагінації (кодування/декодування).

## ML-тести

| Тест | Опис | Поріг | Де |
|---|---|---|---|
| **Overfit на 1 батч** | 64 вікна, 300 кроків | loss < 0.01 | CI (синтетичні дані) |
| **Smoke-навчання** | 2 епохи на крихітному синтетичному датасеті (2 «види» = 2 частоти синуса) | val accuracy > 0.95 | CI |
| **Детермінізм** | два запуски з одним seed (CPU) | однакові ваги / метрики до 1e-6 | CI (smoke) |
| **Витік спліту** | перетин `recordist` і `source_id` між сплітами | ∅ | CI (маніфест у git) |
| **Хеш тест-спліту** | хеш тест-підмножини маніфесту = `TEST_SPLIT_HASH` | рівність | CI |
| **Паритет PyTorch ↔ ONNX** | 200 тестових вікон (реальна модель) / синтетика (dummy у CI) | `max |Δp| ≤ 1e-4`, top-1 100 % | вручну + CI |
| **Конфіг моделі** | `config.json` проходить схему; `config_hash` = хешу `audio_core` | рівність | CI + старт worker-а |
| **Регресія метрик** | кандидат vs поточна дефолтна модель на замороженому тесті | див. нижче | вручну перед `register --default` |

### Регресійний гейт моделі

Модель стає дефолтною (`is_default=true`), лише якщо на замороженому тест-спліті:

1. recording-level macro-F1 ≥ поточної − 0.005 (шум між запусками), **і**
2. жоден клас не втратив > 0.05 F1, **і**
3. FPR на `noise` не зріс більш ніж на 0.02, **і**
4. p95 латентності на вікно не зросла більш ніж у 1.5 раза.

Скрипт `ml/evaluation/gate.py` порівнює `metrics.json` двох версій і повертає ненульовий exit code при провалі. Аудіо тест-спліту немає в CI (дані не в репо), тому гейт запускається **локально або в Kaggle**, а його звіт (`gate_report.md`) додається до PR, що змінює дефолтну модель.

## Інтеграційні тести

Запускаються проти `docker compose` (той самий `compose.yml` + `compose.test.yml`, ізольовані бакети/БД). Альтернатива — testcontainers; обрано compose, бо він уже є і перевіряє реальну конфігурацію ([open-questions Q-11](open-questions.md)).

| Сценарій | Перевірка |
|---|---|
| Upload валідного файлу | `201`, об'єкт у RustFS, рядок у БД |
| Upload `.txt` як `.mp3` / 51 МБ / 11 хв | `415` / `413` / `422` |
| Ідемпотентність | повтор з тим самим ключем → той самий `recording_id`, один об'єкт |
| Повний аналіз | `done`, детекції, PNG, `scores.npz` |
| Битий файл, що пройшов ffprobe | `failed`, `decode_error`, `attempts=1` |
| Недоступний RustFS під час аналізу | ретраї → `done` після відновлення |
| Вбивство worker-а під час `processing` | після рестарту → `done` |
| Збій enqueue після коміту | reaper → `queued` → `done` |
| SSE | `processing → done`; перепідключення одразу отримує поточний стан |
| `/ready` | 503 при зупиненому Postgres/Redis/RustFS |
| Retention | протермінований запис видаляється з БД і RustFS |

## Навантажувальні тести

**Інструмент:** locust (Python, сценарії як код — ближче до стеку автора, ніж k6): `tests/load/locustfile.py`, запуск — `make load-test ARGS="UploadAndWait -u 5 -t 3m"` на стеку з піднятими лімітами (`RATE_LIMIT_UPLOADS`, `RATE_LIMIT_REQUESTS`).

| Сценарій | Профіль | Що вимірюємо |
|---|---|---|
| `UploadAndWait` | 1 → 5 → 10 одночасних користувачів, 1-хв файли | p50/p95 від upload до `done`, частка помилок |
| `Burst` | 30 завантажень за 10 с | максимальна довжина черги, час її спорожнення |
| `ReadHeavy` | GET результатів і видів | RPS API, p95 |

Ціль: S4 (p95 ≤ 10 с обробки 1-хв запису при 2 vCPU без черги) і відсутність помилок 5xx до 10 користувачів. Результати — `reports/load_test.md`.

## CI (GitHub Actions)

```mermaid
flowchart LR
    push(["push / PR"]) --> lint["lint<br/>ruff, mypy"]
    push --> unit["unit + ml smoke<br/>pytest -m 'not integration and not e2e'"]
    lint --> build["build<br/>docker images"]
    unit --> build
    build --> integ["integration + e2e<br/>compose, dummy model"]
    integ --> pub{"git tag?"}
    pub -->|так| push_img["push to GHCR"]
    pub -->|ні| finish(["done"])
    push_img --> deploy["deploy job<br/>manual approval"]
```

*Рис. 12. CI-пайплайн.* Lint і unit ідуть паралельно; інтеграційні тести використовують dummy-модель (реальна модель в CI не потрібна для перевірки флоу). Деплой — лише з тегу і з ручним підтвердженням (GitHub Environments), щоб випадковий тег не оновив демо.

**Що вже є (P0-T5)** — `.github/workflows/ci.yml`, запускається на push у `main`, на кожен PR і вручну (`workflow_dispatch`):

| Job | Що робить | Залежить від |
|---|---|---|
| `lint` | `uv sync --locked` (падає, якщо `uv.lock` застарів) → `make lint` (ruff check, ruff format --check, mypy) → решта хуків pre-commit (гігієна файлів, приватні ключі, заборона аудіо й ML-артефактів) | — |
| `unit` | `uv sync --locked` → `make test` з вимірюванням покриття (конфіг з `.env.example`, без сервісів) | — |
| `build` | образи `api` і `worker` під linux/amd64 (`docker buildx`, без push) з кешем шарів `type=gha`; smoke: імпорти, torch `+cpu`, ffmpeg; далі ці ж образи як запущений стек: інтеграційні та e2e тести, пороги покриття | `lint`, `unit` |

- **Кеш:** `astral-sh/setup-uv` зберігає `~/.cache/uv` з ключем «ОС + архітектура + Python + хеш `uv.lock`», pre-commit — `~/.cache/pre-commit` з ключем за хешем `.pre-commit-config.yaml`, Docker — шари BuildKit (`mode=max`, разом із builder-стейджем, у якому venv з torch).
- **Безпека:** `permissions: contents: read`; actions закріплені за SHA коміту з коментарем-версією; checkout без збереження токена (`persist-credentials: false`). `.github/dependabot.yml` щотижня відкриває один згрупований PR з оновленням actions і пропускає релізи, молодші за 7 днів (`cooldown`).
- **Версії:** uv 0.14.0 (як в образі Docker), Python 3.13 (managed uv), раннер `ubuntu-24.04` (закріплений, а не `ubuntu-latest`, щоб оновлення образу раннера не ламало збірку несподівано).
- Повторний push у той самий PR скасовує застарілий прогін (`concurrency`); прогони на `main` завжди доходять до кінця.
- **Покриття (P8-T1):** `unit` передає свої дані в `build` артефактом, `make coverage` зводить їх з інтеграційними й перевіряє поріг кожного пакета окремо; таблиця — у summary прогону. Окремого job `integration` немає: образи вже лежать на раннері `build`, передавати їх далі довше, ніж запустити тести на місці. Локально: `make test ARGS=--cov`, `make test-integration ARGS=--cov`, `make coverage`. `birdsound_ml` не рахуємо: його команди потребують датасету.
- **Незмінність моделі:** паритет torch ↔ ONNX (`test_verify_export.py`), ознак із librosa (`test_features.py`) і зафіксований `config_hash` (`test_preprocessing_config.py`) перевіряє job `unit`.
- Ще не зроблено: публікація образів у GHCR — фаза 8; захист гілки `main` (обов'язкові перевірки `lint`/`unit`/`build`) налаштовує автор у GitHub → Settings → Branches після першого прогону, коли назви перевірок уже відомі.

| Правило | Значення |
|---|---|
| Гілки | `main` захищена; зміни через PR; обов'язкові перевірки `lint`, `unit`, `build` |
| Типи | mypy strict для `packages/*`, звичайний для `apps/*` |
| Покриття | ≥ 80 % `audio_core`, ≥ 70 % `api`/`worker` (CI падає; звіт у summary прогону) |
| Ноутбуки | `nbstripout`; виконання ключових ноутбуків — ручне (дані не в CI) |
| Залежності | `uv.lock` у git; Dependabot для GitHub Actions (щотижня, P0-T5). Python-пакети — поки вручну (`uv lock --upgrade`): Dependabot погано працює з uv workspace і explicit-індексом `pytorch-cpu` |

## Якість коду і даних — чекліст рев'ю PR

- [ ] Новий/змінений препроцесинг — лише в `audio_core`, з тестом; змінено `config_hash`, якщо змінились параметри.
- [ ] Зміна схеми БД — з Alembic-міграцією і `downgrade`.
- [ ] Новий ендпоінт — описаний у [05-api-spec](05-api-spec.md), має тести помилок.
- [ ] Зміна дефолтної моделі — з `gate_report.md`.
- [ ] Нові дані — з ліцензією в маніфесті.
- [ ] Нові змінні оточення — у `.env.example`.

## Джерела

- pytest — https://docs.pytest.org/
- Hypothesis — https://hypothesis.readthedocs.io/
- Locust — https://docs.locust.io/
- GitHub Actions: environments і ручне підтвердження — https://docs.github.com/en/actions/deployment/targeting-different-environments
