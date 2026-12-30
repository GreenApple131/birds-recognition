# CLAUDE.md — контекст для агента

Цей файл — передача роботи між машинами/сесіями. Читай його першим, потім [docs/README.md](docs/README.md).

## Проєкт

**BirdSound ID** — вебзастосунок для розпізнавання птахів за аудіо (аналог Merlin Sound ID), побудований з нуля: мел-спектрограми → власна CNN → transfer learning → ONNX → FastAPI + Celery сервіс. 15 видів України + `noise`. Навчальний і портфоліо-проєкт.

Повна документація — `docs/` (бачення, архітектура, ML-дизайн, API, БД, роадмапа, **69 задач у [docs/08-detailed-plan.md](docs/08-detailed-plan.md)**, ризики, 11 ADR, відкриті питання). Вихідне ТЗ, з якого створено документацію (`agent-plan-birdsound.md`), у репо не входить — усе суттєве з нього перенесено в `docs/`.

## Автор і стиль роботи

- Python backend-розробник (~3 роки: FastAPI, Django/DRF, Celery, PostgreSQL, Redis, Docker, AWS), переходить в AI/ML.
- Пише українською. Документація — українською; ідентифікатори, код, назви полів — англійською; терміни при першій появі «українською (english)».
- Мета — **розуміти** кожен крок, а не лише «щоб працювало»: пояснюй «чому», давай альтернативи, після задачі — навчальний чекпоінт.
- **Просив ставити питання, коли щось неясно** (AskUserQuestion), але не дрібницями, які мають очевидний дефолт.
- Рішення, які автор уже ухвалив, не переобговорювати (таблиця нижче).

## Ухвалені рішення

| Тема | Рішення |
|---|---|
| Python | **3.13** через uv (`requires-python = ">=3.13,<3.14"`) |
| Пакетний менеджер | uv workspace, backend `uv_build`, src-layout |
| Фронтенд | Jinja2 + HTMX ([ADR-0002](docs/adr/0002-frontend-htmx-jinja.md)) |
| Auth | MVP анонімно, v1 акаунти ([ADR-0009](docs/adr/0009-auth-anonymous-mvp.md)) |
| Темп | 20+ год/тиждень, ≈ 13 тижнів до v1-демо |
| Mermaid | Валідація вручну / рендером на GitHub (без mermaid-cli) |
| Машина | З P0-T2 — **MacBook Air M2, 16 ГБ** (arm64). P0-T1 зроблено на Windows/WSL2 |
| Docker на Mac | **Docker Desktop** (P0-T3) |
| Локальне S3 | **RustFS** замість MinIO, сервіс `s3` ([ADR-0011](docs/adr/0011-local-s3-rustfs.md)) |
| Postgres | **18.7** (не 19.0) |
| torch у worker-і | CPU-only, доданий уже в P0-T3 (рішення автора) |
| Конфігурація | `packages/common` (`birdsound_common.settings`): міксини `PostgresSettings`/`RedisSettings`/`S3Settings`, сервіси складають свої `ApiSettings`/`WorkerSettings` (P0-T4) |
| Підключення до БД | Частини `POSTGRES_HOST/PORT/USER/PASSWORD/DB`, **не** `DATABASE_URL`; URL — `birdsound_db.connection.database_url()` |
| Ліцензія | Код — MIT (`LICENSE`); фото, зображення записів і чужі бібліотеки — під власними, навчена модель некомерційна |
| Git | Гілка `main`; **окремий коміт на кожну задачу плану** (`P0-T2: ...` у заголовку); **push — лише з явного дозволу автора** |

## Конвенції коду

- Пакети: `apps/api` → `birdsound_api`, `apps/worker` → `birdsound_worker`, `packages/audio_core` → `audio_core`, `packages/common` → `birdsound_common`, `packages/db` → `birdsound_db`, `ml` → `birdsound_ml`. `apps/web` — шаблони/статика, не Python-пакет.
- Кореневий `pyproject.toml` віртуальний (`[tool.uv] package = false`) і залежить від усіх членів → `uv sync` ставить усе в один `.venv`.
- Шляхи `ml/data/x.py`, `ml/training/...` у документах = модулі `ml/src/birdsound_ml/...` (див. «Конвенція шляхів» у [docs/03-architecture.md](docs/03-architecture.md#пропонована-структура-репозиторію)). Дані — `ml/data/` (у git лише `manifests/`), звіти — `ml/reports/`, конфіги — `ml/configs/`.
- **Аудіо, датасети, кеш фіч, чекпоінти, `.onnx` — ніколи в git** (`.gitignore` це блокує).
- **Головний архітектурний принцип:** весь препроцесинг/постпроцесинг — лише в `packages/audio_core`, спільний для навчання і worker-а; параметри — `PreprocessingConfig` з `config_hash`. Не дублювати DSP-код деінде.
- **Конфіг — лише через `Settings` + `load_settings()`**, ніякого `os.environ` у коді сервісів. Нова змінна = поле в `Settings` + рядок у `.env.example` (інакше впаде `tests/unit/test_settings.py`). Секрети — `SecretStr`. Точки входу — фабрики (`create_app`, `create_celery_app`); імпорт модулів не читає оточення.
- Тести: `uv run pytest` (маркери `integration`, `e2e`, `ml` оголошені в кореневому `pyproject.toml`).

## Стан роботи

| Задача | Стан | Примітки |
|---|---|---|
| Документація | ✅ | 26 файлів у `docs/`, посилання/якорі перевірені скриптом |
| **P0-T1** Ініціалізація репо і uv workspace | ✅ | Скелет тек з `.gitkeep`, 5 пакетів, `tests/unit/test_workspace.py` (6 тестів зелені на Linux), `.gitignore` перевірено `git check-ignore` |
| **P0-T2** Лінтери, типи, pre-commit | ✅ | ruff 0.17 + mypy 2.4 + pre-commit 4.7 (dev-група, версії з `uv.lock`); локальні хуки `uv run`; заборона аудіо/ML-артефактів (`language: fail`); `Makefile`: `lint`/`format`/`test`/`hooks`/`pre-commit`. Після клонування — `make install` (ставить git-хуки) |
| **P0-T3** Docker-образи і compose | ✅ | `infra/docker/Dockerfile` (цілі `api`/`worker`), `infra/compose/compose.yml` (default + профілі `ml`, `obs`); `make up` → усе healthy за ~10 с; `/health` 200; heartbeat beat→Redis→worker кожні 30 с; 16 юніт + 4 інтеграційні тести (`make test-integration`). Креди в compose — dev-дефолти `${VAR:-...}` (у P0-T4 перенесено в `.env`) |
| **P0-T4** Конфігурація | ✅ | `packages/common` + `ApiSettings`/`WorkerSettings`; `.env.example` (хостові значення), compose бере `.env` через `--env-file` і `${VAR:?...}`; fail-fast з іменами змінних (`ConfigError`); uvicorn `--factory`, `app_factory.create_celery_app` + `@shared_task`; 34 юніт + 4 інтеграційні тести |
| **P0-T5** CI-скелет (GitHub Actions) | ✅ | `.github/workflows/ci.yml`: `lint` і `unit` паралельно → `build` (amd64, без push, кеш `type=gha`, smoke torch `+cpu`); actions за SHA + `.github/dependabot.yml` (лише Actions, рішення автора). PR #1 зелений за 5.0 хв (`build` ~4 хв холодним; кеш PR не видно з `main`, наповнюється прогоном на `main`) |
| **P1-T1** Клієнт метаданих xeno-canto | ✅ | `uv run python -m birdsound_ml.data.fetch_metadata` (`--offline`, `--refresh`, `--species`): 20 видів, 176 запитів за 4.4 хв, 91 656 записів (Європа); сирі сторінки — `ml/data/raw/xc/<code>/<hash>/` (177 МБ), таблиця — `ml/data/interim/candidates.parquet` (8.3 МБ, gitignored); повторний запуск — 0 HTTP |
| **P1-T2** Вибір видів | ✅ | `ml/data/species.yaml` (порядок = індекс виходу моделі, **не переставляти**), звіт `ml/reports/species_selection.md` |
| **P1-T3** Аудіо і маніфест | ✅ | `download_audio` (без прапорців — синхронізація з маніфестом; `--reselect` — новий відбір, стирає спліт): 3000 MP3, 4.3 ГБ, ~38 хв; `ml/data/manifests/recordings.parquet` |
| **P1-T4** Негативи | ✅ | `fetch_noise`: 1200 ff1010bird + 640 ESC-50, 1.3 ГБ, ~25 хв; `noise.parquet` |
| **P1-T5** Спліт | ✅ | `split` (`--check`); група — людина (`author_groups`), **заморожено** `TEST_SPLIT_HASH`, без дозволу автора не переробляти |
| **P1-T6** EDA | ✅ | `make nb NB=01_eda`; прослуховування 5 записів на вид — за автором |
| **P2-T1…T5, T8** DSP | ✅ | `audio_core`: `io`, `config`, `windows`, `features` (лог-мел, PCEN); torch лише в extra `audio-core[dsp]` (api без torch); `make nb NB=02_dsp_theory`, `ml/reports/gallery.png` |
| **P2-T6** Відбір вікон | ✅ | S1: 94 % на слух (47/50, оцінка автора), 88 % на 15 розмічених записах (`ml/reports/weak_labels.md`) |
| **P2-T7** Кеш фіч | ✅ | `feature_cache`: 14 339 вікон, 1.84 ГБ, ~5 хв; `open_cache` перевіряє відбиток даних і параметрів |
| **P3-T1** Dataset | ✅ | `birdsound_ml.training.dataset`: `CachedWindowDataset`, `balanced_sampler` |
| **P3-T2** `BirdCNN` | ✅ | `training/{model,loss,overfit}.py`; overfit на 64 вікнах: loss < 0.01 за 266 кроків (`python -m birdsound_ml.training.overfit`, ~2 хв на MPS); Q-28 вирішено: `subtract_peak`; пояснення для автора — `docs/12-how-the-model-works.md` (**оновлювати разом із моделлю**) |
| **P3-T3** Цикл навчання, MLflow | ✅ | `python -m birdsound_ml.training.train ml/configs/train/<name>.yaml` (MPS за замовчуванням, ~1 хв/епоха) → `ml/runs/<id>/` (gitignored) → копія в MLflow. Лише MLflow з залежностями: `docker compose --env-file .env -f infra/compose/compose.yml --profile ml up -d --wait mlflow`. Експеримент = новий YAML, у ньому лише відмінності від baseline |
| **P3-T4, T5** Оцінка, baseline | ✅ | `make report RUN=ml/runs/<id> [ARGS=--test]`; test macro-F1 **0.757**, `ml/reports/baseline.md`; порівнюємо варіанти лише на val |
| **P4** Експерименти | ✅ | `python -m birdsound_ml.training.sweep ml/configs/train/*.yaml` → `ml/reports/experiments.csv` (навчене пропускає, перерване продовжує з останньої епохи — `last.pt` у теці запуску); ~45–80 хв на запуск; **не під час роботи контейнерів** (пам'ять); висновки — `ml/reports/experiments.md`; референс — `evaluation.perch`, дві моделі поруч — `evaluation.compare`, шум — `evaluation.robustness`, двоє птахів — `evaluation.two_species`, помилки — `make nb NB=05_error_analysis`. **Для сайту обрано `resnet18_avgmax_aug_overlap_seed1` = пакет `cnn-0.2.0`** (тест 0.883; тест більше не чіпати), на локальному сайті за замовчуванням, у MLflow Registry |
| **P5-T0…T5** Пакет моделі | ✅ | `make model RUN=ml/runs/<id> VERSION=cnn-0.1.1 ARGS=--default` = `export.to_onnx` (→ `ml/models/`, з model card) + `export.register`; копія в MLflow Registry — `training.tracking ml/runs/<id> --package ml/models/<version>`; версія незмінна: інші ваги = нова версія; `export.verify <run>` (паритет, швидкість, int8); `export.dummy`; `export.register <пакет> --default` (S3 + `model_versions`) |
| **P6-T1…T9** Бекенд | ✅ | api: `routers/`, `services.py` (`Services`), `errors.py` (problem+json); `access.py` (що видно відвідувачу); worker: `analysis.py`, `reaper.py`, `purge.py`, `model_store.py`; спільні зміни стану — `birdsound_db.analyses`; тести — `make test-integration` (окрема тимчасова база), `make test-e2e` |
| **P7-T6…T8** Акаунти, історія, відгуки | ✅ | `feedback.py`, `python -m birdsound_ml.data.export_feedback <файл.csv>`; `birdsound_api/auth.py` (JWT у cookie, CSRF перевіряє `ViewerDep`), `access.py` (`visible_*` вимагає `viewer`), `history.py`; `AUTH_SECRET` обов'язковий, коли `COOKIE_SECURE=true`; локально без Docker запускати api з `COOKIE_SECURE=false` |
| **P7-T1…T5** Сайт | ✅ | `apps/web/{templates,static}`, `birdsound_api/{rendering,messages}.py`, `routers/pages.py`; чужий JS — у `static/vendor` (без CDN, не форматувати); CSP забороняє inline-скрипти й `eval`; обрис хвилі рахує worker (`audio_core.waveform`). Firefox ще не перевірено; приклади співу — `python -m birdsound_ml.data.publish_examples` (S3 + таблиця `species`; MP3 і PNG для 3D). фото видів — `ml/data/photos.yaml` → `python -m birdsound_ml.data.fetch_photos` → `apps/web/static/species/` і `species_photos.json` (у git; лише CC0/BY/BY-SA, підпис обов'язковий); 3D-сцена — `static/scene/{scene,relief,trajectory}.js` (WebGL2 без бібліотек; новий режим = файл, що додає себе в `sceneViews`): гучність читає з кольорів PNG, тож палітра там і в `audio_core/spectrogram.py` має збігатися (перевіряє тест) |
| **P8-T1** Покриття | ✅ | `make test ARGS=--cov`, `make test-integration ARGS=--cov`, `make coverage`; пороги 80/70/70 % перевіряє CI (job `build`) |
| **P8-T3** Логи, дашборд | ✅ | `birdsound_common.logs` (JSON, `LOG_FORMAT=text` для термінала): писати у звичайний `logging`, значення — в `extra=`, текст події — константа; контекст — `structlog.contextvars`; api в образі — `python -m birdsound_api`; дашборд — `infra/grafana/provisioning/dashboards/overview.json` |
| **P8-T6** Бекапи | ✅ | `infra/backup/*.sh` + `birdsound_db.backup`; `make backup restore-check` (без нового образу: `BACKUP_PYTHON="uv run python"`); нічний cron — разом із сервером (P8-T4) |
| **P8-T4, T5** AWS, деплой | 🔄 | `infra/terraform`, `compose.prod.yml`, `infra/caddy`, `infra/deploy/{deploy,rehearse}.sh`, `release.yml`; спільне для скриптів — `infra/lib.sh`; `terraform apply`, теги й сервер — лише автор |
| **P7-T9** Демо-відео | 🔄 | Сценарій — `docs/13-demo-video.md` (змінилися підписи на сайті чи числа — оновити); відеоряд — `~/Movies/birdsound-demo/`, там само `recorder/` (headless Chrome, для перезйомки); озвучка й публікація — автор |
| **P8-T8** README | 🔄 | Написано для рев'юера портфоліо; `README.md` і `README.en.md` **міняти разом**; числа — лише зі звітів (`experiments.md`, `load_test.md`), змінилася модель — оновити й README; бракує посилання на демо |
| **P8-T7** Алерти, runbook | 🔄 | `infra/grafana/provisioning/alerting/`; новий алерт = правило + розділ `#### Назва` у docs/10 (перевіряє тест); доставка в Telegram чекає на токен автора |

**Git-процес:** коміт задачі — у `main` локально; push — лише з дозволу автора. Зміни, які треба перевірити в CI (як P0-T5), — гілка + PR; PR відкриває і мерджить автор (`gh` немає, стан CI — через публічний API).

Перед кожною задачею: прочитати її в `docs/08-detailed-plan.md`, виконати кроки, **перевірити DoD командою/тестом**, коротко записати відповіді на «навчальний чекпоінт» у [docs/learning-log.md](docs/learning-log.md), **оновити [ROADMAP.md](ROADMAP.md)** (стан задачі, лічильники, «Зараз»; це файл для автора, писати просто), закомітити. Нові невирішені питання — у `docs/open-questions.md` з дефолтом, без блокування.

## Налаштування на Mac (перший запуск)

```bash
# Homebrew-інструменти (make вже є з Xcode Command Line Tools)
brew install uv ffmpeg git
uv python install 3.13
git clone <repo-url> && cd birds-recognition
uv sync
make install             # uv sync + pre-commit install
make lint && make test   # очікується: 430+ passed
cp .env.example .env     # без нього make up підкаже те саме
make up && make test-integration   # Docker Desktop має бути запущений; 110+ passed

# ML-дані не в git: відтворити локально (потрібен XC_API_KEY у .env — ключ з акаунта xeno-canto автора)
uv run python -m birdsound_ml.data.fetch_metadata   # ~4.5 хв, 176 запитів; повторно — з кешу, 0 запитів
uv run python -m birdsound_ml.data.download_audio   # ~38 хв, 4.3 ГБ за маніфестом
uv run python -m birdsound_ml.data.fetch_noise      # ~25 хв, 1.3 ГБ
uv run python -m birdsound_ml.data.feature_cache    # ~5 хв, 1.8 ГБ
```

## Факти, перевірені на P0-T1…P1-T1, і підводні камені

- ML-стек під Python 3.13 (linux x86_64, CPU): torch 2.15.0, **torchaudio 2.11.1 (відстає від torch — режим підтримки)**, torchvision 0.29.2, onnxruntime 1.31.1, onnx 1.23.2, **librosa 1.0.0 (новий мажорний — перевірити дефолти перед паритет-тестом)**, timm 1.0.31 (**на macOS arm64 — ті самі версії, `torch.backends.mps.is_available() == True`, перевірено 2026-11-08**). `torchaudio.transforms.MelSpectrogram(sample_rate=32000, n_fft=2048, hop_length=320, n_mels=128, f_min=150, f_max=14000, mel_scale="slaney", norm="slaney", pad_mode="constant")` на 5 с дає `[1, 128, 501]` — як у ML-дизайні, на обох платформах.
- torch (зараз 2.16.0) у залежностях `birdsound-worker`. Кореневий `[tool.uv.sources] torch` з маркером `sys_platform == 'linux'` → індекс `pytorch-cpu` (`explicit = true`): Linux/Docker бере `+cpu`-колеса, Mac — PyPI (з MPS). Не прибирати маркер, бо інакше в образ потрапить CUDA. Коли torch/torchaudio знадобляться в `audio_core`, подумати про extra, щоб torch не потрапив в образ api.
- **MPS (GPU M2)** можна використовувати для навчання, але детермінізм і паритет-тести — лише на CPU.
- **arm64 vs amd64:** образи, зібрані на Mac, — arm64; EC2 `t3` — amd64. Продакшн-образи збирає CI (linux/amd64) або `docker buildx --platform linux/amd64`.
- 16 ГБ RAM: compose-стек + навчання — тримати профілі `ml`/`obs` вимкненими, коли не потрібні.
- Сторінка API xeno-canto (`https://xeno-canto.org/explore/api`) **блокує автоматичне читання** (бот-захист): нові деталі — лише з тексту від автора. Що відомо (вставлено 2026-12-23) — у docstring `birdsound_ml/data/xc_client.py` і [Q-01](docs/open-questions.md). Головне: обов'язковий `User-Agent`, ключ іде в URL (`?key=`), тому логер `httpx2` приглушено (`quiet_http_logs`) — **ніколи не логувати URL запитів**.
- Node.js не використовується; Mermaid перевіряти рендером на GitHub.
- **mypy 2.4: `strict = true` у `[[tool.mypy.overrides]]` вмикає strict глобально** — для per-module strict прапорці розписані явно в `pyproject.toml`. Не «спрощувати» назад.
- ruff 0.17 форматує Python-блоки в Markdown — `*.md` виключено з `ruff format`.
- У shell автора pyenv виставляє `VIRTUAL_ENV=~/.pyenv/versions/3.13.11`; uv ігнорує його і бере `.venv`, але друкує попередження. Нешкідливо.
- **Диск Mac майже повний** (~8–18 ГБ вільних, коливається). На P0-T3 збірка заповнила його до 100%, і ВМ Docker Desktop перейшла в read-only (`meta.db: read-only file system`, потім «Docker Desktop is unable to start»). Лікування: перезапуск Docker Desktop, `docker builder prune -af`. Перед важкими збірками перевіряти `df -h /System/Volumes/Data`.
- **Порти на Mac:** 5432 зайнятий локальним `postgresql@14` (brew services), 5000 — AirPlay Receiver. Тому compose публікує Postgres на **5433**, MLflow на **5001** (`POSTGRES_PORT`/`MLFLOW_HOST_PORT` у `.env`).
- **MinIO більше немає в реєстрах** (Docker Hub, quay.io) → RustFS ([ADR-0011](docs/adr/0011-local-s3-rustfs.md)). RustFS — лише path-style адресація: boto3 з `Config(s3={"addressing_style": "path"})`.
- **SQLAlchemy 2.1:** `postgresql://` за замовчуванням = psycopg 3, не psycopg2. Завжди писати `postgresql+psycopg://`.
- **MLflow 3:** без `MLFLOW_SERVER_ENABLE_JOB_EXECUTION=false` і `--workers=1` з'їдає ~2.5 ГБ RAM (huey-консьюмери). У compose вже налаштовано.
- **Starlette TestClient** вимагає `httpx2` (а не `httpx`, deprecated). Типи boto3 — dev-залежність `types-boto3[s3]`, Celery — `celery-types`.
- **CI:** uv у CI і в Dockerfile — 0.14.0, локально в автора був 0.11.11 (`uv.lock` сумісний, перевірено `uv lock --check` під 0.14). Нові actions — лише з SHA коміту (`git ls-remote https://github.com/<owner>/<repo>.git refs/tags/<tag>`) і коментарем версії. `gh` CLI не встановлено: репо публічне, стан прогонів читається через `https://api.github.com/repos/GreenApple131/birds-recognition/actions/runs` без токена.
- `cpus: 2` у compose не змінює `torch.get_num_threads()` (=8): потоки ORT/torch треба обмежувати явно (фази 5–6).
- **`.env` — хостові адреси** (`localhost:5433`, `localhost:9000`), контейнерам compose передає мережеві (`postgres:5432`) через `environment:`. `POSTGRES_PASSWORD` контейнер застосовує лише при створенні тому `pgdata`: зміна в `.env` потребує `ALTER USER` або нового тому.
- **pydantic-settings:** порожня змінна = відсутня (`env_ignore_empty`); оточення має пріоритет над `.env`, тож у тестах — фікстура `env_example` (чистить оточення, дає шлях до `.env.example`). mypy потребує плагіна `pydantic.mypy` (уже в `pyproject.toml`), інакше `Settings()` — «missing named argument».
- **ML-дані:** pandas **3.x** (рядки — `str` на pyarrow, copy-on-write). Перший імпорт pandas/pyarrow після `uv sync` компілює байткод (~15 с), далі тести йдуть ~1–2 с. Таблиці-проміжні (`candidates.parquet`) — у `ml/data/interim/` (gitignored, > 500 КБ ліміту хука); у git — лише `ml/data/manifests/`. Шляхи — `birdsound_ml.paths`.
- **Пам'ять (16 ГБ):** 6 процесів по 1.1 ГБ забили swap і диск. Кеш — 4 процеси; `FeatureExtractor` рахує порціями по 8 вікон. Не запускати важкі задачі паралельно; Docker Desktop зупинений, поки не потрібен.
- **ffmpeg:** не `-ac 1` (різна гучність float/int), не `-t` для ліміту (вірить міткам часу) — див. `audio_core/io.py` і ADR-0010.
- **Графіки в git — лише із записів без ND-ліцензії** (репо публічне), автори — `ml/reports/figure_credits.md`.
- **CI без токена:** журнали недоступні, але впалі тести видно як анотації: `https://api.github.com/repos/GreenApple131/birds-recognition/check-runs/<job_id>/annotations` (плагін `pytest-github-actions-annotate-failures`). float32 на x86 округлює інакше, ніж на ARM: допуски паритету — з запасом.
- **Стан аналізу міняти лише через `UPDATE … WHERE status = …`** (`_claim`, `_update_claimed`, `enqueue`): Celery доставляє повідомлення щонайменше раз, тож кожен запуск має бути безпечним для повтору.
- **pre-commit ховає незакомічені зміни, але не нові файли:** mypy бачить нові файли без змін, від яких вони залежать, і падає. Комітити зв'язані файли разом.
- **Перевірка сайту в браузері без Docker-образів:** `make up` лише для postgres/redis/s3, `uv run uvicorn birdsound_api.main:create_app --factory`, worker — обов'язково `--pool solo` (на macOS `prefork` запускає дочірній процес без ініціалізації).
- **Кеш фіч** зберігає лог-мел **до** віднімання піка; статистику `norm_*` рахує `open_cache` під поточний конфіг. Зміна `subtract_peak` не потребує перебудови, але в `preprocessing.yaml` треба скинути `norm_*` у null.
