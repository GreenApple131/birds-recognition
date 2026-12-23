# 03. Архітектура

> **Мета документа:** описати компоненти системи, їхню взаємодію, структуру репо і ключові архітектурні принципи. · **Для кого:** автор як розробник; рев'юер. · **Пов'язані документи:** [04-ml-design](04-ml-design.md), [05-api-spec](05-api-spec.md), [06-data-model](06-data-model.md), [10-ops-and-deploy](10-ops-and-deploy.md), [adr/](adr/)

## Огляд компонентів

| Компонент | Технологія | Відповідальність | Рішення |
|---|---|---|---|
| **web** | Jinja2 + HTMX + wavesurfer.js | Сторінки upload / статус / результат / види. Рендериться процесом `api` (окремого контейнера немає) | [ADR-0002](adr/0002-frontend-htmx-jinja.md) |
| **api** | FastAPI (uvicorn) | Приймання файлів, валідація (ffprobe), створення аналізів, видача результатів, SSE-статус, `/metrics` | — |
| **broker** | Redis | Черга Celery + pub/sub для SSE-подій + rate limiting + ідемпотентність | [ADR-0001](adr/0001-task-queue-celery.md) |
| **worker** | Celery | Декодування → вікна → лог-мел → ONNX → агрегація → запис детекцій → PNG спектрограми | [ADR-0001](adr/0001-task-queue-celery.md) |
| **inference** | ONNX Runtime (CPU), бібліотечний модуль у worker | Завантаження моделі, перевірка конфігу препроцесингу, батчевий інференс | [ADR-0003](adr/0003-onnx-runtime-inference.md), [ADR-0004](adr/0004-inference-in-worker.md) |
| **db** | PostgreSQL 16 | Користувачі, записи, аналізи, детекції, види, версії моделей, фідбек | [06-data-model](06-data-model.md) |
| **object storage** | RustFS (локально) / S3 (AWS) | Оригінали аудіо, превʼю, PNG спектрограм, сирі скори вікон, артефакти моделей | [06-data-model](06-data-model.md#object-storage) |
| **ml** (офлайн) | PyTorch, torchaudio, timm, MLflow | Завантаження даних, навчання, оцінка, експорт ONNX, реєстрація моделі | [04-ml-design](04-ml-design.md), [ADR-0007](adr/0007-experiment-tracking-mlflow.md) |
| **observability** | structlog (JSON-логи), Prometheus, Grafana | Латентність, довжина черги, помилки, розподіл впевненостей | [10-ops-and-deploy](10-ops-and-deploy.md#спостережуваність) |

## Критичний принцип: спільний `audio_core` (без training/serving skew)

**Training/serving skew** — ситуація, коли модель у продакшні бачить вхідні дані, оброблені інакше, ніж під час навчання (інша частота дискретизації, інший `hop_length`, інша нормалізація, інший декодер mp3). Модель при цьому «тихо» деградує: помилок немає, а точність падає.

Правила:

1. **Весь препроцесинг** — декодування (через ffmpeg), зведення в моно, ресемплінг, нарізка на вікна, лог-мел / PCEN, нормалізація — живе в **одному пакеті `packages/audio_core`**. Його імпортують і `ml/training`, і `apps/worker`. Копіювати код препроцесингу заборонено.
2. **Постпроцесинг** (згладжування в часі, пороги, злиття вікон в інтервали) теж живе в `audio_core.postprocess` — бо його використовує і офлайн-оцінка recording-level метрик, і worker.
3. Параметри описуються одним Pydantic-класом `PreprocessingConfig` (sr, window, hop, n_fft, hop_length, n_mels, fmin, fmax, frontend `logmel|pcen`, нормалізація + статистики). Від нього рахується **`config_hash`** (SHA-256 канонічного JSON).
4. Під час експорту моделі `PreprocessingConfig` + `config_hash` + версія `audio_core` записуються у `config.json` поруч із `model.onnx` і в `model_versions.preprocessing_config`.
5. Worker при завантаженні моделі **перераховує хеш** своєї конфігурації й порівнює. Невідповідність або несумісна мажорна версія `audio_core` → worker **відмовляється стартувати** (`/ready` = 503).
6. Паритет-тести: librosa ↔ torchaudio всередині `audio_core` ([09-testing-and-quality](09-testing-and-quality.md#юніт-тести)), PyTorch ↔ ONNX Runtime після експорту.

## Пропонована структура репозиторію

```
apps/
  api/            # src/birdsound_api — FastAPI: routers, schemas (Pydantic), services, SSE; монтує web
  worker/         # src/birdsound_worker — Celery app, tasks, inference (ONNX Runtime), генерація PNG
  web/            # Jinja2-шаблони, HTMX-фрагменти, static (wavesurfer.js, CSS) — не Python-пакет
packages/
  audio_core/     # src/audio_core — спільний pre/postprocessing (train + serve), PreprocessingConfig
  common/         # src/birdsound_common — спільний сервісний код api і worker: Settings (pydantic-settings)
  db/             # src/birdsound_db — SQLAlchemy-моделі + Alembic-міграції (спільні для api і worker)
ml/
  src/birdsound_ml/
    data/         # завантаження метаданих/аудіо, маніфести, спліт
    training/     # Dataset, моделі, цикл навчання
    evaluation/   # метрики, пороги, звіти, регресійний гейт
    export/       # ONNX-експорт, паритет, model card, реєстрація
  data/           # ДАНІ: manifests/ (у git), raw/ interim/ audio/ cache/ (gitignored)
  configs/        # YAML-конфіги запусків навчання
  notebooks/      # EDA, теорія DSP, аналіз помилок
  reports/        # згенеровані звіти й графіки (у git)
infra/
  docker/         # Dockerfile-и (api, worker, ml)
  compose/        # docker-compose.yml + override-и (dev, prod, ml)
  grafana/        # дашборди (JSON provisioning)
  prometheus/     # prometheus.yml, правила алертів
docs/
tests/
  unit/ integration/ e2e/ load/ fixtures/
```

Python-проєкт — **uv workspace** (`apps/*`, `packages/*`, `ml` як члени), **Python 3.13** (керується через uv: `uv python install 3.13`, системний Python не використовується). Пакет `packages/db` додано відносно ТЗ: моделі БД потрібні і в `api`, і в `worker` — дублювання так само небезпечне, як і для препроцесингу. З тієї ж причини в P0-T4 з'явився `packages/common`: підключення до Postgres, Redis і S3 потрібні обом сервісам і `migrate`. Це пакет **сервісного** коду, а не «смітник»: DSP туди не потрапляє, бо воно живе в `audio_core`, як і моделі БД, що живуть у `db`.

**Конвенція шляхів у документації:** код офлайн-пайплайну живе в пакеті `birdsound_ml`. Шлях на кшталт `ml/data/fetch_metadata.py` в інших документах означає модуль `ml/src/birdsound_ml/data/fetch_metadata.py`, який запускається як `uv run python -m birdsound_ml.data.fetch_metadata`. `ml/evaluation/reports/` і `reports/` означають `ml/reports/`, а `ml/training/configs/` — `ml/configs/`. Усі пакети використовують src-layout і backend `uv_build`; кореневий `pyproject.toml` — віртуальний (`package = false`) і просто підтягує всіх членів workspace, тому `uv sync` ставить усе в один `.venv`.

---

## Діаграми

### 1. System context

```mermaid
flowchart LR
    user(["Користувач<br/>браузер"])
    app["BirdSound ID<br/>вебзастосунок"]
    xc[("xeno-canto<br/>API v3")]
    kaggle[("Kaggle / Colab<br/>GPU для навчання")]
    ebird[("eBird API<br/>опційно, stretch")]
    wiki[("Wikipedia<br/>опційно")]

    user -->|HTTPS: upload, перегляд результатів| app
    app -.->|офлайн: метадані та аудіо для датасету| xc
    app -.->|офлайн: ноутбуки навчання| kaggle
    app -.->|офлайн: частоти видів за регіоном| ebird
    app -.->|офлайн: описи видів| wiki
```

*Рис. 1. Контекст системи.* Єдиний онлайн-актор — користувач у браузері. Усі зовнішні джерела використовуються **лише офлайн** (пунктир): дані тягнуться скриптами `ml/data` під час підготовки датасету, а не під час запиту користувача. Тому недоступність xeno-canto не впливає на роботу сервісу.

### 2. Container diagram

```mermaid
flowchart TB
    browser(["Браузер<br/>HTMX + wavesurfer.js"])

    subgraph runtime["Runtime docker-compose"]
        api["api<br/>FastAPI + Jinja2"]
        redis[("redis<br/>broker, pub/sub")]
        worker["worker<br/>Celery + ONNX Runtime"]
        beat["beat<br/>Celery beat"]
        pg[("postgres")]
        s3[("RustFS / S3")]
    end

    subgraph obs["Observability"]
        prom["prometheus"]
        graf["grafana"]
    end

    subgraph mlstack["ML офлайн"]
        mlflow["mlflow server"]
        train["ml training<br/>local CPU / Kaggle"]
    end

    browser -->|HTTPS REST, SSE| api
    browser -->|HTTPS GET presigned URL| s3
    api -->|SQL| pg
    api -->|S3 PutObject, presign| s3
    api -->|enqueue task| redis
    api -->|SUBSCRIBE events| redis
    redis -->|consume task| worker
    beat -->|enqueue periodic| redis
    worker -->|SQL| pg
    worker -->|S3 GetObject, PutObject| s3
    worker -->|PUBLISH events| redis
    prom -->|HTTP scrape /metrics| api
    prom -->|HTTP scrape :9808| worker
    graf -->|PromQL| prom
    train -->|HTTP log metrics, artifacts| mlflow
    mlflow -->|S3 PutObject| s3
    train -.->|register model.onnx| s3
    worker -.->|load model.onnx on start| s3
```

*Рис. 2. Контейнери.* `web` не є окремим контейнером — шаблони рендерить `api`. `beat` запускає періодичні задачі (reaper застряглих аналізів, видалення протермінованих анонімних записів). Браузер отримує спектрограми й аудіо напряму з S3 за presigned URL, щоб не ганяти байти через API. ML-стек піднімається окремим compose-профілем `ml`.

### 3. Sequence: завантаження і аналіз

```mermaid
sequenceDiagram
    autonumber
    actor U as Користувач
    participant W as Браузер
    participant A as api
    participant S as S3 / RustFS
    participant D as Postgres
    participant R as Redis
    participant K as worker

    U->>W: обирає файл
    W->>A: POST /api/v1/recordings multipart
    A->>A: stream у temp, SHA-256, ffprobe
    A->>S: PutObject recordings/uuid/original.ext
    A->>D: INSERT recording, analysis status=uploaded
    A->>R: enqueue analyze_recording
    A->>D: UPDATE analysis status=queued
    A-->>W: 201 recording_id, analysis_id
    W->>A: GET /api/v1/analyses/id/events SSE
    A->>R: SUBSCRIBE analysis:id
    R->>K: deliver task
    K->>D: UPDATE status=processing
    K->>R: PUBLISH status processing
    R-->>A: event
    A-->>W: SSE status=processing
    K->>S: GetObject original
    K->>K: decode, resample 32 kHz, windows 5 s
    K->>K: log-mel batch, ONNX Runtime
    K->>K: smooth, thresholds, merge intervals
    K->>S: PutObject spectrogram.png, scores.npz
    K->>D: INSERT detections, UPDATE status=done
    K->>R: PUBLISH status done
    R-->>A: event
    A-->>W: SSE status=done
    W->>A: GET /api/v1/analyses/id
    A->>D: SELECT analysis, detections, species
    A-->>W: 200 result JSON або HTML-фрагмент
    W-->>U: таблиця видів і таймлайн
```

*Рис. 3. Основний флоу.* Задача публікується **після коміту** транзакції (інакше worker може взяти задачу раніше, ніж рядок аналізу стане видимим). Якщо `enqueue` впав після коміту, аналіз лишається в `uploaded` — його перевидасть reaper (`beat`, кожну хвилину, поріг 5 хв). Worker ідемпотентний: перед вставкою детекцій видаляє попередні для цього `analysis_id`.

### 4. Sequence: live-розпізнавання (stretch)

```mermaid
sequenceDiagram
    autonumber
    actor U as Користувач
    participant W as Браузер MediaRecorder
    participant L as live endpoint
    participant B as Кільцевий буфер 5 s
    participant M as ONNX сесія

    U->>W: натискає Live
    W->>L: WS connect /api/v1/live
    L-->>W: ready, chunk_ms=1000, sr=32000
    loop кожну секунду
        W->>W: AudioWorklet, PCM float32 mono
        W->>L: WS binary chunk 1 s
        L->>B: append, витіснення найстаршого
        alt минув hop 1 s і буфер повний
            L->>M: log-mel вікна 5 s, run
            M-->>L: ймовірності 15 видів
            L->>L: EMA-згладжування, пороги
            L-->>W: WS push detections JSON
        end
    end
    U->>W: Стоп
    W->>L: WS close
    L->>L: опційно зберегти запис як recording
```

*Рис. 4. Live (stretch).* Браузер шле вже декодований PCM (через `AudioWorklet`), бо стиснуті чанки MediaRecorder (webm/opus) не декодуються незалежно один від одного. Інференс тут синхронний у процесі live-ендпоінта, без Celery — латентність черги неприйнятна. Це головна причина розглянути окремий inference-сервіс ([ADR-0004](adr/0004-inference-in-worker.md)).

### 5. Flowchart: офлайн ML-пайплайн

```mermaid
flowchart LR
    A["Метадані xeno-canto<br/>fetch_metadata"] --> B["Фільтрація<br/>якість A/B, ліцензія, тривалість"]
    B --> C["Завантаження аудіо<br/>SHA-256, маніфест"]
    N["Негативи<br/>freefield1010, warblrb10k, ESC-50"] --> C
    C --> D["Спліт за recordist<br/>train / val / test"]
    D --> E["audio_core<br/>decode, windows, log-mel"]
    E --> F["Вибір вікон<br/>weak labels, top-K за енергією"]
    F --> G["Кеш фіч .npy"]
    G --> H["Навчання<br/>CNN / timm"]
    H --> I["Оцінка<br/>macro-F1, mAP, ECE, пороги"]
    I -->|гірше за поточну| H
    I -->|краще за поточну| J["Експорт ONNX<br/>паритет-тест"]
    J --> K["Реєстрація<br/>MLflow Registry, model_versions"]
    K --> L["Деплой у worker<br/>MODEL_VERSION, rolling restart"]
```

*Рис. 5. Офлайн-пайплайн.* Кожен вузол — окремий CLI-скрипт у `ml/`, вихід якого — файл (маніфест, кеш, чекпоінт, звіт), тому крок можна перезапустити ізольовано. Спліт робиться **до** витягування фіч, щоб жодне вікно не «перетекло» між сплітами. Модель потрапляє в продакшн лише після проходження регресійного порогу ([09-testing-and-quality](09-testing-and-quality.md#ml-тести)).

### 6. State diagram: життєвий цикл аналізу

```mermaid
stateDiagram-v2
    [*] --> uploaded: INSERT після валідації
    uploaded --> queued: enqueue OK
    uploaded --> queued: reaper, застряг більше 5 хв
    queued --> processing: worker взяв задачу
    processing --> done: детекції записані
    processing --> queued: транзієнтна помилка, retry до 3 разів
    processing --> queued: worker помер, acks_late
    processing --> failed: decode_error, без ретраїв
    processing --> failed: timeout 360 s
    processing --> failed: ретраї вичерпано
    queued --> failed: у черзі більше 30 хв
    done --> [*]
    failed --> [*]
```

*Рис. 6. Стани аналізу.* Транзієнтні помилки (недоступність S3/БД) ретраяться з експоненційним backoff (10 с, 30 с, 90 с); перманентні (битий файл, невідповідність конфігу моделі) одразу переводять у `failed` з `error_code`. `failed` — термінальний стан: повторний аналіз = новий `analysis` для того ж `recording`. Ліміти: soft time limit 300 с, hard 360 с; `visibility_timeout` Redis-брокера має бути більшим за hard limit.

### 7. Flowchart: фідбек-петля

```mermaid
flowchart TB
    A["Користувач: правильно / неправильно / інший вид"] -->|POST feedback| B[("feedback у Postgres")]
    B --> C["export_feedback<br/>CSV: detection, verdict, model_version"]
    C --> D{"Достатньо голосів<br/>і згода на використання?"}
    D -->|ні| B
    D -->|так| E["Ручна перевірка автором<br/>прослуховування фрагментів"]
    E --> F["Нові мітки<br/>hard negatives, виправлені види"]
    F --> G["feedback-маніфест<br/>версіонується в git"]
    G --> H["Наступна ітерація навчання<br/>train + feedback-маніфест"]
    H --> I{"Регресійний тест<br/>на замороженому test"}
    I -->|гірше| E
    I -->|краще| J["Нова model_version"]
    J -->|детекції нової моделі| A
```

*Рис. 7. Фідбек-петля (v1 збір, stretch навчання).* Фідбек **ніколи не потрапляє в тест-спліт** — інакше метрики стануть непорівнюваними між версіями. Ручна перевірка обов'язкова: фідбек користувачів шумний, і без неї модель вчиться на помилках. Використання записів користувачів для навчання потребує явної згоди (чекбокс у v1, див. [open-questions](open-questions.md)).

### 8. Deployment diagram

```mermaid
flowchart TB
    subgraph local["Локально: docker compose"]
        direction LR
        l_api["api :8000"] --- l_redis[("redis")]
        l_worker["worker"] --- l_redis
        l_api --- l_pg[("postgres")]
        l_worker --- l_pg
        l_api --- l_s3[("s3 (RustFS) :9000")]
        l_worker --- l_s3
        l_mlflow["mlflow :5000 (хост :5001)<br/>профіль ml"] --- l_s3
        l_prom["prometheus + grafana<br/>профіль obs"]
    end

    subgraph aws["AWS: EC2 + docker compose"]
        direction TB
        dns(["Route 53 / DNS"])
        subgraph ec2["EC2 t3.large, Elastic IP"]
            caddy["caddy<br/>TLS, reverse proxy"] -->|HTTP 8000| e_api["api"]
            e_api --- e_redis[("redis")]
            e_worker["worker x2"] --- e_redis
            e_api --- e_pg[("postgres<br/>EBS volume")]
            e_worker --- e_pg
            e_obs["prometheus + grafana"]
        end
        s3[("S3 bucket<br/>private")]
        ecr[("GHCR<br/>образи")]
        dns -->|HTTPS 443| caddy
        e_api -->|IAM role, S3 API| s3
        e_worker -->|IAM role, S3 API| s3
        e_pg -.->|pg_dump щоночі| s3
        ecr -.->|docker pull| ec2
    end
```

*Рис. 8. Розгортання.* Локально і на AWS використовується **той самий** compose-файл з різними override-ами; різниця — S3 замість RustFS і Caddy для TLS. Postgres у контейнері на EBS з нічними бекапами в S3 — найдешевший варіант для портфоліо; RDS і ECS/Fargate описані як шлях розвитку в [ADR-0008](adr/0008-aws-deploy-target.md).

---

## Наскрізні аспекти

| Аспект | Рішення |
|---|---|
| **Конфігурація** | `pydantic-settings`, змінні оточення, `.env.example` у репо; секрети — не в git. Спільні міксини `Settings` — у `packages/common`, fail-fast на старті ([10-ops-and-deploy](10-ops-and-deploy.md#конфігурація-і-змінні-оточення)) |
| **Логування** | structlog, JSON у stdout; `request_id` (з заголовка `X-Request-ID` або згенерований) прокидається в задачу Celery як `correlation_id` |
| **Безпека** | UUIDv4 як ідентифікатори (неможливо перебрати); перевірка вмісту файлу через ffprobe; ліміти розміру на рівні Caddy і API; S3-бакет приватний, доступ лише через presigned URL з TTL 15 хв; CORS вимкнено (same-origin) |
| **Масштабування** | горизонтально — кількість worker-контейнерів і `--concurrency`; API — stateless; bottleneck — CPU worker-а |
| **Версіонування моделей** | `model_versions` у БД + MLflow Registry; кожен аналіз зберігає `model_version_id` |
| **Міграції БД** | Alembic у `packages/db`; запуск окремим one-shot сервісом `migrate` у compose перед `api`/`worker` |

## Джерела

- FastAPI — https://fastapi.tiangolo.com/
- Celery: Tasks, retries, `acks_late` — https://docs.celeryq.dev/en/stable/userguide/tasks.html
- HTMX SSE extension — https://htmx.org/extensions/sse/
- wavesurfer.js (regions, spectrogram plugins) — https://wavesurfer.xyz/
- ONNX Runtime — https://onnxruntime.ai/docs/
- Mermaid — https://mermaid.js.org/
