# 06. Модель даних

> **Мета документа:** описати схему PostgreSQL, ключі об'єктного сховища та політики зберігання/видалення. · **Для кого:** автор як розробник api/worker і міграцій. · **Пов'язані документи:** [05-api-spec](05-api-spec.md), [03-architecture](03-architecture.md), [04-ml-design](04-ml-design.md#артефакти-моделі), [10-ops-and-deploy](10-ops-and-deploy.md)

Офлайн-дані для навчання (маніфести, кеш фіч) **не** зберігаються в продакшн-БД — вони живуть у `ml/data/manifests` (git) і в локальному/Kaggle-сховищі. Цей документ — про runtime-дані сервісу.

## ER-діаграма

```mermaid
erDiagram
    users |o--o{ recordings : "owns"
    recordings ||--o{ analyses : "has"
    model_versions ||--o{ analyses : "used by"
    analyses ||--o{ detections : "produces"
    species ||--o{ detections : "detected as"
    analyses ||--o{ feedback : "receives"
    detections |o--o{ feedback : "about"
    users |o--o{ feedback : "gives"
    species |o--o{ feedback : "suggested as"

    users {
        uuid id PK
        citext email UK
        text password_hash
        bool is_active
        timestamptz created_at
    }
    recordings {
        uuid id PK
        uuid user_id FK "nullable, v1"
        uuid anon_session_id "nullable"
        text original_filename
        text storage_key
        text preview_key "nullable"
        text content_type
        text codec
        bigint size_bytes
        real duration_s
        int sample_rate
        smallint channels
        char64 sha256
        real peak_dbfs
        smallint_array waveform "обрис хвилі для плеєра"
        bool consent_training
        timestamptz created_at
        timestamptz expires_at "nullable"
        timestamptz deleted_at "nullable"
    }
    analyses {
        uuid id PK
        uuid recording_id FK
        int model_version_id FK
        analysis_status status
        real progress
        smallint attempts
        text error_code "nullable"
        text error_message "nullable"
        text celery_task_id "nullable"
        text spectrogram_key "nullable"
        real spectrogram_px_per_s "nullable"
        text scores_key "nullable"
        timestamptz created_at
        timestamptz queued_at
        timestamptz started_at
        timestamptz finished_at
    }
    detections {
        bigint id PK
        uuid analysis_id FK
        smallint species_id FK
        real start_s
        real end_s
        real confidence
    }
    species {
        smallint id PK
        text code UK
        text latin_name UK
        text name_uk
        text name_en
        text ebird_code "nullable"
        text description_uk
        text description_source
        text example_source_url
        text example_audio_key
        text example_recordist
        text example_license_name
        text example_license_url
        bool is_active
    }
    model_versions {
        int id PK
        text version UK
        text architecture
        text onnx_key
        char64 onnx_sha256
        char64 config_hash
        jsonb preprocessing_config
        jsonb labels
        jsonb thresholds
        jsonb metrics
        text mlflow_run_id
        bool is_default
        bool is_active
        timestamptz created_at
    }
    feedback {
        bigint id PK
        uuid analysis_id FK
        bigint detection_id FK "nullable"
        uuid user_id FK "nullable"
        uuid anon_session_id "nullable"
        feedback_verdict verdict
        smallint species_id FK "nullable"
        text comment "nullable"
        timestamptz created_at
        timestamptz updated_at
    }
```

*Рис. 10. ER-діаграма.* `recordings` і `analyses` розділені, бо один запис можна проаналізувати кількома версіями моделі (F12, регресійне порівняння). `detections` не має `model_version_id` — версія визначається через `analyses`. Підсумок по виду (max впевненість, тривалість) не зберігається, а рахується `GROUP BY` по `detections` — даних мало, денормалізація не потрібна.

## Таблиці: ключові рішення

| Таблиця | Примітки |
|---|---|
| `users` | v1. `email` — `citext` (регістронезалежна унікальність). Пароль — argon2 |
| `recordings` | Власник — `user_id` (v1) **або** `anon_session_id` (cookie анонімної сесії); обидва nullable. `expires_at` заповнюється для анонімних (30 днів). `sha256` — для статистики дублікатів, не унікальний (двоє людей можуть завантажити той самий файл) |
| `analyses` | `status` — PostgreSQL enum `analysis_status` (`uploaded, queued, processing, done, failed`). `attempts` інкрементується worker-ом на кожну спробу. `scores_key` — сирі ймовірності вікон (`.npz`) для переагрегації і фідбеку |
| `detections` | `CHECK (end_s > start_s)`, `CHECK (confidence BETWEEN 0 AND 1)`. Worker перед вставкою видаляє детекції цього аналізу (ідемпотентні ретраї) — в одній транзакції з `status=done` |
| `species` | Довідник, наповнюється міграцією-сідом (`alembic` data migration). Список у міграції — копія `ml/data/species.yaml` (міграція не має залежати від файлу, який може змінитися); юніт-тест стежить, щоб вони збігалися. `is_active=false` — вид прибраний з моделі, але історичні детекції лишаються |
| `model_versions` | `labels` — впорядкований масив `code` (індекс = вихід моделі). `preprocessing_config` + `config_hash` — для перевірки skew. Рівно одна модель `is_default=true` (частковий унікальний індекс) |
| `feedback` | `verdict` — enum `feedback_verdict` (`correct, incorrect, other_species`). `species_id` — запропонований вид; дозволений лише при `other_species`, а порожній там означає «інший птах, але не знаю який» |

## Індекси

| Індекс | Навіщо |
|---|---|
| `recordings (user_id, created_at DESC, id)` | Історія користувача з курсорною пагінацією |
| `recordings (anon_session_id)` | Прив'язка анонімних записів до акаунту після реєстрації |
| `recordings (expires_at) WHERE deleted_at IS NULL` | Задача очищення протермінованих |
| `analyses (recording_id, created_at DESC)` | Аналізи запису |
| `analyses (status, created_at) WHERE status IN ('uploaded','queued','processing')` | Reaper застряглих аналізів; частковий — малий і швидкий |
| `UNIQUE analyses (recording_id, model_version_id) WHERE status IN ('uploaded','queued','processing')` | Один незавершений аналіз на запис і модель. Перевірка в коді пропустила б два одночасні запити, база — ні; порушення → `409 analysis_in_progress` |
| `analyses (model_version_id)` | Статистика по версіях моделі |
| `detections (analysis_id)` | Видача результату |
| `detections (species_id)` | Аналітика, моніторинг розподілу видів |
| `feedback (analysis_id)` | Видача фідбеку з аналізом |
| `UNIQUE feedback (analysis_id, detection_id, user_id) NULLS NOT DISTINCT WHERE user_id IS NOT NULL` і аналогічний для `anon_session_id` | Upsert фідбеку без дублів. `NULLS NOT DISTINCT`, бо `detection_id` порожній у фідбеку на весь аналіз, а звичайний індекс вважає всі NULL різними |
| `UNIQUE model_versions (is_default) WHERE is_default` | Не більше однієї дефолтної моделі |

Зовнішні ключі: `analyses → recordings ON DELETE CASCADE`, `detections → analyses ON DELETE CASCADE`, `feedback → analyses ON DELETE CASCADE`, `feedback.detection_id → detections ON DELETE CASCADE` (не `SET NULL`: під час видалення запису кілька відгуків однієї людини одночасно стали б «відгуком на весь аналіз», порушили б унікальний індекс, і запис не вдалося б видалити), `recordings.user_id → users ON DELETE RESTRICT` (спершу файли з S3, потім рядки), `analyses.model_version_id → model_versions ON DELETE RESTRICT` (версію з аналізами видалити не можна — лише `is_active=false`).

## Object storage

Локально — RustFS, на AWS — S3; доступ через S3 API (boto3), endpoint задається конфігом.

| Бакет | Ключ | Вміст | Хто пише | Зберігання |
|---|---|---|---|---|
| `birdsound-media` | `recordings/{recording_id}/original.{ext}` | Оригінал як завантажено | api | Як запис у БД |
| `birdsound-media` | `recordings/{recording_id}/preview.mp3` | Транскодована копія для браузера (v1) | worker | Як запис |
| `birdsound-media` | `analyses/{analysis_id}/spectrogram.png` | Спектрограма для UI | worker | Як аналіз |
| `birdsound-media` | `analyses/{analysis_id}/scores.npz` | Ймовірності вікон `[n_windows, n_classes]` + часові мітки | worker | Як аналіз |
| `birdsound-media` | `species/{code}/example.{ext}` | Еталонний запис (лише якщо ліцензія дозволяє копіювання) | сід-скрипт | Постійно |
| `birdsound-models` | `models/{model_version}/model.onnx`, `config.json`, `model_card.md`, `metrics.json` | Артефакти моделі | `ml/export/register.py` | Постійно (versioning бакета увімкнено) |
| `birdsound-mlflow` | `mlflow/...` | Артефакти MLflow | MLflow server | Постійно |
| `birdsound-backups` | `postgres/{YYYY-MM-DDTHHMMSSZ}.dump` | `pg_dump -Fc` | cron на EC2 | 14 днів (lifecycle rule) |

Правила: усі бакети приватні; браузер отримує лише presigned GET з TTL 15 хв; ключі містять тільки UUID (без імен файлів користувача — ім'я зберігається в БД).

## Політики зберігання та видалення

| Дані | Політика за замовчуванням |
|---|---|
| Анонімні записи | `expires_at = created_at + 30 днів`; щогодинна задача `purge_expired` (Celery beat); для відвідувача запис зникає одразу, щойно минув термін. Файли видаляються ще через 10 хв: аналіз, який почався раніше, міг би дописати свої вже після очищення |
| Анонімні записи з `consent_training=true` і фідбеком | Зберігаються 365 днів (джерело для фідбек-петлі) — **припущення**, [open-questions Q-10](open-questions.md) |
| Записи користувача (v1) | До видалення користувачем або видалення акаунту |
| Видалення | Soft delete (`deleted_at`, запис зникає з API одразу) → `purge_expired` видаляє об'єкти S3, потім рядки (каскад). Порядок «спершу S3, потім БД» — щоб не лишилось «сиріт» у сховищі без посилань |
| Незавершені multipart-завантаження S3 | Lifecycle rule: abort через 1 день |
| Бекапи БД | 14 днів (lifecycle) |
| Логи | 5 файлів по 10 МБ на контейнер (Docker rotation); без пошт і адрес клієнтів |
