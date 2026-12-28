# 10. Експлуатація і деплой

> **Мета документа:** описати локальне середовище, деплой на AWS, секрети, бекапи, ресурси, спостережуваність, алерти та оновлення моделі без даунтайму. · **Для кого:** автор як «оператор» сервісу. · **Пов'язані документи:** [03-architecture](03-architecture.md#8-deployment-diagram), [ADR-0008](adr/0008-aws-deploy-target.md), [09-testing-and-quality](09-testing-and-quality.md), [06-data-model](06-data-model.md#політики-зберігання-та-видалення)

## Локальне середовище (docker compose)

Файли: `infra/compose/compose.yml`, `infra/docker/Dockerfile` (один файл, цілі `api` і `worker`), `infra/docker/mlflow.Dockerfile`.

| Сервіс | Образ / база | Порт (хост) | Профіль | Примітки |
|---|---|---|---|---|
| `api` | власний, ціль `api` (`python:3.13-slim-trixie` + ffmpeg) | 8000 | default | uvicorn, 2 процеси; healthcheck `/health` |
| `worker` | власний, ціль `worker` (+ CPU-only torch; onnxruntime — у фазі 5) | 9808 (metrics, фаза 8) | default | Celery, `--concurrency=2`; healthcheck `celery inspect ping` |
| `beat` | образ worker | — | default | heartbeat кожні 30 с; reaper щохвилини; `purge_expired_recordings` щогодини о 17-й хвилині (за годинником, щоб перезапуск не відкладав); healthcheck — свіжість liveness-файлу |
| `migrate` | образ api | — | default | `python -m birdsound_db.migrate` (= `alembic upgrade head`), one-shot |
| `postgres` | `postgres:18.7-trixie` | **5433** → 5432 | default | volume `pgdata` на `/var/lib/postgresql`; init-скрипт створює БД `mlflow` |
| `redis` | `redis:8.12-trixie` | 6379 | default | лише брокер: AOF і RDB вимкнено (черга відновлюється reaper-ом) |
| `s3` + `s3-init` | `rustfs/rustfs:1.1.0` + образ api (boto3) | 9000 (S3 API), 9001 (консоль) | default | [ADR-0011](adr/0011-local-s3-rustfs.md); init створює бакети з [06-data-model](06-data-model.md#object-storage), versioning на `birdsound-models` |
| `mlflow` | власний на базі `ghcr.io/mlflow/mlflow:v3.18.2` (+ psycopg 3, boto3) | **5001** → 5000 | `ml` | backend — БД `mlflow` у тому ж Postgres, артефакти — RustFS; `--workers=1`, job-runner-и вимкнено (~370 МБ RAM замість ~2.5 ГБ) |
| `prometheus`, `grafana` | `prom/prometheus:v3.17.0`, `grafana/grafana:13.4.0` | 9090, 3000 | `obs` | provisioning з `infra/` |

Хост-порти прив'язані до `127.0.0.1` (не видно в LAN). Postgres і MLflow мають нестандартні хост-порти, бо на Mac 5432 зазвичай зайнятий локальним Postgres, а 5000 — AirPlay Receiver; змінюються через `POSTGRES_PORT` / `MLFLOW_HOST_PORT` у `.env`. Усередині docker-мережі сервіси звертаються один до одного за стандартними портами.

Команди: `make up` (default), `make up-ml`, `make up-obs`, `make down`, `make ps`, `make logs S=worker`, `make test`, `make test-integration`, `make e2e` (фаза 6). `make up*` чекає (`--wait`), доки всі сервіси стануть `healthy`, а one-shot-и завершаться з кодом 0, максимум 2 хв.

Версії образів пінуються до мінорної версії (перевірено 2026-12-19, [Q-18](open-questions.md)).

### Конфігурація і змінні оточення

Уся конфігурація задається **змінними оточення** (12-factor). Код читає їх через `pydantic-settings` (P0-T4):

- спільні міксини — у `packages/common` (`birdsound_common.settings`): `PostgresSettings`, `RedisSettings`, `S3Settings`;
- кожен сервіс складає з них свій клас: `ApiSettings` (`birdsound_api.settings`), `WorkerSettings` (`birdsound_worker.settings`, для worker і beat), `migrate` бере `PostgresSettings`;
- сервіс завантажує налаштування **один раз на старті** через `load_settings()`. Якщо змінної немає (або вона порожня) чи значення невалідне, процес падає з `ConfigError`, де названо саму змінну. Помилку видно відразу при старті, а не при першому запиті;
- секрети мають тип `SecretStr`, тож не потрапляють у `repr`, логи й трейсбеки. Невалідні значення в повідомленні не повторюються, бо це може бути секрет із помилкою.

Звідки беруться значення (вищий пріоритет — першим):

1. оточення процесу: `environment:` у compose, CI, на AWS — `.env`, згенерований з SSM;
2. файл `.env` у поточній теці — лише для запуску з хоста з кореня репо (`uv run`, `make test-integration`). В образах `.env` немає.

`.env.example` у корені — шаблон з усіма змінними й коментарями. Локально: `cp .env.example .env`. Значення в ньому — для **хоста** (`localhost:5433`, `localhost:9000`). Контейнерам compose передає адреси всередині мережі (`postgres:5432`, `s3:9000`) через `environment:`, і вони перекривають хостові. Compose читає той самий `.env`, `make` передає його через `--env-file`. Обов'язкові змінні в `compose.yml` записані як `${VAR:?...}`, тож без них compose не стартує й називає змінну. Тест `tests/unit/test_settings.py` перевіряє, що `.env.example` містить 100 % полів `Settings`, сам є повною робочою конфігурацією і не містить зайвих змінних.

| Змінна | Приклад (`.env.example`) | Сервіс | Статус |
|---|---|---|---|
| `POSTGRES_HOST`, `POSTGRES_PORT` | `localhost`, `5433` (у compose: `postgres`, `5432`) | api, worker, migrate | P0-T4 |
| `POSTGRES_USER`, `POSTGRES_PASSWORD`, `POSTGRES_DB` | `birdsound`, секрет, `birdsound` | api, worker, migrate, контейнер `postgres`, mlflow | P0-T4 |
| `REDIS_URL` | `redis://localhost:6379/0` | api, worker, beat | P0-T4 |
| `S3_ENDPOINT`, `S3_PUBLIC_ENDPOINT` | `http://localhost:9000`; на AWS не задаються | api, worker, s3-init | P0-T4 |
| `S3_REGION` | `us-east-1` | api, worker, s3-init, mlflow | P0-T4 |
| `S3_ACCESS_KEY`, `S3_SECRET_KEY` | `birdsound`, секрет; на AWS не задаються (instance role) | api, worker, s3-init, `s3`, mlflow | P0-T4 |
| `S3_BUCKET_MEDIA`, `S3_BUCKET_MODELS` | `birdsound-media`, `birdsound-models` | api, worker, s3-init | P0-T4 |
| `S3_BUCKET_MLFLOW` | `birdsound-mlflow` | s3-init, mlflow | P0-T4 |
| `S3_BUCKET_BACKUPS` | `birdsound-backups` | `infra/backup`, worker (вік бекапу), s3-init | P8-T6 |
| `IMAGE_TAG`, `MLFLOW_HOST_PORT`, `GRAFANA_ADMIN_PASSWORD` | `dev`, `5001`, секрет | лише compose | P0-T4 |
| `MAX_UPLOAD_BYTES`, `MIN_DURATION_S` | `52428800`, `1` | api | P6-T3 |
| `MAX_DURATION_S` | `600` | api (за заголовком файлу), worker (за декодованим звуком) | P6-T3, T5 |
| `RATE_LIMIT_UPLOADS`, `RATE_LIMIT_REQUESTS` | `20` на годину, `120` на хвилину, з однієї адреси | api | P6-T3 |
| `ANON_RETENTION_DAYS` | `30` | api (`expires_at`) | P6-T3 |
| `COOKIE_SECURE` | `false` локально, `true` на AWS | api | P6-T3 |
| `AUTH_SECRET` | **секрет**; локально dev-значення, з `COOKIE_SECURE=true` api з ним не стартує. Зміна виводить усіх з акаунтів | api | P7-T6 |
| `TRUSTED_PROXIES` | `127.0.0.1`; у продакшні `*`, бо до api дістає лише Caddy | api | P8-T5 |
| `WEB_DIR` | `apps/web`; в образі `/opt/web` | api | P7-T1 |
| `ORT_INTRA_OP_THREADS` | `1` | worker | P6-T5 |
| `MODEL_CACHE_DIR` | `/tmp/birdsound-models` | worker | P6-T5 |
| `WORKER_METRICS_PORT` | `9808` | worker | P6-T8 |
| `JWT_SECRET` | — (секрет) | api | v1 |
| `XC_API_KEY`, `XC_USER_AGENT` | порожньо (особистий секрет, лише `.env`), `birdsound-id/0.1` | офлайн-скрипти `ml/` | P1-T1 |

Нова змінна додається разом із полем у `Settings` і рядком у `.env.example`, інакше тест упаде. Пароль Postgres контейнер застосовує лише під час **створення** тому `pgdata`, тож пізніша зміна в `.env` сама собою не діє: потрібен `ALTER USER` або новий том.

## Ресурси worker-а

| Параметр | Значення | Чому |
|---|---|---|
| `--concurrency` | 2 (= vCPU) | Інференс CPU-bound |
| `ORT_INTRA_OP_THREADS` | 1 | Інакше 2 задачі × N потоків ORT конкурують за 2 ядра |
| `worker_prefetch_multiplier` | 1 | Довгі задачі: не забирати зайві задачі в один процес |
| `task_acks_late` | `true` | Задача повертається в чергу, якщо worker помер |
| `worker_max_tasks_per_child` | 100 | Захист від витоків пам'яті (ffmpeg, numpy) |
| `soft_time_limit` / `time_limit` | 300 / 360 с | [03-architecture, рис. 6](03-architecture.md#6-state-diagram-життєвий-цикл-аналізу) |
| `broker_transport_options.visibility_timeout` | 3600 с | > `time_limit`, інакше Redis перевидасть задачу, що ще виконується |
| Docker limits | `cpus: 2`, `mem_limit: 3g` | Пік пам'яті — декодування 10-хв запису (≈ 77 МБ float32) + модель + PNG; запас |

## Деплой на AWS

Рішення — [ADR-0008](adr/0008-aws-deploy-target.md): **одна EC2 + docker compose + S3**.

| Ресурс | Конфігурація |
|---|---|
| EC2 | `t3.large` (2 vCPU, 8 ГБ), Ubuntu LTS, EBS gp3 30 ГБ, Elastic IP. Вартість — `TODO: verify` в AWS Pricing Calculator; розглянути Savings Plan або Graviton (`t4g`, потребує arm64-образів) |
| Мережа | Security Group: 443/80 — всі; 22 — лише IP автора (або SSM Session Manager замість SSH) |
| TLS | Caddy з автоматичним Let's Encrypt; домен — `TODO` ([open-questions Q-09](open-questions.md)) |
| S3 | `birdsound-media`, `birdsound-models` (versioning), `birdsound-backups`; Block Public Access; lifecycle з [06-data-model](06-data-model.md#політики-зберігання-та-видалення) |
| IAM | Instance role з доступом лише до цих бакетів; IMDSv2 обов'язковий; жодних статичних ключів на інстансі |
| Образи | GHCR (безкоштовно для публічних репо); ECR — альтернатива |
| Бюджет | AWS Budgets: алерти на 50 % і 100 % місячного ліміту (ліміт — [open-questions Q-09](open-questions.md)) |

### Що лежить у репозиторії

| Файл | Навіщо |
|---|---|
| `infra/terraform/` | Сервер, бакети, роль, бюджет. `terraform validate` перевіряє CI |
| `infra/compose/compose.prod.yml` | Відмінності продакшну: образи з GHCR, Caddy, S3 без ключів |
| `infra/caddy/Caddyfile` | HTTPS із сертифікатом Let's Encrypt; `/metrics` і `/ready` зовні дають 404 |
| `infra/deploy/deploy.sh` | Оновити сервер до версії |
| `infra/deploy/rehearse.sh` | Репетиція деплою; CI запускає її на кожен push |
| `.github/workflows/release.yml` | Тег → усі перевірки → образи в GHCR → підтвердження → деплой |

### Перша установка

Потрібно: акаунт AWS, домен, [Terraform](https://developer.hashicorp.com/terraform/install), `aws configure` на своєму комп'ютері.

1. **Створити інфраструктуру.** У `infra/terraform/terraform.tfvars` (у git не потрапляє):

   ```hcl
   ssh_public_key     = "ssh-ed25519 AAAA..."
   ssh_from           = ["<твоя адреса>/32"]
   monthly_budget_usd = "80"
   alert_email        = "..."
   ```

   ```bash
   cd infra/terraform
   terraform init
   terraform plan      # прочитати, що буде створено; ціну перевірити в AWS Pricing Calculator
   terraform apply
   ```

   Файл `terraform.tfstate` — єдиний запис про те, що створено. Не губити й не комітити.
2. **Домен:** запис A → `address` з виводу Terraform.
3. **Перший випуск:** `git tag v0.1.0 && git push origin v0.1.0`. Коли образи з'являться в GHCR, зробити обидва пакети публічними (GitHub → Packages → Package settings).
4. **Налаштувати сервер:**

   ```bash
   ssh ubuntu@<address>
   cd /opt/birdsound && git fetch --tags && git checkout v0.1.0
   install -m 600 infra/deploy/env.production.example .env
   nano .env                         # паролі: openssl rand -hex 32
   infra/deploy/deploy.sh v0.1.0
   ```
5. **Зареєструвати модель** зі свого комп'ютера. База сервера доступна лише через тунель, а налаштування беруться з `.env` **поточної теки**. Тому потрібна окрема тека: порожня змінна на кшталт `S3_ENDPOINT=` не допоможе, значення візьметься з локального `.env`, і модель потрапить не туди.

   ```bash
   ssh -N -L 5434:127.0.0.1:5432 ubuntu@<address> &
   mkdir -p ~/birdsound-prod && cd ~/birdsound-prod
   install -m 600 /dev/null .env && nano .env
   #   POSTGRES_HOST=127.0.0.1   POSTGRES_PORT=5434   POSTGRES_USER, POSTGRES_PASSWORD, POSTGRES_DB
   #   S3_REGION, S3_BUCKET_MEDIA, S3_BUCKET_MODELS   (без S3_ENDPOINT і ключів: їх дасть aws configure)
   repo=~/pet/birds-recognition
   uv run --project $repo python -m birdsound_ml.export.register $repo/ml/models/<версія> --default
   uv run --project $repo python -m birdsound_ml.data.publish_examples   # приклади співу
   ```
6. **Автоматичний деплой:** GitHub → Settings → Environments → `production` з Required reviewers; секрет `DEPLOY_SSH_KEY`; змінні `DEPLOY_HOST` і `DEPLOY_KNOWN_HOSTS` (`ssh-keyscan <address>`, відбиток звірити). Доки `DEPLOY_HOST` порожній, тег лише публікує образи. SSH з GitHub потребує відкритого порту 22 для його адрес, а їх багато й вони змінюються: доки це не вирішено, запускай `deploy.sh` на сервері руками.

### Процес деплою

`deploy.sh vX.Y.Z` робить по черзі:

1. Завантажує образи; бекапить базу; виконує міграції.
2. Оновлює api, beat і Caddy. Сайт недоступний кілька секунд, поки стартує новий api.
3. Запускає **другий** worker з новою версією і лише тоді зупиняє старий. Той за `SIGTERM` не бере нових задач і дораховує поточну (`stop_grace_period` 6 хв, більше за ліміт задачі).
4. Перевіряє `/ready` і записує версію в `.env`.

**Відкат** — та сама команда з попередньою версією. Тому міграції мають бути зворотно сумісними (expand → migrate → contract): старий код працює з новою схемою.

**Репетиція в CI:** встановлює версію, завантажує шість десятихвилинних записів, посеред аналізу деплоїть наступну версію й вимагає, щоб усі шість стали `done`.

### Секрети

Лежать у `.env` на сервері (права `600`), крім доступу до AWS: контейнери беруть тимчасові ключі ролі інстансу через IMDSv2, і boto3 сам їх оновлює. SSM Parameter Store — якщо серверів стане більше одного. Секрети ніколи не потрапляють в образи й git.

### Бекапи і відновлення

| Що | Як | Зберігання |
|---|---|---|
| Postgres | `infra/backup/backup.sh` щоночі (cron на сервері) → `s3://birdsound-backups/postgres/<час>.dump` | 14 днів, правило lifecycle бакета |
| S3-медіа | не бекапиться (відновлюваний / тимчасовий контент) | — |
| Моделі | бакет з versioning + MLflow | постійно |

**RPO** ≤ 24 год: стільки даних можемо втратити. **RTO** ≤ 1 год: стільки часу на відновлення. Для демо цього досить.

**Команди.** `make backup` — зробити зараз. `make restore-check` — відновити останній бекап у порожній тимчасовий Postgres і показати кількість рядків у таблицях; робочу базу не чіпає. CI виконує обидві на кожен push.

**Як влаштовано:**
- `pg_dump` працює в контейнері `postgres`, бо його версія має збігатися з версією сервера; у сховище файл кладе образ api (`python -m birdsound_db.backup`).
- Дамп спершу стає файлом, його перевіряє `pg_restore --list`, і лише тоді він іде в S3. Обірваний дамп туди не потрапить.
- Серверу досить права **писати** в бакет бекапів. Видаляє старі сам S3, тож зламаний сервер не знищить копії.
- У дампі є пошти й хеші паролів: тимчасові файли читає лише власник (`umask 077`), бакет закритий.
- Видалені користувачем дані лишаються в бекапах ще до 14 днів.

**Тренування (P8-T6, 2026-12-24, Mac):** `make restore-check` — 1 с на відновлення 78 КБ (60 аналізів), кількість рядків у всіх таблицях збіглася з робочою базою. На сервері додасться час на завантаження файла і запуск контейнера.

**Відновити робочу базу** (перевірено на тимчасових базах). Стара лишається поруч, доки не переконаєшся, що все гаразд:

```bash
dc() { docker compose --env-file .env -f infra/compose/compose.yml "$@"; }
dc stop api worker beat
dc run --rm --no-deps -T api python -m birdsound_db.backup get > /tmp/db.dump   # або get <ключ>
dc exec -T postgres sh -c 'createdb -U "$POSTGRES_USER" restored &&
  pg_restore -U "$POSTGRES_USER" -d restored --no-owner --exit-on-error' < /tmp/db.dump
dc exec -T postgres sh -c 'psql -U "$POSTGRES_USER" -d postgres -v ON_ERROR_STOP=1 \
  -c "ALTER DATABASE \"$POSTGRES_DB\" RENAME TO broken" \
  -c "ALTER DATABASE restored RENAME TO \"$POSTGRES_DB\""'
rm /tmp/db.dump
make up                      # migrate доведе схему до поточної версії
curl -s localhost:8000/ready
```

## Оновлення моделі без даунтайму

1. Нова модель зареєстрована (`register.py`) і пройшла гейт ([09-testing-and-quality](09-testing-and-quality.md#регресійний-гейт-моделі)).
2. `UPDATE model_versions SET is_default` (через `register.py --default`) — нові аналізи з `model_version=None` отримують нову версію; аналізи вже в черзі зберігають свою `model_version_id`.
3. Перезапустити worker, щоб він завантажив модель наперед: `infra/deploy/deploy.sh <поточна версія>` (див. [Процес деплою](#процес-деплою)). Без цього її завантажить перша ж задача, на кілька секунд довше.
4. Worker на старті кешує **кілька** версій моделей (дефолтну + ті, що згадуються в черзі), тому аналіз, створений зі старою версією, обробляється нею ж.
5. Відкат — повернути `is_default` попередній версії; перезапуск не потрібен для нових аналізів, якщо стара версія ще в кеші worker-а.

Гарячий reload без рестарту (перечитування `model_versions` раз на хвилину) — можливе спрощення пізніше; rolling restart простіший і надійніший для старту.

## Спостережуваність

### Логи

Кожен рядок у stdout — один JSON-об'єкт; Docker зберігає їх з ротацією (`max-size: 10m`, `max-file: 5`). Формат задає `birdsound_common.logs.configure_logging`: код пише у звичайний `logging`, а structlog лише форматує, тому рядки uvicorn, Celery і SQLAlchemy мають той самий вигляд. Для термінала є `LOG_FORMAT=text`.

| Поле | Звідки |
|---|---|
| `ts`, `level`, `service`, `logger`, `event` | є завжди |
| `request_id` | з `X-Request-ID` або новий; іде з api у worker у заголовку задачі |
| `analysis_id`, `recording_id` | з адреси запиту; у worker-і — на всіх рядках задачі |
| `method`, `route`, `status`, `duration_ms` | рядок `request`, один на запит |
| `model_version`, `audio_s`, `detections`, `error_code` | рядки `analysis done` і `analysis failed` |
| `exception` | traceback у тому самому рядку |

**Як знайти, що сталося:** користувач бачить `request_id` на сторінці помилки.

```bash
docker compose -f infra/compose/compose.yml logs --no-log-prefix api worker | grep '"abc123"'
```

**Чого в логах немає:** аудіо, пошти, адреси клієнта, query-рядка. Тому власний рядок uvicorn про запит вимкнено. Успішні `/health`, `/ready`, `/metrics` не логуються: їх питають кожні кілька секунд. `recording_id` анонімного запису відкриває його сторінку, тож доступ до логів — лише для адміністратора.

На AWS — опційно CloudWatch Logs agent ([open-questions Q-09](open-questions.md)).

### Метрики (Prometheus)

| Метрика | Тип | Мітки | Сервіс |
|---|---|---|---|
| `birdsound_http_requests_total` | counter | `route`, `method`, `status` | api |
| `birdsound_http_request_duration_seconds` | histogram | `route` | api |
| `birdsound_uploads_rejected_total` | counter | `code` | api |
| `birdsound_dependency_up` | gauge | `dependency` | api (перевіряє в момент збору, як `/ready`) |
| `birdsound_analysis_total` | counter | `status` (`done`/`failed`), `error_code` | worker |
| `birdsound_analysis_duration_seconds` | histogram | `stage` (`decode`, `features`, `inference`, `postprocess`, `persist`, `total`) | worker |
| `birdsound_analysis_queue_wait_seconds` | histogram | — | worker |
| `birdsound_audio_duration_seconds` | histogram | — | worker |
| `birdsound_queue_length` | gauge | `queue` | worker (питає Redis у момент збору) |
| `birdsound_detection_max_confidence` | histogram | `species` | worker |
| `birdsound_analysis_empty_total` | counter | — | worker |
| `birdsound_last_backup_timestamp_seconds` | gauge | — | worker (раз на годину дивиться в бакет) |
| `birdsound_model_info` | gauge (=1) | `model_version`, `config_hash` | worker |

Bucket-и гістограми тривалості: `0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 60, 120, 300`.

У api і worker-а по кілька процесів, і кожен має власні лічильники. Тому в образі задано `PROMETHEUS_MULTIPROC_DIR`: процеси пишуть числа у файли, а `/metrics` (api) і порт 9808 (worker) показують суму.

### Grafana-дашборд «BirdSound Overview»

`make up-obs` → http://localhost:3000 (`admin`, пароль — `GRAFANA_ADMIN_PASSWORD`). Дашборд лежить у git: `infra/grafana/provisioning/dashboards/overview.json`. Щоб змінити панель, відредагуй її в Grafana, експортуй JSON і заміни файл: зміна, збережена лише в Grafana, зникне після перезапуску. Тест `test_dashboard.py` перевіряє, що кожна метрика з дашборда є в коді.

| Ряд | Панелі |
|---|---|
| Зараз | черга, частка невдалих аналізів, частка 5xx, кількість аналізів, активна модель |
| API | запити за статусом, p95 за маршрутом, відхилені файли за кодом |
| Аналізи | p50/p95 разом і за стадіями, очікування й довжина черги, результати, хвилин звуку за хвилину |
| Модель | знайдені види, розподіл найвищої впевненості, частка записів без птахів |

![Дашборд BirdSound Overview](images/grafana-overview.png)

- Лічильники за період можуть показати 39 замість 40: `increase()` не бачить приросту до першого збору нового ряду. Точні числа — у базі.
- CPU й пам'ять контейнерів (cAdvisor) — на AWS, разом з алертами (P8-T7).

### Алерти

Правила — `infra/grafana/provisioning/alerting/rules.yml`, канал — `contacts.yml` поруч. Перевіряє їх Grafana, щохвилини.

| Алерт | Умова | Severity |
|---|---|---|
| `ApiDown` | Prometheus не може прочитати `/metrics` api протягом 2 хв | critical |
| `WorkerDown` | те саме для worker-а | critical |
| `NotReady` | `birdsound_dependency_up` = 0 протягом 5 хв | critical |
| `ApiErrors` | понад 5 % відповідей 5xx протягом 5 хв (без службових маршрутів) | critical |
| `AnalysisFailureRate` | понад 10 % аналізів невдалі за 15 хв, якщо їх було більше 5; пошкоджені файли не рахуються | critical |
| `QueueBacklog` | у черзі понад 20 задач протягом 10 хв | warning |
| `SlowAnalysis` | p95 аналізу > 30 с протягом 15 хв | warning |
| `BackupMissing` | останньому бекапу понад 26 год; мовчить, доки не було жодного | warning |
| `DiskFull` | вільно < 20 % на EBS | warning; разом з AWS (P8-T4) |
| `ConfidenceDrift` (stretch) | PSI розподілу `max_confidence` > 0.2 за тиждень | info; [P9-T4](08-detailed-plan.md#p9-t4-моніторинг-дрейфу-впевненостей) |

**Telegram.** Без налаштування алерти видно лише в Grafana (Alerting → Alert rules). Щоб отримувати повідомлення:

1. Написати [@BotFather](https://t.me/BotFather) команду `/newbot`; він дасть токен → `TELEGRAM_BOT_TOKEN` у `.env`.
2. Написати щось своєму боту, відкрити `https://api.telegram.org/bot<токен>/getUpdates` і взяти `chat.id` → `TELEGRAM_CHAT_ID`.
3. `make up-obs`, далі Grafana → Alerting → Contact points → telegram → Test.

Примітка: інстанси `t3` працюють на CPU-кредитах — тривале навантаження вичерпує кредити (або включає платний unlimited-режим); стежити за `CPUCreditBalance` у CloudWatch.

## Runbook

Команди — з кореня репозиторію. `dc` тут означає `docker compose --env-file .env -f infra/compose/compose.yml`. Після дій перевір, що алерт у Grafana став `Normal`.

#### ApiDown

**Симптом:** сайт не відкривається.

```bash
make ps
make logs S=api
curl -i localhost:8000/health
```

- **Контейнер перезапускається, у логах `ConfigError`** → бракує змінної, її ім'я є в повідомленні. Виправити `.env`, `make up`.
- **`migrate` завершився помилкою** → api його чекає. `dc logs migrate`.
- **Контейнер працює, але не відповідає** → `dc restart api`.
- **Усе гаразд, а алерт є** → Prometheus не бачить api: http://localhost:9090/targets.

#### WorkerDown

**Симптом:** записи приймаються, але аналіз не починається. Нічого не загубиться: задачі чекають у Redis, завислі аналізи раз на хвилину підбирає beat.

```bash
make ps
make logs S=worker
dc exec redis redis-cli llen celery
```

- **`refusing to start`** → файл моделі не збігається з базою. Повернути попередню версію: `register <пакет> --default`.
- **Контейнер убито, код 137** → бракує пам'яті (`mem_limit: 3g`). Зменшити `--concurrency`.
- **Перевірка:** черга коротшає, у логах є `analysis done`.

#### NotReady

**Симптом:** сайт відкривається, але завантаження дає 503. У тексті алерту назва залежності.

```bash
curl -s localhost:8000/ready
make ps
make logs S=api
```

- **`postgres`, `redis`, `storage`** → `dc restart <сервіс>`, а якщо не допомогло — його логи. Часта причина — повний диск (`df -h`).
- **`model`** → у базі немає моделі за замовчуванням. `uv run python -m birdsound_ml.export.register ml/models/<версія> --default`.
- **Перевірка:** `/ready` повертає 200.

#### ApiErrors

**Симптом:** частина відвідувачів бачить сторінку помилки.

```bash
dc logs --no-log-prefix --since 15m api | grep '"level": "error"' | tail -5
curl -s localhost:8000/ready
git log --oneline -5
```

- **`dependency failed`** → дивись [NotReady](#notready).
- **`exception` із traceback** → помилка в коді. Якщо почалося після оновлення, повернути попередній `IMAGE_TAG` і `make up`.
- **Решту рядків того самого запиту** знайдеш за `request_id`.

#### AnalysisFailureRate

**Симптом:** люди бачать «не вдалося проаналізувати».

```bash
dc logs --no-log-prefix --since 30m worker | grep '"analysis failed"' | tail -20
curl -s localhost:8000/ready
make logs S=worker
```

- **`error_code` = `timeout`** → дивись [SlowAnalysis](#slowanalysis).
- **`model_config_mismatch`** → модель і код різних версій: повернути попередню модель.
- **`internal_error`** → traceback є в рядку з тим самим `analysis_id`.
- **Після виправлення** невдалі аналізи можна запустити знову: `POST /api/v1/recordings/{id}/analyses`.

#### QueueBacklog

**Симптом:** результату доводиться довго чекати.

```bash
dc exec redis redis-cli llen celery
make ps
docker stats --no-stream
```

- **Worker зайнятий, усе йде** → забагато записів. `dc up -d --scale worker=2 --no-recreate worker`, якщо є вільні ядра.
- **Worker простоює** → він втратив з'єднання з Redis: `dc restart worker`.
- **Багато записів з однієї адреси** → зменшити `RATE_LIMIT_UPLOADS`.

#### SlowAnalysis

**Симптом:** аналіз триває понад 30 с, норма — кілька секунд.

Спершу подивись на панель «Стадії, p95» дашборда: яка з них виросла?

```bash
docker stats --no-stream
uptime
dc logs --no-log-prefix --since 30m worker | grep '"analysis done"' | tail -20
```

- **`decode`, `features`, `inference` разом** → бракує процесора. На AWS перевір `CPUCreditBalance`.
- **`persist`** → повільне сховище або база.
- **Лише `audio_s` великі** → це довгі записи, а не проблема. Якщо так постійно, підняти поріг.

#### BackupMissing

**Симптом:** сайт працює, але в разі аварії втратимо більше ніж добу даних.

```bash
infra/backup/backup.sh
grep birdsound-backup /var/log/syslog | tail -5
df -h
```

- **Скрипт руками працює** → не спрацював cron: перевірити /etc/cron.d/birdsound-backup.
- **`put postgres/...: AccessDenied`** → роль сервера втратила право писати в бакет.
- **`service "postgres" is not running`** → дивись [NotReady](#notready).
- **Перевірка:** `make restore-check`; алерт зникне протягом години.

## Джерела

- Celery: Optimizing, worker settings — https://docs.celeryq.dev/en/stable/userguide/optimizing.html
- Docker Compose — https://docs.docker.com/compose/
- Caddy automatic HTTPS — https://caddyserver.com/docs/automatic-https
- Prometheus histograms — https://prometheus.io/docs/practices/histograms/
- AWS EC2 instance roles / IMDSv2 — https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/iam-roles-for-amazon-ec2.html
- AWS T3 CPU credits — https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/burstable-performance-instances.html
