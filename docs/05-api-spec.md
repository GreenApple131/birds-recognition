# 05. Специфікація API

> **Мета документа:** зафіксувати контракти REST / SSE / WebSocket: шляхи, схеми, коди помилок, ліміти. · **Для кого:** автор як розробник api, worker і web; автори тестів. · **Пов'язані документи:** [02-functional-spec](02-functional-spec.md), [03-architecture](03-architecture.md), [06-data-model](06-data-model.md), [ADR-0009](adr/0009-auth-anonymous-mvp.md)

## Загальні правила

| Аспект | Правило |
|---|---|
| Базовий шлях | `/api/v1`; службові — `/health`, `/ready`, `/metrics` без префікса |
| Формат | JSON (`application/json`), час — ISO 8601 UTC, тривалості — секунди `float` |
| Ідентифікатори | UUIDv4 (рядок); види — `code` (`parus_major`) |
| Автентифікація | MVP: немає — доступ до ресурсу за знанням UUID («capability URL»). v1: JWT в httpOnly cookie `access_token`; ресурси з `user_id` доступні лише власнику (чужий → `404`, не `403`, щоб не розкривати існування) |
| Помилки | RFC 9457 `application/problem+json` (див. нижче) |
| Версіонування | Ламаючі зміни → `/api/v2`; додавання полів — не ламаюча зміна, клієнти ігнорують невідомі поля |
| HTML vs JSON | Ті самі обробники віддають HTML-фрагмент, якщо запит має заголовок `HX-Request: true` (HTMX), інакше JSON |
| Кореляція | Заголовок `X-Request-ID` приймається або генерується; повертається у відповіді і пишеться в логи |
| Rate limit | Анонімно: 20 `POST /recordings` на годину з IP; 120 запитів/хв на інші ендпоінти. Перевищення → `429` + `Retry-After` |

### Формат помилки

```json
{
  "type": "https://birdsound.example/errors/duration_exceeded",
  "title": "Recording is too long",
  "status": 422,
  "detail": "Duration 734.2 s exceeds the limit of 600 s.",
  "code": "duration_exceeded",
  "instance": "/api/v1/recordings",
  "request_id": "3f1c..."
}
```

### Каталог кодів помилок

| HTTP | `code` | Коли |
|---|---|---|
| 400 | `bad_request` | Некоректний multipart, відсутнє поле `file` |
| 401 | `unauthorized` | Ендпоінт потребує логіну |
| 401 | `wrong_credentials` | Неправильна пошта або пароль (одна відповідь на обидва випадки) |
| 403 | `csrf_failed` | Немає або неправильний `X-CSRF-Token`; для входу й реєстрації — запит з іншого сайту |
| 404 | `not_found` | Ресурс не існує або належить іншому користувачу |
| 409 | `analysis_in_progress` | Новий аналіз для запису, у якого є аналіз у `uploaded/queued/processing` з тією самою `model_version` |
| 409 | `idempotency_conflict` | Той самий `Idempotency-Key` з іншим тілом запиту |
| 409 | `request_in_progress` | Перший запит із цим `Idempotency-Key` ще виконується; повторити через `Retry-After` |
| 409 | `email_taken` | Реєстрація з поштою, яка вже має акаунт |
| 413 | `file_too_large` | > `MAX_UPLOAD_BYTES` (50 МБ) |
| 415 | `unsupported_media` | ffprobe не розпізнав аудіо або кодек не в білому списку |
| 422 | `validation_error` | Помилка Pydantic-валідації (поле `errors[]`) |
| 422 | `duration_exceeded` / `duration_too_short` | Тривалість > 600 с або < 1 с |
| 422 | `invalid_email` / `invalid_password` | Реєстрація: не адреса; пароль коротший за 10 або довший за 200 символів |
| 422 | `unknown_model_version` | `model_version` не існує або неактивна |
| 429 | `rate_limited` | Перевищено ліміт |
| 500 | `internal_error` | Помилка в коді; подробиці лише в логах, за `request_id` |
| 503 | `not_ready` | Сховище/БД/Redis недоступні або немає дефолтної моделі |

Помилки **аналізу** (асинхронні) не є HTTP-помилками: аналіз переходить у `failed` з полем `error.code` ∈ `decode_error`, `timeout`, `model_config_mismatch`, `internal_error`.

### Ідемпотентність

`POST /recordings` і `POST /recordings/{id}/analyses` приймають заголовок `Idempotency-Key` (UUID, генерує клієнт). Сервер зберігає `key → (hash тіла, статус, тіло відповіді)` у Redis на 24 год. Повтор з тим самим ключем і тілом → та сама відповідь (той самий `recording_id`); з іншим тілом → `409 idempotency_conflict`. Для multipart «тіло» = SHA-256 файлу + поля форми. Помилки не зберігаються: після них ключ знову вільний. Ключ не прив'язаний до cookie сесії: якщо загубилася перша відповідь, то загубилася й cookie, і повтор приходить «від іншого відвідувача».

### Пагінація

Курсорна: `?limit=20&cursor=<opaque>` → `{"items": [...], "next_cursor": "..." | null}`. Курсор — base64 від `(created_at, id)`; `limit` ≤ 100.

---

## Ендпоінти

| Метод і шлях | Рівень | Опис |
|---|---|---|
| `POST /api/v1/recordings` | MVP | Завантаження аудіо |
| `GET /api/v1/recordings/{recording_id}` | MVP | Метадані запису |
| `GET /api/v1/recordings/{recording_id}/audio` | v1 | `307` на presigned URL MP3-копії; `404`, поки її немає. Оригінал не віддається: у файлах із телефона бувають координати |
| `DELETE /api/v1/recordings/{recording_id}` | v1 | Видалення (лише власник) |
| `POST /api/v1/recordings/{recording_id}/analyses` | MVP | Запуск аналізу |
| `GET /api/v1/analyses/{analysis_id}` | MVP | Статус + результат |
| `GET /api/v1/analyses/{analysis_id}/events` | MVP | SSE-події статусу |
| `GET /api/v1/analyses/{analysis_id}/spectrogram` | v1 | `307` на presigned URL PNG |
| `POST /api/v1/analyses/{analysis_id}/feedback` | v1 | Фідбек на детекцію |
| `GET /api/v1/species` | MVP | Список видів, які знає модель |
| `GET /api/v1/species/{code}` | v1 | Деталі виду |
| `POST /api/v1/auth/register`, `POST /api/v1/auth/login`, `POST /api/v1/auth/logout` | v1 | Акаунти ([ADR-0009](adr/0009-auth-anonymous-mvp.md)) |
| `GET /api/v1/me` | v1 | Хто увійшов і його `csrf_token` |
| `GET /api/v1/me/analyses` | v1 | Історія користувача |
| `GET /api/v1/models` | stretch | Активні версії моделей (F12) |
| `WS /api/v1/live` | stretch | Live-розпізнавання |
| `GET /health`, `GET /ready`, `GET /metrics` | MVP | Службові |

### `POST /api/v1/recordings`

`multipart/form-data`:

| Поле | Тип | Обов'язкове | Опис |
|---|---|---|---|
| `file` | binary | так | Аудіо; MIME з заголовка ігнорується, формат визначає ffprobe |
| `auto_analyze` | bool | ні (default `true`) | Одразу створити аналіз дефолтною моделлю |
| `consent_training` | bool | ні (default `false`) | v1: згода на використання запису для навчання |

Обробка: потокове читання з обривом на 50 МБ → temp-файл → SHA-256 → `ffprobe` (контейнер, кодек ∈ {pcm, mp3, aac, vorbis, opus, flac}, тривалість 1–600 с) → `S3 PutObject` → `INSERT`.

`201 Created`, `Location: /api/v1/recordings/{id}`:

```python
class RecordingOut(BaseModel):
    id: UUID
    original_filename: str
    content_type: str          # визначений ffprobe, напр. "audio/mpeg"
    size_bytes: int
    duration_s: float
    sample_rate: int           # вихідна частота
    channels: int
    sha256: str
    created_at: datetime
    analysis_id: UUID | None   # якщо auto_analyze=true (лише у відповіді на POST)
```

Помилки: `400`, `413`, `415`, `422 duration_*`, `429`, `503`.

### `POST /api/v1/recordings/{recording_id}/analyses`

```python
class AnalysisCreate(BaseModel):
    model_version: str | None = None   # None -> модель з is_default=true
```

`202 Accepted`, `Location: /api/v1/analyses/{id}` → `AnalysisOut` зі статусом `queued` (або `uploaded`, якщо enqueue ще не підтверджено). Помилки: `404`, `409 analysis_in_progress`, `422 unknown_model_version`.

### `GET /api/v1/analyses/{analysis_id}`

`200 OK`:

```python
class AnalysisStatus(StrEnum):
    uploaded = "uploaded"; queued = "queued"; processing = "processing"
    done = "done"; failed = "failed"

class DetectionOut(BaseModel):
    id: int
    start_s: float
    end_s: float
    confidence: float          # 0..1, згладжена ймовірність, max по інтервалу

class SpeciesResultOut(BaseModel):
    code: str                  # "parus_major"
    name_uk: str
    name_en: str
    latin_name: str
    max_confidence: float
    confidence_level: Literal["high", "medium", "low"]   # ≥ 0.8, ≥ 0.5, нижче
    total_duration_s: float
    detections: list[DetectionOut]   # відсортовані за start_s

class AnalysisResultOut(BaseModel):
    duration_s: float
    window_s: float
    hop_s: float
    species: list[SpeciesResultOut]  # відсортовані за max_confidence desc; [] якщо птахів немає

class AnalysisErrorOut(BaseModel):
    code: Literal["decode_error", "timeout", "model_config_mismatch", "internal_error"]
    message: str

class AnalysisOut(BaseModel):
    id: UUID
    recording_id: UUID
    status: AnalysisStatus
    progress: float | None     # 0..1 під час processing
    model_version: str         # "cnn-0.1.0"
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    error: AnalysisErrorOut | None
    result: AnalysisResultOut | None   # лише при status=done
    spectrogram: SpectrogramOut | None # url (шлях до /spectrogram) і px_per_second
```

Приклад (`done`):

```json
{
  "id": "6f0e...", "recording_id": "a1b2...", "status": "done", "progress": 1.0,
  "model_version": "cnn-0.1.0",
  "created_at": "2026-05-12T06:31:02Z", "started_at": "2026-05-12T06:31:03Z", "finished_at": "2026-05-12T06:31:06Z",
  "error": null,
  "result": {
    "duration_s": 62.4, "window_s": 5.0, "hop_s": 2.5,
    "species": [
      {"code": "fringilla_coelebs", "name_uk": "Зяблик", "name_en": "Common Chaffinch", "latin_name": "Fringilla coelebs",
       "max_confidence": 0.93, "confidence_level": "high", "total_duration_s": 22.5,
       "detections": [{"id": 101, "start_s": 2.5, "end_s": 15.0, "confidence": 0.93},
                      {"id": 102, "start_s": 40.0, "end_s": 50.0, "confidence": 0.81}]}
    ]
  },
  "spectrogram": {"url": "/api/v1/analyses/6f0e.../spectrogram", "px_per_second": 50.0}
}
```

### `GET /api/v1/analyses/{analysis_id}/events` (SSE)

`text/event-stream`. Одразу після підключення сервер шле **поточний стан** (щоб не втратити подію, що сталася до підписки), далі — події з Redis pub/sub каналу `analysis:{id}`. Heartbeat-коментар `: ping` кожні 15 с; на кожній паузі сервер ще раз звіряється з БД, бо pub/sub нічого не зберігає і подія могла загубитися. Після `done`/`failed` сервер закриває потік.

```
event: status
data: {"analysis_id": "6f0e...", "status": "processing", "progress": 0.4}

event: status
data: {"analysis_id": "6f0e...", "status": "done", "progress": 1.0}

event: end
data: {}
```

`end` — останнє повідомлення: клієнт має закрити з'єднання, інакше `EventSource` вважатиме його обірваним і підключатиметься знову.

Fallback для клієнтів без SSE — поллінг `GET /analyses/{id}` кожні 2 с. Вибір SSE замість WebSocket: потік односпрямований, SSE працює поверх звичайного HTTP, має автоперепідключення в браузері й готове HTMX-розширення.

### `GET /api/v1/analyses/{analysis_id}/spectrogram`

`307 Temporary Redirect` на presigned URL `analyses/{id}/spectrogram.png` (TTL 15 хв). `404`, якщо аналіз не `done`. PNG: лог-мел (той самий `PreprocessingConfig`, що й у моделі), висота 256 px, ширина ≤ 4000 px; у метаданих відповіді API — масштаб `px_per_second` для накладання регіонів.

### `POST /api/v1/analyses/{analysis_id}/feedback`

```python
class FeedbackVerdict(StrEnum):
    correct = "correct"; incorrect = "incorrect"; other_species = "other_species"

class FeedbackCreate(BaseModel):
    detection_id: int | None = None      # None -> фідбек на весь аналіз ("птаха пропущено")
    verdict: FeedbackVerdict
    species_code: str | None = None      # обов'язкове при other_species; "unknown" дозволено
    comment: str | None = Field(None, max_length=500)
```

`201 Created` → `FeedbackOut` (`id`, поля запиту, `created_at`). Upsert за `(analysis_id, detection_id, user_id|anon_session)`. Помилки: `404`, `422` `unknown_detection` (не з цього аналізу), `unknown_species` (невідомий код або код без вердикту `other_species`). `Idempotency-Key` не потрібен: повтор просто замінює попередній вердикт.

### `GET /api/v1/species` і `GET /api/v1/species/{code}`

```python
class SpeciesOut(BaseModel):
    code: str
    latin_name: str
    name_uk: str
    name_en: str

class SpeciesDetailOut(SpeciesOut):
    description_uk: str | None
    description_source: str | None       # URL + ліцензія, якщо текст запозичено
    example: ExampleRecordingOut | None

class ExampleRecordingOut(BaseModel):
    source_url: str                      # https://xeno-canto.org/123456
    audio_url: str                       # presigned або пряме посилання xeno-canto
    recordist: str
    license_name: str                    # "CC BY-NC-SA 4.0"
    license_url: str
```

`GET /species` — без пагінації (≤ 20 записів), `Cache-Control: max-age=3600`.

### `POST /api/v1/auth/register`, `/login`, `/logout`

Поля форми (`application/x-www-form-urlencoded`): `email`, `password`. Відповідь — `AccountOut` (`id`, `email`, `csrf_token`) і cookie `access_token` (JWT HS256 на 30 днів, `HttpOnly`, `SameSite=Lax`). Анонімні записи цього браузера переходять в акаунт і більше не мають строку. `logout` → `204`, видаляє обидві cookie.

- **CSRF:** кожен запит, який щось змінює, від користувача, що увійшов, має нести заголовок `X-CSRF-Token`. Токен — у відповіді входу, в `GET /me` і в HTML-сторінках.
- **Ліміт входу за 15 хв:** 30 спроб з адреси, 10 — з адреси на одну пошту, 200 — на одну пошту звідусіль. Низький ліміт прив'язано до пари «пошта + адреса», інакше будь-хто міг би заблокувати вхід власнику. Реєстрація — 10 на годину з адреси.

### `DELETE /api/v1/recordings/{recording_id}`

`204`. Дозволено власнику: користувачу або, для анонімного запису, браузеру з тією самою `anon_session`. Для решти — `404`. Запис зникає одразу, файли прибирає `purge_expired`.

### `GET /api/v1/me/analyses` (v1)

Курсорна пагінація; елемент:

```python
class AnalysisListItem(BaseModel):
    id: UUID
    recording_id: UUID
    original_filename: str
    duration_s: float
    status: AnalysisStatus
    top_species: list[str]     # до 3 code за max_confidence
    created_at: datetime
```

### `WS /api/v1/live` (stretch)

| Напрям | Повідомлення |
|---|---|
| server → client (на connect) | `{"type": "ready", "sample_rate": 32000, "chunk_ms": 1000, "window_s": 5.0}` |
| client → server | binary frame: PCM `float32` little-endian, моно, 32 кГц, 1 с (128 000 байт) |
| server → client | `{"type": "detections", "t_end_s": 17.0, "species": [{"code": "...", "confidence": 0.87}]}` |
| server → client | `{"type": "error", "code": "bad_frame"}` і закриття `1003` |

Ліміти: сесія ≤ 5 хв, ≤ 2 одночасні сесії з IP.

### Службові ендпоінти

| Шлях | Відповідь |
|---|---|
| `GET /health` | `200 {"status": "ok"}` — процес живий (liveness), без перевірки залежностей |
| `GET /ready` | `200`, якщо доступні Postgres, Redis, S3 і в БД є дефолтна модель; інакше `503` з переліком непрацюючих залежностей (readiness) |
| `GET /metrics` | Prometheus text format; закритий від публічного доступу на рівні Caddy |

Worker експортує метрики на окремому порту (`:9808`) і має власну readiness-перевірку: модель завантажена, `config_hash` збігся.

## Джерела

- RFC 9457 Problem Details — https://www.rfc-editor.org/rfc/rfc9457
- FastAPI: Request Files, Custom Responses — https://fastapi.tiangolo.com/tutorial/request-files/
- Server-Sent Events (WHATWG HTML) — https://html.spec.whatwg.org/multipage/server-sent-events.html
- IETF draft *The Idempotency-Key HTTP Header Field* — https://datatracker.ietf.org/doc/draft-ietf-httpapi-idempotency-key-header/
