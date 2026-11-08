# CLAUDE.md — контекст для агента

Цей файл — передача роботи між машинами/сесіями. Читай його першим, потім [docs/README.md](docs/README.md).

## Проєкт

**BirdSound ID** — вебзастосунок для розпізнавання птахів за аудіо (аналог Merlin Sound ID), побудований з нуля: мел-спектрограми → власна CNN → transfer learning → ONNX → FastAPI + Celery сервіс. 15 видів України + `noise`. Навчальний і портфоліо-проєкт.

Повна документація — `docs/` (бачення, архітектура, ML-дизайн, API, БД, роадмапа, **69 задач у [docs/08-detailed-plan.md](docs/08-detailed-plan.md)**, ризики, 10 ADR, відкриті питання). Вихідне ТЗ, з якого створено документацію (`agent-plan-birdsound.md`), у репо не входить — усе суттєве з нього перенесено в `docs/`.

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
| Git | Гілка `main`; **окремий коміт на кожну задачу плану** (`P0-T2: ...` у заголовку); **push — лише з явного дозволу автора** |

## Конвенції коду

- Пакети: `apps/api` → `birdsound_api`, `apps/worker` → `birdsound_worker`, `packages/audio_core` → `audio_core`, `packages/db` → `birdsound_db`, `ml` → `birdsound_ml`. `apps/web` — шаблони/статика, не Python-пакет.
- Кореневий `pyproject.toml` віртуальний (`[tool.uv] package = false`) і залежить від усіх членів → `uv sync` ставить усе в один `.venv`.
- Шляхи `ml/data/x.py`, `ml/training/...` у документах = модулі `ml/src/birdsound_ml/...` (див. «Конвенція шляхів» у [docs/03-architecture.md](docs/03-architecture.md#пропонована-структура-репозиторію)). Дані — `ml/data/` (у git лише `manifests/`), звіти — `ml/reports/`, конфіги — `ml/configs/`.
- **Аудіо, датасети, кеш фіч, чекпоінти, `.onnx` — ніколи в git** (`.gitignore` це блокує).
- **Головний архітектурний принцип:** весь препроцесинг/постпроцесинг — лише в `packages/audio_core`, спільний для навчання і worker-а; параметри — `PreprocessingConfig` з `config_hash`. Не дублювати DSP-код деінде.
- Тести: `uv run pytest` (маркери `integration`, `e2e`, `ml` оголошені в кореневому `pyproject.toml`).

## Стан роботи

| Задача | Стан | Примітки |
|---|---|---|
| Документація | ✅ | 25 файлів у `docs/`, посилання/якорі перевірені скриптом |
| **P0-T1** Ініціалізація репо і uv workspace | ✅ | Скелет тек з `.gitkeep`, 5 пакетів, `tests/unit/test_workspace.py` (6 тестів зелені на Linux), `.gitignore` перевірено `git check-ignore` |
| **P0-T2** Лінтери, типи, pre-commit | ✅ | ruff 0.17 + mypy 2.4 + pre-commit 4.7 (dev-група, версії з `uv.lock`); локальні хуки `uv run`; заборона аудіо/ML-артефактів (`language: fail`); `Makefile`: `lint`/`format`/`test`/`hooks`/`pre-commit`. Після клонування — `make install` (ставить git-хуки) |
| **P0-T3** Docker-образи і compose | ⏭ **наступна** | Залежить від вибору Docker-рантайму на Mac ([Q-26](docs/open-questions.md)) |
| P0-T4 Конфігурація (pydantic-settings, `.env.example`) | ⏳ | |
| P0-T5 CI-скелет (GitHub Actions) | ⏳ | Потрібен remote на GitHub |

Перед кожною задачею: прочитати її в `docs/08-detailed-plan.md`, виконати кроки, **перевірити DoD командою/тестом**, коротко записати відповіді на «навчальний чекпоінт» у [docs/learning-log.md](docs/learning-log.md), закомітити. Нові невирішені питання — у `docs/open-questions.md` з дефолтом, без блокування.

## Налаштування на Mac (перший запуск)

```bash
# Homebrew-інструменти (make вже є з Xcode Command Line Tools)
brew install uv ffmpeg git
uv python install 3.13
git clone <repo-url> && cd birds-recognition
uv sync
make install             # uv sync + pre-commit install
make lint && make test   # очікується: 6 passed
```

Docker-рантайм — **спитати автора**: Docker Desktop, OrbStack або Colima ([Q-26](docs/open-questions.md)).

## Факти, перевірені на P0-T1/P0-T2, і підводні камені

- ML-стек під Python 3.13 (linux x86_64, CPU): torch 2.15.0, **torchaudio 2.11.1 (відстає від torch — режим підтримки)**, torchvision 0.29.2, onnxruntime 1.31.1, onnx 1.23.2, **librosa 1.0.0 (новий мажорний — перевірити дефолти перед паритет-тестом)**, timm 1.0.31 (**на macOS arm64 — ті самі версії, `torch.backends.mps.is_available() == True`, перевірено 2026-11-08**). `torchaudio.transforms.MelSpectrogram(sample_rate=32000, n_fft=2048, hop_length=320, n_mels=128, f_min=150, f_max=14000, mel_scale="slaney", norm="slaney", pad_mode="constant")` на 5 с дає `[1, 128, 501]` — як у ML-дизайні, на обох платформах.
- torch на Linux ставився з CPU-індексу `https://download.pytorch.org/whl/cpu`; на macOS arm64 колеса з PyPI вже містять MPS — окремий індекс не потрібен. Коли torch з'явиться в залежностях (фаза 2), налаштувати `[tool.uv.sources]`/`[[tool.uv.index]]` з маркерами платформи так, щоб Linux-Docker брав CPU-колеса, а Mac — PyPI.
- **MPS (GPU M2)** можна використовувати для навчання, але детермінізм і паритет-тести — лише на CPU.
- **arm64 vs amd64:** образи, зібрані на Mac, — arm64; EC2 `t3` — amd64. Продакшн-образи збирає CI (linux/amd64) або `docker buildx --platform linux/amd64`.
- 16 ГБ RAM: compose-стек + навчання — тримати профілі `ml`/`obs` вимкненими, коли не потрібні.
- Сторінка API xeno-canto (`https://xeno-canto.org/explore/api`) **блокує автоматичне читання** (бот-захист) — попросити автора вставити текст документації. Відомо: API v3 `https://xeno-canto.org/api/3/recordings`, параметр `key`, ключ обов'язковий з 10.10.2025.
- Node.js не використовується; Mermaid перевіряти рендером на GitHub.
- **mypy 2.4: `strict = true` у `[[tool.mypy.overrides]]` вмикає strict глобально** — для per-module strict прапорці розписані явно в `pyproject.toml`. Не «спрощувати» назад.
- ruff 0.17 форматує Python-блоки в Markdown — `*.md` виключено з `ruff format`.
- У shell автора pyenv виставляє `VIRTUAL_ENV=~/.pyenv/versions/3.13.11`; uv ігнорує його і бере `.venv`, але друкує попередження. Нешкідливо.
