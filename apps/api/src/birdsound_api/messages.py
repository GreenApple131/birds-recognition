"""Errors in the language of the pages. The API itself answers in English (``errors.py``)."""

from birdsound_api.settings import ApiSettings

_MESSAGES = {
    "bad_request": "Не вийшло прочитати запит. Оберіть файл і спробуйте ще раз.",
    "not_found": "Такої сторінки або запису немає. Можливо, строк зберігання вже минув.",
    "analysis_in_progress": "Цей запис уже аналізується.",
    "request_in_progress": "Цей файл уже надсилається. Зачекайте кілька секунд.",
    "file_too_large": "Файл завеликий: можна до {megabytes} МБ.",
    "unsupported_media": "Це не схоже на аудіо. Підходять WAV, MP3, M4A, OGG, FLAC і WebM.",
    "duration_exceeded": "Запис задовгий: можна до {minutes} хв. Виріжте потрібний уривок.",
    "duration_too_short": "Запис закороткий: потрібно щонайменше {shortest} с.",
    "unauthorized": "Спершу увійдіть.",
    "csrf_failed": "Сторінка застаріла. Оновіть її та спробуйте ще раз.",
    "invalid_email": "Це не схоже на адресу пошти.",
    "invalid_password": "Пароль має містити щонайменше 10 символів.",
    "email_taken": "Ця адреса вже має акаунт. Увійдіть.",
    "wrong_credentials": "Неправильна пошта або пароль.",
    "unknown_species": "Оберіть вид зі списку.",
    "rate_limited": "Забагато запитів. Спробуйте ще раз через {wait}.",
    "not_ready": "Сервіс зараз недоступний. Спробуйте за хвилину.",
}
_OTHER = "Щось пішло не так. Ми вже бачимо цю помилку в журналі."

# Why an analysis failed (``Analysis.error_code``)
_ANALYSIS = {
    "decode_error": "Файл пошкоджений: його не вдалося прочитати. Спробуйте інший запис.",
    "timeout": "Аналіз тривав задовго, і ми його зупинили. Спробуйте коротший запис.",
}
_ANALYSIS_OTHER = "Не вдалося проаналізувати запис. Спробуйте завантажити його ще раз."


def error_message(code: str, settings: ApiSettings, *, retry_after_s: int = 0) -> str:
    minutes = -(-retry_after_s // 60)
    return _MESSAGES.get(code, _OTHER).format(
        megabytes=settings.max_upload_bytes // 1024**2,
        minutes=f"{settings.max_duration_s / 60:g}",
        shortest=f"{settings.min_duration_s:g}",
        wait=f"{retry_after_s} с" if retry_after_s < 60 else f"{minutes} хв",
    )


def analysis_message(code: str) -> str:
    return _ANALYSIS.get(code, _ANALYSIS_OTHER)
