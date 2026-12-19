"""Database URL from settings. The engine factory joins it in P6."""

from sqlalchemy import URL

from birdsound_common.settings import PostgresSettings

DRIVER = "postgresql+psycopg"  # SQLAlchemy 2.1 maps plain postgresql:// to psycopg too: be explicit


def database_url(settings: PostgresSettings) -> URL:
    """SQLAlchemy URL; ``URL.create`` escapes special characters in user and password.

    ``repr``/``str`` of the result hide the password, so it is safe to log.
    """
    return URL.create(
        DRIVER,
        username=settings.postgres_user,
        password=settings.postgres_password.get_secret_value(),
        host=settings.postgres_host,
        port=settings.postgres_port,
        database=settings.postgres_db,
    )
