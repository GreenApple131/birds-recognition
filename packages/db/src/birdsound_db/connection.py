"""Database URL and engine from settings, the same for api and worker."""

from sqlalchemy import URL, Engine, create_engine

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


def make_engine(settings: PostgresSettings) -> Engine:
    """Connections are opened on first use, so this works while the database is still down."""
    return create_engine(
        database_url(settings),
        # a connection that died while idle (database restart) is replaced, not handed out
        pool_pre_ping=True,
        # errors end up in the logs: without the file names and session ids of the query
        hide_parameters=True,
        connect_args={"connect_timeout": 5},
    )
