"""Apply database migrations: ``python -m birdsound_db.migrate``.

This is the compose one-shot service ``migrate``. The Alembic config is built in code
instead of ``alembic.ini`` because the Docker image installs this package as a wheel
(no source tree): migrations ship inside the package and are found by import path.
"""

import logging

from alembic import command
from alembic.config import Config
from sqlalchemy import URL

from birdsound_common.logs import configure_logging
from birdsound_common.settings import LogSettings, PostgresSettings, load_settings
from birdsound_db.connection import database_url

SCRIPT_LOCATION = "birdsound_db:migrations"

logger = logging.getLogger(__name__)


def alembic_config(url: URL) -> Config:
    """Alembic config pointing at the packaged migrations and the given database."""
    cfg = Config()
    cfg.set_main_option("script_location", SCRIPT_LOCATION)
    rendered = url.render_as_string(hide_password=False)
    # ConfigParser treats "%" as interpolation; an escaped password may contain it.
    cfg.set_main_option("sqlalchemy.url", rendered.replace("%", "%%"))
    return cfg


def main() -> None:
    configure_logging("migrate", load_settings(LogSettings).log_format)
    url = database_url(load_settings(PostgresSettings))
    logger.info("migrating %s", url)  # URL's str() hides the password
    command.upgrade(alembic_config(url), "head")
    logger.info("database is at head")


if __name__ == "__main__":
    main()
