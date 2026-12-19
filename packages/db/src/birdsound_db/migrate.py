"""Apply database migrations: ``python -m birdsound_db.migrate``.

This is the compose one-shot service ``migrate``. The Alembic config is built in code
instead of ``alembic.ini`` because the Docker image installs this package as a wheel
(no source tree): migrations ship inside the package and are found by import path.
"""

import logging
import os

from alembic import command
from alembic.config import Config

SCRIPT_LOCATION = "birdsound_db:migrations"


def alembic_config(database_url: str) -> Config:
    """Alembic config pointing at the packaged migrations and the given database."""
    cfg = Config()
    cfg.set_main_option("script_location", SCRIPT_LOCATION)
    # ConfigParser treats "%" as interpolation; URL-encoded passwords may contain it.
    cfg.set_main_option("sqlalchemy.url", database_url.replace("%", "%%"))
    return cfg


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    database_url = os.environ["DATABASE_URL"]  # P0-T4 moves this to pydantic-settings
    command.upgrade(alembic_config(database_url), "head")
    logging.getLogger(__name__).info("database is at head")


if __name__ == "__main__":
    main()
