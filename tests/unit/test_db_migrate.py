"""P0-T3: packaged Alembic migrations are discoverable without alembic.ini."""

from alembic.script import ScriptDirectory

from birdsound_db.migrate import alembic_config


def test_migrations_found_by_package_path() -> None:
    script = ScriptDirectory.from_config(alembic_config("postgresql+psycopg://u:p@h/db"))

    assert script.dir.endswith("birdsound_db/migrations")
    assert script.get_heads() == []  # first revision arrives in P6-T1


def test_percent_in_url_survives_configparser() -> None:
    url = "postgresql+psycopg://u:p%40ss@h/db"

    assert alembic_config(url).get_main_option("sqlalchemy.url") == url
