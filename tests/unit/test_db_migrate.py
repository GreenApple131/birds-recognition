"""P0-T3: packaged Alembic migrations are discoverable without alembic.ini."""

from alembic.script import ScriptDirectory
from sqlalchemy import URL, make_url

from birdsound_db.migrate import alembic_config


def test_migrations_found_by_package_path() -> None:
    script = ScriptDirectory.from_config(alembic_config(make_url("postgresql+psycopg://u:p@h/db")))

    assert script.dir.endswith("birdsound_db/migrations")
    assert script.get_heads() == []  # first revision arrives in P6-T1


def test_percent_in_password_survives_configparser() -> None:
    url = URL.create("postgresql+psycopg", username="u", password="p@ss%", host="h", database="db")

    rendered = alembic_config(url).get_main_option("sqlalchemy.url")

    assert rendered is not None
    assert make_url(rendered).password == "p@ss%"
