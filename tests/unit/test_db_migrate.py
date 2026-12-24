"""P0-T3, P6-T1: migrations travel inside the package; the species list matches the model's."""

from pathlib import Path

import yaml
from alembic.script import ScriptDirectory
from sqlalchemy import URL, make_url

from birdsound_db.migrate import alembic_config

SPECIES_YAML = Path(__file__).resolve().parents[2] / "ml" / "data" / "species.yaml"


def test_migrations_found_by_package_path() -> None:
    script = ScriptDirectory.from_config(alembic_config(make_url("postgresql+psycopg://u:p@h/db")))

    assert script.dir.endswith("birdsound_db/migrations")
    assert script.get_heads() == ["0004"]


def test_species_migration_copies_the_list_of_the_model() -> None:
    script = ScriptDirectory.from_config(alembic_config(make_url("postgresql+psycopg://u:p@h/db")))
    migration = script.get_revision("0002").module
    listed = yaml.safe_load(SPECIES_YAML.read_text(encoding="utf-8"))["species"]

    assert [tuple(s[k] for k in ("code", "latin", "uk", "en")) for s in listed] == list(
        migration.SPECIES
    )


def test_every_species_has_a_description() -> None:
    script = ScriptDirectory.from_config(alembic_config(make_url("postgresql+psycopg://u:p@h/db")))
    species = {row[0] for row in script.get_revision("0002").module.SPECIES}
    assert set(script.get_revision("0004").module.DESCRIPTIONS) == species


def test_percent_in_password_survives_configparser() -> None:
    url = URL.create("postgresql+psycopg", username="u", password="p@ss%", host="h", database="db")

    rendered = alembic_config(url).get_main_option("sqlalchemy.url")

    assert rendered is not None
    assert make_url(rendered).password == "p@ss%"
