"""Alembic environment: how migrations connect to the database.

The config (``script_location``, ``sqlalchemy.url``) is built in code by
:func:`birdsound_db.migrate.alembic_config`, not read from ``alembic.ini``.
"""

from alembic import context
from sqlalchemy import engine_from_config, pool

from birdsound_db.models import Base

config = context.config

# what `alembic revision --autogenerate` and `alembic check` compare the database with
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Emit SQL to stdout instead of executing it (``alembic upgrade --sql``)."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Connect and apply migrations in a transaction."""
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,  # one-shot process: no reason to keep connections around
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
