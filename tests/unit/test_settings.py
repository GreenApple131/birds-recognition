"""P0-T4: configuration from the environment.

DoD: a start without a required variable fails with a message naming the variable;
.env.example covers 100 % of the Settings fields.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
from dotenv import dotenv_values
from pydantic_settings import BaseSettings
from sqlalchemy import make_url

from birdsound_api.settings import ApiSettings
from birdsound_common.settings import ConfigError, PostgresSettings, S3Settings, load_settings
from birdsound_db.connection import database_url
from birdsound_ml.settings import TrackingSettings, XenoCantoSettings
from birdsound_worker.settings import WorkerSettings

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_EXAMPLE = REPO_ROOT / ".env.example"
COMPOSE_FILE = REPO_ROOT / "infra" / "compose" / "compose.yml"

# Settings each service loads at startup (the mixins are covered through them):
# .env.example alone must be a working configuration for them.
SERVICE_SETTINGS: list[type[BaseSettings]] = [
    ApiSettings,
    WorkerSettings,
    PostgresSettings,
    TrackingSettings,
]
# Settings with a personal secret (no usable placeholder): listed in .env.example, left empty.
PERSONAL_SETTINGS: list[type[BaseSettings]] = [XenoCantoSettings]
ALL_SETTINGS = SERVICE_SETTINGS + PERSONAL_SETTINGS


def env_names(cls: type[BaseSettings]) -> set[str]:
    prefix = str(cls.model_config.get("env_prefix", ""))
    return {(prefix + name).upper() for name in cls.model_fields}


def example_vars() -> dict[str, str | None]:
    return dotenv_values(ENV_EXAMPLE)


def test_production_needs_its_own_auth_secret(env_example: Path) -> None:
    with pytest.raises(ConfigError, match="AUTH_SECRET"):
        load_settings(ApiSettings, _env_file=env_example, cookie_secure=True)
    load_settings(ApiSettings, _env_file=env_example, cookie_secure=True, auth_secret="x" * 40)
    with pytest.raises(ConfigError, match="AUTH_SECRET"):
        load_settings(ApiSettings, _env_file=env_example, auth_secret="short")


# --- .env.example <-> Settings -------------------------------------------------------


@pytest.mark.parametrize("cls", ALL_SETTINGS, ids=lambda c: c.__name__)
def test_env_example_lists_every_field(cls: type[BaseSettings]) -> None:
    assert env_names(cls) - example_vars().keys() == set()


@pytest.mark.parametrize("cls", SERVICE_SETTINGS, ids=lambda c: c.__name__)
def test_env_example_is_a_complete_config(cls: type[BaseSettings], env_example: Path) -> None:
    """`cp .env.example .env` must be enough to start: every required value is filled in."""
    load_settings(cls, _env_file=env_example)


def test_env_example_has_no_stale_variables() -> None:
    """Every variable is read by a Settings class or by compose: none is left over."""
    known = set().union(*(env_names(cls) for cls in ALL_SETTINGS))
    known |= set(re.findall(r"\$\{([A-Z0-9_]+)", COMPOSE_FILE.read_text()))

    assert example_vars().keys() - known == set()


def test_personal_secret_left_empty_in_env_example(env_example: Path) -> None:
    """A real key must never land in the committed template; empty = missing = clear error."""
    assert example_vars()["XC_API_KEY"] in ("", None)
    with pytest.raises(ConfigError, match="missing environment variables: XC_API_KEY"):
        load_settings(XenoCantoSettings, _env_file=env_example)


# --- fail fast with a useful message -----------------------------------------------------


def test_missing_variable_is_named(env_example: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    values = {k: v for k, v in example_vars().items() if v is not None}
    del values["POSTGRES_PASSWORD"]
    for name, value in values.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(ConfigError) as exc:
        load_settings(ApiSettings, _env_file=None)

    message = str(exc.value)
    assert "missing environment variables: POSTGRES_PASSWORD\n" in message
    assert ".env.example" in message


def test_empty_value_counts_as_missing(env_example: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in example_vars().items():
        monkeypatch.setenv(name, value or "")
    monkeypatch.setenv("POSTGRES_PASSWORD", "")  # `POSTGRES_PASSWORD=` in .env

    with pytest.raises(ConfigError, match="missing environment variables: POSTGRES_PASSWORD\n"):
        load_settings(PostgresSettings, _env_file=None)


def test_all_missing_variables_are_named(env_example: Path) -> None:
    with pytest.raises(ConfigError) as exc:
        load_settings(WorkerSettings, _env_file=None)

    missing = re.search(r"missing environment variables: (.*)", str(exc.value))
    assert missing is not None
    assert set(missing.group(1).split(", ")) == {
        "POSTGRES_HOST",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "POSTGRES_DB",
        "REDIS_URL",
        "S3_BUCKET_MEDIA",
        "S3_BUCKET_MODELS",
    }


def test_invalid_value_is_named_without_echoing_it(env_example: Path) -> None:
    with pytest.raises(ConfigError) as exc:
        load_settings(PostgresSettings, _env_file=env_example, postgres_port="s3cr3t-typo")

    assert "invalid value: POSTGRES_PORT" in str(exc.value)
    assert "s3cr3t-typo" not in str(exc.value)  # a mistyped value may be a secret


@pytest.mark.parametrize(
    "module", ["birdsound_db.migrate", "birdsound_worker.celery_app"], ids=["migrate", "celery"]
)
def test_service_start_fails_on_missing_config(module: str, tmp_path: Path) -> None:
    """The DoD as the container sees it: the real entry point, an empty environment, no .env."""
    env = {"PATH": os.environ["PATH"]}
    result = subprocess.run(
        [sys.executable, "-m", module],
        cwd=tmp_path,  # no .env here
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode != 0
    assert "ConfigError" in result.stderr
    missing = re.search(r"missing environment variables: (.*)", result.stderr)
    assert missing is not None
    assert "POSTGRES_HOST" in missing.group(1).split(", ")


# --- secrets and derived values ---------------------------------------------------------


def test_secrets_hidden_in_repr(env_example: Path) -> None:
    secrets = {"postgres_password": "pg-secret-value", "s3_secret_key": "s3-secret-value"}
    settings = load_settings(ApiSettings, _env_file=env_example, **secrets)

    for secret in secrets.values():
        assert secret not in repr(settings)
        assert secret not in str(settings.model_dump())


def test_s3_keys_must_come_in_pairs(env_example: Path) -> None:
    with pytest.raises(ConfigError, match="S3_ACCESS_KEY and S3_SECRET_KEY"):
        load_settings(S3Settings, _env_file=env_example, s3_secret_key=None)


def test_s3_on_aws_needs_no_endpoint_or_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """Production: AWS endpoint and instance-role credentials are boto3's defaults."""
    monkeypatch.setenv("S3_BUCKET_MEDIA", "media")
    monkeypatch.setenv("S3_BUCKET_MODELS", "models")
    for name in ("S3_ENDPOINT", "S3_PUBLIC_ENDPOINT", "S3_ACCESS_KEY", "S3_SECRET_KEY"):
        monkeypatch.delenv(name, raising=False)

    settings = load_settings(S3Settings, _env_file=None)

    assert settings.s3_endpoint is None
    assert settings.s3_access_key is None


def test_database_url_escapes_password(env_example: Path) -> None:
    password = "p@ss:w/rd%"
    settings = load_settings(PostgresSettings, _env_file=env_example, postgres_password=password)

    url = database_url(settings)

    assert make_url(url.render_as_string(hide_password=False)).password == password
    assert password not in str(url)
    assert url.drivername == "postgresql+psycopg"
