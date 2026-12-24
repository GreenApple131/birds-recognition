"""Typed configuration from environment variables (12-factor, docs/10-ops-and-deploy.md).

Each service builds its ``Settings`` from the mixins below, e.g.
``class ApiSettings(PostgresSettings, RedisSettings, S3Settings)``, and loads it once at
startup with :func:`load_settings`: a missing or invalid variable stops the process with
a message that names the variable.

Where values come from, highest priority first:

1. the process environment: compose ``environment:``, CI, an AWS-rendered ``.env``;
2. ``.env`` in the current directory: local runs from the repository root
   (``cp .env.example .env``). Docker images contain no ``.env``.

Every field must be listed in ``.env.example`` (``tests/unit/test_settings.py`` checks it).
Secrets are ``SecretStr``: they never show up in ``repr``, logs or tracebacks.
"""

from typing import Any, Self

from pydantic import HttpUrl, RedisDsn, SecretStr, ValidationError, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from birdsound_common.logs import LogFormat

ENV_FILE = ".env"


class ConfigError(Exception):
    """Configuration is missing or invalid; the message lists the environment variables."""


class ServiceSettings(BaseSettings):
    """Base for every settings class: shared source rules, read-only after loading."""

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        # .env holds variables of all services (and of compose): ignore the foreign ones
        extra="ignore",
        # `POSTGRES_PASSWORD=` (forgotten value) counts as missing, like ${VAR:?} in compose
        env_ignore_empty=True,
        frozen=True,
    )


class LogSettings(ServiceSettings):
    """``text`` is easier to read in a terminal; whatever collects the logs needs ``json``."""

    log_format: LogFormat = "json"


class PostgresSettings(ServiceSettings):
    """Postgres connection. The same USER/PASSWORD/DB variables configure the postgres
    container itself, so the password lives in exactly one place."""

    postgres_host: str
    postgres_port: int = 5432
    postgres_user: str
    postgres_password: SecretStr
    postgres_db: str


class RedisSettings(ServiceSettings):
    """Celery broker. The local Redis has no password; a URL with one would leak in repr."""

    redis_url: RedisDsn


class S3Settings(ServiceSettings):
    """Object storage: RustFS locally (ADR-0011), AWS S3 in production.

    On AWS the endpoint and the keys stay unset: boto3 then talks to AWS itself and takes
    temporary credentials from the EC2 instance role (no static keys on the instance).
    """

    s3_endpoint: HttpUrl | None = None
    # what the browser uses in presigned URLs (the container network name is not reachable)
    s3_public_endpoint: HttpUrl | None = None
    s3_region: str = "us-east-1"
    s3_access_key: str | None = None
    s3_secret_key: SecretStr | None = None
    # no defaults: bucket names are global on AWS, production ones will differ
    s3_bucket_media: str
    s3_bucket_models: str

    @model_validator(mode="after")
    def _keys_come_in_pairs(self) -> Self:
        if (self.s3_access_key is None) != (self.s3_secret_key is None):
            raise ValueError("set both S3_ACCESS_KEY and S3_SECRET_KEY, or neither")
        return self


def load_settings[T: BaseSettings](cls: type[T], **kwargs: Any) -> T:
    """Instantiate ``cls``; turn pydantic's error into one naming the environment variables.

    ``kwargs`` go to the constructor, e.g. ``_env_file=None`` in tests to ignore ``.env``.
    """
    try:
        return cls(**kwargs)
    except ValidationError as e:
        raise ConfigError(_describe(cls, e)) from None


def _describe(cls: type[BaseSettings], error: ValidationError) -> str:
    prefix = str(cls.model_config.get("env_prefix", ""))
    missing: list[str] = []
    invalid: list[str] = []
    for err in error.errors(include_url=False, include_input=False):
        # loc is (field_name, ...) for a field, () for a model-level validator
        name = (prefix + str(err["loc"][0])).upper() if err["loc"] else "(settings)"
        if err["type"] == "missing":
            missing.append(name)
        else:
            invalid.append(f"{name}: {err['msg']}")

    lines = [f"invalid configuration for {cls.__name__}"]
    if missing:
        lines.append("missing environment variables: " + ", ".join(missing))
    lines.extend(f"invalid value: {item}" for item in invalid)
    lines.append(f"set them in the environment or in {ENV_FILE} (template: .env.example)")
    return "\n".join(lines)
