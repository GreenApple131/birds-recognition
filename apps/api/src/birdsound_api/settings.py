"""API configuration; fields and sources: birdsound_common.settings."""

from pathlib import Path
from typing import Self

from pydantic import Field, PositiveFloat, PositiveInt, SecretStr, model_validator

from birdsound_common.settings import LogSettings, PostgresSettings, RedisSettings, S3Settings

# public, so good for a developer machine only
DEV_AUTH_SECRET = "development-only-secret-do-not-deploy"


class ApiSettings(PostgresSettings, RedisSettings, S3Settings, LogSettings):
    """Limits are product decisions (docs/02-functional-spec.md), hence the defaults here."""

    max_upload_bytes: PositiveInt = 50 * 1024 * 1024
    max_duration_s: PositiveFloat = 600.0
    min_duration_s: PositiveFloat = 1.0
    # per client address
    rate_limit_uploads: PositiveInt = 20  # an hour
    rate_limit_requests: PositiveInt = 120  # a minute
    # anonymous recordings are deleted after this many days
    anon_retention_days: PositiveInt = 30
    # send the session cookie over HTTPS only; plain http://localhost needs false
    cookie_secure: bool = True
    # signs login cookies: whoever knows it can log in as anybody
    auth_secret: SecretStr = Field(default=SecretStr(DEV_AUTH_SECRET), min_length=32)
    # who may tell the address of the visitor (X-Forwarded-For): addresses, or "*" when only the
    # proxy can reach the api. A visitor who can do it has a new upload limit for every request
    trusted_proxies: str = "127.0.0.1"
    # templates and static files; relative to the repository root on a developer machine
    web_dir: Path = Path("apps/web")

    @model_validator(mode="after")
    def _own_secret_in_production(self) -> Self:
        if self.cookie_secure and self.auth_secret.get_secret_value() == DEV_AUTH_SECRET:
            raise ValueError("AUTH_SECRET: set a random value (or COOKIE_SECURE=false locally)")
        return self
