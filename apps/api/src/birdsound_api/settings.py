"""API configuration; fields and sources: birdsound_common.settings."""

from pathlib import Path

from pydantic import PositiveFloat, PositiveInt

from birdsound_common.settings import PostgresSettings, RedisSettings, S3Settings


class ApiSettings(PostgresSettings, RedisSettings, S3Settings):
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
    # templates and static files; relative to the repository root on a developer machine
    web_dir: Path = Path("apps/web")
