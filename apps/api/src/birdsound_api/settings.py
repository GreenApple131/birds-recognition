"""API configuration; fields and sources: birdsound_common.settings."""

from birdsound_common.settings import PostgresSettings, RedisSettings, S3Settings


class ApiSettings(PostgresSettings, RedisSettings, S3Settings):
    """Upload limits (MAX_UPLOAD_BYTES, ...) arrive with the upload endpoint in P6."""
