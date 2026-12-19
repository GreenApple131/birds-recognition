"""Worker and beat configuration; fields and sources: birdsound_common.settings."""

from birdsound_common.settings import PostgresSettings, RedisSettings, S3Settings


class WorkerSettings(PostgresSettings, RedisSettings, S3Settings):
    """Model and inference settings (MODEL_VERSION, ORT_INTRA_OP_THREADS) arrive in P5-P6."""
