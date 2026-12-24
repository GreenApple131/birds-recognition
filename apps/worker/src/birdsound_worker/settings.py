"""Worker and beat configuration; fields and sources: birdsound_common.settings."""

from pathlib import Path

from pydantic import PositiveFloat, PositiveInt

from birdsound_common.settings import LogSettings, PostgresSettings, RedisSettings, S3Settings


class WorkerSettings(PostgresSettings, RedisSettings, S3Settings, LogSettings):
    # the api checks the length by the file header; here it is checked on decoded samples
    max_duration_s: PositiveFloat = 600.0
    # the default of ONNX Runtime is all cores: two analyses at once would fight for them
    ort_intra_op_threads: PositiveInt = 1
    model_cache_dir: Path = Path("/tmp/birdsound-models")
    worker_metrics_port: PositiveInt = 9808
    # where to look for the age of the last backup; without it nobody looks
    s3_bucket_backups: str | None = None
