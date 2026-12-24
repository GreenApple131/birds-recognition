"""Metrics of the worker (docs/10-ops-and-deploy.md), served by its parent process."""

import logging
from collections.abc import Iterator

from prometheus_client import Counter, Gauge, Histogram, start_http_server
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector
from redis import Redis
from redis.exceptions import RedisError

from birdsound_common.metrics import DURATION_BUCKETS_S, service_registry

QUEUE = "celery"  # the default queue: a list in Redis with this name

ANALYSES = Counter("birdsound_analysis_total", "Finished analyses", ["status", "error_code"])
STAGE_DURATION = Histogram(
    "birdsound_analysis_duration_seconds",
    "Duration of an analysis by stage",
    ["stage"],
    buckets=DURATION_BUCKETS_S,
)
QUEUE_WAIT = Histogram(
    "birdsound_analysis_queue_wait_seconds",
    "From the queue to the start",
    buckets=DURATION_BUCKETS_S,
)
AUDIO_DURATION = Histogram(
    "birdsound_audio_duration_seconds",
    "Length of the analysed recordings",
    buckets=(1, 5, 10, 20, 30, 60, 120, 300, 600),
)
MAX_CONFIDENCE = Histogram(
    "birdsound_detection_max_confidence",
    "Best confidence of every species found in a recording",
    ["species"],
    buckets=[i / 10 for i in range(1, 11)],
)
EMPTY = Counter("birdsound_analysis_empty_total", "Analyses without a single bird")
MODEL_INFO = Gauge(
    "birdsound_model_info",
    "Loaded default model",
    ["model_version", "config_hash"],
    multiprocess_mode="max",
)

LAST_BACKUP = Gauge(
    "birdsound_last_backup_timestamp_seconds",
    "When the newest database backup was written",
    multiprocess_mode="max",
)

logger = logging.getLogger(__name__)


class QueueLength(Collector):
    """Asked at the moment of the scrape, so there is nobody who could forget to update it."""

    def __init__(self, redis: "Redis") -> None:
        self._redis = redis

    def collect(self) -> Iterator[GaugeMetricFamily]:
        gauge = GaugeMetricFamily(
            "birdsound_queue_length", "Tasks waiting for a worker", labels=["queue"]
        )
        try:
            gauge.add_metric([QUEUE], float(self._redis.llen(QUEUE)))
        except RedisError as error:  # the other metrics matter most just then
            logger.warning("queue length unknown: %s", error)
        yield gauge


def serve_metrics(port: int, redis: "Redis") -> None:
    registry = service_registry()
    registry.register(QueueLength(redis))
    start_http_server(port, registry=registry)
