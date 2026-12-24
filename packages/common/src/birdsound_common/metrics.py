"""Prometheus registry for services that run in several processes.

Uvicorn and Celery fork: a counter lives in the process that increased it, and a scrape would
see whichever process happened to answer. With ``PROMETHEUS_MULTIPROC_DIR`` set (the Docker
image does it) prometheus-client keeps the values in files, and this registry adds them up.
"""

import os

from prometheus_client import REGISTRY, CollectorRegistry
from prometheus_client.multiprocess import MultiProcessCollector

# docs/10-ops-and-deploy.md; the defaults of the library end at 10 s
DURATION_BUCKETS_S = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 60, 120, 300)


def service_registry() -> CollectorRegistry:
    """What ``/metrics`` shows: make a new one for every scrape."""
    # not a setting: prometheus-client itself reads the variable, while it is being imported
    if "PROMETHEUS_MULTIPROC_DIR" not in os.environ:
        return REGISTRY
    registry = CollectorRegistry()
    MultiProcessCollector(registry)  # type: ignore[no-untyped-call]
    return registry
