"""P8-T3: a renamed metric would leave an empty panel, and nobody would notice."""

import json
import re
from pathlib import Path
from typing import Any

from prometheus_client import REGISTRY

import birdsound_api.metrics
import birdsound_worker.metrics

PROVISIONING = Path(__file__).resolve().parents[2] / "infra" / "grafana" / "provisioning"
DASHBOARD = PROVISIONING / "dashboards" / "overview.json"
QUEUE_LENGTH = "birdsound_queue_length"  # a collector of its own, registered by the worker


REGISTERED = (birdsound_api.metrics, birdsound_worker.metrics)  # by importing them


def _panels() -> list[dict[str, Any]]:
    panels: list[dict[str, Any]] = json.loads(DASHBOARD.read_text(encoding="utf-8"))["panels"]
    return [panel for panel in panels if panel["type"] != "row"]


def test_every_metric_of_the_dashboard_exists() -> None:
    known = {QUEUE_LENGTH} | {
        re.sub(r"_(total|bucket|sum|count|created)$", "", sample)
        for sample in REGISTRY._names_to_collectors
        if sample.startswith("birdsound_")
    }
    used = {
        re.sub(r"_(total|bucket|sum|count)$", "", name)
        for panel in _panels()
        for target in panel["targets"]
        for name in re.findall(r"\bbirdsound_\w+", target["expr"])
    }
    assert used
    assert used <= known


def test_panels_do_not_overlap() -> None:
    cells = [
        (x, y)
        for panel in _panels()
        for x in range(panel["gridPos"]["x"], panel["gridPos"]["x"] + panel["gridPos"]["w"])
        for y in range(panel["gridPos"]["y"], panel["gridPos"]["y"] + panel["gridPos"]["h"])
    ]
    assert len(cells) == len(set(cells))
    assert max(x for x, _ in cells) < 24
