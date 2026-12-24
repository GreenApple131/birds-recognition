"""P8-T3: a renamed metric would leave an empty panel, and nobody would notice."""

import json
import re
from pathlib import Path
from typing import Any

import yaml
from prometheus_client import REGISTRY

import birdsound_api.metrics
import birdsound_worker.metrics

PROVISIONING = Path(__file__).resolve().parents[2] / "infra" / "grafana" / "provisioning"
DASHBOARD = PROVISIONING / "dashboards" / "overview.json"
OPS_DOC = Path(__file__).resolve().parents[2] / "docs" / "10-ops-and-deploy.md"
# computed during a scrape, so not in the registry
COMPUTED = {"birdsound_queue_length", "birdsound_dependency_up"}


REGISTERED = (birdsound_api.metrics, birdsound_worker.metrics)  # by importing them


def _panels() -> list[dict[str, Any]]:
    panels: list[dict[str, Any]] = json.loads(DASHBOARD.read_text(encoding="utf-8"))["panels"]
    return [panel for panel in panels if panel["type"] != "row"]


def _rules() -> list[dict[str, Any]]:
    text = (PROVISIONING / "alerting" / "rules.yml").read_text(encoding="utf-8")
    rules: list[dict[str, Any]] = yaml.safe_load(text)["groups"][0]["rules"]
    return rules


def test_every_metric_of_panels_and_alerts_exists() -> None:
    known = COMPUTED | {
        re.sub(r"_(total|bucket|sum|count|created)$", "", sample)
        for sample in REGISTRY._names_to_collectors
        if sample.startswith("birdsound_")
    }
    queries = [target["expr"] for panel in _panels() for target in panel["targets"]]
    queries += [rule["data"][0]["model"]["expr"] for rule in _rules()]
    used = {
        re.sub(r"_(total|bucket|sum|count)$", "", name)
        for query in queries
        for name in re.findall(r"\bbirdsound_\w+", query)
    }
    assert used
    assert used <= known


def test_every_alert_has_a_section_in_the_runbook() -> None:
    headings = re.findall(r"^#### (\w+)$", OPS_DOC.read_text(encoding="utf-8"), re.MULTILINE)
    assert [rule["title"] for rule in _rules()] == headings
    for rule in _rules():
        assert rule["annotations"]["runbook_url"].endswith(f"#{rule['title'].lower()}")


def test_panels_do_not_overlap() -> None:
    cells = [
        (x, y)
        for panel in _panels()
        for x in range(panel["gridPos"]["x"], panel["gridPos"]["x"] + panel["gridPos"]["w"])
        for y in range(panel["gridPos"]["y"], panel["gridPos"]["y"] + panel["gridPos"]["h"])
    ]
    assert len(cells) == len(set(cells))
    assert max(x for x, _ in cells) < 24
