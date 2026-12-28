"""Load on the running stack (P8-T2): `make load-test ARGS="UploadAndWait -u 5 -t 3m"`.

Three kinds of visitors, one per run:

- ``UploadAndWait``: sends a one-minute recording, follows the event stream to the end, repeats;
- ``Burst``: the same, but once: ``-u 30 -r 3`` is thirty recordings in ten seconds;
- ``ReadHeavy``: only reads pages and results.

Besides HTTP requests the table has three lines measured by the service itself: ``queue``
(created → started), ``processing`` (started → done, the target S4) and ``total``.

The stack must allow more uploads than usual: RATE_LIMIT_UPLOADS=100000 RATE_LIMIT_REQUESTS=100000.
"""

import json
import os
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

from locust import HttpUser, between, constant, events, task


def _one_minute() -> bytes:
    """``LOAD_AUDIO``, or a minute of noise: every window goes through the model either way."""
    if given := os.environ.get("LOAD_AUDIO"):
        return Path(given).read_bytes()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "noise.mp3"
        source = "anoisesrc=color=pink:duration=60:sample_rate=44100:amplitude=0.3"
        command = ["ffmpeg", "-v", "error", "-nostdin", "-f", "lavfi", "-i", source, str(path)]
        subprocess.run(command, check=True)
        return path.read_bytes()


AUDIO = _one_minute()


class UploadAndWait(HttpUser):
    wait_time = between(0, 1)

    @task
    def analyse(self) -> None:
        files = {"file": ("load.mp3", AUDIO, "audio/mpeg")}
        created = self.client.post("/api/v1/recordings", files=files)
        if not created.ok:
            return  # already counted as a failure
        url = f"/api/v1/analyses/{created.json()['analysis_id']}"
        name = "/api/v1/analyses/[id]"
        # catch_response: without it locust refuses ``with``, and the visitor would not wait
        with self.client.get(
            f"{url}/events", name=f"{name}/events", stream=True, catch_response=True
        ) as stream:
            for _ in stream.iter_lines():
                pass  # the server closes the stream after the last status
        _report(self.client.get(url, name=name).json())


class Burst(UploadAndWait):
    wait_time = constant(24 * 3600)


class ReadHeavy(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(3)
    def species(self) -> None:
        self.client.get("/api/v1/species")

    @task(2)
    def species_page(self) -> None:
        self.client.get("/species")

    @task(1)
    def home(self) -> None:
        self.client.get("/")


def _report(analysis: dict[str, Any]) -> None:
    created, started, finished = (
        datetime.fromisoformat(analysis[key]) if analysis.get(key) else None
        for key in ("created_at", "started_at", "finished_at")
    )
    if analysis["status"] != "done" or created is None or started is None or finished is None:
        problem = RuntimeError(json.dumps({k: analysis.get(k) for k in ("status", "error")}))
        _fire("total", 0.0, problem)
        return
    _fire("queue", (started - created).total_seconds())
    _fire("processing", (finished - started).total_seconds())
    _fire("total", (finished - created).total_seconds())


def _fire(name: str, seconds: float, problem: Exception | None = None) -> None:
    events.request.fire(
        request_type="ANALYSIS",
        name=name,
        response_time=seconds * 1000,
        response_length=0,
        exception=problem,
        context={},
    )
