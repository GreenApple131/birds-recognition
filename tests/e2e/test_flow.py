"""The whole service in containers: `make up`, a default model, then `make test-e2e`.

Upload over HTTP → task in Redis → worker → detections, followed through the event stream.
"""

import json
import os
import time
from collections.abc import Callable
from pathlib import Path

import httpx2
import pytest

pytestmark = pytest.mark.e2e

API_URL = os.environ.get("API_URL", "http://localhost:8000")
AudioFactory = Callable[..., Path]


def test_from_upload_to_result(make_audio: AudioFactory) -> None:
    path = make_audio("tone.mp3", freq=4000, seconds=60.0)
    with httpx2.Client(base_url=API_URL, timeout=30) as client:
        created = client.post("/api/v1/recordings", files={"file": path.open("rb")})
        assert created.status_code == 201, created.text
        url = f"/api/v1/analyses/{created.json()['analysis_id']}"

        started, events = time.monotonic(), []
        with client.stream("GET", url + "/events") as stream:
            for line in stream.iter_lines():
                if line.startswith("data: "):
                    events.append(json.loads(line.removeprefix("data: ")))
        assert events.pop() == {}  # "event: end" tells the client to close the stream
        assert events[-1]["status"] == "done", events
        assert time.monotonic() - started < 30
        progress = [e["progress"] for e in events]
        assert progress == sorted(progress)

        state = client.get(url).json()
    assert state["result"]["duration_s"] == pytest.approx(60, abs=0.2)
