"""P8-T3: one JSON object per line, and one request id from the api to the worker."""

import io
import json
import logging
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import structlog
from fastapi.testclient import TestClient

from birdsound_api.main import create_app
from birdsound_api.settings import ApiSettings
from birdsound_common.logs import LogFormat, configure_logging
from birdsound_common.settings import load_settings
from birdsound_worker.tasks import analyze_recording

Lines = Callable[[], list[dict[str, Any]]]


def _configure(log_format: LogFormat) -> io.StringIO:
    """Into a buffer: pytest swaps stdout between the fixture and the test."""
    configure_logging("test", log_format)
    (handler,) = logging.getLogger().handlers
    assert isinstance(handler, logging.StreamHandler)
    output = io.StringIO()
    handler.setStream(output)
    return output


@pytest.fixture
def lines() -> Iterator[Lines]:
    """What the service has written so far. The logging of pytest comes back afterwards."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    output = _configure("json")
    yield lambda: [json.loads(line) for line in output.getvalue().splitlines()]
    root.handlers[:] = handlers
    root.setLevel(level)
    structlog.contextvars.clear_contextvars()


@pytest.fixture
def client(env_example: Path) -> TestClient:
    settings = load_settings(ApiSettings, _env_file=env_example)
    return TestClient(create_app(settings), raise_server_exceptions=False)


def test_a_line_of_plain_logging_becomes_an_object(lines: Lines) -> None:
    with structlog.contextvars.bound_contextvars(request_id="r1"):
        logging.getLogger("some.module").info("saved %d rows", 3, extra={"duration_ms": 12})
    (line,) = lines()
    assert line.pop("ts").endswith("Z")
    assert line == {
        "service": "test",
        "level": "info",
        "logger": "some.module",
        "event": "saved 3 rows",
        "duration_ms": 12,
        "request_id": "r1",
    }


def test_a_traceback_stays_in_its_line(lines: Lines) -> None:
    try:
        raise ValueError("Ґанок\nз двох рядків")
    except ValueError:
        logging.getLogger("x").exception("failed")
    (line,) = lines()
    assert "ValueError: Ґанок\nз двох рядків" in line["exception"]


def test_uvicorn_writes_through_the_same_handler(lines: Lines) -> None:
    server = logging.getLogger("uvicorn.error")
    server.info("Started", extra={"color_message": "\x1b[36mStarted"})
    (line,) = lines()
    assert (line["event"], "color_message" in line) == ("Started", False)


@pytest.mark.usefixtures("lines")
def test_uvicorn_does_not_log_addresses_of_clients() -> None:
    """It writes its line about a request only if somebody listens."""
    logging.getLogger().handlers.clear()  # pytest adds its own before every test
    _configure("json")
    assert not logging.getLogger("uvicorn.access").hasHandlers()


@pytest.mark.usefixtures("lines")
def test_text_for_people() -> None:
    root = logging.getLogger()
    root.handlers.clear()
    output = _configure("text")
    logging.getLogger("x").warning("careful")
    assert "careful" in output.getvalue()
    assert not output.getvalue().startswith("{")


def test_a_request_is_one_line_without_private_details(lines: Lines, client: TestClient) -> None:
    client.get("/api/v1/nothing?email=someone@example.com", headers={"X-Request-ID": "abc-1"})
    (line,) = [one for one in lines() if one["event"] == "request"]
    assert (line["method"], line["route"], line["status"]) == ("GET", "unmatched", 404)
    assert line["request_id"] == "abc-1"
    assert line["duration_ms"] >= 0
    assert "someone" not in json.dumps(line)
    assert "testclient" not in json.dumps(line)  # the address of the client


def test_probes_do_not_fill_the_log(lines: Lines, client: TestClient) -> None:
    assert client.get("/health").status_code == 200
    assert [one for one in lines() if one["event"] == "request"] == []


def test_the_task_continues_the_request(monkeypatch: pytest.MonkeyPatch, lines: Lines) -> None:
    def run(*_: object) -> None:
        logging.getLogger("worker").info("working")

    monkeypatch.setattr("birdsound_worker.analysis.run_analysis", run)
    monkeypatch.setattr("birdsound_worker.tasks.runtime", lambda: None)
    analysis_id = str(uuid.uuid4())
    analyze_recording.apply(args=(analysis_id,), headers={"request_id": "abc-2"})
    analyze_recording.apply(args=(analysis_id,))  # published by the reaper: no request

    first, second = [one for one in lines() if one["event"] == "working"]
    assert (first["request_id"], first["analysis_id"]) == ("abc-2", analysis_id)
    assert "request_id" not in second
