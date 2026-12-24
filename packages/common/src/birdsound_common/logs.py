"""Logs of the services: one JSON object per line on stdout (docs/10-ops-and-deploy.md).

The code keeps using the standard ``logging``, so lines of uvicorn, Celery and SQLAlchemy look
the same as our own. structlog formats them and adds what ``bind_contextvars`` has put into the
context: the id of the request, the id of the analysis. Values go into ``extra=``.
"""

import logging
import sys
from typing import Literal

import structlog
from structlog.typing import EventDict, Processor, WrappedLogger

type LogFormat = Literal["json", "text"]

# uvicorn repeats the message with terminal colours, Celery describes the task a second time
_REPEATS = ("color_message", "data")


def configure_logging(service: str, log_format: LogFormat) -> None:
    """Called once by every entry point, never at import: tests keep the logging of pytest."""

    def finish(_: WrappedLogger, __: str, line: EventDict) -> EventDict:
        for key in _REPEATS:
            line.pop(key, None)
        line["service"] = service
        return line

    fields: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_log_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.ExtraAdder(),
        structlog.processors.TimeStamper(fmt="iso", utc=True, key="ts"),
        finish,
    ]
    render: list[Processor] = [structlog.stdlib.ProcessorFormatter.remove_processors_meta]
    if log_format == "json":
        render += [
            structlog.processors.format_exc_info,  # a traceback inside the object, not after it
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ]
    else:
        render.append(structlog.dev.ConsoleRenderer(timestamp_key="ts"))

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        structlog.stdlib.ProcessorFormatter(foreign_pre_chain=fields, processors=render)
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.INFO)
    # uvicorn has handlers of its own. Its line about a request stays off: it has the address of
    # the client, and the api writes a better one.
    for name, propagate in (("uvicorn", True), ("uvicorn.error", True), ("uvicorn.access", False)):
        logging.getLogger(name).handlers.clear()
        logging.getLogger(name).propagate = propagate
    logging.captureWarnings(True)
