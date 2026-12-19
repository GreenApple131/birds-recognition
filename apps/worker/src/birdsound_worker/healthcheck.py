"""Container healthchecks too involved for a one-liner: ``python -m birdsound_worker.healthcheck beat``.

Celery beat has no ping endpoint (unlike workers: ``celery inspect ping``), so beat
touches a liveness file every time it publishes a task, and the healthcheck checks
that the file is fresh. Kept free of Celery imports so the check starts fast.
"""

import sys
import time
from pathlib import Path

# A fixed path, not a setting: beat and its healthcheck run in the same container.
BEAT_LIVENESS_FILE = Path("/tmp/birdsound-beat-alive")
# 3 heartbeat intervals (app_factory.HEARTBEAT_INTERVAL_S): one late publish is not a failure.
BEAT_MAX_AGE_S = 90.0


def beat_is_alive(
    path: Path = BEAT_LIVENESS_FILE, max_age_s: float = BEAT_MAX_AGE_S, now: float | None = None
) -> bool:
    try:
        mtime = path.stat().st_mtime
    except FileNotFoundError:
        return False
    return (time.time() if now is None else now) - mtime <= max_age_s


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args != ["beat"]:
        print("usage: python -m birdsound_worker.healthcheck beat", file=sys.stderr)
        return 2
    return 0 if beat_is_alive() else 1


if __name__ == "__main__":
    sys.exit(main())
