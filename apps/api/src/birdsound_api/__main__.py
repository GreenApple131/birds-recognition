"""``python -m birdsound_api``: the server of the Docker image.

The same as ``uvicorn birdsound_api.main:create_app --factory`` with several processes, but the
parent process logs like its children (uvicorn would configure its own format there).
"""

import uvicorn

from birdsound_api.settings import ApiSettings
from birdsound_common.logs import configure_logging
from birdsound_common.settings import load_settings

PROCESSES = 2


def main() -> None:
    configure_logging("api", load_settings(ApiSettings).log_format)
    uvicorn.run(
        "birdsound_api.main:create_app",
        factory=True,
        host="0.0.0.0",  # inside the container; compose decides who can reach it
        port=8000,
        workers=PROCESSES,
        log_config=None,
        access_log=False,  # our own line has the request id, and no address of the client
    )


if __name__ == "__main__":
    main()
