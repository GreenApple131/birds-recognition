"""P8-T5: how the server of the image is started."""

from pathlib import Path
from typing import Any

import pytest
import uvicorn
from dotenv import dotenv_values

from birdsound_api import __main__ as server


@pytest.mark.parametrize("proxies", ["127.0.0.1", "*"])
def test_the_address_of_a_visitor_is_taken_from_trusted_proxies_only(
    env_example: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, proxies: str
) -> None:
    """Believing everybody would let a visitor choose an address, and so escape the limits."""
    started: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **options: started.update(options))
    monkeypatch.setattr(server, "configure_logging", lambda *_: None)
    monkeypatch.chdir(tmp_path)  # away from the .env of the developer
    for name, value in dotenv_values(env_example).items():
        monkeypatch.setenv(name, value or "")
    monkeypatch.setenv("TRUSTED_PROXIES", proxies)
    server.main()
    assert started["proxy_headers"] is True
    assert started["forwarded_allow_ips"] == proxies
