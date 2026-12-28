"""HTML pages and fragments: Jinja2 templates from ``apps/web`` (ADR-0002)."""

import hashlib
import json
import secrets
from functools import cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from fastapi import Request
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader, StrictUndefined

TICK_STEPS_S = (1, 2, 5, 10)


def is_htmx(request: Request) -> bool:
    """The request comes from a script on our page, which wants a piece of HTML."""
    return request.headers.get("hx-request") == "true"


def wants_page(request: Request) -> bool:
    """A person opened this address in a browser. The API always answers with JSON."""
    accepts = "text/html" in request.headers.get("accept", "")
    return accepts and not request.url.path.startswith("/api/")


class Pages:
    def __init__(self, web_dir: Path, *, media_url: str) -> None:
        """``media_url``: any presigned link. Audio and pictures come from its host."""
        self.static_dir = web_dir / "static"
        self._media_origin = "{0.scheme}://{0.netloc}".format(urlsplit(media_url))
        # StrictUndefined: a typo in a template is an error in a test, not an empty space
        self._templates = Environment(
            loader=FileSystemLoader(web_dir / "templates"),
            autoescape=True,
            undefined=StrictUndefined,
            trim_blocks=True,
            lstrip_blocks=True,
        )
        self._templates.filters |= {"clock": clock, "plural": plural}
        self._templates.globals |= {"static": cache(self._static), "ticks": ticks}
        # code → who took the photo and on what terms (birdsound_ml.data.fetch_photos)
        photos = json.loads((web_dir / "species_photos.json").read_text(encoding="utf-8"))
        self._templates.globals["photos"] = photos

    def render(
        self,
        template: str,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
        **values: Any,
    ) -> HTMLResponse:
        nonce = secrets.token_urlsafe(16)
        html = self._templates.get_template(template).render(nonce=nonce, **values)
        # the same address answers with a page or a fragment: caches must keep them apart
        security = {
            "Content-Security-Policy": self._policy(nonce),
            "Referrer-Policy": "same-origin",
            "X-Content-Type-Options": "nosniff",
            "Vary": "HX-Request",
            "Cache-Control": "private, no-cache",
        }
        return HTMLResponse(html, status_code=status, headers=security | (headers or {}))

    def _policy(self, nonce: str) -> str:
        """Scripts only from our own files: a file name with <script> in it stays a name, even
        if a template forgot to escape it. The nonce is for the styles of wavesurfer.js."""
        media = self._media_origin
        return "; ".join(
            [
                "default-src 'self'",
                f"style-src 'self' 'nonce-{nonce}'",
                "style-src-attr 'unsafe-inline'",  # positions of the detections
                f"img-src 'self' data: {media}",
                f"media-src 'self' blob: {media}",
                "object-src 'none'",
                "base-uri 'none'",
                "form-action 'self'",
                "frame-ancestors 'none'",
            ]
        )

    def _static(self, name: str) -> str:
        """The hash in the address makes browsers load a changed file at once."""
        digest = hashlib.sha256((self.static_dir / name).read_bytes()).hexdigest()
        return f"/static/{name}?v={digest[:10]}"


def clock(seconds: float) -> str:
    """83.4 → 1:23"""
    minutes, rest = divmod(int(seconds), 60)
    return f"{minutes}:{rest:02d}"


def plural(count: int, one: str, few: str, many: str) -> str:
    """1 вид, 2 види, 5 видів, 11 видів, 21 вид"""
    if count % 10 == 1 and count % 100 != 11:
        return one
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return few
    return many


def ticks(duration_s: float) -> list[int]:
    """Labels of the time axis: about ten, and every 10 s in a long recording that scrolls."""
    step = next(s for s in TICK_STEPS_S if s >= min(duration_s / 10, TICK_STEPS_S[-1]))
    return list(range(0, int(duration_s) + 1, step))
