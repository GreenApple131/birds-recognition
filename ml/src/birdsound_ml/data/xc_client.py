"""xeno-canto API v3 client: rate limit, retries with backoff, on-disk cache of raw pages.

API facts (docs: https://xeno-canto.org/explore/api, read 2026-12-23; open-questions Q-01):

- ``GET https://xeno-canto.org/api/3/recordings?query=...&key=...&per_page=...&page=...``
- ``query``: search tags only (``sp:"parus major" area:europe``); multi-word values quoted.
- ``key`` is required; ``per_page`` is 50..500 (default 100); ``page`` is 1..numPages.
- A ``User-Agent`` header is required (since 2026-11): requests without it are blocked.
- Errors: HTTP 400/500 with ``{"error": {"code": ..., "message": ...}}``.
- The strict rate limit was lifted in v3; we stay polite anyway (1 request/s by default).

The key travels in the URL, so nothing here logs URLs; ``httpx2``'s own request log
(which prints the full URL) must stay below INFO, see ``quiet_http_logs``.
"""

import hashlib
import json
import logging
import os
import random
import shutil
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import httpx2

ENDPOINT = "https://xeno-canto.org/api/3/recordings"
PER_PAGE_MAX = 500
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

logger = logging.getLogger(__name__)

Page = dict[str, Any]


class XenoCantoError(Exception):
    """The API refused a request (or kept failing after all retries)."""

    def __init__(self, code: str, message: str, status: int | None = None) -> None:
        super().__init__(f"{code}: {message}" + (f" (HTTP {status})" if status else ""))
        self.code = code
        self.message = message
        self.status = status


def quiet_http_logs() -> None:
    """httpx2 logs every request with its full URL at INFO, and the URL contains the key."""
    logging.getLogger("httpx2").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 6
    backoff_base_s: float = 2.0
    backoff_max_s: float = 60.0

    def delay(self, attempt: int, rng: random.Random) -> float:
        """Exponential backoff with jitter: ~2, 4, 8, 16 ... s, capped.

        Jitter spreads retries of many clients over time instead of synchronised bursts.
        """
        base = self.backoff_base_s * 2 ** (attempt - 1)
        return min(self.backoff_max_s, base + rng.uniform(0, self.backoff_base_s))


@dataclass
class RateLimiter:
    """At most one request per ``min_interval_s`` (measured start to start)."""

    min_interval_s: float
    clock: Callable[[], float] = time.monotonic
    sleep: Callable[[float], None] = time.sleep
    _last: float | None = field(default=None, init=False)

    def wait(self) -> None:
        now = self.clock()
        if self._last is not None:
            remaining = self._last + self.min_interval_s - now
            if remaining > 0:
                self.sleep(remaining)
                now += remaining
        self._last = now


class XenoCantoClient:
    def __init__(
        self,
        api_key: str,
        user_agent: str,
        *,
        min_interval_s: float = 1.0,
        retry: RetryPolicy | None = None,
        timeout_s: float = 60.0,
        transport: httpx2.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        rng: random.Random | None = None,
    ) -> None:
        if not api_key:
            raise ValueError("xeno-canto API key is empty")
        self._key = api_key
        self._retry = retry or RetryPolicy()
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._limiter = RateLimiter(min_interval_s, clock=clock, sleep=sleep)
        self._http = httpx2.Client(
            headers={"User-Agent": user_agent, "Accept": "application/json"},
            timeout=timeout_s,
            transport=transport,
        )
        self.requests_made = 0  # HTTP attempts, including retries

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def get_page_text(self, query: str, page: int, per_page: int) -> str:
        """One results page as the raw response body (JSON text), retrying transient failures."""
        if not 50 <= per_page <= PER_PAGE_MAX:
            raise ValueError(f"per_page must be 50..{PER_PAGE_MAX}, got {per_page}")
        params: dict[str, str | int] = {
            "query": query,
            "page": page,
            "per_page": per_page,
            "key": self._key,
        }
        for attempt in range(1, self._retry.max_attempts + 1):
            self._limiter.wait()
            self.requests_made += 1
            try:
                response = self._http.get(ENDPOINT, params=params)
            except httpx2.TransportError as e:  # network errors and timeouts
                failure = XenoCantoError("transport", type(e).__name__ + ": " + str(e))
                delay = self._retry.delay(attempt, self._rng)
            else:
                if response.status_code == 200:
                    return response.text
                failure = _api_error(response)
                if response.status_code not in RETRYABLE_STATUS:
                    raise failure  # 4xx: our request is wrong, repeating it will not help
                delay = _retry_after_s(response) or self._retry.delay(attempt, self._rng)

            if attempt == self._retry.max_attempts:
                raise failure
            logger.warning(
                "xeno-canto page %d: %s; retry %d/%d in %.1f s",
                page,
                failure,
                attempt,
                self._retry.max_attempts - 1,
                delay,
            )
            self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover


def _api_error(response: httpx2.Response) -> XenoCantoError:
    try:
        error = response.json()["error"]
        return XenoCantoError(str(error["code"]), str(error["message"]), response.status_code)
    except (ValueError, KeyError, TypeError):
        return XenoCantoError("http_error", response.reason_phrase, response.status_code)


def _retry_after_s(response: httpx2.Response) -> float | None:
    """Seconds from a numeric Retry-After header (the HTTP-date form is not worth parsing)."""
    value = response.headers.get("Retry-After", "")
    return float(value) if value.strip().isdigit() else None


# --- raw page cache --------------------------------------------------------------------


class PageCache:
    """Raw API pages of one query on disk: ``<root>/<query key>/page-0001.json``.

    The directory name is a hash of (query, per_page): a different query never reads
    pages of another one. Pages are stored byte-for-byte as received and written
    atomically, so an interrupted run leaves no half-written page behind.
    """

    def __init__(self, root: Path, query: str, per_page: int) -> None:
        self.query = query
        self.per_page = per_page
        digest = hashlib.sha256(f"{query}\n{per_page}".encode()).hexdigest()[:12]
        self.dir = root / digest

    def _page_path(self, page: int) -> Path:
        return self.dir / f"page-{page:04d}.json"

    def load(self, page: int) -> Page | None:
        path = self._page_path(page)
        if not path.exists():
            return None
        data: Page = json.loads(path.read_text(encoding="utf-8"))
        return data

    def save(self, page: int, text: str) -> Page:
        data: Page = json.loads(text)  # refuse to cache something that is not JSON
        self.dir.mkdir(parents=True, exist_ok=True)
        if page == 1:  # human-readable description of what this directory holds
            meta = {
                "endpoint": ENDPOINT,
                "query": self.query,
                "per_page": self.per_page,
                "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
            _write_atomic(self.dir / "query.json", json.dumps(meta, indent=2) + "\n")
        _write_atomic(self._page_path(page), text)
        return data

    def clear(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)  # atomic on POSIX: readers see the old file or the new one


@dataclass(frozen=True)
class FetchResult:
    pages: list[Page]
    requests_made: int  # 0 = everything came from the cache


def fetch_all_pages(
    client: XenoCantoClient | None,
    cache: PageCache,
    *,
    refresh: bool = False,
) -> FetchResult:
    """All pages of the cache's query: from disk when present, else from the API.

    ``client`` may be ``None`` for an offline run; a missing page then raises.
    Page 1 tells how many pages exist, so a fully cached query needs no HTTP at all.
    """
    if refresh:
        cache.clear()
    before = client.requests_made if client else 0

    def get(page: int) -> Page:
        cached = cache.load(page)
        if cached is not None:
            return cached
        if client is None:
            raise FileNotFoundError(f"page {page} of {cache.query!r} is not cached")
        return cache.save(page, client.get_page_text(cache.query, page, cache.per_page))

    first = get(1)
    pages = [first] + [get(page) for page in range(2, int(first["numPages"]) + 1)]
    return FetchResult(pages, (client.requests_made if client else 0) - before)
