"""Polite, resumable, verified file downloads.

- a partial file ``X.part`` is continued with an HTTP Range request;
- the final name appears only after a complete download (atomic rename);
- a file is skipped only if its SHA-256 matches the known one, so silent corruption
  (disk error, truncated copy) is found and the file is fetched again.
"""

import hashlib
import logging
import os
import random
import shutil
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx2

from birdsound_ml.data.xc_client import RETRYABLE_STATUS, RateLimiter, RetryPolicy

logger = logging.getLogger(__name__)

CHUNK = 1 << 20


class DownloadError(Exception):
    """Permanent failure for one file (404, not audio, retries exhausted)."""


class DiskFullError(Exception):
    """Free space dropped below the safety margin: stop the whole run."""


@dataclass(frozen=True)
class Downloaded:
    sha256: str
    size_bytes: int
    fetched: bool  # False = already on disk with the expected hash


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Downloader:
    """Thread-safe: share one instance between a few worker threads."""

    def __init__(
        self,
        user_agent: str,
        *,
        min_interval_s: float = 0.5,
        retry: RetryPolicy | None = None,
        min_free_bytes: int = 4 * 10**9,
        expected_type: str = "audio/",
        transport: httpx2.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._http = httpx2.Client(
            headers={"User-Agent": user_agent},
            timeout=60,
            follow_redirects=True,
            transport=transport,
        )
        self._limiter = RateLimiter(min_interval_s, sleep=sleep)
        self._lock = threading.Lock()
        self._retry = retry or RetryPolicy(max_attempts=5)
        self._rng = random.Random()
        self._sleep = sleep
        self._min_free = min_free_bytes
        self._expected_type = expected_type
        self.requests_made = 0

    def close(self) -> None:
        self._http.close()

    def fetch(self, url: str, dest: Path, expected_sha256: str | None = None) -> Downloaded:
        """Make ``dest`` hold the file. ``expected_sha256`` = what an earlier run recorded."""
        if dest.exists() and expected_sha256:
            actual = sha256_file(dest)
            if actual == expected_sha256:
                return Downloaded(actual, dest.stat().st_size, fetched=False)
            logger.warning("%s is corrupted (sha256 mismatch), downloading again", dest.name)
            dest.unlink()

        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        self._retrying(dest.name, dest.parent, lambda: self._stream(url, part))
        actual = sha256_file(part)
        if expected_sha256 and actual != expected_sha256:
            part.unlink()
            raise DownloadError(f"{dest.name} changed at the source: sha256 differs")
        os.replace(part, dest)
        return Downloaded(actual, dest.stat().st_size, fetched=True)

    def get_range(self, url: str, start: int, end: int) -> bytes:
        """Bytes ``start..end`` (inclusive) of a remote file, see remote_zip."""

        def request() -> bytes:
            response = self._http.get(url, headers={"Range": f"bytes={start}-{end}"})
            if response.status_code in RETRYABLE_STATUS:
                raise _TransientError(f"HTTP {response.status_code}")
            if response.status_code != 206:
                raise DownloadError(f"no Range support: HTTP {response.status_code}")
            return response.content

        return self._retrying(url.rsplit("/", 1)[-1], None, request)

    def get_bytes(self, url: str) -> bytes:
        """A small file (labels, metadata) straight into memory."""

        def request() -> bytes:
            response = self._http.get(url)
            if response.status_code in RETRYABLE_STATUS:
                raise _TransientError(f"HTTP {response.status_code}")
            if response.status_code != 200:
                raise DownloadError(f"HTTP {response.status_code}")
            return response.content

        return self._retrying(url.rsplit("/", 1)[-1], None, request)

    def remote_size(self, url: str) -> int:
        """Total size from ``Content-Range: bytes 0-0/<size>``."""
        response = self._http.get(url, headers={"Range": "bytes=0-0"})
        return int(response.headers["content-range"].rsplit("/", 1)[1])

    def _retrying[T](self, name: str, target_dir: Path | None, action: Callable[[], T]) -> T:
        for attempt in range(1, self._retry.max_attempts + 1):
            if target_dir:
                self._require_space(target_dir)
            with self._lock:
                self._limiter.wait()
                self.requests_made += 1
            try:
                return action()
            except (httpx2.TransportError, _TransientError) as e:
                if attempt == self._retry.max_attempts:
                    raise DownloadError(f"{name}: {type(e).__name__}: {e}") from None
                delay = self._retry.delay(attempt, self._rng)
                logger.warning("%s: %s; retry in %.0f s", name, type(e).__name__, delay)
                self._sleep(delay)
        raise AssertionError("unreachable")  # pragma: no cover

    def _stream(self, url: str, part: Path) -> None:
        offset = part.stat().st_size if part.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        with self._http.stream("GET", url, headers=headers) as response:
            if response.status_code == 416:  # the partial file is not a prefix of this one
                part.unlink(missing_ok=True)
                raise _TransientError("stale partial file")
            if response.status_code in RETRYABLE_STATUS:
                raise _TransientError(f"HTTP {response.status_code}")
            if response.status_code not in (200, 206):
                raise DownloadError(f"{part.stem}: HTTP {response.status_code}")
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith(self._expected_type):
                raise DownloadError(f"{part.stem}: unexpected content type {content_type!r}")
            # 200 to a Range request = the server ignored it and sends the file from byte 0
            mode = "ab" if response.status_code == 206 else "wb"
            with part.open(mode) as f:
                for chunk in response.iter_bytes(CHUNK):
                    self._require_space(part.parent)
                    f.write(chunk)

    def _require_space(self, directory: Path) -> None:
        if shutil.disk_usage(directory).free < self._min_free:
            raise DiskFullError(f"less than {self._min_free / 1e9:.0f} GB free")


class _TransientError(Exception):
    pass
