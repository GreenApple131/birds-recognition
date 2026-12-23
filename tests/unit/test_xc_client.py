"""P1-T1: xeno-canto client — pagination, cache (no HTTP on rerun), retries, rate limit.

No network: a fake API behind httpx2.MockTransport, a fake clock instead of real sleeps.
"""

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx2
import pytest

from birdsound_ml.data.xc_client import (
    PageCache,
    RateLimiter,
    RetryPolicy,
    XenoCantoClient,
    XenoCantoError,
    fetch_all_pages,
)

KEY = "test-key-123"
QUERY = 'sp:"parus major" area:europe grp:birds'


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def page_json(page: int, total: int, per_page: int) -> dict[str, Any]:
    num_pages = math.ceil(total / per_page)
    first = (page - 1) * per_page
    ids = range(first + 1, min(first + per_page, total) + 1)
    return {
        "numRecordings": str(total),
        "numSpecies": "1",
        "page": page,
        "numPages": num_pages,
        "recordings": [{"id": str(i), "gen": "Parus", "sp": "major"} for i in ids],
    }


class FakeApi:
    """Answers like API v3; ``failures`` queues responses served before the real ones."""

    def __init__(
        self, total: int = 120, failures: list[Callable[[], httpx2.Response]] | None = None
    ):
        self.total = total
        self.failures = list(failures or [])
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        if self.failures:
            return self.failures.pop(0)()
        params = request.url.params
        if not params.get("key"):
            return httpx2.Response(
                400, json={"error": {"code": "missing_parameter", "message": "No key"}}
            )
        body = page_json(int(params["page"]), self.total, int(params["per_page"]))
        return httpx2.Response(200, text=json.dumps(body, indent=4))


def make_client(api: FakeApi, clock: FakeClock, **kwargs: Any) -> XenoCantoClient:
    return XenoCantoClient(
        KEY,
        "birdsound-test/0",
        transport=httpx2.MockTransport(api),
        sleep=clock.sleep,
        clock=clock,
        **kwargs,
    )


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def test_fetches_every_page_and_sends_key_and_user_agent(tmp_path: Path, clock: FakeClock) -> None:
    api = FakeApi(total=120)
    with make_client(api, clock) as client:
        result = fetch_all_pages(client, PageCache(tmp_path, QUERY, per_page=50))

    assert [p["page"] for p in result.pages] == [1, 2, 3]
    assert sum(len(p["recordings"]) for p in result.pages) == 120
    assert result.requests_made == 3
    request = api.requests[0]
    assert request.headers["User-Agent"] == "birdsound-test/0"
    assert request.url.params["query"] == QUERY
    assert request.url.params["key"] == KEY


def test_second_run_makes_no_http_requests(tmp_path: Path, clock: FakeClock) -> None:
    cache = PageCache(tmp_path, QUERY, per_page=50)
    with make_client(FakeApi(), clock) as client:
        first = fetch_all_pages(client, cache)

    api = FakeApi()
    with make_client(api, clock) as client:
        second = fetch_all_pages(client, cache)

    assert second.requests_made == 0
    assert api.requests == []
    assert second.pages == first.pages
    assert fetch_all_pages(None, cache).pages == first.pages  # --offline


def test_cache_keeps_raw_bytes_and_never_the_key(tmp_path: Path, clock: FakeClock) -> None:
    cache = PageCache(tmp_path, QUERY, per_page=50)
    with make_client(FakeApi(), clock) as client:
        fetch_all_pages(client, cache)

    files = sorted(p.name for p in cache.dir.iterdir())
    assert files == ["page-0001.json", "page-0002.json", "page-0003.json", "query.json"]
    raw = (cache.dir / "page-0001.json").read_text()
    assert raw == json.dumps(page_json(1, 120, 50), indent=4)  # verbatim, not re-serialized
    assert json.loads((cache.dir / "query.json").read_text())["query"] == QUERY
    for path in cache.dir.iterdir():
        assert KEY not in path.read_text()


def test_query_change_uses_another_cache_dir(tmp_path: Path) -> None:
    assert PageCache(tmp_path, QUERY, 50).dir != PageCache(tmp_path, QUERY + " q:A", 50).dir
    assert PageCache(tmp_path, QUERY, 50).dir != PageCache(tmp_path, QUERY, 100).dir


def test_interrupted_run_resumes_from_missing_pages(tmp_path: Path, clock: FakeClock) -> None:
    cache = PageCache(tmp_path, QUERY, per_page=50)
    broken = FakeApi()
    broken_client = make_client(broken, clock, retry=RetryPolicy(max_attempts=1))
    original = broken_client.get_page_text

    def fail_on_page_3(query: str, page: int, per_page: int) -> str:
        if page == 3:
            raise XenoCantoError("transport", "connection reset")
        return original(query, page, per_page)

    broken_client.get_page_text = fail_on_page_3  # type: ignore[method-assign]
    with pytest.raises(XenoCantoError):
        fetch_all_pages(broken_client, cache)

    api = FakeApi()
    with make_client(api, clock) as client:
        result = fetch_all_pages(client, cache)

    assert [r.url.params["page"] for r in api.requests] == ["3"]
    assert len(result.pages) == 3
    assert not list(cache.dir.glob("*.tmp"))


def test_refresh_downloads_again(tmp_path: Path, clock: FakeClock) -> None:
    cache = PageCache(tmp_path, QUERY, per_page=50)
    with make_client(FakeApi(), clock) as client:
        fetch_all_pages(client, cache)
        result = fetch_all_pages(client, cache, refresh=True)

    assert result.requests_made == 3


def test_offline_without_cache_fails(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not cached"):
        fetch_all_pages(None, PageCache(tmp_path, QUERY, per_page=50))


def test_retries_server_errors_with_backoff(tmp_path: Path, clock: FakeClock) -> None:
    api = FakeApi(total=10, failures=[lambda: httpx2.Response(503), lambda: httpx2.Response(502)])
    with make_client(api, clock, min_interval_s=0) as client:
        result = fetch_all_pages(client, PageCache(tmp_path, QUERY, per_page=50))

    assert result.requests_made == 3
    assert len(clock.sleeps) == 2
    assert 2 <= clock.sleeps[0] < 4  # base 2 s + jitter < 2 s
    assert 4 <= clock.sleeps[1] < 6  # doubled


def test_honours_retry_after(tmp_path: Path, clock: FakeClock) -> None:
    api = FakeApi(total=10, failures=[lambda: httpx2.Response(429, headers={"Retry-After": "7"})])
    with make_client(api, clock, min_interval_s=0) as client:
        fetch_all_pages(client, PageCache(tmp_path, QUERY, per_page=50))

    assert clock.sleeps == [7.0]


def test_retries_network_errors(tmp_path: Path, clock: FakeClock) -> None:
    def connection_refused() -> httpx2.Response:
        raise httpx2.ConnectError("connection refused")

    api = FakeApi(total=10, failures=[connection_refused])
    with make_client(api, clock, min_interval_s=0) as client:
        result = fetch_all_pages(client, PageCache(tmp_path, QUERY, per_page=50))

    assert result.requests_made == 2


def test_client_error_is_not_retried(clock: FakeClock) -> None:
    error = {"error": {"code": "invalid_query", "message": "Tag-less search is not supported"}}
    api = FakeApi(failures=[lambda: httpx2.Response(400, json=error)])
    with make_client(api, clock) as client, pytest.raises(XenoCantoError) as exc:
        client.get_page_text("parus major", 1, 50)

    assert exc.value.code == "invalid_query"
    assert exc.value.status == 400
    assert client.requests_made == 1


def test_gives_up_after_max_attempts(clock: FakeClock) -> None:
    api = FakeApi(failures=[lambda: httpx2.Response(500)] * 3)
    with (
        make_client(api, clock, retry=RetryPolicy(max_attempts=3)) as client,
        pytest.raises(XenoCantoError) as exc,
    ):
        client.get_page_text(QUERY, 1, 50)

    assert exc.value.status == 500
    assert client.requests_made == 3


def test_error_message_never_contains_the_key(clock: FakeClock) -> None:
    api = FakeApi(failures=[lambda: httpx2.Response(500)])
    with (
        make_client(api, clock, retry=RetryPolicy(max_attempts=1)) as client,
        pytest.raises(XenoCantoError) as exc,
    ):
        client.get_page_text(QUERY, 1, 50)

    assert KEY not in str(exc.value)


def test_rate_limiter_spaces_requests(clock: FakeClock) -> None:
    limiter = RateLimiter(1.0, clock=clock, sleep=clock.sleep)

    limiter.wait()  # first request: no wait
    clock.now += 0.25  # the request itself took 0.25 s
    limiter.wait()
    clock.now += 3.0  # slow request: already more than 1 s
    limiter.wait()

    assert clock.sleeps == [0.75]


@pytest.mark.parametrize("per_page", [49, 501])
def test_per_page_range_is_validated(per_page: int, clock: FakeClock) -> None:
    with make_client(FakeApi(), clock) as client, pytest.raises(ValueError, match="per_page"):
        client.get_page_text(QUERY, 1, per_page)
