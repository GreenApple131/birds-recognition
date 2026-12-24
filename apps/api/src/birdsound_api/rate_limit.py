"""Request limits per client address, counted in Redis so that all api processes share them."""

import time

from fastapi import Request
from redis import Redis

from birdsound_api.errors import ApiError
from birdsound_api.services import ServicesDep


def count_request(
    redis: "Redis", name: str, client: str, *, limit: int, window_s: int, now: float | None = None
) -> None:
    """Fixed window: a counter per client and period, which expires together with the period.

    At the border of two windows a client can briefly make twice as many requests. That is the
    price of one counter instead of a list of timestamps, and here it does not matter.
    """
    now = time.time() if now is None else now
    window = int(now // window_s)
    key = f"rate:{name}:{client}:{window}"
    with redis.pipeline(transaction=True) as pipe:
        pipe.incr(key)
        # together with INCR: a crash in between would leave a counter that never expires
        pipe.expire(key, window_s)
        count, _ = pipe.execute()
    if count > limit:
        retry_after = int((window + 1) * window_s - now) + 1
        raise ApiError(
            429,
            "rate_limited",
            "Too many requests",
            f"Try again in {retry_after} s.",
            headers={"Retry-After": str(retry_after)},
        )


def client_address(request: Request) -> str:
    """Behind the proxy uvicorn puts the real address here (``--proxy-headers``, P8)."""
    return request.client.host if request.client else "unknown"


def limit_uploads(request: Request, services: ServicesDep) -> None:
    count_request(
        services.redis,
        "uploads",
        client_address(request),
        limit=services.settings.rate_limit_uploads,
        window_s=3600,
    )


def limit_requests(request: Request, services: ServicesDep) -> None:
    count_request(
        services.redis,
        "requests",
        client_address(request),
        limit=services.settings.rate_limit_requests,
        window_s=60,
    )
