"""``Idempotency-Key``: a repeated POST returns the first answer instead of a second object.

A phone loses the network after sending 40 MB; the request succeeded, the answer did not
arrive, and the client sends everything again. With the same key it gets the same recording.
"""

import json
from collections.abc import Callable
from typing import Annotated, Any
from uuid import UUID

from fastapi import Header
from redis import Redis

from birdsound_api.errors import ApiError

KEEP_S = 24 * 3600
# how long a key stays taken when the process dies in the middle of a request
PENDING_S = 120

IdempotencyKey = Annotated[UUID | None, Header(alias="Idempotency-Key")]


def once(
    redis: "Redis",
    scope: str,
    key: UUID | None,
    fingerprint: str,
    action: Callable[[], dict[str, Any]],
) -> dict[str, Any]:
    """Run ``action`` or return its stored answer.

    ``fingerprint`` identifies the content of the request: the same key with other content is
    a mistake of the client, not a repetition. Errors are not stored: a retry may succeed.
    """
    if key is None:
        return action()
    name = f"idempotency:{scope}:{key}"
    # SET NX is atomic: of two simultaneous requests exactly one gets the key
    if not redis.set(name, json.dumps({"fingerprint": fingerprint}), nx=True, ex=PENDING_S):
        return _stored(redis.get(name), fingerprint)
    try:
        answer = action()
    except BaseException:
        redis.delete(name)
        raise
    redis.set(name, json.dumps({"fingerprint": fingerprint, "answer": answer}), ex=KEEP_S)
    return answer


def _stored(raw: Any, fingerprint: str) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(raw) if raw else {"fingerprint": fingerprint}
    if record["fingerprint"] != fingerprint:
        raise ApiError(
            409,
            "idempotency_conflict",
            "Idempotency-Key was already used",
            "The same key came with a different request.",
        )
    if "answer" not in record:  # the first request is still running (or has just failed)
        raise ApiError(
            409,
            "request_in_progress",
            "The same request is being processed",
            headers={"Retry-After": "2"},
        )
    answer: dict[str, Any] = record["answer"]
    return answer
