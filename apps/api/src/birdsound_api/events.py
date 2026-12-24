"""Server-Sent Events: the state of an analysis, pushed to an open page (P6-T7).

The state comes from Postgres, Redis only says when to look. Pub/sub keeps nothing: an event
sent before the subscription, or while Redis restarts, is gone. So the stream subscribes
first, then sends the current state, and on every pause compares with the database again.
"""

import uuid
from collections.abc import AsyncIterator, Callable

from redis.asyncio import Redis
from starlette.concurrency import run_in_threadpool

from birdsound_db.analyses import event_channel
from birdsound_db.models import AnalysisStatus

PING_INTERVAL_S = 15.0
SUBSCRIBE_TIMEOUT_S = 5.0

# (status, the event as JSON)
type State = tuple[AnalysisStatus, str]


async def analysis_events(
    redis: "Redis",
    analysis_id: uuid.UUID,
    read_state: Callable[[], State],
    *,
    ping_interval_s: float = PING_INTERVAL_S,
) -> AsyncIterator[str]:
    """Ends after ``done`` or ``failed``; when the client leaves, the server cancels it."""
    async with redis.pubsub() as channel:
        await channel.subscribe(event_channel(analysis_id))
        # Redis confirms with a message. Reading the state before that would leave a moment in
        # which a change is neither in the state nor delivered.
        await channel.get_message(timeout=SUBSCRIBE_TIMEOUT_S)
        last = None
        while True:
            status, data = await run_in_threadpool(read_state)
            if data != last:
                last = data
                yield f"event: status\ndata: {data}\n\n"
            if status.is_final:
                # EventSource takes a closed stream for a lost one and connects again, forever.
                # This tells the page to close it.
                yield "event: end\ndata: {}\n\n"
                return
            message = await channel.get_message(timeout=ping_interval_s)
            if message is None:
                # keeps proxies from closing a silent connection
                yield ": ping\n\n"
