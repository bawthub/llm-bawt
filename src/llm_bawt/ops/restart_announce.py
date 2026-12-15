"""TASK-3250: a restart announces itself to browsers before it is dispatched.

The app's state watcher would publish the DISPATCHING row too, but only after
its own fingerprint reads, so nothing orders that publication before the
restart cuts the stream carrying it. The reconciler therefore publishes the
live job list itself, bounded, right before it submits restart work. A failed
publication only costs the announcement: browsers fall back to the outage
notice they showed before.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable

log = logging.getLogger(__name__)

#: Bounds one publication attempt; the restart waits at most this long.
PUBLISH_TIMEOUT_SECONDS = 2.0
#: The app stream every UI window reads (agent_bridge.publisher).
CONFIG_STREAM = "events:system:__config__"
CONFIG_STREAM_MAXLEN = 5_000


def is_restart(snapshot: dict) -> bool:
    return (snapshot.get("operation") or {}).get("category") == "restart"


def redis_announcer(config: Any, store: Any) -> Callable[[], bool]:
    """``() -> published`` over the app's Redis. Never raises."""
    def announce() -> bool:
        url = getattr(config, "REDIS_URL", None) if config is not None else None
        if not url or getattr(store, "engine", None) is None:
            return False
        try:
            import redis

            from ..service.state_events import live_jobs_event
            from .live_jobs import live_jobs_snapshot

            # Stamp before the read (as the watcher and GET do): a later-stamped
            # older read could otherwise resurrect a row that already finished.
            as_of = int(time.time() * 1000)
            event = live_jobs_event(live_jobs_snapshot(store), as_of)
            client = redis.Redis.from_url(url, socket_timeout=PUBLISH_TIMEOUT_SECONDS,
                                          socket_connect_timeout=PUBLISH_TIMEOUT_SECONDS)
            try:
                client.xadd(CONFIG_STREAM, {"payload": json.dumps(event, ensure_ascii=False, default=str)},
                            maxlen=CONFIG_STREAM_MAXLEN, approximate=True)
            finally:
                client.close()
            return True
        except Exception:  # noqa: BLE001 - the outage fallback still covers the restart
            log.warning("restart announcement publish failed", exc_info=True)
            return False
    return announce
