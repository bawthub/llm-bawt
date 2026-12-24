"""The app's Redis connections and its one-event publisher.

Every app module opens Redis here, so the address, decoding and time limits
are the same everywhere. The bridges connect through ``agent_bridge``.

A caller that opens a client closes it: ``contextlib.closing`` for a sync
client, ``contextlib.aclosing`` or ``await client.aclose()`` for an async one.
"""
from __future__ import annotations

import json
import logging
from contextlib import closing
from typing import Any

logger = logging.getLogger(__name__)

TIMEOUT_SECONDS = 2.0


def redis_url(config: Any = None) -> str:
    """The configured Redis address, or an empty string when there is none."""
    if config is None:
        from .utils.config import Config

        config = Config()
    return (getattr(config, "REDIS_URL", None) or "").strip()


def connect(url: str, *, timeout: float = TIMEOUT_SECONDS) -> Any:
    """A sync client; ``timeout`` bounds connecting and each command."""
    import redis

    return redis.Redis.from_url(url, decode_responses=True,
                                socket_timeout=timeout, socket_connect_timeout=timeout)


def connect_async(url: str, *, read_timeout: float | None = TIMEOUT_SECONDS,
                  connect_timeout: float = TIMEOUT_SECONDS) -> Any:
    """An async client. Pass ``read_timeout=None`` for blocking reads and subscriptions."""
    import redis.asyncio as aioredis

    return aioredis.from_url(url, decode_responses=True,
                             socket_timeout=read_timeout, socket_connect_timeout=connect_timeout)


def app_redis(config: Any = None) -> Any:
    """A sync client on the configured address, or None when there is none."""
    url = redis_url(config)
    return connect(url) if url else None


def publish_ui_event(bot_id: str, user_id: str, event: dict[str, Any], config: Any = None) -> bool:
    """Send one event to a user's open windows. Never raises: windows catch up on resync.

    Blocking, so call it from a worker thread. True when Redis accepted it.
    """
    from agent_bridge.user_events import publish_user_event

    try:
        client = app_redis(config)
        if client is None:
            return False
        with closing(client):
            publish_user_event(client, bot_id, user_id, json.dumps(event, ensure_ascii=False, default=str))
        return True
    except Exception:  # noqa: BLE001 - live delivery is an extra; the stored row is the truth
        logger.warning("%s event for %s/%s not published", event.get("_type"), bot_id, user_id, exc_info=True)
        return False
