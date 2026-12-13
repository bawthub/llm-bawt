"""``session_updated`` stream event (TASK-3174).

The UI loads a bot's thread list once per page and keeps it current from
the stream. When one thread row changes outside the window that changed it
(a generated title, or a rename, archive or delete in another tab), this
event carries the list-shaped row so every window patches its cache.
Publication is best-effort: a missed event heals on the next app resync.
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)


def session_updated_event(bot_id: str, user_id: str, session: dict[str, Any]) -> dict[str, Any]:
    return {
        "_type": "session_updated",
        "bot_id": bot_id,
        "user_id": user_id,
        "session": session,
        "ts": time.time(),
    }


def _stream_key(bot_id: str, user_id: str) -> str:
    from agent_bridge.publisher import UNIFIED_EVENTS_PREFIX

    return f"{UNIFIED_EVENTS_PREFIX}{bot_id}:{user_id}"


async def publish_session_updated(bot_id: str, user_id: str | None,
                                  session: dict[str, Any]) -> None:
    """Publish from an async route through the app's stream publisher."""
    if not user_id:
        return
    try:
        from ..service.dependencies import get_service

        subscriber = getattr(get_service(), "_redis_subscriber", None)
        if subscriber is not None:
            await subscriber.publish_tool_event(
                bot_id, user_id, session_updated_event(bot_id, user_id, session))
    except Exception:
        logger.warning("session_updated publish failed for %s/%s", bot_id, user_id,
                       exc_info=True)


def publish_title_sync(bot_id: str, user_id: str | None, session_id: str,
                       title: str, title_source: str) -> None:
    """Publish a generated title from its worker thread (short-lived client).

    Carries a partial row: ``session`` has only ``id`` and the title fields of
    ``session_metadata``; the client merges it into the thread it holds.
    """
    session = {"id": session_id,
               "session_metadata": {"title": title, "title_source": title_source}}
    if not user_id:
        return
    try:
        import redis

        from agent_bridge.publisher import UNIFIED_STREAM_MAXLEN

        from ..utils.config import Config

        url = Config().REDIS_URL
        if not url:
            return
        client = redis.Redis.from_url(url, socket_connect_timeout=2.0, socket_timeout=2.0)
        try:
            payload = json.dumps(session_updated_event(bot_id, user_id, session),
                                 ensure_ascii=False, default=str)
            client.xadd(_stream_key(bot_id, user_id), {"payload": payload},
                        maxlen=UNIFIED_STREAM_MAXLEN, approximate=True)
        finally:
            client.close()
    except Exception:
        logger.warning("session_updated publish failed for %s/%s", bot_id, user_id,
                       exc_info=True)
