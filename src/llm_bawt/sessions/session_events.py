"""``session_updated`` stream event (TASK-3174).

The UI loads a bot's thread list once per page and keeps it current from
the stream. When one thread row changes outside the window that changed it
(a generated title, or a rename, archive or delete in another tab), this
event carries the list-shaped row so every window patches its cache.
Publication is best-effort: a missed event heals on the next app resync.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from ..redis_clients import publish_ui_event

logger = logging.getLogger(__name__)


def session_updated_event(bot_id: str, user_id: str, session: dict[str, Any]) -> dict[str, Any]:
    return {
        "_type": "session_updated",
        "bot_id": bot_id,
        "user_id": user_id,
        "session": session,
        "ts": time.time(),
    }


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
    publish_ui_event(bot_id, user_id, session_updated_event(bot_id, user_id, session))


def publish_messages_removed(bot_id: str, user_id: str | None, message_ids: list[str],
                             turn_id: str | None = None) -> None:
    """Tell every open window these stored messages are gone (TASK-3832).

    ``turn_id`` is set when the whole turn was wiped, so windows also drop its
    tool calls when its prompt is kept. Called from synchronous routes.
    """
    if not user_id or not (message_ids or turn_id):
        return
    publish_ui_event(bot_id, user_id, {
        "_type": "messages_removed",
        "bot_id": bot_id,
        "user_id": user_id,
        "message_ids": message_ids,
        "turn_id": turn_id,
        "ts": time.time(),
    })


def publish_reply_heard(bot_id: str, user_id: str | None, message_id: str | None,
                        content: str, segments: list[Any] | None) -> None:
    """A spoken reply was cut to what the user heard, or the cut was undone (TASK-3893).

    Carries the row's new text and its heard/unheard pieces (None: the whole
    reply is kept), so windows update without reading history again.
    """
    if not user_id or not message_id:
        return
    publish_ui_event(bot_id, user_id, {
        "_type": "reply_heard",
        "bot_id": bot_id,
        "user_id": user_id,
        "message_id": message_id,
        "content": content,
        "heard_segments": segments,
        "ts": time.time(),
    })


def publish_dream(bot_id: str, user_id: str, dream: dict[str, Any]) -> None:
    """A dream was saved (TASK-4061). Carries the dream; it is not a message or activity."""
    publish_ui_event(bot_id, user_id, {
        "_type": "dream", "bot_id": bot_id, "user_id": user_id, "dream": dream, "ts": time.time(),
    })


def publish_topic_report(bot_id: str, user_id: str, report: dict[str, Any],
                         message: dict[str, Any] | None = None) -> None:
    """A topic report changed (TASK-4073). Carries the whole view, and its chat message when it has one."""
    publish_ui_event(bot_id, user_id, {
        "_type": "topic_report", "bot_id": bot_id, "user_id": user_id, "report": report,
        "message": message, "ts": time.time(),
    })


def publish_call_line(bot_id: str, user_id: str, message: dict[str, Any], **private: Any) -> None:
    """A line of a live-voice call was saved (TASK-4246). Carries the chat message.

    ``private`` marks a private session's line, with the turn its removal goes by.
    """
    publish_ui_event(bot_id, user_id, {
        "_type": "call_line", "bot_id": bot_id, "user_id": user_id, "message": message, **private,
        "ts": time.time(),
    })
