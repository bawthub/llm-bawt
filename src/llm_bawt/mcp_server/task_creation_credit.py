"""Credit a bot's triggering human only when the saved message proves it."""
from __future__ import annotations

import asyncio
import logging

from ..memory.storage import get_storage
from ..task_turn_context import TaskTurnContextError
from .bot_access_identity import calling_turn

logger = logging.getLogger(__name__)


async def credit_human_request(headers: dict[str, str]) -> dict[str, str]:
    try:
        turn = calling_turn()
    except TaskTurnContextError:
        return headers
    if (turn is None or turn.bot_id != headers.get("X-Agent-Bot-Id")
            or turn.user_id != headers.get("X-Agent-For-User")):
        return headers
    headers = {**headers, "X-Agent-Task-Creator": "bot"}
    if not turn.user_id or not turn.trigger_message_id:
        return headers
    try:
        storage = await asyncio.to_thread(get_storage)
        message = await storage.admin.get_message_by_id(
            bot_id=turn.bot_id, message_id=turn.trigger_message_id, user_id=turn.user_id,
        )
    except TaskTurnContextError:
        return headers
    except Exception:
        # Attribution is optional; unavailable history must not fail a task write.
        logger.warning("Task creation credit: triggering message unavailable", exc_info=True)
        return headers
    # A regular chat bot's signed trigger ID is real; only its session ID is a placeholder.
    if (message and str(message.get("id")) == turn.trigger_message_id
            and (turn.identity_only or str(message.get("session_id")) == turn.session_id)
            and message.get("role") == "user" and message.get("author_entity_type") == "user"
            and message.get("author_entity_id") == turn.user_id):
        return {**headers, "X-Agent-Task-Creator": "human-request"}
    return headers
