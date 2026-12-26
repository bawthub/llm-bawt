"""Drop what the old chat still asks for when the user starts a new one (TASK-4464, TASK-4520).

A question form belongs to the chat it was asked in. A new chat must not show
it, and the bot must not keep waiting for its answer. The old chat keeps it as
"not answered". Only the user's own new chat counts: a reset by a schedule, an
idle gap or another bot leaves the form open, since nobody chose to drop it.

The same goes for a tool call waiting for approval and a request for computer
access. An ``ops_run`` approval stays: it can be another bot's to decide, and
the operation doesn't belong to the chat.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from ...prompts.text import prompt_text
from ...sessions.chat_pending_questions import UNANSWERED, PendingQuestion
from ..logging import get_service_logger

log = get_service_logger(__name__)


async def _announce(row: PendingQuestion) -> None:
    """Clear the form in every window, and let go of a turn still held on it."""
    from ...agent_backends.agent_bridge import get_agent_subscriber

    subscriber = get_agent_subscriber()
    if subscriber is None:
        return
    if row.status == "awaiting_live" and row.session_key:
        await subscriber.send_tool_result(
            row.session_key, row.tool_use_id, prompt_text("chat.question_left"), backend="claude-code",
        )
    await subscriber.publish_user_event(row.bot_id, row.user_id, json.dumps({
        "_type": "tool_await_resolved", "bot_id": row.bot_id, "user_id": row.user_id,
        "tool_use_id": row.tool_use_id, "turn_id": row.turn_id, "status": UNANSWERED,
        "ts": time.time(),
    }))


async def drop_questions_for_new_chat(service: Any, bot_id: str, user_id: str) -> None:
    """Best effort: the new chat must start even when an old form can't be closed."""
    try:
        for row in await asyncio.to_thread(service._pending_question_store.close_left, bot_id, user_id):
            await _announce(row)
            log.info("Question %s left unanswered: %s started a new chat with %s", row.tool_use_id, user_id, bot_id)
    except Exception:
        log.exception("Could not close the questions %s left open for %s", bot_id, user_id)
    try:
        await _drop_requests(service, bot_id, user_id)
    except Exception:
        log.exception("Could not close the requests %s left open for %s", bot_id, user_id)


async def _drop_requests(service: Any, bot_id: str, user_id: str) -> None:
    from ...approvals.models import KIND_HARNESS, NOT_NEEDED_BY, REQ_PENDING, RESOLVED_VIA_SYSTEM
    from ..approval_resolution import cancel_request
    from ..user_requests.computer_access import drop_left
    from ..dependencies import get_tool_approval_policy_store

    left = service._pending_question_store.asked_in_left_chat
    store = get_tool_approval_policy_store(service.config)
    for row in await asyncio.to_thread(store.requests.list_requests, status=REQ_PENDING,
                                       bot_id=bot_id, user_id=user_id, limit=200):
        if row.request_kind == KIND_HARNESS and await asyncio.to_thread(left, row.turn_id):
            await cancel_request(store, row, reason="You started a new chat.", resolved_by=NOT_NEEDED_BY,
                                 resolved_via=RESOLVED_VIA_SYSTEM)
    await drop_left(bot_id, user_id, left)
