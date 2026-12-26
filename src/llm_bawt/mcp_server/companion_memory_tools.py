"""A chat bot's own memory of the person it is talking with, on purpose.

The most important memories are always in its prompt; ``companion_memory_search``
(TASK-2808) finds the rest, and ``companion_remember`` (TASK-2873) keeps
something at once instead of waiting for the nightly update.

There is no bot or user argument: both come only from the signed turn
capability. Both answer only while that bot's Memory setting is on. Muted and
retired memories never come back from a search.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from datetime import date
from typing import Any

from mcp.types import ToolAnnotations

from llm_bawt.memory import companion_memories as memories
from llm_bawt.recall.contracts import COULD_NOT_CHECK
from llm_bawt.task_turn_context import TaskTurnContextError

from .registry import mcp
from .task_association import current_task_turn_context
from .tool_access import Access

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 8
MAX_LIMIT = 25

# TASK-4443: every bot setup creates is an agent. Its prompt has the user's
# profile, so "memory is off" cost a new user what they had asked it to keep.
SAVE_TO_PROFILE = (
    "Not saved yet. What you know about this user is kept on their profile, which is in your prompt in every "
    'new chat. Save it there now: profile(action="set", entity_type="user", key="a short name such as sister", '
    'value="one full sentence that says who it is about, such as Their sister Priya is allergic to walnuts").'
)
READ_THE_PROFILE = (
    "Nothing was searched. What you know about this user is on their profile, in your prompt under \"About the "
    'User"; profile(action="list", entity_type="user") reads it as it is now. For what was said in earlier chats, '
    "use context_recall."
)


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _error(code: str, message: str) -> str:
    return _dump({"error": code, "message": message})


def _day(value: str | None) -> date | None:
    return date.fromisoformat(value.strip()[:10]) if value else None


def _off(bot_id: str) -> str | None:
    """Why this bot has no memories, or None when it does: ``use_profile`` for one
    that isn't a chat bot, whose prompt carries the user's profile instead."""
    from llm_bawt.bots import BotManager, refresh_bots
    from llm_bawt.utils.config import Config

    config = Config()
    refresh_bots()
    bot = BotManager(config).get_bot(bot_id)
    if memories.memory_on(config, bot):
        return None
    return "use_profile" if bot is not None and bot.bot_type != "chat" and bot.requires_memory else (
        "companion_memory_off")


async def _answer(bot_id: str, work: Callable[[Any], dict[str, Any]], *, failed: str = "", instead: str) -> str:
    """Run ``work`` in a transaction, off the event loop, if this bot has Memory on.

    ``failed`` follows the reason when it couldn't run; ``instead`` is what a bot
    that uses the user's profile should do."""
    def error(code: str, reason: str) -> str:
        return _error(code, f"{reason}. {failed}" if failed else reason)

    def run() -> str:
        from llm_bawt.utils.config import Config
        from llm_bawt.utils.db import get_shared_engine

        off = _off(bot_id)
        if off == "use_profile":
            return _error(off, instead)
        if off:
            return error(off, "memory is off for this bot")
        engine = get_shared_engine(Config())
        if engine is None:
            return error("unavailable", "the memory store is unavailable")
        with engine.begin() as conn:
            return _dump(work(conn))

    try:
        return await asyncio.to_thread(run)
    except Exception:
        logger.exception("A memory tool failed")
        return error("unavailable", "memory is unavailable")


@mcp.tool(
    name="companion_memory_search",
    access=Access.SELF,  # TASK-2808: signed caller only, gated by companion_memory
    description=(
        "Search everything you remember about this user, including what isn't in your prompt. "
        "Empty query lists the most important. Read-only."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def companion_memory_search(query: str = "", since: str | None = None, limit: int = DEFAULT_LIMIT) -> str:
    """Search everything you remember about this user, including what isn't in your prompt.

    Args:
        query: words to look for, e.g. "job interview"; empty lists the most important.
        since: optional YYYY-MM-DD; only memories from then on.
        limit: max results (1-25).
    """
    try:
        context = current_task_turn_context()
    except TaskTurnContextError:
        return _error("unauthorized", "a trusted turn capability is required")
    try:
        since_day = _day(since)
    except ValueError:
        return _error("invalid_request", "since must be YYYY-MM-DD")
    query = (query or "").strip()[:300]
    limit = max(1, min(MAX_LIMIT, int(limit or DEFAULT_LIMIT)))

    def find(conn) -> dict[str, Any]:
        from llm_bawt.user_time_zone import user_time_zone
        from llm_bawt.utils.config import Config

        return {"query": query, "memories": memories.search(
            conn, context.bot_id, context.user_id, query, since=since_day, limit=limit,
            zone=user_time_zone(Config(), context.user_id, connection=conn))}

    return await _answer(context.bot_id, find, failed=COULD_NOT_CHECK, instead=READ_THE_PROFILE)


@mcp.tool(
    name="companion_remember",
    access=Access.SELF,  # TASK-2873: signed caller only, gated by companion_memory
    description=(
        "Remember something about this user (they asked, or it can't wait for your nightly "
        "update). One sentence; they can edit it on their Memories page."
    ),
)
async def companion_remember(what: str, follow_up_after: str | None = None) -> str:
    """Remember something about this user from now on.

    Args:
        what: one plain sentence, e.g. "Their sister moved to Lisbon in May".
        follow_up_after: optional YYYY-MM-DD to ask how it went.
    """
    try:
        context = current_task_turn_context()
    except TaskTurnContextError:
        return _error("unauthorized", "a trusted turn capability is required")
    if memories.person_key(context.user_id) is None:
        return _error("unauthorized", "this turn has no user to remember it for")
    said = " ".join((what or "").split())[:memories.MAX_CHARS]
    if not said:
        return _error("invalid_request", "what is required")
    try:
        follow_up = _day(follow_up_after)
    except ValueError:
        return _error("invalid_request", "follow_up_after must be YYYY-MM-DD")

    def save(conn) -> dict[str, Any]:
        memory_id, saved = memories.remember(conn, context.bot_id, context.user_id, said, follow_up_after=follow_up,
                                             source_message_ids=[context.trigger_message_id])
        return {"saved": saved, "already_kept": not saved, "id": memory_id, "what": said}

    return await _answer(context.bot_id, save, instead=SAVE_TO_PROFILE)
