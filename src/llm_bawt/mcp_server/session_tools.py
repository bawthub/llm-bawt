"""MCP tools for durable conversation sessions."""

from __future__ import annotations

import asyncio
import logging

from .registry import mcp
from .tool_access import Access
from ..memory.storage import get_storage
from .turn_user import resolve_user_id
from mcp.types import ToolAnnotations

logger = logging.getLogger(__name__)


@mcp.tool(
    name="sessions_close",
    access=Access.BOT,
    description="Archive session in required bot_id; retain messages.",
)
async def close_session(session_id: str, bot_id: str) -> bool:
    """Close a session by archiving it without deleting its messages."""
    return await get_storage().sessions.close_session(session_id=session_id, bot_id=bot_id)


@mcp.tool(
    name="sessions_get",
    access=Access.BOT,
    description="Read session by ID in required bot_id.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_session(session_id: str, bot_id: str) -> dict | None:
    """Get one durable session record by id."""
    return await get_storage().sessions.get_session(session_id=session_id, bot_id=bot_id)


@mcp.tool(
    name="sessions_list",
    access=Access.BOT,
    description="List required bot_id's sessions newest first; since: ISO time or Unix seconds.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def list_sessions(
    bot_id: str,
    since: float | str | None = None,
    status: str | None = None,
    limit: int = 50,
) -> list[dict]:
    """List sessions for a bot, newest first."""
    return await get_storage().sessions.list_sessions(
        bot_id=bot_id, since=since, status=status, limit=limit,
    )


@mcp.tool(
    name="sessions_get_active",
    access=Access.BOT,
    description="Read required bot_id/user_id's active session; never creates.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_active_session(
    bot_id: str, user_id: str | None = None,
) -> dict | None:
    """Get the most-recent active session for a (bot, user)."""
    user_id = await asyncio.to_thread(resolve_user_id, user_id)
    return await get_storage().sessions.get_active_session(bot_id=bot_id, user_id=user_id)


@mcp.tool(
    name="sessions_rotate",
    access=Access.BOT,
    description=(
        "Rotate required bot_id's active thread: archive/create successor, not "
        "provider-context reset."
    ),
)
async def rotate_session(
    bot_id: str, user_id: str | None = None,
    key: str = "", accept_pointer: bool = False,
    include_working_memory: bool | None = None,
) -> str:
    """Archive the active session; accepted /new stamps the bot pointer.

    include_working_memory=false suppresses working memory in the successor.
    """
    from ..working_memory.session_state import mode_from_flag

    user_id = await asyncio.to_thread(resolve_user_id, user_id)
    return await get_storage().sessions.rotate_session(
        bot_id=bot_id, user_id=user_id, accept_pointer=accept_pointer,
        working_memory_mode=mode_from_flag(include_working_memory),
        **({"idempotency_key": key} if key else {}),
    )
