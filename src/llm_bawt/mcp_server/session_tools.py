"""MCP tools for durable conversation sessions."""

from __future__ import annotations

import logging

from .server import _get_storage, mcp
from mcp.types import ToolAnnotations

logger = logging.getLogger(__name__)


@mcp.tool(name="sessions_close")
async def close_session(session_id: str, bot_id: str) -> bool:
    """Close a session by archiving it without deleting its messages."""
    return await _get_storage().close_session(session_id=session_id, bot_id=bot_id)


@mcp.tool(name="sessions_get", annotations=ToolAnnotations(readOnlyHint=True))
async def get_session(session_id: str, bot_id: str) -> dict | None:
    """Get one durable session record by id."""
    return await _get_storage().get_session(session_id=session_id, bot_id=bot_id)


@mcp.tool(name="sessions_list", annotations=ToolAnnotations(readOnlyHint=True))
async def list_sessions(
    bot_id: str,
    since: float | str | None = None,
    status: str | None = None,
    limit: int = 50,
) -> list[dict]:
    """List sessions for a bot, newest first."""
    return await _get_storage().list_sessions(
        bot_id=bot_id, since=since, status=status, limit=limit,
    )


@mcp.tool(name="sessions_get_active", annotations=ToolAnnotations(readOnlyHint=True))
async def get_active_session(
    bot_id: str, user_id: str | None = None,
) -> dict | None:
    """Get the most-recent active session for a (bot, user)."""
    return await _get_storage().get_active_session(bot_id=bot_id, user_id=user_id)


@mcp.tool(name="sessions_get_or_create_active")
async def get_or_create_active_session(
    bot_id: str, user_id: str | None = None,
) -> str:
    """Return the active thread id for a (bot, user), creating one if absent."""
    return await _get_storage().get_or_create_active_session(
        bot_id=bot_id, user_id=user_id,
    )


@mcp.tool(name="sessions_rotate")
async def rotate_session(
    bot_id: str, user_id: str | None = None,
    key: str = "", accept_pointer: bool = False,
    include_working_memory: bool | None = None,
) -> str:
    """Archive the active session; accepted /new stamps the bot pointer.

    include_working_memory=false suppresses working memory in the successor.
    """
    from ..working_memory.session_state import mode_from_flag

    return await _get_storage().rotate_session(
        bot_id=bot_id, user_id=user_id, accept_pointer=accept_pointer,
        working_memory_mode=mode_from_flag(include_working_memory),
        **({"idempotency_key": key} if key else {}),
    )
