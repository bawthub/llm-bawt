"""Which tools one request starts with, and the mark that says so (TASK-2970, TASK-4143).

Used by the BawtHub MCP server and by the gateway for connected servers.
"""
from __future__ import annotations

import asyncio
import logging
from contextvars import ContextVar

from mcp.types import Tool

from . import OWN_KEY, SHARED_KEY, combine

logger = logging.getLogger(__name__)

#: Whether the calling turn's model runs locally; the MCP server sets it from LOCAL_MODEL_HEADER.
local_model_turn: ContextVar[bool] = ContextVar("mcp_local_model_turn", default=False)

# TASK-2970/2972: Claude Code defers every MCP tool behind ToolSearch unless
# the server marks it with this _meta key; the lists say which tools get it.
# Bot identity is fixed for an SDK session, so each bot's list stays byte-stable
# for caching.
ALWAYS_LOAD_META = "anthropic/alwaysLoad"

# Last good list per bot and model locality: a transient DB error keeps a bot's
# tools array (and so its cached prompt prefix) unchanged instead of flipping
# to the default.
_last_resolved: dict[tuple[str, bool], frozenset[str]] = {}


PRELOAD_RESOLVE_TIMEOUT = 2.0  # seconds; a slow DB keeps the last good list


def _resolve_from_db(bot_id: str | None, local_model: bool) -> frozenset[str]:
    from ..bot_tags.facade import BotTags
    from ..runtime_setting_resolution import resolve_bot_runtime_setting, resolve_global_runtime_setting
    from ..utils.config import Config

    config = Config()
    shared = resolve_global_runtime_setting(config, SHARED_KEY)
    own = resolve_bot_runtime_setting(config, bot_id, OWN_KEY) if bot_id else None
    tags = frozenset()
    if bot_id and not local_model:
        snapshot = BotTags().snapshot()
        if not snapshot.available:
            raise RuntimeError("tag snapshot unavailable")
        tags = snapshot.tags.get(bot_id, frozenset())
    return frozenset(combine(shared, own, tags, local_model=local_model).tools)


async def resolve_always_loaded(bot_id: str | None) -> frozenset[str]:
    """This request's preload set, for ``bot_id``. Never raises and never blocks the event loop: the DB reads run off-loop with a
    short bound; any failure or timeout keeps the caller's last good list so its
    cached prompt prefix doesn't flip."""
    local_model = local_model_turn.get()
    key = (bot_id or "", local_model)
    try:
        result = await asyncio.wait_for(
            asyncio.to_thread(_resolve_from_db, bot_id, local_model), PRELOAD_RESOLVE_TIMEOUT)
    except Exception as exc:
        logger.warning("Always-loaded tools unresolved (%s); keeping last list",
                       type(exc).__name__)
        return _last_resolved.get(key, frozenset(combine(None, local_model=local_model).tools))
    _last_resolved[key] = result
    return result


def mark_ready(tool: Tool, ready: bool) -> Tool:
    """``tool`` with exactly this preload mark; a server's own is never kept."""
    meta = {k: v for k, v in (tool.meta or {}).items() if k != ALWAYS_LOAD_META}
    if ready:
        meta[ALWAYS_LOAD_META] = True
    return tool.model_copy(update={"meta": meta or None})
