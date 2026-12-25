"""The MCP tool context block both bridges add to a bot's system prompt (TASK-490).

The app holds the text (a prompt-registry key a bot may override), so the bridge
asks it and keeps the answer for a few minutes: an edit reaches running bridges
without a restart (TASK-3975).
"""
from __future__ import annotations

import logging
import time

import httpx
from agent_bridge.shared_tls import shared_tls

from llm_bawt.prompts.synced_defaults import shipped_body

from .mcp_inventory import render_tool_context

logger = logging.getLogger(__name__)

MCP_TOOL_CONTEXT_KEY = "agents.mcp_tool_context_template"
CACHE_SECONDS = 300.0


class McpToolContextMixin:
    """Adds ``_get_mcp_tool_context`` to a bridge that has ``_app_api_url``."""

    #: Bot slug -> (when it was read, text); made on the first read.
    _mcp_ctx_cache: dict[str, tuple[float, str]] | None = None

    async def _get_mcp_tool_context(self, bot_slug: str, user_id: str = "") -> str:
        """The rendered block, WITHOUT a leading separator."""
        return render_tool_context(await self._mcp_tool_context_body(bot_slug), bot_slug, user_id)

    async def _mcp_tool_context_body(self, bot_slug: str) -> str:
        """The bot's text, at most ``CACHE_SECONDS`` old while the app answers.

        Only an answer is cached (TASK-2286). When the app can't be reached the
        bot keeps the last answer, or the shipped default if there is none.
        """
        cache = self._mcp_ctx_cache
        if cache is None:
            cache = self._mcp_ctx_cache = {}
        cached = cache.get(bot_slug)
        if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
            return cached[1]
        body = cached[1] if cached else shipped_body(MCP_TOOL_CONTEXT_KEY)
        if not self._app_api_url:
            return body
        try:
            async with httpx.AsyncClient(verify=shared_tls(), timeout=5) as client:
                resp = await client.get(
                    f"{self._app_api_url}/v1/prompts/{MCP_TOOL_CONTEXT_KEY}",
                    params={"scope_type": "bot", "scope_id": bot_slug},
                )
                resp.raise_for_status()
                body = (resp.json() or {}).get("body") or shipped_body(MCP_TOOL_CONTEXT_KEY)
        except Exception as e:
            logger.warning(
                "MCP tool context fetch failed for %s (%s); using %s",
                bot_slug, e, "the last answer" if cached else "the shipped default",
            )
            return body
        cache[bot_slug] = (time.monotonic(), body)
        return body
