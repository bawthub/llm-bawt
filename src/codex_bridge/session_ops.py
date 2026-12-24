from __future__ import annotations

import logging

import httpx
from agent_bridge.shared_tls import shared_tls

from agent_bridge.mcp_tool_context import McpToolContextMixin

logger = logging.getLogger("codex_bridge.bridge")


class CodexSessionMixin(McpToolContextMixin):
    """Codex session persistence + MCP tool context (TASK-555).

    Split out of ``CodexBridge`` (TASK-555). Composed back on via
    inheritance, so ``self.*`` state set in ``CodexBridge.__init__`` and
    methods on sibling mixins all resolve on the assembled instance.
    """

    async def _set_thread_session(
        self, thread_session_id: str, bot_id: str, sdk_session_id: str, model: str,
        *, required: bool = False,
    ) -> None:
        """Persist an SDK session id onto its bawthub thread.

        Writes to ``sessions.session_metadata.agent_session_keys`` via the
        app's ``PUT /v1/sessions/{id}/agent-session-key`` endpoint. This is
        the ONLY session-key write path (TASK-638); the scalar
        ``agent_backend_config.session_key`` is retired.
        """
        if not self._app_api_url:
            if required:
                raise RuntimeError("Codex reset provider binding requires the app API")
            logger.warning(
                "No API URL — thread session not persisted for %s/%s",
                bot_id, thread_session_id,
            )
            return
        try:
            async with httpx.AsyncClient(verify=shared_tls(), timeout=5) as client:
                resp = await client.put(
                    f"{self._app_api_url}/v1/sessions/{thread_session_id}/agent-session-key",
                    params={"bot_id": bot_id},
                    json={
                        "backend": "codex",
                        "session_key": sdk_session_id,
                        "model": model,
                    },
                )
                resp.raise_for_status()
            logger.info(
                "Thread session persisted: %s thread=%s -> %s",
                bot_id, thread_session_id, sdk_session_id,
            )
        except Exception as e:
            if required:
                raise RuntimeError("Codex reset provider binding failed") from e
            logger.warning(
                "Failed to persist thread session for %s/%s: %s",
                bot_id, thread_session_id, e,
            )

    async def _record_continuity_receipt(
        self, thread_session_id: str | None, bot_id: str, messages: list[dict], *, restored: bool,
    ) -> None:
        """Confirm (or fail) the app's continuity manifest for this exact seed."""
        from agent_bridge.continuity import post_continuity_receipt

        await post_continuity_receipt(
            self._app_api_url, thread_session_id, bot_id, messages,
            restored=restored, logger=logger,
        )

    async def _bot_uses_codex(self, bot_id: str) -> bool:
        """Look up a bot's agent_backend; return True only if it's codex.

        Used to defensively skip legacy RPCs (no `backend` field on the
        message) that target bots owned by other bridges. Without this
        guard, the codex bridge would happily clear session_keys on
        claude-code or local bots — a cross-backend interference bug.
        """
        if not self._app_api_url or not bot_id:
            return True
        try:
            async with httpx.AsyncClient(verify=shared_tls(), timeout=5) as client:
                resp = await client.get(f"{self._app_api_url}/v1/bots")
                resp.raise_for_status()
                for bot in resp.json().get("data", []):
                    if bot.get("slug") == bot_id:
                        return (bot.get("agent_backend") or "") == self._backend_name
        except Exception as e:
            logger.debug("agent_backend lookup failed for %s: %s", bot_id, e)
            return True
        # Bot not found — definitely not ours.
        return False
