"""A bridge's session calls to the app, shared by every agent bridge."""
from __future__ import annotations

import logging

import httpx

from .continuity import post_continuity_receipt
from .mcp_tool_context import McpToolContextMixin
from .shared_tls import shared_tls

logger = logging.getLogger(__name__)


class BridgeSessionMixin(McpToolContextMixin):
    """Needs ``_app_api_url``."""

    #: The harness whose session ids this bridge stores.
    HARNESS: str

    async def _set_thread_session(
        self, thread_session_id: str, bot_id: str, sdk_session_id: str, model: str,
        *, place: str | None = None, required: bool = False,
    ) -> bool:
        """Persist an SDK session id onto its bawthub thread.

        Writes to ``sessions.session_metadata.agent_session_keys`` via the
        app's ``PUT /v1/sessions/{id}/agent-session-key`` endpoint. This is
        the ONLY session-key write path (TASK-638); the scalar
        ``agent_backend_config.session_key`` is retired.

        ``place``: where the session runs, which is the only place it resumes.

        Returns whether it was stored; with ``required`` a failure raises.
        """
        try:
            if not self._app_api_url:
                raise RuntimeError("no app API URL")
            async with httpx.AsyncClient(verify=shared_tls(), timeout=5) as client:
                resp = await client.put(
                    f"{self._app_api_url}/v1/sessions/{thread_session_id}/agent-session-key",
                    params={"bot_id": bot_id},
                    json={
                        "backend": self.HARNESS,
                        "session_key": sdk_session_id,
                        "model": model,
                        **({"place": place} if place else {}),
                    },
                )
                resp.raise_for_status()
        except Exception as e:
            if required:
                raise RuntimeError(f"Could not store the thread's {self.HARNESS} session") from e
            logger.warning(
                "Failed to persist thread session for %s/%s: %s", bot_id, thread_session_id, e,
            )
            return False
        logger.info(
            "Thread session persisted: %s thread=%s -> %s",
            bot_id, thread_session_id, sdk_session_id,
        )
        return True

    async def _record_continuity_receipt(
        self, thread_session_id: str | None, bot_id: str, messages: list[dict], *, restored: bool,
    ) -> None:
        """Confirm (or fail) the app's continuity manifest for this exact seed."""
        await post_continuity_receipt(
            self._app_api_url, thread_session_id, bot_id, messages,
            restored=restored, logger=logger,
        )


__all__ = ["BridgeSessionMixin"]
