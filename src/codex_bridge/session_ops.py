from __future__ import annotations

from agent_bridge.bridge_sessions import BridgeSessionMixin


class CodexSessionMixin(BridgeSessionMixin):
    """Codex session persistence + MCP tool context (TASK-555)."""

    HARNESS = "codex"
