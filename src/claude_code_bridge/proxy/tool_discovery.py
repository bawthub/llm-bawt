"""Clarify deferred-only discovery at the model-facing tool boundary.

An empty ToolSearch result is not a connection check or an inventory of already
loaded tools. Preserve the SDK schema and description; add stable guidance only
for its client-side ToolSearch tool. Never change execution or approval policy.
"""
from __future__ import annotations

from typing import Any

from agent_bridge.bridge_prompts import bridge_prompt



def model_tool_description(tool: dict[str, Any]) -> Any:
    """Keep ordinary descriptions identical and ToolSearch guidance idempotent."""
    description = tool.get("description")
    if tool.get("name") != "ToolSearch":
        return description
    if not isinstance(description, str):
        description = ""
    guidance = bridge_prompt("bridge.tool_search_guidance")
    if guidance not in description:
        description = f"{description}\n\n{guidance}".lstrip()
    return description
