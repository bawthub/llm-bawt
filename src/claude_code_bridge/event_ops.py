from __future__ import annotations

import logging

from agent_bridge.bridge_events import BridgeEventMixin
from agent_bridge.house_move import HOUSE_TOOL, ends_turn
from agent_bridge.tool_images import ToolImageMixin
from agent_bridge.content_provenance import label_mcp_output
from agent_bridge.remote_mcp import bridge_source
from agent_bridge.bridge_prompts import bridge_prompt


logger = logging.getLogger("claude_code_bridge.bridge")


class ClaudeEventMixin(ToolImageMixin, BridgeEventMixin):
    """Claude output persistence + tool/event emission (TASK-555).

    Split out of ``ClaudeCodeBridge`` (TASK-555); composed back via
    inheritance so ``self.*`` state and sibling-mixin methods resolve
    on the assembled instance.
    """

    SHELL_TOOL_NAMES = frozenset({"Bash"})

    @staticmethod
    def _tool_response_content(tool_response: object) -> list:
        """Return MCP content blocks from a PostToolUse response payload."""
        if isinstance(tool_response, list):
            return tool_response
        if isinstance(tool_response, dict):
            content = tool_response.get("content")
            if isinstance(content, list):
                return content
        return []

    def _make_post_tool_use_hook(
        self,
        *,
        session_key: str,
        screenshot_artifacts_by_tool_use_id: dict[str, list[dict]],
        worker_liveness=None,
        remote_mcp: tuple[str, ...] = (),
        private_session: str | None = None,
    ):
        """Persist Playwright images before the SDK resumes model reasoning.

        ``additionalContext`` is appended to the original MCP tool result, so the
        model keeps the inline image for vision and also receives durable Garage
        URLs it can curl later in the same turn.

        TASK-1148: a SendMessage whose resumed worker the bridge stopped gets a
        note telling the parent model the worker timed out and why.
        """

        async def post_tool_use(input_data, tool_use_id, context):
            del context
            tool_name = input_data.get("tool_name") or ""
            worker_stop = (
                worker_liveness.stop_for_tool(tool_use_id or input_data.get("tool_use_id"))
                if worker_liveness is not None else None
            )
            if worker_stop is not None:
                return {
                    "hookSpecificOutput": {
                        "hookEventName": "PostToolUse",
                        "additionalContext": worker_stop.parent_note(),
                    }
                }
            if tool_name == HOUSE_TOOL and ends_turn(input_data.get("tool_response")):
                # TASK-3935: the app queued the next turn, which runs in the
                # house. The CLI lets tools already running finish, then ends
                # this turn with an ordinary success result.
                return {"continue_": False,
                        "stopReason": "moved into a house; the next turn carries on there"}
            source = bridge_source(tool_name, remote_mcp)
            specific = {"hookEventName": "PostToolUse"}
            if source and not tool_name.startswith("mcp__bawthub__"):
                specific["additionalContext"] = bridge_prompt("bridge.external_data", source=source)
                # Remote server results (mcp:<slug>) arrive labelled by the gateway.
                if tool_name.startswith("mcp__") and not source.startswith("mcp:"):
                    specific["updatedMCPToolOutput"] = label_mcp_output(
                        input_data.get("tool_response"), source,
                    )
                # Built-in WebSearch/WebFetch have version-specific schemas:
                # use trusted hook context, not an invalid output replacement.
            labelled = {"hookSpecificOutput": specific} if len(specific) > 1 else {}
            if tool_name.split("__")[-1] != "browser_take_screenshot":
                return labelled
            tuid = (tool_use_id or input_data.get("tool_use_id") or "").strip()
            if not tuid:
                return labelled
            cached = screenshot_artifacts_by_tool_use_id.get(tuid)
            if cached is None:
                content = self._tool_response_content(input_data.get("tool_response"))
                if not any(self._extract_image_block(block) for block in content):
                    return labelled
                cached = await self._persist_screenshot_artifacts(
                    content, session_key, tuid, private_session,
                )
                screenshot_artifacts_by_tool_use_id[tuid] = cached
            additional_context = self._format_screenshot_artifacts(cached)
            if not additional_context:
                additional_context = bridge_prompt("bridge.screenshot_not_saved")
            specific["additionalContext"] = "\n".join(filter(None, (
                specific.get("additionalContext"), additional_context,
            )))
            return {"hookSpecificOutput": specific}

        return post_tool_use

    def _make_external_failure_hook(self, remote_mcp: tuple[str, ...] = ()):
        async def failed(input_data, tool_use_id, context):
            del tool_use_id, context
            source = bridge_source(input_data.get("tool_name") or "", remote_mcp)
            if source is None:
                return {}
            return {"hookSpecificOutput": {
                "hookEventName": "PostToolUseFailure",
                "additionalContext": bridge_prompt("bridge.external_error", source=source),
            }}

        return failed
