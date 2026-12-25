from __future__ import annotations

import logging
from datetime import datetime, timezone


from agent_bridge.bridge_events import BridgeEventMixin
from agent_bridge.events import AgentEventKind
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

    def publish_proxy_egress(self, request_id: str, capture: dict) -> None:
        """Ship one provider-bound proxy body to the app's turn log (TASK-502).

        Serialized now, because adapters may keep mutating the dict after
        send; posted in the background so capture never delays the model call.
        """
        if not self._app_api_url or not self._proxy_request_sessions.get(request_id):
            return
        import asyncio
        import json

        seqs = self.__dict__.setdefault("_proxy_egress_seq", {})
        seqs[request_id] = seq = seqs.get(request_id, 0) + 1
        payload = {
            **{k: v for k, v in capture.items() if k != "body"},
            "request_id": request_id,
            "seq": seq,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "body_json": json.dumps(capture.get("body"), ensure_ascii=False, default=str),
        }
        task = asyncio.get_running_loop().create_task(self._post_proxy_egress(payload))
        pending = self.__dict__.setdefault("_proxy_egress_tasks", set())
        pending.add(task)
        task.add_done_callback(pending.discard)

    async def _post_proxy_egress(self, payload: dict) -> None:
        import httpx
        from agent_bridge.shared_tls import shared_tls

        try:
            async with httpx.AsyncClient(verify=shared_tls(), timeout=30) as client:
                resp = await client.post(
                    f"{self._app_api_url}/v1/turn-logs/egress", json=payload,
                )
            if resp.status_code >= 400:
                logger.warning(
                    "Proxy egress capture rejected request_id=%s: %s %s",
                    payload["request_id"], resp.status_code, resp.text[:200],
                )
        except Exception:
            logger.warning(
                "Proxy egress capture failed request_id=%s", payload["request_id"],
                exc_info=True,
            )

    def publish_proxy_status(self, request_id: str, status: dict) -> None:
        """Bridge an in-process proxy status onto the active Redis run."""
        session_key = self._proxy_request_sessions.get(request_id)
        if not session_key:
            logger.debug(
                "Dropping proxy status for inactive request_id=%s", request_id
            )
            return
        if status.get("state") == "provider_cost":
            # TASK-2751: provider-reported USD per upstream request, summed
            # per turn and applied to the result's total_cost_usd.
            costs = self.__dict__.setdefault("_proxy_reported_costs", {})
            costs[request_id] = costs.get(request_id, 0.0) + float(status["cost_usd"])
            return
        cause = status.get("terminal_tool_error")
        if isinstance(cause, str) and cause:
            if not hasattr(self, "_proxy_tool_errors"):
                self._proxy_tool_errors = {}
            self._proxy_tool_errors[request_id] = cause
        # TASK-1074: the request's phase tracker is the single owner of turn
        # phase; it dedups and stamps phase/since on the same event kind.
        tracker = getattr(self, "_turn_phase_trackers", {}).get(request_id)
        if tracker is not None:
            tracker.on_proxy_status(status)
            return
        if status.get("state") == "waiting":
            # TASK-1079: only a phase tracker can use "a new request began";
            # alone it is a no-op signal and would overwrite real status.
            return
        attempt = status.get("attempt")
        seq = int(attempt) if isinstance(attempt, int) else 0
        self._publish_event(
            request_id,
            session_key,
            seq,
            kind=AgentEventKind.UPSTREAM_STATUS,
            text=str(status.get("message") or "Upstream status changed."),
            extra_raw={"upstream_status": dict(status)},
        )
