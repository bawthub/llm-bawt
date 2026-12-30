"""One ``chat.send`` turn: what outlives a retry of its CLI run."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from agent_bridge.abort_contract import aborted_terminal_raw
from agent_bridge.bridge_prompts import refresh_bridge_prompts
from agent_bridge.events import AgentEventKind
from agent_bridge.maintenance import is_compact_command
from agent_bridge.private_home import files_root
from agent_bridge.turn_files import prepare_turn_files, with_note, workspace_turn_files
from agent_bridge.user_scope import session_user
import llm_bawt.claude_accounts as claude_accounts

from .key_steps import KeySteps
from .route_switch import RouteSwitch
from .send_errors import classify_terminal_error
from agent_bridge.chat_command import ChatSendCommand
from .send_route import TurnRoute
from .send_session import TurnSession
from .send_stream_events import StreamBlockState
from .send_usage import LiveUsagePublisher
from .turn_phase import TurnPhaseTracker

logger = logging.getLogger("claude_code_bridge.bridge")


def _user_content(message: str, attachments: list[dict]) -> str | list[dict]:
    """The prompt: multimodal when images are attached."""
    if not attachments:
        return message
    content: list[dict] = [{"type": "text", "text": message}]
    for att in attachments:
        data = att.get("content", "")
        if data:
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": att.get("mimeType", "image/png"),
                    "data": data,
                },
            })
    logger.info("Multimodal prompt: %d text + %d images", 1, len(attachments))
    return content


class SendTurn:
    """The turn's published output, route and session.

    ``seq`` numbers every event of the turn. Bridge helpers take it and return
    the last number they used, so callers assign it back.
    """

    route: TurnRoute
    session: TurnSession

    def __init__(self, bridge: Any, req: ChatSendCommand, message: str) -> None:
        self.bridge = bridge
        self.req = req
        self.message = message
        self.request_id = req.request_id
        self.session_key = req.session_key
        self.system_prompt = req.system_prompt
        self.user_content: str | list[dict] = message
        self.seq = 0
        # Shared with StreamBlockState; clear it in place, never rebind it.
        self.text_parts: list[str] = []
        self.stream_blocks = StreamBlockState(
            bridge, self.request_id, self.session_key, self.text_parts,
        )
        # TASK-1074: transient turn phase (waiting/reasoning/compacting/…);
        # registered so in-process proxy statuses route through it too.
        self.phase = TurnPhaseTracker(self._publish_phase, model=req.model)
        bridge.proxy.phases[self.request_id] = self.phase
        self.actual_model: str = req.model  # updated from SystemMessage if available
        # Map tool_use_id -> tool name (the SDK's ToolResultBlock doesn't echo
        # the name, only the id) so we can recognise a Playwright screenshot
        # result and persist its image instead of letting the inline base64
        # ride in the model context forever.
        self.tool_names: dict[str, str] = {}
        self.tool_arguments: dict[str, dict] = {}
        # {asset_id, kind} refs for screenshots persisted to the media store
        # during this turn; stamped onto the terminal ASSISTANT_DONE event so
        # the app can attach them to the bot's reply message.
        self.screenshot_assets: list[dict] = []
        # Canonical upload-response envelopes keyed by SDK tool_use_id. The
        # PostToolUse hook fills this before the model resumes so it receives
        # curlable Garage URLs; the later UserMessage observer reuses the same
        # upload for TOOL_END/history instead of uploading duplicate bytes.
        self.screenshot_artifacts: dict[str, list[dict]] = {}
        # Outlives a retry: what a failed run read is still in the transcript.
        self.key_steps = KeySteps()
        self.interrupted_usage: dict | None = None
        self.live_usage: LiveUsagePublisher | None = None
        # Set once the turn moves to the bot's fallback route (TASK-4798).
        self.route_switch: RouteSwitch | None = None
        # This send already published its terminal event (ASSISTANT_DONE or
        # ERROR); a later cancel must not add a cancelled one.
        self.terminal_published = False
        self.cancel_event: asyncio.Event | None = None
        self.use_route(TurnRoute.plan(bridge, req.model, req.access_path))

    def use_route(self, route: TurnRoute) -> None:
        self.route = route
        if route.use_proxy:
            self.bridge.proxy.sessions[self.request_id] = self.session_key

    @property
    def cancelled(self) -> bool:
        return self.cancel_event is not None and self.cancel_event.is_set()

    async def open(self, *, reset: bool) -> None:
        """Resolve the credential, prompt and SDK session before the first run."""
        bridge, req = self.bridge, self.req
        # TASK-3368: every attachment is saved for the agent's file tools;
        # only images go to the model inline, the rest is just a path.
        attachments, files_note = await prepare_turn_files(
            req.attachments, *(workspace_turn_files() if req.workspace_key else (
                self.request_id, files_root("claude", req.bot_slug, req.private_session))))
        self.message = with_note(self.message, files_note)
        if req.computer_locked and is_compact_command(self.message) and "@" in self.message:
            # A command can't go to the CLI verbatim, and the CLI reads the
            # file behind an "@/path" in one, so it runs without its text.
            self.message = "/compact"
        # Unknown/inconsistent access paths fail here, before any SDK work.
        self.route = self.route.resolve(req.access_path_provider)
        # Inject MCP tool context so Claude passes the right identifiers.
        # Body comes from the registry (TASK-490); separator added here.
        await refresh_bridge_prompts(bridge._app_api_url)
        if self.system_prompt and bridge._mcp_servers and req.bot_slug:
            mcp_ctx = await bridge._get_mcp_tool_context(
                req.bot_slug, session_user(self.session_key, req.user_id),
            )
            self.system_prompt += f"\n\n{mcp_ctx}"
        self.session = await TurnSession.open(bridge, req, self.route.model, reset=reset)
        self.user_content = _user_content(self.message, attachments)
        # Pull (or create) the cooperative cancel event for this session so a
        # chat.abort that arrives mid-loop is observed at the next message
        # boundary — without waiting for `task.cancel()` to fire CancelledError
        # at the next `await` (which can be tens of seconds inside a tool call).
        if self.session_key:
            self.cancel_event = bridge._session_queue.cancel_event(self.session_key)

    def publish(self, kind: AgentEventKind, **fields: Any) -> None:
        self.seq += 1
        self.bridge._publish_event(
            self.request_id, self.session_key, self.seq, kind=kind, **fields,
        )

    def _publish_phase(self, text: str, status: dict) -> None:
        self.publish(
            AgentEventKind.UPSTREAM_STATUS, text=text, extra_raw={"upstream_status": status},
        )

    def cancelled_raw(self) -> dict:
        # TASK-1231B: a host-shutdown cancel is stamped so the app can
        # retry it; an abort/cancel RPC keeps the historical shape.
        return aborted_terminal_raw(
            self.bridge._session_queue.cancel_cause(self.session_key, self.request_id)
        )

    def forget_tools(self) -> None:
        """A retry from scratch must not count an earlier run's uploads."""
        self.tool_names.clear()
        self.tool_arguments.clear()
        self.screenshot_assets.clear()
        self.screenshot_artifacts.clear()

    def publish_failure(self, error: Exception) -> None:
        text, raw = classify_terminal_error(
            error,
            direct_anthropic=self.route.claude_subscription,
            proxy_provider=self.route.proxy_provider,
            proxy_tool_error=self.bridge.proxy.tool_errors.get(self.request_id),
            subscription_provider=(
                claude_accounts.provider_for_access_path(self.route.access_path) or "claude"
            ),
        )
        self.publish(
            AgentEventKind.ERROR, text=text, token_usage=self.usage_so_far(), extra_raw=raw,
        )
        self.terminal_published = True

    def usage_so_far(self) -> dict | None:
        """What the turn used, when it ends between runs or without a result."""
        usage = self.interrupted_usage
        return self.live_usage.with_totals(usage) if self.live_usage is not None else usage


__all__ = ["SendTurn"]
