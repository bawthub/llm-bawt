"""What the bridge knows about the turns its in-process proxy is serving.

The proxy names a turn only by request id, so no session key travels in an HTTP
header. Everything it reports about that turn is resolved and kept here until
the turn ends.
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime, timezone
from typing import TYPE_CHECKING

import httpx

from agent_bridge.events import AgentEventKind
from agent_bridge.shared_tls import shared_tls

from .proxy.tool_preview import ENDED, SHOWN

if TYPE_CHECKING:
    from claude_agent_sdk import ClaudeAgentOptions

    from .proxy.turn_pass import TurnPasses
    from .send_stream_events import StreamBlockState
    from .turn_phase import TurnPhaseTracker

logger = logging.getLogger("claude_code_bridge.bridge")


def _nothing(_request_id: str) -> None:
    """The control used while no proxy runs."""


class ProxyRuns:
    """Per-request proxy state, keyed by request id."""

    def __init__(self, *, app_api_url: str, publish_event: Callable[..., None]) -> None:
        self._app_api_url = app_api_url
        self._publish_event = publish_event
        # TASK-270: where the CLI sends its /v1/messages calls when the model
        # belongs to a proxied provider. None when the proxy is disabled.
        self.base_url: str | None = None
        self.sessions: dict[str, str] = {}
        self.tool_errors: dict[str, str] = {}
        self.reported_costs: dict[str, float] = {}
        # TASK-1074: one tracker owns a turn's phase, proxied or not.
        self.phases: dict[str, TurnPhaseTracker] = {}
        # TASK-5024: who shows a turn's calls while the proxy holds them back.
        self.streams: dict[str, StreamBlockState] = {}
        self._egress_seq: dict[str, int] = {}
        self._egress_tasks: set[asyncio.Task] = set()
        # The request tombstone shared with the proxy.
        self.cancel: Callable[[str], None] = _nothing
        self.clear_cancel: Callable[[str], None] = _nothing
        self._passes: TurnPasses | None = None

    def connect(
        self, base_url: str, *, cancel: Callable[[str], None], clear_cancel: Callable[[str], None],
        passes: TurnPasses,
    ) -> None:
        """Use the proxy, once it listens on its port."""
        self.base_url = base_url
        self.cancel = cancel
        self.clear_cancel = clear_cancel
        self._passes = passes
        logger.info("Bridge proxy base_url set: %s", base_url)

    def turn_pass(
        self, options: ClaudeAgentOptions, *, local_answer_only: bool = False,
    ) -> AbstractContextManager[ClaudeAgentOptions]:
        """``options`` whose model calls the proxy takes until the block ends."""
        if self._passes is None or self.base_url is None:
            return nullcontext(options)
        return self._passes.turn(options, self.base_url, local_answer_only=local_answer_only)

    def forget(self, request_id: str) -> None:
        """Drop everything kept for a turn that ended."""
        self.clear_cancel(request_id)
        for state in (self.sessions, self.tool_errors, self.reported_costs, self.phases, self.streams,
                      self._egress_seq):
            state.pop(request_id, None)

    def publish_egress(self, request_id: str, capture: dict) -> None:
        """Ship one provider-bound proxy body to the app's turn log (TASK-502).

        Serialized now, because adapters may keep mutating the dict after
        send; posted in the background so capture never delays the model call.
        """
        if not self._app_api_url or not self.sessions.get(request_id):
            return
        self._egress_seq[request_id] = seq = self._egress_seq.get(request_id, 0) + 1
        payload = {
            **{k: v for k, v in capture.items() if k != "body"},
            "request_id": request_id,
            "seq": seq,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "body_json": json.dumps(capture.get("body"), ensure_ascii=False, default=str),
        }
        task = asyncio.get_running_loop().create_task(self._post_egress(payload))
        self._egress_tasks.add(task)
        task.add_done_callback(self._egress_tasks.discard)

    async def _post_egress(self, payload: dict) -> None:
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

    def publish_status(self, request_id: str, status: dict) -> None:
        """Bridge an in-process proxy status onto the active Redis run."""
        session_key = self.sessions.get(request_id)
        if not session_key:
            logger.debug(
                "Dropping proxy status for inactive request_id=%s", request_id
            )
            return
        if status.get("state") == "provider_cost":
            # TASK-2751: provider-reported USD per upstream request, summed
            # per turn and applied to the result's total_cost_usd.
            self.reported_costs[request_id] = (
                self.reported_costs.get(request_id, 0.0) + float(status["cost_usd"]))
            return
        if status.get("state") in (SHOWN, ENDED):
            stream = self.streams.get(request_id)
            if stream is not None:
                stream.on_tool_preview(status)
            return
        cause = status.get("terminal_tool_error")
        if isinstance(cause, str) and cause:
            self.tool_errors[request_id] = cause
        # TASK-1074: the request's phase tracker is the single owner of turn
        # phase; it dedups and stamps phase/since on the same event kind.
        tracker = self.phases.get(request_id)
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
