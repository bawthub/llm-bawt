"""Bridge run events -> the items a turn's stream yields.

:class:`RunEventTranslator` folds one run's events into stream items and the
run's accumulated result. It writes nothing: approval, steer, reset and exit
records belong to ``AgentBridgeBackend``. A fresh run and a run picked up again
after an app restart both read through it.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from agent_bridge.abort_contract import abort_cause_of
from agent_bridge.events import AgentEventKind

from .upstream_status import upstream_status_queue_item

logger = logging.getLogger(__name__)

StreamItem = str | dict[str, Any]


@dataclass
class AgentToolCall:
    """One tool invocation extracted from an agent-bridge response."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    display_name: str = ""  # friendly name for UI (e.g. first word of exec command)
    result: Any | None = None
    tool_use_id: str | None = None

    def __post_init__(self):
        if not self.display_name:
            self.display_name = _friendly_tool_name(self.name, self.arguments)


class AgentTurnError(RuntimeError):
    """A bridge ERROR terminal, carrying its structured code (TASK-2836)."""

    def __init__(self, message: str, *, error_code: str | None = None,
                 provider: str | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code if isinstance(error_code, str) and error_code else None
        self.provider = provider if isinstance(provider, str) and provider else None

    @classmethod
    def from_event(cls, backend: str, event) -> AgentTurnError:
        meta = event_meta(event)
        return cls(f"{backend} error: {event.text}",
                   error_code=meta.get("error_code"), provider=meta.get("provider"))


def _friendly_tool_name(name: str, arguments: dict[str, Any]) -> str:
    if name == "exec":
        cmd = arguments.get("command", "")
        if cmd:
            first_word = cmd.split()[0] if cmd.split() else name
            first_word = first_word.rsplit("/", 1)[-1]
            return first_word
    return name


def event_meta(event) -> dict[str, Any]:
    """The event's raw payload, or an empty dict when it carries none."""
    return event.raw if isinstance(event.raw, dict) else {}


def steer_lifecycle_item(meta: dict[str, Any], *, message_id: str, state: str, proof: Any) -> dict[str, Any]:
    """The stream item for a steer whose records are already settled."""
    return {
        "event": "steer_lifecycle", "message_id": message_id,
        "state": state, "origin": meta.get("origin"),
        "proof": proof,
        "run_request_id": meta.get("run_request_id"),
        "steer_rpc_id": meta.get("steer_rpc_id"),
        # TASK-3806: the waiting row's controls.
        **{k: meta[k] for k in ("user_authored", "can_escalate", "can_cancel") if k in meta},
    }


class RunEventTranslator:
    """One run's events, in order, as stream items plus the run's result.

    ``stamp_tools`` puts the event's own time on tool items, for a run read
    back from its retained stream rather than live.
    """

    def __init__(self, backend: str, request_id: str, *, stamp_tools: bool = False) -> None:
        self.backend = backend
        self.request_id = request_id
        self.stamp_tools = stamp_tools
        self.started_at = time.time()
        self.text_parts: list[str] = []
        self.tool_calls: list[AgentToolCall] = []
        self.token_usage: dict[str, Any] = {}
        self.upstream_model = ""
        self.finish_reason: str | None = None  # why the model stopped, when the bridge says
        self.terminal_seen = False  # the run finished on its own (TASK-1286 detach)
        # A bridge ERROR. Raised by the reader only after the run is drained,
        # so tool/file events queued before it still persist.
        self.error: AgentTurnError | None = None

    @property
    def text(self) -> str:
        return "".join(self.text_parts)

    def translate(self, event) -> list[StreamItem]:
        """The items ``event`` adds to the stream, in order."""
        handler = self._HANDLERS.get(event.kind)
        return handler(self, event) if handler is not None else []

    # ── text, usage and the end of the run ──────────────────────────────────

    def _assistant_delta(self, event) -> list[StreamItem]:
        delta = event.text or ""
        if not delta:
            return []
        if not self.text_parts:
            logger.debug(
                "%s first-token latency: %.1fms request_id=%s",
                self.backend, (time.time() - self.started_at) * 1000, self.request_id,
            )
        self.text_parts.append(delta)
        return [delta]

    def _reasoning_delta(self, event) -> list[StreamItem]:
        # Model reasoning ("thinking"), as a dict item and NOT a str, so
        # downstream text accumulation (progress.text) never sees it
        # and it cannot leak into the saved message. It does not count as
        # answer text or as first-token latency (TASK-301).
        if not event.text:
            return []
        return [{"event": "reasoning", "text": event.text, "provider": event.provider}]

    def _set_usage(self, usage: dict[str, Any]) -> None:
        self.token_usage = dict(usage)

    def _usage_update(self, event) -> list[StreamItem]:
        if not event.token_usage:
            return []
        # The same final snapshot must reach the run's result, not just the
        # live queue. It can follow ASSISTANT_DONE, whose unenriched usage it
        # then replaces.
        self._set_usage(event.token_usage)
        return [{"event": "live_usage", "token_usage": event.token_usage, "model": event.model}]

    def _assistant_done(self, event) -> list[StreamItem]:
        items: list[StreamItem] = []
        self.finish_reason = event_meta(event).get("finish_reason")
        if event_meta(event).get("end_reason") == "aborted":
            # TASK-1231B: carry the bridge's machine cause (host_shutdown) to
            # the turn row; None otherwise.
            items.append({"event": "turn_cancelled", "abort_cause": abort_cause_of(event.raw)})
        # Capture actual upstream model if provided
        if event.model:
            self.upstream_model = event.model
            items.append({"event": "metadata", "upstream_model": event.model})
        # Forward token usage / context window so the SSE generator can surface
        # it on turn_complete for the chat UI's per-bubble usage pill.
        if event.token_usage:
            self._set_usage(event.token_usage)
            items.append({"event": "token_usage", "token_usage": event.token_usage})
        # Media the bridge persisted during the turn (e.g. Playwright
        # screenshots): forward the {asset_id, kind} refs so the app can attach
        # them to this assistant reply.
        if event.attachments:
            items.append({"event": "attachments", "attachments": event.attachments})
        missing = self._missing_text(event.text or "")
        if missing:
            items.append(missing)
        return items

    def _missing_text(self, done_text: str) -> str:
        """The part of the complete reply not already streamed as deltas.

        Critical for tool-heavy turns, where the final synthesis text only
        appears in ASSISTANT_DONE.
        """
        accumulated = self.text
        if done_text.startswith(accumulated):
            extra = done_text[len(accumulated):]
            if not extra.strip():
                return ""
            self.text_parts.append(extra)
            logger.info(
                "ASSISTANT_DONE: supplemented %d chars (accumulated=%d, done=%d) request_id=%s",
                len(extra), len(accumulated), len(done_text), self.request_id,
            )
            return extra
        if len(done_text) <= len(accumulated):
            return ""
        # Deltas don't prefix-match done text. The result keeps the full done
        # text, so the DB record is correct on reload; the live stream gets
        # the tail and may repeat some content.
        logger.warning(
            "ASSISTANT_DONE: prefix mismatch, yielding full done_text (done=%d, "
            "accumulated=%d) request_id=%s",
            len(done_text), len(accumulated), self.request_id,
        )
        self.text_parts = [done_text]
        return done_text[len(accumulated):]

    def _run_terminal(self, event) -> list[StreamItem]:
        # The run's one terminal (TASK-1233 B1 source (a)).
        self.terminal_seen = True
        return []

    def _error(self, event) -> list[StreamItem]:
        self.error = AgentTurnError.from_event(self.backend, event)
        # Terminal failures can still carry a provider-reported last-iteration
        # usage snapshot (TASK-304), so the app can persist usage-so-far.
        if not event.token_usage:
            return []
        self._set_usage(event.token_usage)
        return [{"event": "token_usage", "token_usage": event.token_usage}]

    # ── tools ───────────────────────────────────────────────────────────────

    def _tool_pending(self, event) -> list[StreamItem]:
        # TASK-3378: display-only early row; the TOOL_START that follows is
        # the real call.
        item = {
            "event": "tool_pending",
            "name": event.tool_name or "unknown",
            "provider": event.provider,
            "trigger_message_id": event.trigger_message_id,
            "tool_use_id": event.tool_use_id,
            # TASK-3873: known before the real start.
            "response_id": event_meta(event).get("response_id") or None,
        }
        # TASK-3670: args the model is still writing.
        if event.tool_arguments:
            item["arguments"] = event.tool_arguments
        return [self._stamped(item, event)]

    def _tool_withdrawn(self, event) -> list[StreamItem]:
        return [{"event": "tool_withdrawn", "tool_use_id": event.tool_use_id}]

    def _stamped(self, item: dict[str, Any], event) -> dict[str, Any]:
        if self.stamp_tools:
            item["ts"] = event.timestamp.timestamp()
        return item

    def _tool_start(self, event) -> list[StreamItem]:
        call = AgentToolCall(
            name=event.tool_name or "unknown",
            arguments=event.tool_arguments or {},
            tool_use_id=event.tool_use_id,
        )
        self.tool_calls.append(call)
        logger.debug("%s tool event: %s", self.backend, call.display_name)
        meta = event_meta(event)
        return [self._stamped({
            "event": "tool_call",
            "name": call.display_name,
            "arguments": call.arguments,
            "provider": event.provider,
            # Forward bridge-stamped originating user-msg UUID so the SSE
            # emitter doesn't have to fall back to request-scope state.
            "trigger_message_id": event.trigger_message_id,
            # Forward the SDK tool_use id (toolu_…) so the unified tool_start
            # event can stamp it on the live activity card. AskUserQuestion's
            # inline picker pairs the card to its pending-question row by this
            # id; without it the live card can't match and the picker only
            # appears on reload.
            "tool_use_id": event.tool_use_id,
            # Parent Agent/Workflow tool_use_id when this call is a sub-agent's
            # inner activity, so the UI nests it under the parent card
            # (TASK-344). None otherwise.
            "parent_tool_use_id": event.parent_tool_use_id,
            # TASK-1095: backend will report execution start.
            "exec_tracked": bool(meta.get("exec_tracked")),
            # TASK-2110: provider id of the LLM response that requested this
            # call (None = unknown).
            "response_id": meta.get("response_id") or None,
        }, event)]

    def _call_for(self, tool_use_id: str | None) -> AgentToolCall:
        # Match completion to its start by the stable SDK tool_use id. Parallel
        # calls need not finish LIFO.
        if tool_use_id:
            for call in reversed(self.tool_calls):
                if call.tool_use_id == tool_use_id:
                    return call
        return self.tool_calls[-1]

    def _tool_end(self, event) -> list[StreamItem]:
        if not self.tool_calls:
            return []
        # The bridge may not include an actual result; use a placeholder so the
        # SSE handler always sees a non-None result.
        result = event.tool_result if event.tool_result is not None else "(completed)"
        call = self._call_for(event.tool_use_id)
        call.result = result
        return [self._stamped({
            "event": "tool_result",
            "name": call.display_name,
            "arguments": call.arguments,
            "result": result,
            "tool_result_payload": event.tool_result_payload,
            "provider": event.provider,
            "trigger_message_id": event.trigger_message_id,
            "tool_use_id": event.tool_use_id,
            # The SDK failure flag (bridge-stamped tool_error), so the
            # published tool_end can persist is_error and light the red ring.
            "is_error": event.tool_error,
            # Parent Agent/Workflow tool_use_id for nesting sub-agent tool
            # results under the parent card (TASK-344). None for top-level.
            "parent_tool_use_id": event.parent_tool_use_id,
            # Media refs the bridge persisted for THIS tool call, so the UI can
            # render them inline in the tool card immediately (TASK-483). The
            # end-of-turn ASSISTANT_DONE attachments still back history/reload.
            "attachments": event.attachments or None,
        }, event)]

    def _tool_executing(self, event) -> list[StreamItem]:
        # TASK-1095: execution start (after queueing and any approval wait).
        # Timing-only; never a tool row of its own.
        if not event.tool_use_id:
            return []
        return [{
            "event": "tool_executing",
            "tool_use_id": event.tool_use_id,
            "name": event.tool_name,
            "ts": event.timestamp.timestamp(),
        }]

    def _await_tool_result(self, event) -> list[StreamItem]:
        # The claude-code bridge has paused the SDK on an interactive tool call
        # (AskUserQuestion). The frontend renders a picker and POSTs the user's
        # answer to /v1/chat/tool-result, which fans out a chat.tool_result
        # Redis command back to the bridge; that resolves the pending Future
        # and the SDK turn continues.
        return [{
            "event": "await_tool_result",
            "tool_name": event.tool_name or "",
            "tool_use_id": event.tool_use_id or "",
            "arguments": event.tool_arguments or {},
            "session_key": event.session_key,
            "provider": event.provider,
            "trigger_message_id": event.trigger_message_id,
            "live_deadline": event_meta(event).get("live_deadline"),
        }]

    def _approval_required(self, event) -> list[StreamItem]:
        # TASK-292: an approval-gated tool policy matched. The bridge denied
        # the call and ended the turn; the app persists a
        # tool_approval_requests row and surfaces an Approve/Deny card. The
        # user's decision comes back via /v1/chat/approvals/{id}/resolve, which
        # grants the bridge a one-shot allow and the client dispatches a
        # continuation turn.
        meta = event_meta(event)
        return [{
            "event": "approval_required",
            "tool_name": event.tool_name or "",
            "tool_use_id": event.tool_use_id or "",
            "arguments": event.tool_arguments or {},
            "session_key": event.session_key,
            "provider": event.provider,
            "trigger_message_id": event.trigger_message_id,
            "policy_id": meta.get("policy_id"),
            "severity": meta.get("severity") or "medium",
            "category": meta.get("category"),
            "subject": meta.get("subject") or "",
            "prompt": meta.get("prompt") or "",
            "grant_key": meta.get("grant_key") or "",
        }]

    def _tool_preapproved(self, event) -> list[StreamItem]:
        # TASK-305: a previously gated tool was re-attempted on this
        # continuation turn and consumed a live one-shot grant. The UI marks
        # that specific tool card as pre-approved (gold/lock).
        meta = event_meta(event)
        return [{
            "event": "tool_preapproved",
            "tool_name": event.tool_name or "",
            "tool_use_id": event.tool_use_id or "",
            "provider": event.provider,
            "trigger_message_id": event.trigger_message_id,
            "policy_id": meta.get("policy_id"),
            "severity": meta.get("severity") or "medium",
            "grant_key": meta.get("grant_key") or "",
        }]

    def _file_changed(self, event) -> list[StreamItem]:
        file_data = event_meta(event).get("file")
        if not isinstance(file_data, dict):
            return []
        return [{
            "event": "file_changed",
            "file": file_data,
            "tool_name": event.tool_name,
            "arguments": event.tool_arguments or {},
            "tool_use_id": event.tool_use_id,
            "trigger_message_id": event.trigger_message_id,
        }]

    # ── model responses and sub-agents ──────────────────────────────────────

    def _upstream_status(self, event) -> list[StreamItem]:
        return [upstream_status_queue_item(event)]

    def _llm_response(self, event) -> list[StreamItem]:
        # TASK-2110: per-response identity + usage record.
        meta = event_meta(event)
        return [{"event": "llm_response", **meta}] if meta.get("response_id") else []

    def _subagent_started(self, event) -> list[StreamItem]:
        # TASK-344: sub-agent spawned by Agent/Workflow tool.
        meta = event_meta(event)
        return [{
            "event": "subagent_started",
            "task_id": meta.get("task_id", ""),
            "description": meta.get("description", ""),
            "task_type": meta.get("task_type"),
            "tool_use_id": event.tool_use_id,
            "provider": event.provider,
            "trigger_message_id": event.trigger_message_id,
        }]

    def _subagent_progress(self, event) -> list[StreamItem]:
        meta = event_meta(event)
        return [{
            "event": "subagent_progress",
            "task_id": meta.get("task_id", ""),
            "description": meta.get("description", ""),
            "last_tool_name": event.tool_name,
            "status": meta.get("status"),
            "usage": meta.get("usage"),
            "failure": meta.get("failure"),
            "tool_use_id": event.tool_use_id,
            "provider": event.provider,
            "trigger_message_id": event.trigger_message_id,
        }]

    def _subagent_done(self, event) -> list[StreamItem]:
        meta = event_meta(event)
        return [{
            "event": "subagent_done",
            "task_id": meta.get("task_id", ""),
            "status": meta.get("status", "completed"),
            "summary": event.text or "",
            "usage": meta.get("usage"),
            "failure": meta.get("failure"),
            "tool_use_id": event.tool_use_id,
            "provider": event.provider,
            "trigger_message_id": event.trigger_message_id,
        }]

    _HANDLERS = {
        AgentEventKind.ASSISTANT_DELTA: _assistant_delta,
        AgentEventKind.REASONING_DELTA: _reasoning_delta,
        AgentEventKind.USAGE_UPDATE: _usage_update,
        AgentEventKind.ASSISTANT_DONE: _assistant_done,
        AgentEventKind.RUN_TERMINAL: _run_terminal,
        AgentEventKind.ERROR: _error,
        AgentEventKind.TOOL_PENDING: _tool_pending,
        AgentEventKind.TOOL_WITHDRAWN: _tool_withdrawn,
        AgentEventKind.TOOL_START: _tool_start,
        AgentEventKind.TOOL_END: _tool_end,
        AgentEventKind.TOOL_EXECUTING: _tool_executing,
        AgentEventKind.AWAIT_TOOL_RESULT: _await_tool_result,
        AgentEventKind.APPROVAL_REQUIRED: _approval_required,
        AgentEventKind.TOOL_PREAPPROVED: _tool_preapproved,
        AgentEventKind.FILE_CHANGED: _file_changed,
        AgentEventKind.UPSTREAM_STATUS: _upstream_status,
        AgentEventKind.LLM_RESPONSE: _llm_response,
        AgentEventKind.SUBAGENT_STARTED: _subagent_started,
        AgentEventKind.SUBAGENT_PROGRESS: _subagent_progress,
        AgentEventKind.SUBAGENT_DONE: _subagent_done,
    }
