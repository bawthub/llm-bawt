"""Streaming content-block state and event publication for Claude send turns."""

from __future__ import annotations

import time

from agent_bridge.events import AgentEventKind
from agent_bridge.partial_json import parse_partial_object

from .narration import is_narration
from .send_boundaries import separator_before_new_block

# TASK-3670: how often the tool box gets the args the model is still writing,
# and the input size past which the preview stops (the box already shows a
# screenful; TOOL_START still carries everything).
PARTIAL_ARGS_INTERVAL_S = 0.1
PARTIAL_ARGS_MAX_CHARS = 32_000


class StreamBlockState:
    """Track block boundaries across SDK frames for one send request."""

    def __init__(self, bridge, request_id: str, session_key: str, text_parts: list[str]):
        self.bridge = bridge
        self.request_id = request_id
        self.session_key = session_key
        self.text_parts = text_parts
        self.reasoning_tail = ""
        self.current_tool_name: str | None = None
        self.current_tool_id: str | None = None
        self.current_tool_input = ""
        self._partial_args_at = 0.0
        self._partial_args: dict | None = None
        # TASK-3873: the model response being streamed. The early tool row names
        # it, so the UI draws that response's divider with the row, not above it
        # once the real start arrives.
        self._response_id: str | None = None
        # TASK-4102: only the signature, which ends a thinking block, says whether
        # the block is a line for the user, so its text is held until the block
        # closes. Models that never narrate this way keep streaming live.
        self._may_narrate = False
        self._held_thinking: str | None = None
        self._signature = ""

    def _pending_raw(self) -> dict | None:
        return {"response_id": self._response_id} if self._response_id else None

    def on_event(self, event: dict, seq: int) -> tuple[int, bool]:
        """Publish deltas and return the sequence and model-side-effect flag."""
        event_type = event.get("type", "")
        model_side_effects = False
        if event_type == "message_start":
            message = event.get("message")
            response_id = message.get("id") if isinstance(message, dict) else None
            self._response_id = response_id if isinstance(response_id, str) and response_id else None
            model = message.get("model") if isinstance(message, dict) else None
            self._may_narrate = isinstance(model, str) and model.startswith("claude-")
            self._held_thinking = None

        elif event_type == "content_block_delta":
            delta = event.get("delta", {})
            if delta.get("type") == "text_delta":
                text = delta.get("text", "")
                if text:
                    model_side_effects = True
                    seq = self._publish_text(text, seq)
            elif delta.get("type") == "thinking_delta":
                # Reasoning belongs in its own lane, never the final answer.
                thinking = delta.get("thinking", "")
                if thinking:
                    model_side_effects = True
                    if self._held_thinking is not None:
                        self._held_thinking += thinking
                    else:
                        seq = self._publish_thinking(thinking, seq)
            elif delta.get("type") == "signature_delta":
                self._signature += delta.get("signature") or ""
            elif delta.get("type") == "input_json_delta":
                self.current_tool_input += delta.get("partial_json", "")
                seq = self._publish_partial_args(seq)

        elif event_type == "content_block_start":
            block = event.get("content_block", {})
            if block.get("type") == "thinking":
                self._signature = ""
                if self._may_narrate:
                    self._held_thinking = ""
                else:
                    seq = self._separate_thinking(seq)
            elif block.get("type") == "tool_use":
                model_side_effects = True
                self.current_tool_name = block.get("name", "unknown")
                self.current_tool_id = block.get("id") or None
                self.current_tool_input = ""
                self._partial_args_at = 0.0
                self._partial_args = None
                # TASK-3378: show the row now; TOOL_START fills in the args
                # once the model finishes writing them (can take 10+ s).
                if block.get("id"):
                    seq += 1
                    self.bridge._publish_event(
                        self.request_id, self.session_key, seq,
                        kind=AgentEventKind.TOOL_PENDING,
                        tool_name=self.current_tool_name,
                        tool_use_id=block.get("id"),
                        extra_raw=self._pending_raw(),
                    )
            elif block.get("type") == "text":
                seq = self._separate_text(seq)

        elif event_type == "content_block_stop":
            held, self._held_thinking = self._held_thinking, None
            if held:
                if is_narration(self._signature):
                    seq = self._publish_text(held, self._separate_text(seq))
                else:
                    seq = self._publish_thinking(held, self._separate_thinking(seq))
            if self.current_tool_name:
                self.current_tool_name = None
                self.current_tool_id = None
                self.current_tool_input = ""
                self._partial_args = None

        return seq, model_side_effects

    def _publish_text(self, text: str, seq: int) -> int:
        self.text_parts.append(text)
        self.bridge._publish_event(
            self.request_id, self.session_key, seq + 1,
            kind=AgentEventKind.ASSISTANT_DELTA,
            text=text,
        )
        return seq + 1

    def _separate_text(self, seq: int) -> int:
        """Each new text block needs a real streamed separator so the final
        message and tool text offsets agree with the UI."""
        separator = separator_before_new_block(self.text_parts[-1] if self.text_parts else "")
        return self._publish_text(separator, seq) if separator else seq

    def _publish_thinking(self, text: str, seq: int) -> int:
        self.reasoning_tail = text
        self.bridge._publish_event(
            self.request_id, self.session_key, seq + 1,
            kind=AgentEventKind.REASONING_DELTA,
            text=text,
        )
        return seq + 1

    def _separate_thinking(self, seq: int) -> int:
        separator = separator_before_new_block(self.reasoning_tail)
        return self._publish_thinking(separator, seq) if separator else seq

    def _publish_partial_args(self, seq: int) -> int:
        """Re-send TOOL_PENDING with the args written so far (throttled)."""
        if not self.current_tool_id or len(self.current_tool_input) > PARTIAL_ARGS_MAX_CHARS:
            return seq
        now = time.monotonic()
        if self._partial_args is not None and now - self._partial_args_at < PARTIAL_ARGS_INTERVAL_S:
            return seq
        partial = parse_partial_object(self.current_tool_input)
        if not partial or partial == self._partial_args:
            return seq
        self._partial_args_at = now
        self._partial_args = partial
        seq += 1
        self.bridge._publish_event(
            self.request_id, self.session_key, seq,
            kind=AgentEventKind.TOOL_PENDING,
            tool_name=self.current_tool_name,
            tool_arguments=partial,
            tool_use_id=self.current_tool_id,
            extra_raw=self._pending_raw(),
        )
        return seq
