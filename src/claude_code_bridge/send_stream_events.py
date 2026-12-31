"""Streaming content-block state and event publication for Claude send turns."""

from __future__ import annotations

from agent_bridge.events import AgentEventKind
from agent_bridge.partial_json import PartialArgs

from .narration import is_narration, may_narrate
from .proxy.tool_preview import SHOWN
from .send_boundaries import separator_before_new_block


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
        self._partial_args = PartialArgs()
        # TASK-5024: calls the proxy still holds back, by response then call id.
        # They wait here until this stream has shown everything before them.
        self._previews: dict[str, dict[str, dict]] = {}
        self._previewed: dict[str, set[str]] = {}
        self._preview_seq = 0
        self._last_closed_index = -1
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
            self._may_narrate = may_narrate(message.get("model") if isinstance(message, dict) else None)
            self._held_thinking = None
            self._last_closed_index = -1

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
                fragment = delta.get("partial_json", "")
                self.current_tool_input += fragment
                seq = self._publish_partial_args(fragment, seq)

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
                self._partial_args = PartialArgs()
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
            if isinstance(event.get("index"), int):
                self._last_closed_index = event["index"]

        if event_type in ("message_start", "content_block_stop"):
            self._show_previews()
        return seq, model_side_effects

    def on_tool_preview(self, status: dict) -> None:
        """TASK-5024: a call the proxy holds back, as written so far, or its end.

        Matched by response id: a sub-agent or a side request shares this turn's
        request id, but its response is never one this stream shows.
        """
        response_id = status["response_id"]
        if status["state"] == SHOWN:
            self._previews.setdefault(response_id, {})[status["tool_use_id"]] = status
            self._show_previews()
            return
        self._previews.pop(response_id, None)
        shown = self._previewed.pop(response_id, set())
        if status["withdrawn"]:
            for tool_use_id in sorted(shown):
                self._publish_preview(AgentEventKind.TOOL_WITHDRAWN, tool_use_id=tool_use_id)

    def _show_previews(self) -> None:
        """Show the waiting calls, once the text written before them is out."""
        waiting = self._previews.get(self._response_id or "")
        if not waiting or self._last_closed_index < next(iter(waiting.values()))["first_index"] - 1:
            return
        del self._previews[self._response_id]
        for tool_use_id, call in waiting.items():
            self._previewed.setdefault(self._response_id, set()).add(tool_use_id)
            self._publish_preview(
                AgentEventKind.TOOL_PENDING,
                tool_name=call["name"],
                tool_arguments=call["arguments"] or None,
                tool_use_id=tool_use_id,
                extra_raw=self._pending_raw(),
            )

    def _publish_preview(self, kind: AgentEventKind, **fields) -> None:
        # Published beside the turn's own sequence: numbers below zero keep
        # every event id of the run unique.
        self._preview_seq -= 1
        self.bridge._publish_event(
            self.request_id, self.session_key, self._preview_seq, kind=kind, **fields)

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

    def _publish_partial_args(self, fragment: str, seq: int) -> int:
        """Re-send TOOL_PENDING with the args written so far (throttled)."""
        partial = self._partial_args.add(fragment)
        if partial is None or not self.current_tool_id:
            return seq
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
