"""A non-executable, model-visible result for one withheld incomplete tool.

This is not a retry: the upstream sample and original tool are discarded. The
CLI returns its ordinary unknown-tool error for the reserved carrier, letting
the model generate a new call. Completed/parallel tool batches stay fail-closed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from agent_bridge.bridge_prompts import bridge_prompt

from . import sse_frames as frames

CARRIER_NAME = "ToolArgumentsIncomplete"


@dataclass
class ToolArgumentGenerationError(RuntimeError):
    tool_name: str
    held_chars: int
    cause: str
    incomplete: bool = True
    guidance: str | None = None

    def __str__(self) -> str:
        return (f"Upstream tool argument generation failed: {self.cause}; "
                f"tool={self.tool_name} held_arg_chars={self.held_chars}; tool did not run")


def carrier_allowed(body: dict, *, scan_history: bool = True) -> bool:
    """Never shadow a real tool; without a turn id, one substitution per model turn.

    TASK-2349: bridge requests pass ``scan_history=False`` because the turn-scoped
    retry registry already caps them. The history scan can't see turn boundaries:
    after a failed turn the CLI drops its error message and merges the old
    carrier's tool_result into the next prompt's user message, so the scan ran
    past the new prompt and refused every stall in the following turn.
    """
    if any(tool.get("name") == CARRIER_NAME for tool in body.get("tools", [])):
        return False
    if not scan_history:
        return True
    for message in reversed(body.get("messages", [])):
        content = message.get("content", [])
        blocks = content if isinstance(content, list) else []
        if any(block.get("type") == "tool_use" and block.get("name") == CARRIER_NAME
               for block in blocks if isinstance(block, dict)):
            return False
        if message.get("role") == "user" and not any(
            block.get("type") == "tool_result" for block in blocks if isinstance(block, dict)
        ):
            break
    return True


def recovery_frames(error: ToolArgumentGenerationError, *, index: int, call_id: str,
                    output_tokens: int = 0) -> Iterator[bytes]:
    """Replace only the withheld suffix, preserving already-forwarded indexes."""
    message = bridge_prompt(
        "bridge.incomplete_call", error=error,
        next_step=error.guidance or bridge_prompt("bridge.incomplete_call.retry"))
    yield from (
        frames.text_start(index), frames.text_delta(index, message), frames.block_stop(index),
        frames.tool_start(index + 1, call_id, CARRIER_NAME),
        frames.tool_input_delta(index + 1, "{}"), frames.block_stop(index + 1),
        frames.message_delta("tool_use", {"output_tokens": output_tokens}),
        frames.message_stop(),
    )
