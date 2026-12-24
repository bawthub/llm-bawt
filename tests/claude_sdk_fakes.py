"""Let a fake SDK client feed the bridge the raw frames production reads."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    StreamEvent,
    SystemMessage,
    TextBlock,
    ThinkingBlock,
    ToolResultBlock,
    ToolUseBlock,
    UserMessage,
)
from claude_agent_sdk._internal.query import Query

_BLOCK_TYPES = {
    TextBlock: "text", ThinkingBlock: "thinking",
    ToolUseBlock: "tool_use", ToolResultBlock: "tool_result",
}


def _content(content: Any) -> Any:
    if isinstance(content, str):
        return content
    return [{"type": _BLOCK_TYPES[type(block)], **asdict(block)} for block in content]


def to_frame(message: Any) -> dict:
    """The CLI frame ``parse_message`` turns back into ``message``."""
    if isinstance(message, dict):
        return message
    if isinstance(message, SystemMessage):
        return {**message.data, "type": "system", "subtype": message.subtype}
    fields = asdict(message)
    if isinstance(message, StreamEvent):
        return {"type": "stream_event", **fields}
    if isinstance(message, ResultMessage):
        return {"type": "result", **fields, "modelUsage": fields["model_usage"]}
    if isinstance(message, AssistantMessage):
        return {"type": "assistant", **fields, "message": {
            "role": "assistant", "content": _content(message.content), "model": message.model,
            "usage": message.usage, "id": message.message_id, "stop_reason": message.stop_reason,
        }}
    if isinstance(message, UserMessage):
        return {"type": "user", **fields,
                "message": {"role": "user", "content": _content(message.content)}}
    raise TypeError(f"no CLI frame for {type(message).__name__}")


class MessageQuery(Query):
    """Serves ``client.receive_messages()`` as raw frames.

    Set ``client._query = MessageQuery(client)`` on a fake that yields SDK
    messages (or ready-made frames).
    """

    def __init__(self, client: Any) -> None:  # noqa: D401 - deliberately skip SDK init
        self._client = client

    async def receive_messages(self):
        async for message in self._client.receive_messages():
            yield to_frame(message)
