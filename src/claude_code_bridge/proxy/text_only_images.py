"""Leave images out of requests to a model that can't read them (TASK-3748).

An image stays in the SDK session once a tool returns it or a user attaches
it, so it is resent on every later request. A text-only model server rejects
each of those requests, which would break the conversation for good. Replacing
the image at send time also repairs a session that already holds one.
"""

from __future__ import annotations

from typing import Any

IMAGE_PLACEHOLDER = "[Image left out: this model can't read images.]"


def _is_image(block: Any) -> bool:
    return isinstance(block, dict) and block.get("type") == "image"


def _replace(content: Any) -> tuple[Any, int]:
    """Copy of a content list with its images replaced, and how many there were."""
    if not isinstance(content, list):
        return content, 0
    replaced = 0
    blocks = []
    for block in content:
        if _is_image(block):
            text = {"type": "text", "text": IMAGE_PLACEHOLDER}
            if "cache_control" in block:
                text["cache_control"] = block["cache_control"]
            block, count = text, 1
        elif isinstance(block, dict) and block.get("type") == "tool_result":
            inner, count = _replace(block.get("content"))
            if count:
                block = {**block, "content": inner}
        else:
            count = 0
        replaced += count
        blocks.append(block)
    return (blocks, replaced) if replaced else (content, 0)


def without_images(messages: Any) -> tuple[Any, int]:
    """Messages with every image replaced by a text note; the input is not changed."""
    if not isinstance(messages, list):
        return messages, 0
    replaced = 0
    result = []
    for message in messages:
        if isinstance(message, dict):
            content, count = _replace(message.get("content"))
            if count:
                message = {**message, "content": content}
                replaced += count
        result.append(message)
    return (result, replaced) if replaced else (messages, 0)
