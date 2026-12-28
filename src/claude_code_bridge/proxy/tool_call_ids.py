"""One unique id per tool call, whatever the upstream host sends (TASK-4648).

Some hosts derive the id from the call (``call_0_<hash of the arguments>``) or
count from zero in each conversation (``functions.Bash:0``). The transcript,
saved tool calls and approval requests all key on that id, so a repeat lands on
the earlier call: its result is read as the old one, and its approval as the
request already decided.

Every tool_use block therefore leaves the proxy with a fresh tail on its id.
On the way back up the tail comes off again, so a host sees the ids it issued;
only a repeat gets a new id there, because two calls sharing one can't be told
apart by the model either. The mapping depends on message order alone, so a
growing conversation keeps the same prefix and its prompt cache.
"""
from __future__ import annotations

import json
import re
import uuid
from typing import Any

from . import sse_frames as frames
from .apply_patch import PATCH_MEMBER_ID

_TAIL = re.compile(r"^(?P<upstream>.*)__u(?P<nonce>[0-9a-f]{16})$", re.DOTALL)


def with_unique_id(tool_start_frame: bytes) -> bytes:
    """The same ``content_block_start`` frame, its tool_use id made unique."""
    payload = json.loads(b"\n".join(
        line[5:].lstrip() for line in tool_start_frame.splitlines() if line.startswith(b"data:")))
    block = payload["content_block"]
    block["id"] = f"{block.get('id') or 'call'}__u{uuid.uuid4().hex[:16]}"
    return frames.sse(payload)


def with_upstream_ids(body: dict[str, Any]) -> dict[str, Any]:
    """The request with the host's own ids back; ``body`` is left untouched."""
    used: set[str] = set()
    upstream: dict[str, str] = {}
    patches: dict[str, tuple[str, int, str]] = {}  # host id → (id sent, last member, member count)
    messages: list[Any] = []

    def unused(original: str, nonce: str) -> str:
        return f"call_{nonce}" if original in used else original

    def host_id(call_id: str) -> str:
        tail = _TAIL.match(call_id)
        original = tail["upstream"] if tail else call_id
        patch = PATCH_MEMBER_ID.match(original)
        call = patch["call"] if patch else original
        if not tail:
            used.add(call)
            patches.pop(call, None)
            return call_id
        if not patch or patch["i"] is None:
            sent = unused(call, tail["nonce"])
            patches.pop(call, None)
        else:
            # One patch is one call to the host, so its files share an id. They
            # arrive in order: a file number that doesn't go up is a new patch.
            index, count = int(patch["i"]), patch["n"]
            current = patches.get(call)
            if current and current[1] < index and current[2] == count:
                sent = current[0]
            else:
                sent = unused(call, tail["nonce"])
            patches[call] = (sent, index, count)
        used.add(sent)
        return sent + original[len(call):]

    for message in body.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, list):
            messages.append(message)
            continue
        blocks = []
        for block in content:
            kind = block.get("type") if isinstance(block, dict) else None
            if kind == "tool_use" and isinstance(block.get("id"), str):
                call_id = block["id"]
                sent_id = host_id(call_id)
                if sent_id != call_id:
                    upstream[call_id] = sent_id
                    block = {**block, "id": sent_id}
            elif kind == "tool_result" and block.get("tool_use_id") in upstream:
                block = {**block, "tool_use_id": upstream[block["tool_use_id"]]}
            blocks.append(block)
        messages.append({**message, "content": blocks})
    return {**body, "messages": messages} if upstream else body
