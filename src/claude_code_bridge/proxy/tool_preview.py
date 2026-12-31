"""Show a tool call while the model is still writing it (TASK-5024).

``ToolCallGuard`` withholds every tool block until the response is known to be
whole, and the Responses translator holds arguments until it can clean them, so
nothing of a call used to reach the chat before it was finished. This sends the
chat a display-only copy over the turn's status channel. No byte of it reaches
the SDK: what runs is still only what the guard releases, once and complete.
A failure in here is logged and never reaches the response.

A response that ends any other way withdraws what it showed.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Callable

from agent_bridge.partial_json import PartialArgs

logger = logging.getLogger(__name__)

SHOWN = "tool_preview"
ENDED = "tool_preview_ended"


class ToolPreview:
    """The calls of one proxied response, as written so far."""

    def __init__(self, report: Callable[[dict[str, Any]], None]) -> None:
        self._report = report
        self._response_id: str | None = None
        self._first_index: int | None = None
        self._calls: dict[int, dict[str, Any]] = {}
        self._args: dict[int, PartialArgs] = {}
        # Blocks whose raw arguments a translator reports itself; the cleaned
        # copy that follows on the wire would double them.
        self._reported: set[int] = set()

    def observe(self, frame: bytes) -> None:
        """Follow the response's own frames, before the guard withholds them."""
        if not any(kind in frame for kind in (
                b"message_start", b"tool_use", b"input_json_delta", b"message_stop")):
            return
        try:
            payload = json.loads(b"\n".join(
                line[5:].lstrip() for line in frame.splitlines() if line.startswith(b"data:")))
            kind = payload.get("type")
            if kind == "message_start":
                self._response_id = payload["message"].get("id") or None
            elif kind == "content_block_start" and payload["content_block"]["type"] == "tool_use":
                self._start(payload["index"], payload["content_block"])
            elif (kind == "content_block_delta" and payload["delta"]["type"] == "input_json_delta"
                    and payload["index"] not in self._reported):
                self._add(payload["index"], payload["delta"]["partial_json"])
            elif kind == "message_stop":
                self._end(withdrawn=False)
        except Exception:  # display only; the guard judges malformed frames
            logger.warning("Tool preview skipped a frame", exc_info=True)

    def write(self, index: int, text: str) -> None:
        """Raw arguments a translator is holding back. The heartbeat pulls one
        step ahead, so they may arrive before the block's start was observed."""
        self._reported.add(index)
        try:
            self._add(index, text)
        except Exception:
            logger.warning("Tool preview skipped a fragment", exc_info=True)

    def withdraw(self) -> None:
        """The response failed, was replaced or was cancelled. Idempotent."""
        self._end(withdrawn=True)

    def _start(self, index: int, block: dict[str, Any]) -> None:
        if self._first_index is None:
            self._first_index = index
        self._calls[index] = {"tool_use_id": block["id"], "name": block.get("name") or "unknown"}
        early = self._args.get(index)
        self._show(index, (early and early.latest) or {})

    def _add(self, index: int, text: str) -> None:
        arguments = self._args.setdefault(index, PartialArgs()).add(text)
        if arguments and index in self._calls:
            self._show(index, arguments)

    def _show(self, index: int, arguments: dict[str, Any]) -> None:
        if self._response_id is None:
            return  # nothing to match it to the turn's own stream by
        self._report({
            "state": SHOWN,
            "response_id": self._response_id,
            # Every block before this one has already gone to the SDK.
            "first_index": self._first_index,
            "arguments": arguments,
            **self._calls[index],
        })

    def _end(self, *, withdrawn: bool) -> None:
        if not self._calls:
            return
        self._calls = {}
        self._report({"state": ENDED, "response_id": self._response_id, "withdrawn": withdrawn})
