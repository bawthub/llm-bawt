"""The context limits the Claude Code CLI itself reports (TASK-3780).

The finished meter shows the CLI's own window and auto-compact point. The live
meter used to work its limit out from the model catalog, so a wrong catalog row
made the number jump when a turn ended. Both now use what the CLI reported.

The limits depend only on the model and the compact setting, so one answer
serves every later turn. Until a model has one, the turn asks its own CLI as
soon as the session starts, well before the first usage event.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

LimitsKey = tuple[str, int | None]


def limits_from_native(native: object) -> dict[str, Any] | None:
    """Usage fields from a CLI context report; ``None`` when it has no window."""
    if not isinstance(native, dict):
        return None
    window = native.get("maxTokens")
    if isinstance(window, bool) or not isinstance(window, (int, float)) or window <= 0:
        return None
    return {
        "context_window": int(window),
        "auto_compact_enabled": native.get("isAutoCompactEnabled"),
        "auto_compact_threshold": native.get("autoCompactThreshold"),
    }


class TurnNativeLimits:
    """One turn's view of the bridge-wide ``{(model, compact setting): limits}``."""

    def __init__(self, known: dict[LimitsKey, dict], model: str, compact_threshold: int | None):
        self._known = known
        self._key: LimitsKey = (model, compact_threshold)
        self._read: asyncio.Task | None = None

    @property
    def current(self) -> dict[str, Any] | None:
        return self._known.get(self._key)

    def record(self, native: object) -> None:
        """Keep the newest report; an unusable one never replaces a good one."""
        limits = limits_from_native(native)
        if limits is not None:
            self._known[self._key] = limits

    def apply(self, usage: dict | None) -> dict | None:
        """Put the reported limits on a usage payload that describes the context."""
        if not usage or not self.current or "context_window" not in usage:
            return usage
        return {**usage, **self.current}

    def start_read(self, read: Callable[[], Awaitable[dict | None]]) -> None:
        """Ask the CLI in the background, once, when nothing is known yet."""
        if self.current is not None or self._read is not None:
            return

        async def _run() -> None:
            self.record(await read())

        self._read = asyncio.create_task(_run())

    def stop_read(self) -> None:
        if self._read is not None:
            self._read.cancel()
