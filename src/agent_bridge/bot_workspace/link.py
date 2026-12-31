"""What the bridge and the workspace say to each other.

The workspace dials the bridge, never the other way round. Its first connection waits
for work; each program it starts gets a connection of its own. Every connection opens
with one JSON line, then carries frames: a kind, a length and that many bytes.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

#: Where the workspace dials in, and where the bridge's relays find the hub.
LINK_PORT = 8791
HUB_SOCKET = Path(os.environ.get("BAWT_WORKSPACE_SOCKET", "/tmp/bawt-workspace.sock"))

#: Towards the program: what to start, the session it continues (empty: that was all),
#: its input (empty: no more), a signal.
START, SESSION, INPUT, SIGNAL = b"S", b"T", b"I", b"K"
#: From the program: output, errors, and how it ended.
OUTPUT, ERRORS, ENDED = b"O", b"E", b"X"

CHUNK = 64 * 1024
#: A start frame carries the system prompt and the MCP settings.
MAX_FRAME = 16 * 1024 * 1024


async def send(writer: asyncio.StreamWriter, kind: bytes, payload: bytes = b"") -> None:
    writer.write(kind + len(payload).to_bytes(4, "big") + payload)
    await writer.drain()


async def receive(reader: asyncio.StreamReader) -> tuple[bytes, bytes] | None:
    """The next frame, or None once the other side is gone."""
    try:
        head = await reader.readexactly(5)
        size = int.from_bytes(head[1:], "big")
        if size > MAX_FRAME:
            return None
        return head[:1], await reader.readexactly(size)
    except (asyncio.IncompleteReadError, ConnectionError):
        return None


async def send_line(writer: asyncio.StreamWriter, message: dict[str, Any]) -> None:
    writer.write(json.dumps(message).encode() + b"\n")
    await writer.drain()


async def receive_line(reader: asyncio.StreamReader) -> dict[str, Any] | None:
    try:
        line = await reader.readline()
        message = json.loads(line) if line.endswith(b"\n") else None
    except (ConnectionError, ValueError):
        return None
    return message if isinstance(message, dict) else None


async def private_server(answer: Callable[..., Awaitable[None]], socket: Path, **options: Any) -> asyncio.Server:
    """Listen on ``socket``, which only this process's own user can open."""
    socket.unlink(missing_ok=True)
    before = os.umask(0o177)
    try:
        return await asyncio.start_unix_server(answer, str(socket), **options)
    finally:
        os.umask(before)


async def splice(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Copy bytes until either side is gone, then close the far side."""
    try:
        while data := await reader.read(CHUNK):
            writer.write(data)
            await writer.drain()
    except ConnectionError:
        pass
    finally:
        writer.close()


def same_secret(given: object, expected: str) -> bool:
    return bool(expected) and isinstance(given, str) and hmac.compare_digest(given.encode(), expected.encode())
