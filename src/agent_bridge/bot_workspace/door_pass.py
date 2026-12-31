"""How a bridge in another process gets a turn's pass from the door.

The Claude bridge serves the door and the link to the workspace. The Codex bridge runs
beside it as a process of its own, so it asks over a private socket: it names what the
turn may call, and the pass works for as long as it keeps the connection open.
"""
from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .link import MAX_FRAME, private_server, receive_line, send_line

log = logging.getLogger(__name__)

DOOR_SOCKET = Path(os.environ.get("BAWT_DOOR_SOCKET", "/tmp/bawt-door.sock"))
TOKEN_HEADER = "X-BawtHub-Door"
MCP_CALLS = frozenset({("POST", ""), ("GET", ""), ("DELETE", "")})


class WorkspaceUnavailable(RuntimeError):
    def __init__(self) -> None:
        super().__init__("The bots' workspace isn't running, so this turn couldn't start. "
                         "Restart BawtHub, or check that its workspace container is up.")


@dataclass(frozen=True)
class Opening:
    """One destination a turn may call, as ``/<name>/<path>`` at the door."""

    #: The destination, without a trailing slash.
    upstream: str
    #: Exactly these calls: ``("POST", "v1/messages")``. An empty path is ``upstream`` itself.
    calls: frozenset[tuple[str, str]]
    #: Who is asking and who pays.
    headers: Mapping[str, str] = field(default_factory=dict)
    #: The only models the body may name. None where the account is fixed by ``upstream``.
    models: frozenset[str] | None = None


@dataclass(frozen=True)
class Pass:
    token: str
    #: The door's address as the workspace reaches it.
    door: str
    #: The relay to start in place of the CLI.
    program: str


Issue = Callable[[Mapping[str, Opening]], AbstractAsyncContextManager[Pass]]


async def serve_passes(issue: Issue, socket: Path = DOOR_SOCKET) -> asyncio.Server:
    """Answer the other bridge's requests with ``issue``."""

    async def answer(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            asked = await receive_line(reader)
            if asked is None:
                return
            openings = {name: Opening(sent["upstream"], frozenset(map(tuple, sent["calls"])), sent["headers"])
                        for name, sent in asked.items()}
            async with issue(openings) as given:
                await send_line(writer, asdict(given))
                await reader.read()  # until the turn is over, or its bridge is gone
        except WorkspaceUnavailable:
            log.warning("no pass given: the workspace isn't connected")
        except ConnectionError:
            pass
        finally:
            writer.close()

    return await private_server(answer, socket, limit=MAX_FRAME)


@asynccontextmanager
async def door_pass(openings: Mapping[str, Opening], socket: Path = DOOR_SOCKET) -> AsyncIterator[Pass]:
    """A pass for these openings. It ends with the block."""
    try:
        reader, writer = await asyncio.open_unix_connection(str(socket))
    except OSError as exc:
        raise WorkspaceUnavailable from exc
    try:
        await send_line(writer, {
            name: {"upstream": opening.upstream, "calls": sorted(opening.calls), "headers": dict(opening.headers)}
            for name, opening in openings.items()})
        given = await receive_line(reader)
        if given is None:
            raise WorkspaceUnavailable
        yield Pass(**given)
    finally:
        writer.close()


__all__ = ["MCP_CALLS", "Opening", "Pass", "TOKEN_HEADER", "WorkspaceUnavailable", "door_pass", "serve_passes"]
