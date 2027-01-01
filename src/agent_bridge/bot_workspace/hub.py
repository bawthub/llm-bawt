"""The bridge's side of the link: joins each relay to a connection from the workspace."""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
from contextlib import suppress
from pathlib import Path
from typing import Any

from ..private_home import live_digests
from .link import HUB_SOCKET, LINK_PORT, MAX_FRAME, private_server, receive_line, same_secret, send_line, splice

log = logging.getLogger(__name__)

#: How long a turn waits for a workspace that is starting or reconnecting.
WAIT_SECONDS = 20.0
#: How often the workspace hears which private sessions still exist.
PRIVATE_SECONDS = 5.0

_Stream = tuple[asyncio.StreamReader, asyncio.StreamWriter]


def load_or_make_secret(path: Path) -> str:
    """The link's secret, made on first use. Only the bridge's user and root can read it."""
    try:
        with open(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as file:
            file.write(secrets.token_urlsafe(32))
    except FileExistsError:
        pass
    return path.read_text().strip()


class WorkspaceHub:
    """Accepts the workspace on a port, and this bridge's relays on a private socket."""

    def __init__(self, secret: str, *, port: int = LINK_PORT, socket: Path = HUB_SOCKET) -> None:
        if not secret:
            raise ValueError("the workspace link needs a secret")
        self._secret = secret
        self._port = port
        self._socket = socket
        self._servers: list[asyncio.Server] = []
        self._workspace: asyncio.StreamWriter | None = None
        self._connected = asyncio.Event()
        self._waiting: dict[str, asyncio.Future[_Stream]] = {}
        #: This bridge's address as the workspace dialed it, the only one its rules open.
        self.address: str | None = None
        #: What each running program is doing, by session key: the workspace's latest word.
        self.work: dict[str, dict[str, Any]] = {}
        #: Which deleted chats it has no files of any more (``deleted_chats.digest``).
        self.forgotten_chats: str | None = None

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    @property
    def port(self) -> int:
        return self._servers[0].sockets[0].getsockname()[1]

    async def wait(self) -> bool:
        """Whether a workspace is there, or comes within :data:`WAIT_SECONDS`."""
        try:
            await asyncio.wait_for(self._connected.wait(), WAIT_SECONDS)
        except TimeoutError:
            return False
        return True

    async def start(self) -> None:
        self._servers.append(await asyncio.start_server(self._from_workspace, "0.0.0.0", self._port, limit=MAX_FRAME))
        self._servers.append(await private_server(self._from_relay, self._socket))

    async def close(self) -> None:
        for server in self._servers:
            server.close()
        if self._workspace:
            self._workspace.close()
        self._socket.unlink(missing_ok=True)

    async def _from_workspace(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            hello = await asyncio.wait_for(receive_line(reader), 10)
        except TimeoutError:
            hello = None
        if not hello or not same_secret(hello.get("secret"), self._secret):
            writer.close()
            return
        if job := hello.get("job"):
            waiting = self._waiting.pop(str(job), None)
            if waiting is None or waiting.done():
                writer.close()
            else:
                waiting.set_result((reader, writer))
            return
        if self._workspace:
            self._workspace.close()
        self._workspace = writer
        self.address = writer.get_extra_info("sockname")[0]
        self._connected.set()
        log.info("workspace connected")
        telling = asyncio.create_task(self._tell_private(writer))
        while said := await receive_line(reader):
            self.work = said.get("work") or {}
            self.forgotten_chats = said.get("forgotten_chats")
        telling.cancel()
        writer.close()
        if self._workspace is writer:
            self._workspace = None
            self._connected.clear()
            self.work = {}
            self.forgotten_chats = None
            log.warning("workspace disconnected")

    @staticmethod
    async def _tell_private(writer: asyncio.StreamWriter) -> None:
        """The workspace deletes the files of every private session that isn't named."""
        with suppress(ConnectionError):  # the reader sees it too, and cleans up
            while True:
                # Read and sent in one step, so no turn can start in between and go unnamed.
                await send_line(writer, {"private": live_digests()})
                await asyncio.sleep(PRIVATE_SECONDS)

    async def _from_relay(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        job = secrets.token_hex(16)
        try:
            async with asyncio.timeout(WAIT_SECONDS):
                await self._connected.wait()
                assert self._workspace is not None
                self._waiting[job] = asyncio.get_running_loop().create_future()
                await send_line(self._workspace, {"job": job})
                far_reader, far_writer = await self._waiting[job]
        except (TimeoutError, ConnectionError) as exc:
            log.warning("workspace did not take a program: %s", type(exc).__name__)
            writer.close()
            return
        finally:
            self._waiting.pop(job, None)
        # Either side going away ends both: the workspace stops the program when its
        # connection closes, and the relay ends when the workspace's does.
        await asyncio.gather(splice(reader, far_writer), splice(far_reader, writer))
