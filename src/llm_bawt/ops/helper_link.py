"""Where helper PCs connect (TASK-4948): pairing, and each PC's Docker as a local socket.

A helper dials out to BawtHub's own web address, so nothing has to find it and it
opens no port. The web server passes these three WebSocket paths here unread:

* ``/pair``: a new PC says its name and gets a six-digit code to show. When an
  admin enters that code, the PC gets its own key. Only the key's hash is kept.
* ``/link``: with that key, a PC says it is there. While it is, its Docker is
  ``<slug>/docker.sock`` in the helpers folder, where the test workers look.
* ``/stream``: one per connection made to that socket, opened by the PC when the
  link asks for it. Binary messages are the bytes; the text ``eof`` means that
  side has finished sending.

This ends in the ops service, not the app, so an app restart loses no run. A key
opens nothing else, and removing the PC ends it. Pairings live in memory: after
a restart the PC simply shows a new code.
"""
from __future__ import annotations

import asyncio
import hashlib
import ipaddress
import json
import logging
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from http import HTTPStatus
from pathlib import Path
from threading import Event, Lock, Thread
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import ServerConnection, serve
from websockets.exceptions import ConnectionClosed

from . import helper_pcs, test_host
from .service import OpsDispatchError

logger = logging.getLogger(__name__)

LINK_PORT = 8652
PREFIX = "/api/helper-pcs"
CODE_SECONDS = 600
#: Anyone who can open BawtHub can ask for a code, so these are shared out by caller.
MAX_PAIRINGS = 100
MAX_HOPS = 8
MAX_WRONG_CODES = 10
#: The PC reports in every 20 seconds, so this long without a word means it is gone.
SILENT_SECONDS = 60
#: A dropped link may come back this soon without costing the runs there.
RETURN_SECONDS = 30
REPLY_SECONDS = 10
_CHUNK = 64 * 1024
EOF = "eof"


def key_hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def _place(address: str) -> str:
    """An address, or an IPv6 one's network, since one computer can use any address in it."""
    try:
        ip = ipaddress.ip_address(address.strip())
    except ValueError:
        return ""
    ip = getattr(ip, "ipv4_mapped", None) or ip
    return str(ipaddress.ip_network((ip, 64), strict=False)) if ip.version == 6 else str(ip)


def _route(addresses: str) -> tuple[str, ...]:
    """The addresses a caller came through, nearest first. Each is only as good
    as the one before it, so none is believed: see _most_crowded."""
    return tuple(_place(address) for address in reversed(addresses.split(",")[-MAX_HOPS:]))


@dataclass(eq=False)
class _Pairing:
    ws: ServerConnection
    route: tuple[str, ...]
    expires: float
    #: Empty until the PC has said what it is; its code finds nothing before that.
    name: str = ""
    system: str | None = None
    memory_mb: int | None = None
    #: Whether it can tell when someone is using it.
    knows_idle: bool = False
    #: An admin has entered its code, so it keeps its place.
    found: bool = False
    gone: bool = False


@dataclass(eq=False)
class _Link:
    ws: ServerConnection
    key_sha256: str
    idle_seconds: float | None = None


@dataclass(eq=False)
class _Opening:
    """A connection to a PC's socket, waiting for the PC to open its stream."""
    slug: str
    stream: asyncio.Future
    finished: asyncio.Event = field(default_factory=asyncio.Event)


async def bridge(ws, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Carry bytes both ways until both sides have finished, or either is lost.
    Each side waits for the other to take what it sent."""
    async def send():
        while data := await reader.read(_CHUNK):
            await ws.send(data)
        await ws.send(EOF)

    async def receive():
        async for message in ws:
            if isinstance(message, str):
                writer.write_eof()
                return
            writer.write(message)
            await writer.drain()
        raise ConnectionError("the helper's stream closed early")

    tasks = [asyncio.create_task(send()), asyncio.create_task(receive())]
    try:
        await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)  # A lost side is an ended stream.
        writer.close()
        await ws.close()


class HelperLink:
    """The listener, on its own loop thread. ``find``, ``confirm``, ``idle`` and
    ``keep`` are called from other threads."""

    def __init__(self, engine_factory, address=("0.0.0.0", LINK_PORT), *, root: Path | None = None):
        self._engine_factory = engine_factory
        self._address = address
        self.root = root or helper_pcs.receipt_root()
        self.port: int | None = None
        self._lock = Lock()
        self._pairings: dict[str, _Pairing] = {}
        self._wrong: deque[float] = deque()
        self._links: dict[str, _Link] = {}
        self._streams: dict[str, set[ServerConnection]] = {}
        self._openings: dict[str, _Opening] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop: asyncio.Event | None = None
        self._ready = Event()
        self._thread = Thread(target=lambda: asyncio.run(self._serve()), name="ops-helper-link", daemon=True)

    # ---- lifecycle

    def start(self) -> None:
        self._thread.start()
        if not self._ready.wait(10) or self.port is None:
            raise RuntimeError("the helper PC listener did not start")

    def close(self) -> None:
        if self._loop is not None and self._thread.is_alive():
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(timeout=2)

    async def _serve(self) -> None:
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        try:
            # Pings keep proxies from closing a quiet connection. An unanswered
            # one proves nothing: a stream that waits for Docker to take its
            # bytes reads no pings. A silent link is what ends a PC's streams.
            async with serve(self._handle, *self._address, process_request=self._admit, compression=None,
                             max_size=4 * _CHUNK, max_queue=8, ping_interval=20, ping_timeout=None,
                             close_timeout=2, server_header=None) as server:
                self.port = server.sockets[0].getsockname()[1]
                self._ready.set()
                await self._stop.wait()
        finally:
            self._ready.set()

    # ---- what a PC reaches

    async def _admit(self, ws: ServerConnection, request):
        path = urlsplit(request.path).path
        if path == f"{PREFIX}/pair":
            return None
        if path not in (f"{PREFIX}/link", f"{PREFIX}/stream"):
            return ws.respond(HTTPStatus.NOT_FOUND, "not found\n")
        scheme, _, key = (request.headers.get("Authorization") or "").partition(" ")
        try:
            slug = await asyncio.to_thread(self._slug_for, key) if scheme == "Bearer" and key else None
        except Exception:  # noqa: BLE001 - the PC keeps its key and tries again
            logger.exception("a helper PC's key could not be checked")
            return ws.respond(HTTPStatus.SERVICE_UNAVAILABLE, "try again\n")
        if slug is None:
            return ws.respond(HTTPStatus.UNAUTHORIZED, "this PC is not paired\n")
        ws.slug, ws.key_sha256 = slug, key_hash(key)
        return None

    def _slug_for(self, key: str) -> str | None:
        return helper_pcs.slug_for_key(self._engine_factory(), key_hash(key))

    async def _handle(self, ws: ServerConnection) -> None:
        url = urlsplit(ws.request.path)
        try:
            if url.path.endswith("/pair"):
                await self._pair(ws)
            elif url.path.endswith("/link"):
                await self._linked(ws)
            else:
                await self._stream(ws, (parse_qs(url.query).get("id") or [""])[0])
        except (ConnectionClosed, TimeoutError, ValueError, TypeError, AttributeError) as exc:
            logger.debug("helper PC connection ended: %r", exc)

    async def _pair(self, ws: ServerConnection) -> None:
        route = _route(ws.request.headers.get("X-Forwarded-For") or ws.remote_address[0])
        pairing = _Pairing(ws, route, time.monotonic() + CODE_SECONDS)
        code = self._admit_pairing(pairing)  # Before waiting for a word from it.
        try:
            hello = json.loads(await asyncio.wait_for(ws.recv(), REPLY_SECONDS))
            name = " ".join("".join(c for c in str(hello["name"]) if c.isprintable()).split())[:helper_pcs.MAX_NAME]
            pairing.system = "".join(c for c in str(hello.get("system") or "") if c.isprintable())[:128] or None
            memory = hello.get("memory_mb")
            pairing.memory_mb = memory if type(memory) is int and memory > 0 else None
            pairing.knows_idle = hello.get("knows_idle") is True
            pairing.name = name or "Helper PC"
            await ws.send(json.dumps({"code": code, "expires_in": CODE_SECONDS}))
            await asyncio.wait_for(ws.wait_closed(), CODE_SECONDS)  # _deliver closes it.
        finally:
            with self._lock:
                pairing.gone = True
                if self._pairings.get(code) is pairing:
                    del self._pairings[code]

    def _admit_pairing(self, pairing: _Pairing) -> str:
        """Its code. When every place is taken, the caller holding the most gives
        up its oldest, so one caller can't keep everyone else from pairing."""
        with self._lock:
            dropped = None
            if len(self._pairings) >= MAX_PAIRINGS:
                waiting = [p for p in self._pairings.values() if not p.found] or list(self._pairings.values())
                dropped = self._most_crowded([*waiting, pairing])[0]
                self._pairings = {code: p for code, p in self._pairings.items() if p is not dropped}
            code = next(c for c in iter(lambda: f"{secrets.randbelow(10 ** 6):06d}", None) if c not in self._pairings)
            self._pairings[code] = pairing
        if dropped is not None:
            dropped.ws.transport.abort()
        return code

    @staticmethod
    def _most_crowded(pairings: list[_Pairing]) -> list[_Pairing]:
        """Those of the caller holding the most, oldest first: the fullest nearest
        address, then the fullest one behind it, and so on. A made-up address only
        divides the share of the caller that made it up, with any proxy or none."""
        for hop in range(MAX_HOPS):
            places: dict[str | None, list[_Pairing]] = {}
            for p in pairings:
                places.setdefault(p.route[hop] if hop < len(p.route) else None, []).append(p)
            pairings = max(places.values(), key=len)  # The oldest's, when equal.
        return pairings

    async def _linked(self, ws: ServerConnection) -> None:
        slug, link = ws.slug, _Link(ws, ws.key_sha256)
        previous = self._links.get(slug)
        self._links[slug] = link
        if previous is not None:
            await previous.ws.close(1000, "connected again")
        path = self.root / test_host.HELPERS_DIR / slug / "docker.sock"
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        path.unlink(missing_ok=True)
        server = await asyncio.start_unix_server(lambda r, w: self._opened(link, slug, r, w), path=str(path))
        try:
            path.chmod(0o600)
            await ws.send(json.dumps({"linked": True}))
            while True:
                report = json.loads(await asyncio.wait_for(ws.recv(), SILENT_SECONDS))
                idle = report.get("idle")
                link.idle_seconds = float(idle) if isinstance(idle, (int, float)) and idle >= 0 else None
        finally:
            server.close()
            if self._links.get(slug) is link:
                del self._links[slug]
                path.unlink(missing_ok=True)
                self._loop.call_later(RETURN_SECONDS, self._drop_streams_unless_linked, slug)

    async def _opened(self, link: _Link, slug: str, reader, writer) -> None:
        """Something here connected to the PC's socket."""
        ident, opening = secrets.token_urlsafe(16), _Opening(slug, self._loop.create_future())
        self._openings[ident] = opening
        try:
            await link.ws.send(json.dumps({"open": ident}))
            ws = await asyncio.wait_for(opening.stream, REPLY_SECONDS)
            await bridge(ws, reader, writer)
        except (ConnectionClosed, TimeoutError, OSError) as exc:
            logger.debug("no stream to helper PC %s: %r", slug, exc)
        finally:
            self._openings.pop(ident, None)
            opening.finished.set()
            writer.close()

    async def _stream(self, ws: ServerConnection, ident: str) -> None:
        opening = self._openings.pop(ident, None)
        if opening is None or opening.slug != ws.slug or opening.stream.done():
            return
        streams = self._streams.setdefault(ws.slug, set())
        streams.add(ws)
        try:
            opening.stream.set_result(ws)
            await opening.finished.wait()
        finally:
            streams.discard(ws)

    def _drop_streams(self, slug: str) -> None:
        for ws in self._streams.pop(slug, ()):
            ws.transport.abort()  # A lost PC answers no closing handshake.

    def _drop_streams_unless_linked(self, slug: str) -> None:
        if slug not in self._links:
            self._drop_streams(slug)

    # ---- what the rest of the ops service asks

    def find(self, code: str) -> dict:
        """The PC that shows this code."""
        pairing = self._waiting(code)
        return {"name": pairing.name, "system": pairing.system, "memory_mb": pairing.memory_mb,
                "knows_idle": pairing.knows_idle}

    def _waiting(self, code: str, *, take=False) -> _Pairing:
        now = time.monotonic()
        with self._lock:
            while self._wrong and now - self._wrong[0] > CODE_SECONDS:
                self._wrong.popleft()
            if len(self._wrong) >= MAX_WRONG_CODES:
                raise OpsDispatchError("pairing_locked", "Too many wrong codes. Wait ten minutes, then try again.")
            pairing = self._pairings.get(code)
            if pairing is None or not pairing.name or pairing.expires <= now:
                self._wrong.append(now)
                raise OpsDispatchError("pairing_code", "That code doesn’t match.")
            pairing.found = True
            if take:
                del self._pairings[code]
            return pairing

    def confirm(self, code: str, settings: dict, *, actor: str | None = None) -> dict:
        """Add the PC that shows this code, with its name and limits, and give it its key."""
        pairing, key = self._waiting(code, take=True), secrets.token_urlsafe(32)
        engine = self._engine_factory()
        try:
            row = helper_pcs.create_helper(engine, settings, key_sha256=key_hash(key), actor=actor, root=self.root)
        except helper_pcs.HelperPcError as exc:  # Something to correct: the code still works.
            with self._lock:
                if not pairing.gone:
                    self._pairings[code] = pairing
            raise OpsDispatchError("pairing_settings", str(exc)) from exc
        try:
            asyncio.run_coroutine_threadsafe(self._deliver(pairing.ws, key), self._loop).result(REPLY_SECONDS + 2)
        except Exception as exc:
            helper_pcs.delete_helper(engine, row["id"], root=self.root)
            raise OpsDispatchError("pairing_gone", "That computer stopped answering. Get a new code on it and "
                                                   "try again.") from exc
        return row

    @staticmethod
    async def _deliver(ws: ServerConnection, key: str) -> None:
        await ws.send(json.dumps({"key": key}))
        reply = json.loads(await asyncio.wait_for(ws.recv(), REPLY_SECONDS))
        if reply.get("saved") is not True:
            raise ValueError("the PC did not save its key")
        await ws.close()

    def idle(self, slug: str) -> float | None:
        """Seconds since someone used that PC, or None when it can't say."""
        link = self._links.get(slug)
        return link.idle_seconds if link else None

    def keep(self, keys: dict[str, str]) -> None:
        """Only these PCs, by slug and key hash, may stay connected."""
        def drop():
            for slug, link in list(self._links.items()):
                if keys.get(slug) != link.key_sha256:
                    link.ws.transport.abort()
            # Runs outlive a dropped link for a while, so a removed PC may have only these.
            for streams in list(self._streams.values()):
                for ws in list(streams):
                    if keys.get(ws.slug) != ws.key_sha256:
                        ws.transport.abort()
        if self._loop is not None:
            self._loop.call_soon_threadsafe(drop)
