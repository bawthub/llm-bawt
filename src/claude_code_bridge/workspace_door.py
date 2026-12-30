"""The door: the one BawtHub address a turn in the bots' workspace can reach.

A turn gets a token for as long as it runs. The token stands for a :class:`Grant`: a
short list of calls, each with its destination and the headers that say who is asking
and which account pays. Those headers are set here, whatever the caller sends, so a
token can't be used as another bot, person, turn or model account. Real logins stay on
this side.
"""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field

import httpx
import uvicorn
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response
from starlette.types import Receive, Scope, Send

from agent_bridge.shared_tls import shared_tls

from .proxy.client_gone import ClosingStreamingResponse, while_connected

log = logging.getLogger(__name__)

#: The only port of this bridge the workspace's rules let a bot reach.
DOOR_PORT = 8790
TOKEN_HEADER = "X-BawtHub-Door"
#: A long conversation with pictures stays well under this.
MAX_BODY = 64 * 1024 * 1024

#: Never passed on: they belong to one connection, or say who the caller is.
_DROPPED = frozenset({
    "authorization", "connection", "content-length", "cookie", "forwarded", "host", "keep-alive",
    "proxy-authorization", "te", "trailer", "transfer-encoding", "upgrade", "x-api-key",
    "chatgpt-account-id", "x-real-ip", TOKEN_HEADER.lower(),
})
_DROPPED_PREFIXES = ("x-llm-bawt-", "x-bawthub-", "x-forwarded-")
_NOT_RETURNED = frozenset({"connection", "keep-alive", "set-cookie", "transfer-encoding"})

Headers = Mapping[str, str]


@dataclass(frozen=True)
class Opening:
    """One destination a turn may call, as ``/<name>/<path>`` at the door."""

    #: The destination, without a trailing slash.
    upstream: str
    #: Exactly these calls: ``("POST", "v1/messages")``. An empty path is ``upstream`` itself.
    calls: frozenset[tuple[str, str]]
    #: Who is asking and who pays. A function when the login can change during a turn.
    headers: Headers | Callable[[], Awaitable[Headers]] = field(default_factory=dict)
    #: The only models the body may name. None where the account is fixed by ``upstream``.
    models: frozenset[str] | None = None

    async def identity(self) -> Headers:
        return await self.headers() if callable(self.headers) else self.headers


@dataclass
class Grant:
    """What one turn may do, for as long as it runs."""

    openings: Mapping[str, Opening]
    running: set[asyncio.Task] = field(default_factory=set)


def _refused(status: int, message: str) -> JSONResponse:
    return JSONResponse({"type": "error", "error": {"type": "permission_error", "message": message}}, status)


def _passed_on(headers: Mapping[str, str]) -> dict[str, str]:
    return {name: value for name, value in headers.items()
            if name.lower() not in _DROPPED and not name.lower().startswith(_DROPPED_PREFIXES)}


def _token(request: Request) -> str:
    """The door's own header, or the last part of a login shaped like Codex's."""
    return request.headers.get(TOKEN_HEADER) or request.headers.get("authorization", "").rpartition(".")[2]


class Door:
    """Serves the grants of the turns now running. An ASGI app."""

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self._grants: dict[str, Grant] = {}
        self._client = client or httpx.AsyncClient(
            verify=shared_tls(), timeout=httpx.Timeout(600.0, connect=20.0), follow_redirects=False,
            trust_env=False,
        )
        self._server: uvicorn.Server | None = None
        self._serving: asyncio.Task[None] | None = None

    @contextmanager
    def grant(self, openings: Mapping[str, Opening]) -> Iterator[str]:
        """A token for these openings. When the block ends it stops working, and so do its open calls."""
        token = secrets.token_urlsafe(32)
        grant = self._grants[token] = Grant(dict(openings))
        try:
            yield token
        finally:
            del self._grants[token]
            for task in tuple(grant.running):
                task.cancel()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            return
        request = Request(scope, receive)
        grant = self._grants.get(_token(request))
        if grant is None:
            await _refused(401, "This turn has ended, or never had access.")(scope, receive, send)
            return
        task = asyncio.current_task()
        assert task is not None
        grant.running.add(task)
        try:
            response = await self._answer(request, grant)
            await response(scope, receive, send)
        except ClientDisconnect:
            pass
        finally:
            grant.running.discard(task)

    async def _answer(self, request: Request, grant: Grant) -> Response:
        name, _, path = request.url.path.removeprefix("/").partition("/")
        opening = grant.openings.get(name)
        if opening is None or (request.method, path) not in opening.calls:
            log.info("door refused %s /%s/%s", request.method, name[:40], path[:80])
            return _refused(403, "Bots can't call this from their workspace.")
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_BODY:
                return _refused(413, "The request is too large.")
        if opening.models is not None and _model(body) not in opening.models:
            return _refused(403, "This turn may not use that model.")
        return await while_connected(request, self._forward(request, opening, path, bytes(body)))

    async def _forward(self, request: Request, opening: Opening, path: str, body: bytes) -> Response:
        # The path comes from the allowed list, so nothing the caller wrote picks the destination.
        url = httpx.URL(f"{opening.upstream}/{path}" if path else opening.upstream)
        if request.url.query:
            url = url.copy_with(query=request.url.query.encode())
        headers = httpx.Headers(_passed_on(request.headers))
        headers.update(await opening.identity())
        try:
            answer = await self._client.send(
                self._client.build_request(request.method, url, headers=headers, content=body), stream=True)
        except httpx.HTTPError as exc:
            log.warning("door could not reach %s: %s", url.host, type(exc).__name__)
            return _refused(502, "BawtHub couldn't reach that service.")
        return ClosingStreamingResponse(
            answer.aiter_raw(), status_code=answer.status_code, close=answer.aclose,
            headers={name: value for name, value in answer.headers.items() if name.lower() not in _NOT_RETURNED},
        )

    async def start(self, host: str = "0.0.0.0", port: int = DOOR_PORT) -> int:
        """Listen, and return the port."""
        self._server = uvicorn.Server(uvicorn.Config(
            self, host=host, port=port, log_level="warning", access_log=False, lifespan="off", ws="none"))
        self._server.install_signal_handlers = lambda: None  # type: ignore[attr-defined]
        self._serving = asyncio.create_task(self._server.serve())
        while not self._server.started:
            if self._serving.done():
                self._serving.result()
                raise RuntimeError("the door ended before it opened")
            await asyncio.sleep(0.01)
        return self._server.servers[0].sockets[0].getsockname()[1]

    async def close(self) -> None:
        if self._server and self._serving:
            self._server.should_exit = True
            self._server.force_exit = True
            await self._serving
        await self._client.aclose()


def _model(body: bytes | bytearray) -> str | None:
    try:
        sent = json.loads(body)
    except ValueError:
        return None
    model = sent.get("model") if isinstance(sent, dict) else None
    return model.strip() if isinstance(model, str) else None
