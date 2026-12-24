"""A sign-in gate in front of a house's preview port (TASK-2390).

Off unless ``BAWT_HOUSE_PREVIEW_GATE=on`` (a tenant install turns it on; an
install that reaches previews only through its own authenticating proxy keeps
the ungated preview). When on, the gate owns the published preview port for
the house's whole life, so no preview state is ever reachable without it:
Vite listens on loopback only (:data:`~agent_bridge.house_preview.INNER_PORT`)
and the fallback page is served by the gate itself.

Entry: the signed-in BawtHub frontend asks the gate for a one-use link
(``POST /__gate/mint`` with this house's gate token as a bearer and the
signed-in user in the body; the house holds only the token's SHA-256, so its
bot can't make a link). The link,
``/__gate/enter?n=<nonce>``, is good once, for :data:`NONCE_TTL_S`. Opening it
sets this house's cookie and redirects to ``/`` so the nonce leaves the
address bar. The cookie is an HMAC under a key drawn when the gate starts, over
the house id, expiry and user: another house's cookie, or one from before a restart,
doesn't open this gate. Everything else, WebSocket upgrades included, gets 401.

The preview itself holds no sign-in secret and can't read the session table
(TASK-4024). The gate names the user to it in ``X-Forwarded-User``, after
dropping every identity header the client sent, and proves it with a secret
drawn when the gate starts, which the supervisor hands to the preview
(:meth:`PreviewGate.preview_env`). BawtHub believes no identity header without
its proxy's secret (BawtHub docs/IDENTITY_PROXY_TRUST.md, TASK-3986).

Proxying is plain HTTP/1.1: every request head on a connection is parsed and
checked (so a keep-alive connection can't carry an unchecked request), its
body is forwarded by length or chunk framing, the gate's own cookie and the main
site's sign-in cookies are removed and the client's address appended to ``X-Forwarded-For``. Responses stream back
byte for byte, which keeps SSE and HMR intact. An upgrade is checked like any
request, then piped both ways.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import html
import json
import logging
import os
import re
import secrets
import time
from pathlib import Path
from typing import Callable
from urllib.parse import parse_qs

from .house_preview import INNER_PORT, PREVIEW_PORT, fallback_response

logger = logging.getLogger(__name__)

NONCE_TTL_S = 60.0
COOKIE_TTL_S = 12 * 3600
MAX_NONCES = 256
HEAD_LIMIT = 64 * 1024
FIRST_HEAD_TIMEOUT_S = 10.0
IDLE_TIMEOUT_S = 120.0
UPGRADE_DRAIN_S = 5.0
CHUNK = 64 * 1024
GATE_FILE_ENV = "BAWTHUB_PREVIEW_GATE_FILE"
MAX_MINT_BODY = 4096
#: A profile id, as BawtHub's userDirectory accepts it: safe in a header.
USER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
#: What the preview's server believes from a trusted proxy (BawtHub's
#: lib/identity/headerTrust.ts); only the gate may set these.
USER_HEADER = "X-Forwarded-User"
PROXY_SECRET_HEADER = "X-BawtHub-Proxy-Secret"
IDENTITY_HEADERS = frozenset({
    PROXY_SECRET_HEADER.lower(),
    "x-forwarded-user", "x-forwarded-email", "x-auth-request-user",
    "x-auth-request-email", "remote-user", "remote-email",
})


#: BawtHub's own sign-in cookies. Browsers send them to every port of a host,
#: and the code a preview runs must not see the main site's session.
SIGN_IN_COOKIE_RE = re.compile(r"(?:__Secure-|__Host-)?better-auth\b", re.IGNORECASE)


def read_token_hash() -> str:
    """SHA-256 hex of this house's gate token, re-read on every use so a rotation applies."""
    path = os.environ.get(GATE_FILE_ENV, "").strip()
    try:
        return Path(path).read_text().strip() if path else ""
    except OSError:
        return ""


class BadRequest(Exception):
    pass


class Request:
    def __init__(self, method: str, target: str, version: str,
                 headers: list[tuple[str, str]]) -> None:
        self.method, self.target, self.version, self.headers = method, target, version, headers

    def get(self, name: str) -> str | None:
        name = name.lower()
        for key, value in self.headers:
            if key.lower() == name:
                return value
        return None

    def all(self, name: str) -> list[str]:
        name = name.lower()
        return [value for key, value in self.headers if key.lower() == name]

    @property
    def path(self) -> str:
        return self.target.split("?", 1)[0]

    @property
    def query(self) -> dict[str, list[str]]:
        return parse_qs(self.target.split("?", 1)[1]) if "?" in self.target else {}

    @property
    def is_upgrade(self) -> bool:
        conn = ",".join(self.all("connection")).lower()
        return self.get("upgrade") is not None and "upgrade" in [
            part.strip() for part in conn.split(",")]


_TOKEN_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")


def parse_head(raw: bytes) -> Request:
    try:
        text = raw.decode("latin-1")
    except UnicodeDecodeError as exc:  # pragma: no cover - latin-1 decodes anything
        raise BadRequest("undecodable head") from exc
    lines = text[:-4].split("\r\n") if text.endswith("\r\n\r\n") else text.split("\r\n")
    parts = lines[0].split(" ")
    if len(parts) != 3 or not _TOKEN_RE.match(parts[0]) or not parts[2].startswith("HTTP/1."):
        raise BadRequest("bad request line")
    if not parts[1].startswith("/"):
        raise BadRequest("origin-form targets only")
    headers: list[tuple[str, str]] = []
    for line in lines[1:]:
        name, sep, value = line.partition(":")
        if not sep or not _TOKEN_RE.match(name):  # also rejects obsolete line folding
            raise BadRequest("bad header line")
        headers.append((name, value.strip(" \t")))
    return Request(parts[0], parts[1], parts[2], headers)


def body_framing(req: Request) -> tuple[str, int]:
    """("none"|"length"|"chunked", length). Ambiguous framing is refused."""
    te = [v.strip().lower() for v in ",".join(req.all("transfer-encoding")).split(",") if v.strip()]
    cl = {v.strip() for v in req.all("content-length")}
    if te:
        if cl or te != ["chunked"]:
            raise BadRequest("unsupported or ambiguous body framing")
        return "chunked", 0
    if len(cl) > 1:
        raise BadRequest("conflicting Content-Length")
    if cl:
        value = cl.pop()
        if not value.isdigit():
            raise BadRequest("bad Content-Length")
        return ("length", int(value)) if int(value) else ("none", 0)
    return "none", 0


def cookie_name(house: str) -> str:
    return "bawthub_preview_" + re.sub(r"[^a-z0-9_]", "_", house.lower())


def split_cookie(values: list[str], name: str) -> tuple[list[str], str | None]:
    """(other cookie pairs, this gate's cookie value) from the Cookie headers."""
    others: list[str] = []
    found: str | None = None
    for header in values:
        for pair in header.split(";"):
            pair = pair.strip()
            if not pair:
                continue
            key, _, value = pair.partition("=")
            if key.strip() == name:
                found = value.strip() if found is None else found
            else:
                others.append(pair)
    return others, found


def _status(head: bytes) -> int:
    """The status code of an upstream response head; 0 when unreadable."""
    parts = head.split(b"\r\n", 1)[0].split(b" ", 2)
    return int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else 0


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


class PreviewGate:
    """Owns the preview port; serves the page, or proxies to loopback Vite."""

    def __init__(self, house: str, *, port: int = PREVIEW_PORT,
                 upstream_port: int = INNER_PORT, host: str = "0.0.0.0",
                 token_hash: Callable[[], str] = read_token_hash,
                 clock: Callable[[], float] = time.time) -> None:
        self.house = house
        self.port = port
        self.upstream_port = upstream_port
        self.host = host
        self.page = ""
        #: Where the 401 page points people (BawtHub's Campus), if known.
        self.campus_url: str | None = None
        self._token_hash = token_hash
        self._clock = clock
        self._key = secrets.token_bytes(32)
        self._proxy_secret = secrets.token_hex(32)
        self._nonces: dict[str, tuple[float, str]] = {}
        self._cookie = cookie_name(house)
        self._server: asyncio.base_events.Server | None = None

    # -- lifecycle (same surface as FallbackServer) ------------------------
    @property
    def serving(self) -> bool:
        return self._server is not None

    async def start(self) -> None:
        if self._server is None:
            self._server = await asyncio.start_server(
                self._handle, self.host, self.port, reuse_address=True, limit=HEAD_LIMIT)

    async def stop(self) -> None:
        server, self._server = self._server, None
        if server is not None:
            server.close()
            await server.wait_closed()

    def preview_env(self) -> dict[str, str]:
        """What the preview behind this gate needs to believe who it names."""
        return {"BAWTHUB_IDENTITY_HEADER": USER_HEADER,
                "BAWTHUB_IDENTITY_PROXY_SECRET": self._proxy_secret}

    # -- links and cookies -------------------------------------------------
    def mint(self, user: str) -> str:
        now = self._clock()
        self._nonces = {n: v for n, v in self._nonces.items() if v[0] > now}
        if len(self._nonces) >= MAX_NONCES:
            oldest = min(self._nonces, key=self._nonces.__getitem__)
            del self._nonces[oldest]
        nonce = secrets.token_urlsafe(32)
        self._nonces[nonce] = (now + NONCE_TTL_S, user)
        return nonce

    def consume(self, nonce: str) -> str | None:
        """The user this link was made for, once; None when used or expired."""
        expires, user = self._nonces.pop(nonce, (0.0, ""))  # one event loop: pop is atomic
        return user if expires > self._clock() else None

    def _mac(self, expires: int, user: str) -> str:
        msg = f"{self.house}|{expires}|{user}".encode()
        return _b64(hmac.new(self._key, msg, hashlib.sha256).digest())

    def make_cookie(self, user: str) -> str:
        expires = int(self._clock()) + COOKIE_TTL_S
        return f"{expires}.{self._mac(expires, user)}.{user}"

    def cookie_user(self, value: str | None) -> str | None:
        """The user a valid cookie names, else None."""
        expires, _, rest = (value or "").partition(".")
        mac, _, user = rest.partition(".")  # base64url has no dot; a user may
        if not expires.isdigit() or int(expires) <= self._clock():
            return None
        ok = hmac.compare_digest(mac.encode(), self._mac(int(expires), user).encode())
        return user if ok and user else None

    def _bearer_ok(self, req: Request) -> bool:
        expected = self._token_hash()
        auth = req.get("authorization") or ""
        scheme, _, given = auth.partition(" ")
        return bool(expected) and scheme.lower() == "bearer" and hmac.compare_digest(
            hashlib.sha256(given.strip().encode()).hexdigest(), expected)

    # -- connection handling -----------------------------------------------
    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        peer = (writer.get_extra_info("peername") or ("",))[0] or ""
        up_writer: asyncio.StreamWriter | None = None
        pump: asyncio.Task | None = None
        first = True
        try:
            while True:
                try:
                    raw = await self._next_head(reader, first, pump)
                    if raw is None:  # upstream closed: its answers are all sent
                        return
                except asyncio.LimitOverrunError:
                    if up_writer is None:
                        await self._respond(writer, 431, "Request headers too large")
                    return await self._finish(up_writer, pump)
                try:
                    req = parse_head(raw)
                    framing = body_framing(req)
                except BadRequest as exc:
                    if up_writer is None:
                        await self._respond(writer, 400, str(exc))
                    return await self._finish(up_writer, pump)
                first = False
                if req.path.startswith("/__gate/"):
                    if up_writer is None:
                        await self._gate_endpoint(req, framing, reader, writer)
                    return await self._finish(up_writer, pump)
                others, value = split_cookie(req.all("cookie"), self._cookie)
                others = [pair for pair in others if not SIGN_IN_COOKIE_RE.match(pair)]
                user = self.cookie_user(value)
                if user is None:
                    # Mid-connection (e.g. the cookie just expired) the request
                    # is never forwarded; earlier answers still arrive, then the
                    # connection closes (a 401 can't be interleaved with them).
                    if up_writer is None:
                        await self._unauthorized(writer)
                    return await self._finish(up_writer, pump)
                if req.is_upgrade:
                    # Its own upstream connection: earlier answers finish first.
                    await self._finish(up_writer, pump, UPGRADE_DRAIN_S)
                    if up_writer is not None:
                        up_writer.close()
                    up_writer = pump = None
                    return await self._upgrade(reader, writer, req, framing, others, peer, user)
                if up_writer is None:
                    try:
                        up_reader, up_writer = await asyncio.open_connection(
                            "127.0.0.1", self.upstream_port)
                    except OSError:
                        await self._fallback(writer, req)
                        return
                    pump = asyncio.create_task(self._pipe(up_reader, writer, half_close=False))
                up_writer.write(self._forward_head(req, others, peer, user))
                await self._forward_body(reader, up_writer, framing)
                await up_writer.drain()
        except (asyncio.TimeoutError, asyncio.IncompleteReadError, ConnectionError,
                BadRequest, ValueError):
            pass
        except Exception:
            logger.warning("house %s preview gate: connection failed", self.house, exc_info=True)
        finally:
            if pump is not None and not pump.done():
                pump.cancel()
            for w in (up_writer, writer):
                if w is not None:
                    w.close()

    @staticmethod
    async def _next_head(reader: asyncio.StreamReader, first: bool,
                         pump: asyncio.Task | None) -> bytes | None:
        """The next request head, or None once upstream has closed.

        The idle timer covers only a connection with no answer in flight: while
        upstream is still sending (an SSE stream, a slow download) the client
        has no reason to speak, so waiting for it never cuts the answer off.
        Upstream's own keep-alive policy ends an idle upstream connection,
        which ends the pump.
        """
        read = asyncio.ensure_future(reader.readuntil(b"\r\n\r\n"))
        try:
            if pump is not None:
                await asyncio.wait({read, pump}, return_when=asyncio.FIRST_COMPLETED)
                if not read.done():
                    return None
                return read.result()
            return await asyncio.wait_for(read, FIRST_HEAD_TIMEOUT_S if first else IDLE_TIMEOUT_S)
        finally:
            if not read.done():
                read.cancel()

    async def _upgrade(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                       req: Request, framing: tuple[str, int], others: list[str], peer: str,
                       user: str) -> None:
        """Tunnel only after upstream answers 101; a refusal passes through, then closes.

        Until the 101 every client byte is a checked request, so a declined
        upgrade never turns the connection into an unchecked pipe.
        """
        try:
            up_reader, up_writer = await asyncio.open_connection("127.0.0.1", self.upstream_port)
        except OSError:
            await self._fallback(writer, req)
            return
        try:
            up_writer.write(self._forward_head(req, others, peer, user))
            await self._forward_body(reader, up_writer, framing)
            await up_writer.drain()
            head = await asyncio.wait_for(up_reader.readuntil(b"\r\n\r\n"), IDLE_TIMEOUT_S)
            writer.write(head)
            await writer.drain()
            pump = asyncio.create_task(self._pipe(up_reader, writer))
            if _status(head) == 101:
                await self._pipe(reader, up_writer)
                await pump
            else:
                await self._finish(up_writer, pump)
        finally:
            up_writer.close()

    @staticmethod
    async def _finish(up_writer: asyncio.StreamWriter | None, pump: asyncio.Task | None,
                      wait_s: float = IDLE_TIMEOUT_S) -> None:
        """Stop forwarding requests, but let answers already asked for arrive."""
        if up_writer is None or pump is None:
            return
        try:
            if up_writer.can_write_eof():
                up_writer.write_eof()
            await asyncio.wait_for(asyncio.shield(pump), wait_s)
        except (asyncio.TimeoutError, OSError, RuntimeError):
            pass
        finally:
            if not pump.done():
                pump.cancel()

    async def _pipe(self, src: asyncio.StreamReader, dst: asyncio.StreamWriter,
                    half_close: bool = True) -> None:
        """Copy src to dst. half_close=False leaves dst writable: the HTTP answer
        pump never ends the client's write side, so a later answer (an upgrade's
        101 after a drained keep-alive) can still go out; the gate closes the
        client connection itself when it is done."""
        try:
            while data := await src.read(CHUNK):
                dst.write(data)
                await dst.drain()
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            try:
                if half_close and dst.can_write_eof():
                    dst.write_eof()
            except (OSError, RuntimeError):
                pass

    def _forward_head(self, req: Request, cookies: list[str], peer: str, user: str) -> bytes:
        lines = [f"{req.method} {req.target} {req.version}"]
        forwarded = None
        for name, value in req.headers:
            low = name.lower()
            if low == "cookie" or low.replace("_", "-") in IDENTITY_HEADERS:
                continue
            if low == "x-forwarded-for":
                forwarded = value if forwarded is None else f"{forwarded}, {value}"
                continue
            lines.append(f"{name}: {value}")
        lines.append(f"{USER_HEADER}: {user}")
        lines.append(f"{PROXY_SECRET_HEADER}: {self._proxy_secret}")
        if cookies:
            lines.append("Cookie: " + "; ".join(cookies))
        if peer:
            lines.append("X-Forwarded-For: " + (f"{forwarded}, {peer}" if forwarded else peer))
        elif forwarded:
            lines.append("X-Forwarded-For: " + forwarded)
        return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")

    async def _forward_body(self, reader: asyncio.StreamReader, dst: asyncio.StreamWriter,
                            framing: tuple[str, int]) -> None:
        kind, left = framing
        if kind == "length":
            while left:
                data = await reader.readexactly(min(left, CHUNK))
                dst.write(data)
                left -= len(data)
                await dst.drain()
        elif kind == "chunked":
            while True:
                line = await reader.readuntil(b"\r\n")
                size = int(line.split(b";", 1)[0].strip(), 16)
                dst.write(line)
                if size == 0:
                    while True:  # trailers, then the blank line
                        trailer = await reader.readuntil(b"\r\n")
                        dst.write(trailer)
                        if trailer == b"\r\n":
                            return
                while size + 2:
                    data = await reader.readexactly(min(size + 2, CHUNK))
                    dst.write(data)
                    size -= len(data)
                await dst.drain()

    async def _gate_endpoint(self, req: Request, framing: tuple[str, int],
                             reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        if req.path == "/__gate/mint" and req.method == "POST":
            if not self._bearer_ok(req):
                return await self._respond(writer, 401, "unauthorized")
            kind, length = framing
            if kind != "length" or length > MAX_MINT_BODY:
                return await self._respond(writer, 400, "a small JSON body is required")
            raw = await asyncio.wait_for(reader.readexactly(length), FIRST_HEAD_TIMEOUT_S)
            try:
                user = json.loads(raw)["user"]
            except (ValueError, KeyError, TypeError):
                user = None
            if not isinstance(user, str) or not USER_RE.fullmatch(user):
                return await self._respond(writer, 400, "the signed-in user is required")
            body = json.dumps({"nonce": self.mint(user), "expires_in": int(NONCE_TTL_S)})
            return await self._respond(writer, 200, body, content_type="application/json")
        if req.path == "/__gate/enter" and req.method in ("GET", "HEAD"):
            nonce = (req.query.get("n") or [""])[0]
            user = self.consume(nonce) if nonce else None
            if user is None:
                return await self._unauthorized(writer, expired=bool(nonce))
            secure = (req.get("x-forwarded-proto") or "").lower() == "https"
            cookie = (f"{self._cookie}={self.make_cookie(user)}; Path=/; Max-Age={COOKIE_TTL_S}; "
                      "HttpOnly; SameSite=Lax" + ("; Secure" if secure else ""))
            return await self._respond(writer, 303, "", headers=[
                ("Location", "/"), ("Set-Cookie", cookie)])
        await self._respond(writer, 404, "not found")

    async def _unauthorized(self, writer: asyncio.StreamWriter, expired: bool = False) -> None:
        esc = html.escape
        why = ("This preview link was already used or has expired."
               if expired else "This house preview needs sign-in.")
        back = (f'<p><a href="{esc(self.campus_url)}/tools/campus">Open it from Campus</a></p>'
                if self.campus_url else "<p>Open it from Campus in BawtHub.</p>")
        body = (f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
                f'<meta name="viewport" content="width=device-width,initial-scale=1">'
                f"<title>House {esc(self.house)}: sign-in needed</title></head>"
                f'<body style="font:16px/1.5 system-ui,sans-serif;background:#0b0f17;'
                f'color:#e5e7eb;display:grid;place-items:center;min-height:100vh;margin:0">'
                f'<main style="max-width:30rem;padding:1.5rem"><h1 style="font-size:1.3rem">'
                f"House {esc(self.house)}</h1><p>{why}</p>{back}</main></body></html>")
        await self._respond(writer, 401, body, html_body=True)

    async def _fallback(self, writer: asyncio.StreamWriter, req: Request) -> None:
        status, content_type, body = fallback_response(
            "UPGRADE" if req.is_upgrade else req.method, req.target, self.page)
        await self._respond(writer, status, body, content_type=content_type,
                            head_only=req.method == "HEAD")

    @staticmethod
    async def _respond(writer: asyncio.StreamWriter, status: int, body: str, *,
                       headers: list[tuple[str, str]] | None = None, html_body: bool = False,
                       content_type: str | None = None, head_only: bool = False) -> None:
        reason = {200: "OK", 303: "See Other", 400: "Bad Request", 401: "Unauthorized",
                  404: "Not Found", 431: "Request Header Fields Too Large",
                  503: "Service Unavailable"}.get(status, "Error")
        data = body.encode()
        ctype = content_type or ("text/html; charset=utf-8" if html_body
                                 else "text/plain; charset=utf-8")
        lines = [f"HTTP/1.1 {status} {reason}", f"Content-Type: {ctype}",
                 "Cache-Control: no-store", "Referrer-Policy: no-referrer",
                 "Connection: close", f"Content-Length: {len(data)}"]
        lines += [f"{k}: {v}" for k, v in headers or []]
        try:
            writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1")
                         + (b"" if head_only else data))
            await writer.drain()
        except ConnectionError:
            pass


__all__ = ["COOKIE_TTL_S", "NONCE_TTL_S", "PreviewGate", "body_framing", "cookie_name",
           "parse_head", "read_token_hash", "split_cookie"]
