"""Install-to-install mail endpoints on the :8001 listener (TASK-2946).

Mounted inside the MCP caller gate, so every request already carries a
verified credential: the token of the connection the calling install holds.
A bot turn capability is refused: these speak for an install, not a bot.

* ``GET  /.well-known/bawthub/install``     this install's id and name
* ``POST /.well-known/bawthub/mail``        deliver one envelope here
* ``POST /.well-known/bawthub/mail/fetch``  collect mail queued for the caller,
  acknowledging earlier items; waits up to ``wait_seconds`` (max 25) for some
"""
from __future__ import annotations

import json
import logging
import time
from typing import Any

import anyio

from .mail import PATH_FETCH, PATH_INSTALL, PATH_MAIL, PROTOCOL, MailError, mail_store, receive, self_identity
from .address import AddressError, valid_install_name

logger = logging.getLogger(__name__)

PATHS = frozenset({PATH_INSTALL, PATH_MAIL, PATH_FETCH})
MAX_BODY = 256_000
MAX_WAIT_SECONDS = 25.0
POLL_SECONDS = 1.5


async def _json(send, status: int, payload: dict[str, Any]) -> None:
    body = json.dumps(payload).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"cache-control", b"no-store"),
                            (b"content-length", str(len(body)).encode())]})
    await send({"type": "http.response.body", "body": body})


async def _body(receive) -> Any:
    chunks, size = [], 0
    while True:
        message = await receive()
        chunk = message.get("body", b"")
        size += len(chunk)
        if size > MAX_BODY:
            raise MailError("request too large")
        chunks.append(chunk)
        if not message.get("more_body"):
            break
    try:
        return json.loads(b"".join(chunks) or b"null")
    except ValueError:
        raise MailError("request is not JSON") from None


def _has_turn(scope) -> bool:
    from ..task_turn_context import TASK_TURN_CONTEXT_HEADER

    name = TASK_TURN_CONTEXT_HEADER.lower().encode("ascii")
    return any(k.lower() == name for k, _ in scope.get("headers") or ())


def _config():
    from ..utils.config import Config
    return Config()


async def _fetch(config, body: Any) -> dict[str, Any]:
    if not isinstance(body, dict) or not isinstance(body.get("from"), dict):
        raise MailError("malformed fetch")
    caller = body["from"]
    install_id = caller.get("install_id")
    if not (isinstance(install_id, str) and 0 < len(install_id) <= 64):
        raise MailError("malformed sender install")
    try:
        name = valid_install_name(caller.get("name"))
    except AddressError as exc:
        raise MailError(str(exc)) from None
    store = mail_store(config)
    if install_id == await anyio.to_thread.run_sync(store.self_id):
        raise MailError("fetch from this install to itself")
    await anyio.to_thread.run_sync(lambda: store.seen(install_id, name))
    acks = body.get("ack") if isinstance(body.get("ack"), list) else []
    if acks:
        await anyio.to_thread.run_sync(lambda: store.ack(install_id, acks))
    try:
        wait = min(max(float(body.get("wait_seconds") or 0), 0.0), MAX_WAIT_SECONDS)
    except (TypeError, ValueError):
        wait = 0.0
    deadline = time.monotonic() + wait
    while True:
        items = await anyio.to_thread.run_sync(lambda: store.pending(install_id))
        if items or time.monotonic() >= deadline:
            return {"protocol": PROTOCOL, "mail": items}
        await anyio.sleep(POLL_SECONDS)


async def handle(scope, receive_, send) -> None:
    path, method = scope.get("path"), scope.get("method")
    if _has_turn(scope):
        await _json(send, 403, {"error": "install_credential_required"})
        return
    config = _config()
    try:
        if path == PATH_INSTALL and method == "GET":
            identity = await anyio.to_thread.run_sync(self_identity, config)
            await _json(send, 200, {"protocol": PROTOCOL, **identity})
        elif path == PATH_MAIL and method == "POST":
            result = await receive(config, await _body(receive_))
            identity = await anyio.to_thread.run_sync(self_identity, config)
            await _json(send, 200, {"protocol": PROTOCOL, "install": identity, **result})
        elif path == PATH_FETCH and method == "POST":
            await _json(send, 200, await _fetch(config, await _body(receive_)))
        else:
            await _json(send, 405, {"error": "method_not_allowed"})
    except MailError as exc:
        await _json(send, 422, {"error": str(exc)})
    except Exception as exc:  # noqa: BLE001 - never echo internals to another install
        logger.warning("remote mail %s failed: %s", path, type(exc).__name__, exc_info=True)
        await _json(send, 503, {"error": "unavailable"})


class WithInstallMail:
    """Route the install-mail paths to :func:`handle`, everything else to ``inner``."""

    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive_, send) -> None:
        if scope.get("type") == "http" and scope.get("path") in PATHS:
            await handle(scope, receive_, send)
            return
        await self.inner(scope, receive_, send)
