"""Install-to-install mail endpoints on the :8001 listener (TASK-2946).

Mounted inside the MCP caller gate. Each request must carry a verified
connection credential (the user token the calling install's connection
holds), whatever the gate's mode; a bot turn capability, bridge, service key
or anonymous caller is refused: these speak for an install, not a bot.

* ``GET  /.well-known/bawthub/install``     this install's id and name
* ``POST /.well-known/bawthub/mail``        deliver one envelope here
* ``POST /.well-known/bawthub/mail/fetch``  collect mail queued for the caller,
  acknowledging earlier items (``ack``) and naming those it could not deliver
  (``failed``: ``[{"id", "error"}]``); waits up to ``wait_seconds`` (max 25) for some
"""
from __future__ import annotations

import json
import logging
import math
import time
from typing import Any

import anyio

from .mail import PATH_FETCH, PATH_INSTALL, PATH_MAIL, PROTOCOL, MailError, mail_store, receive, register, report_failed, self_identity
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


# A connection credential is a signed-in user's token (OAuth or personal),
# verified by the MCP OAuth layer. Service keys (the only keys :8001 accepts),
# bot turns, bridges and anonymous callers (gate in off/log mode) are not.
INSTALL_PRINCIPAL_KINDS = frozenset({"user"})


def _connection_caller(scope) -> bool:
    principal = (scope.get("state") or {}).get("api_principal")
    return getattr(principal, "kind", None) in INSTALL_PRINCIPAL_KINDS and not _has_turn(scope)


def _wait_seconds(value: Any) -> float:
    try:
        wait = float(value or 0)
    except (TypeError, ValueError):
        return 0.0
    return min(max(wait, 0.0), MAX_WAIT_SECONDS) if math.isfinite(wait) else 0.0


async def _until_disconnect(receive_, gone: anyio.Event) -> None:
    while True:
        message = await receive_()
        if message.get("type") == "http.disconnect":
            gone.set()
            return


def _config():
    from ..utils.config import Config
    return Config()


async def _fetch(config, body: Any, account: str, gone: anyio.Event | None = None) -> dict[str, Any]:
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
    peer = await register(store, install_id, name, account=account)
    acks = await report_failed(store, peer, body.get("failed"), account)
    acks += body["ack"] if isinstance(body.get("ack"), list) else []
    if acks:
        await anyio.to_thread.run_sync(lambda: store.ack(install_id, acks))
    deadline = time.monotonic() + _wait_seconds(body.get("wait_seconds"))
    while True:
        items = await anyio.to_thread.run_sync(lambda: store.pending(install_id))
        if items or time.monotonic() >= deadline or (gone is not None and gone.is_set()):
            return {"protocol": PROTOCOL, "mail": items}
        with anyio.move_on_after(POLL_SECONDS):  # a hang-up ends the pause at once
            await (gone.wait() if gone is not None else anyio.sleep_forever())


async def _fetch_request(config, receive_, account: str) -> dict[str, Any]:
    """Fetch, but stop waiting once the collecting install hangs up."""
    body = await _body(receive_)
    gone = anyio.Event()
    outcome: list = []

    async def fetch() -> None:
        try:
            outcome.append(await _fetch(config, body, account, gone))
        except Exception as exc:  # noqa: BLE001 - re-raised below, outside the task group
            outcome.append(exc)
        group.cancel_scope.cancel()

    async with anyio.create_task_group() as group:
        group.start_soon(_until_disconnect, receive_, gone)
        group.start_soon(fetch)
    if not outcome:
        raise RuntimeError("fetch cancelled")
    if isinstance(outcome[0], Exception):
        raise outcome[0]
    return outcome[0]


async def handle(scope, receive_, send) -> None:
    path, method = scope.get("path"), scope.get("method")
    if not _connection_caller(scope):
        await _json(send, 403, {"error": "install_credential_required"})
        return
    config = _config()
    account = scope["state"]["api_principal"].name
    try:
        if path == PATH_INSTALL and method == "GET":
            identity = await anyio.to_thread.run_sync(self_identity, config)
            await _json(send, 200, {"protocol": PROTOCOL, **identity})
        elif path == PATH_MAIL and method == "POST":
            result = await receive(config, await _body(receive_), owner=account)
            identity = await anyio.to_thread.run_sync(self_identity, config)
            await _json(send, 200, {"protocol": PROTOCOL, "install": identity, **result})
        elif path == PATH_FETCH and method == "POST":
            await _json(send, 200, await _fetch_request(config, receive_, account))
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
