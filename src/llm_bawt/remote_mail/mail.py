"""Send, receive and admit remote bot mail (TASK-2946).

Envelope (protocol 1)::

    {"id": "<hex>", "from": {"install_id": "...", "name": "laptop", "bot": "alpha"},
     "to_bot": "beta", "message": "..."}

``from.name`` is the sender's own install name. The receiver addresses the
sender as ``bot@label``, where the label is its connection slug for that
install, else that name.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import uuid
from typing import Any
from urllib.parse import urlsplit

from .address import AddressError, RemoteAddress, parse_address, valid_bot, valid_install_name
from .store import MAX_ACKS, Peer, PeerAccountError, RemoteMailStore

logger = logging.getLogger(__name__)

PROTOCOL = 1
PATH_INSTALL = "/.well-known/bawthub/install"
PATH_MAIL = "/.well-known/bawthub/mail"
PATH_FETCH = "/.well-known/bawthub/mail/fetch"
MAX_MESSAGE = 100_000
PUSH_TIMEOUT_SECONDS = 20.0
_APP_BASE_URL = os.getenv("LLM_BAWT_APP_BASE_URL", "http://localhost:8642").rstrip("/")
_NAMESPACE = uuid.UUID("5d0c8f0e-7a43-4a0e-9b0e-29460000b0b0")


class MailError(Exception):
    """A refusal with a message safe to show the sending bot."""


def _config():
    from ..utils.config import Config
    return Config()


def mail_store(config=None) -> RemoteMailStore:
    from ..utils.db import get_shared_engine
    engine = get_shared_engine(config or _config())
    if engine is None:
        raise MailError("This install's database is unavailable")
    return RemoteMailStore(engine)


def derived_name(public_origin: str | None) -> str:
    host = (urlsplit(public_origin or "").hostname or "").lower()
    label = host.split(".", 1)[0]
    if not label or host in ("localhost",) or re.fullmatch(r"[0-9.]+|\[?[0-9a-f:]+\]?", host):
        return "bawthub"
    label = re.sub(r"[^a-z0-9_-]", "-", label).strip("-_")
    try:
        return valid_install_name(label)
    except AddressError:
        return "bawthub"


def install_name(config=None) -> str:
    from ..runtime_setting_resolution import resolve_global_runtime_setting
    config = config or _config()
    try:
        configured = resolve_global_runtime_setting(config, "install_name")
        if configured:
            return valid_install_name(str(configured))
    except AddressError:
        logger.warning("install_name setting is not a valid name; using the derived one")
    except Exception as exc:  # noqa: BLE001 - settings outage: derived name still routes
        logger.warning("install_name unreadable (%s)", type(exc).__name__)
    return derived_name(getattr(config, "PUBLIC_ORIGIN", None) or os.getenv("LLM_BAWT_PUBLIC_ORIGIN"))


def self_identity(config=None) -> dict[str, str]:
    config = config or _config()
    return {"install_id": mail_store(config).self_id(), "name": install_name(config)}


def origin_of(url: str) -> str:
    parts = urlsplit(url)
    return f"{parts.scheme}://{parts.netloc}"


def envelope(identity: dict[str, str], from_bot: str, to_bot: str, message: str,
             idempotency_key: str | None) -> dict[str, Any]:
    key = (idempotency_key or "").strip()
    mail_id = (uuid.uuid5(_NAMESPACE, f"{identity['install_id']}:{from_bot}:{key}").hex if key
               else uuid.uuid4().hex)
    return {"id": mail_id, "from": {**identity, "bot": from_bot}, "to_bot": to_bot, "message": message}


def validate_envelope(value: Any) -> dict[str, Any]:
    """The envelope with normalized fields, or MailError."""
    if not isinstance(value, dict) or not isinstance(value.get("from"), dict):
        raise MailError("malformed mail")
    sender = value["from"]
    mail_id, install_id, message = value.get("id"), sender.get("install_id"), value.get("message")
    if not (isinstance(mail_id, str) and 0 < len(mail_id) <= 64 and re.fullmatch(r"[A-Za-z0-9_-]+", mail_id)):
        raise MailError("malformed mail id")
    if not (isinstance(install_id, str) and 0 < len(install_id) <= 64):
        raise MailError("malformed sender install")
    if not (isinstance(message, str) and message.strip() and len(message) <= MAX_MESSAGE):
        raise MailError("message is empty or too long")
    try:
        return {"id": mail_id, "message": message, "to_bot": valid_bot(value.get("to_bot")),
                "from": {"install_id": install_id, "name": valid_install_name(sender.get("name")),
                         "bot": valid_bot(sender.get("bot"))}}
    except AddressError as exc:
        raise MailError(str(exc)) from None


async def admit(mail: dict[str, Any], peer: Peer, owner: str | None = None) -> dict[str, Any]:
    """Deliver validated mail to the local bot as an async message from ``bot@label``.

    ``owner`` is the local person whose connection carried it (the pushing
    caller, or whoever set up the collecting connection); it lands in their
    chat. Without one, DEFAULT_USER decides.
    """
    import httpx
    from agent_bridge.shared_tls import shared_tls

    address = f"{mail['from']['bot']}@{peer.label}"
    body = {
        "target_bot_id": mail["to_bot"], "message": mail["message"], "sender_bot_id": address,
        "remote_sender": address, "reply_mode": "async", "prefer_steer": False,
        "idempotency_key": f"remote-mail:{mail['id']}",
    }
    if isinstance(owner, str) and owner.strip():
        body["owner_user_id"] = owner.strip()
    async with httpx.AsyncClient(verify=shared_tls()) as client:
        response = await client.post(f"{_APP_BASE_URL}/v1/inter-bot-deliveries", json=body, timeout=15.0)
    try:
        data = response.json()
    except ValueError:
        data = {}
    if not isinstance(data, dict):
        data = {}
    recorded = bool(data.get("delivery_id"))
    if response.status_code >= 500 and not recorded:
        # Transient: not a refusal, so collected mail stays unacknowledged and is retried.
        raise RuntimeError(f"delivery route unavailable ({response.status_code})")
    if response.status_code >= 400 or data.get("success") is False or not recorded:
        # Permanent: refused outright, or recorded already terminal (e.g. no such bot).
        detail = data.get("detail") or data.get("last_error")
        if isinstance(detail, dict):
            detail = detail.get("detail") or detail.get("error")
        if response.status_code == 404:
            detail = f"No bot named {mail['to_bot']!r} here"
        raise MailError(str(detail or f"delivery refused ({response.status_code})"))
    return {"delivery_id": data.get("delivery_id"), "status": data.get("status"), "from": address}


async def _push(config, slug: str, mail: dict[str, Any]) -> dict[str, Any]:
    import httpx
    from agent_bridge.shared_tls import shared_tls

    from ..integrations.connections import IntegrationError
    from ..integrations.mcp_servers.service import McpServers

    servers = McpServers(config)
    try:
        server = await asyncio.to_thread(servers.get, slug)
        if not server.enabled:
            raise MailError(f"The connection {slug!r} is turned off")
        headers = await asyncio.to_thread(servers.headers, server)
    except IntegrationError:
        raise MailError(f"The connection {slug!r} needs signing in again") from None
    except MailError:
        raise
    except Exception:  # noqa: BLE001 - McpServerError not_found and storage errors
        raise MailError(f"No connected install named {slug!r}") from None
    try:
        async with httpx.AsyncClient(verify=shared_tls(), timeout=PUSH_TIMEOUT_SECONDS) as client:
            response = await client.post(origin_of(server.url) + PATH_MAIL, json=mail, headers=headers)
    except httpx.HTTPError as exc:
        raise MailError(f"{slug} could not be reached ({type(exc).__name__})") from None
    try:
        data = response.json()
    except ValueError:
        data = {}
    if response.status_code == 404:
        raise MailError(f"{slug} does not accept bot mail (not a BawtHub install, or an older one)")
    if response.status_code >= 400:
        raise MailError(f"{slug} refused the message: {data.get('error') or response.status_code}")
    return data


async def send(config, sender_bot: str, target: str, message: str,
               idempotency_key: str | None = None) -> dict[str, Any]:
    """Send one message to ``bot@install``; a receipt, or MailError."""
    try:
        address: RemoteAddress = parse_address(target)
    except AddressError as exc:
        raise MailError(str(exc)) from None
    if not (message or "").strip():
        raise MailError("message is required")
    if len(message) > MAX_MESSAGE:
        raise MailError("message is too long")
    store = mail_store(config)
    identity = await asyncio.to_thread(self_identity, config)
    mail = envelope(identity, sender_bot, address.bot, message, idempotency_key)
    peer = await asyncio.to_thread(store.peer_by_label, address.install)
    slug = peer.connection_slug if peer else None
    if slug is None and peer is None:
        slug = address.install  # a connection not yet heard from
    if slug is not None:
        result = await _push(config, slug, mail)
        receiver = result.get("install") if isinstance(result, dict) else None
        receiver_id = receiver.get("install_id") if isinstance(receiver, dict) else None
        if isinstance(receiver_id, str) and 0 < len(receiver_id) <= 64:
            try:
                await asyncio.to_thread(store.seen, receiver_id, valid_install_name(receiver.get("name")), slug)
            except (AddressError, ValueError):
                pass
        return {"success": True, "dispatched": True, "remote": str(address), "via": "connection",
                "mail_id": mail["id"], "remote_delivery_id": result.get("delivery_id")}
    await asyncio.to_thread(store.enqueue, peer.install_id, mail)
    return {"success": True, "dispatched": True, "queued": True, "remote": str(address), "via": "outbox",
            "mail_id": mail["id"],
            "note": f"{address.install} collects it over its connection to this install"}


async def receive(config, raw: Any, connection_slug: str | None = None,
                  owner: str | None = None, *, peer_id: str | None = None) -> dict[str, Any]:
    """Admit one incoming envelope: pushed to us by the signed-in ``owner``, or
    collected over ``connection_slug`` from install ``peer_id``."""
    mail = validate_envelope(raw)
    store = mail_store(config)
    if mail["from"]["install_id"] == await asyncio.to_thread(store.self_id):
        raise MailError("mail from this install to itself")
    if peer_id is not None and mail["from"]["install_id"] != peer_id:
        raise MailError("mail from an install other than the one it was collected from")
    peer = await register(store, mail["from"]["install_id"], mail["from"]["name"], connection_slug,
                          account=owner if connection_slug is None else None)
    return await admit(mail, peer, owner)


async def register(store: RemoteMailStore, install_id: str, name: str, connection_slug: str | None = None,
                   account: str | None = None) -> Peer:
    """Record the peer, or refuse an ``account`` that does not own its install id."""
    try:
        return await asyncio.to_thread(store.seen, install_id, name, connection_slug, account)
    except PeerAccountError as exc:
        raise MailError(str(exc)) from None


async def report_failed(store: RemoteMailStore, peer: Peer, failed: Any, owner: str | None) -> list[str]:
    """Tell the sending bots which collected mail their target install could not
    deliver; returns the ids to take off the queue."""
    done: list[str] = []
    for item in (failed if isinstance(failed, list) else [])[:MAX_ACKS]:
        mail_id = item.get("id") if isinstance(item, dict) else None
        queued = await asyncio.to_thread(store.queued, peer.install_id, mail_id) if isinstance(mail_id, str) else None
        if queued is None:
            continue
        reason = str(item.get("error") or "refused")[:300]
        notice = {
            "id": f"{mail_id}-failed", "to_bot": queued["from"]["bot"],
            "from": {"install_id": peer.install_id, "name": peer.name, "bot": queued["to_bot"]},
            "message": f"Your message to {queued['to_bot']}@{peer.label} was not delivered: {reason}",
        }
        try:
            await admit(notice, peer, owner)
        except MailError as exc:
            logger.warning("remote mail %s: sender not told it failed: %s", mail_id, exc)
        done.append(mail_id)
    return done
