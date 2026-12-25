"""Collect mail queued for this install on the installs it is connected to (TASK-2946).

One loop per enabled MCP server connection. A connection that is not a
BawtHub install (no install endpoint) or is signed out is rechecked slowly;
a BawtHub install is long-polled, so a reply arrives within seconds while an
idle connection costs about two requests a minute.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from .mail import PATH_FETCH, PATH_INSTALL, MailError, mail_store, origin_of, receive, self_identity

logger = logging.getLogger(__name__)

RECONCILE_SECONDS = 60.0
NOT_AN_INSTALL_RETRY_SECONDS = 1800.0
WAIT_SECONDS = 25.0
REQUEST_TIMEOUT_SECONDS = WAIT_SECONDS + 15.0
MAX_BACKOFF_SECONDS = 300.0


class _Unusable(Exception):
    """Not a BawtHub install, or its credential is unusable right now."""


class _Refused(_Unusable):
    """A BawtHub install that won't hand over this install's mail, so none of it arrives."""


def _refusal(response) -> str:
    try:
        reason = response.json().get("error")
    except (ValueError, AttributeError):  # a proxy's error page
        reason = None
    return " ".join(str(reason or f"HTTP {response.status_code}").split())[:300]


async def _headers(servers, slug: str):
    server = await asyncio.to_thread(servers.get, slug)
    if not server.enabled:
        raise _Unusable("disabled")
    try:
        return server, await asyncio.to_thread(servers.headers, server)
    except Exception as exc:  # noqa: BLE001 - signed out or credential store outage
        raise _Unusable(type(exc).__name__) from None


async def _fetch_once(client, config, servers, slug: str, report: dict[str, list]) -> dict[str, list]:
    """One long-poll; returns what the next one reports: ids collected, and those undeliverable here."""
    server, headers = await _headers(servers, slug)
    origin = origin_of(server.url)
    info = await client.get(origin + PATH_INSTALL, headers=headers)
    if info.status_code != 200:
        raise _Unusable(f"install endpoint {info.status_code}")
    peer = info.json()
    store = mail_store(config)
    if peer.get("install_id") == await asyncio.to_thread(store.self_id):
        raise _Unusable("connection points at this install")
    identity = await asyncio.to_thread(self_identity, config)
    response = await client.post(origin + PATH_FETCH, headers=headers, json={
        "from": identity, **report, "wait_seconds": WAIT_SECONDS})
    if response.status_code != 200:
        raise _Refused(_refusal(response))
    collected: dict[str, list] = {"ack": [], "failed": []}
    for raw in (response.json().get("mail") or [])[:50]:
        mail_id = raw.get("id") if isinstance(raw, dict) else None
        try:
            await receive(config, raw, connection_slug=slug, owner=server.updated_by,
                          peer_id=peer.get("install_id"))
        except MailError as exc:
            # Undeliverable here (unknown bot, malformed): acknowledge so it is not retried forever,
            # and say why, so the sending bot is told.
            logger.warning("remote mail %s from %s not delivered: %s", mail_id, slug, exc)
            if isinstance(mail_id, str):
                collected["failed"].append({"id": mail_id, "error": str(exc)[:300]})
        if isinstance(mail_id, str):
            collected["ack"].append(mail_id)
    return collected


async def _poll(config, servers, slug: str) -> None:
    import httpx
    from agent_bridge.shared_tls import shared_tls

    report: dict[str, list] = {"ack": [], "failed": []}
    backoff = 5.0
    async with httpx.AsyncClient(verify=shared_tls(), timeout=REQUEST_TIMEOUT_SECONDS) as client:
        while True:
            try:
                report = await _fetch_once(client, config, servers, slug, report)
                backoff = 5.0
            except asyncio.CancelledError:
                raise
            except _Unusable as exc:
                if isinstance(exc, _Refused):
                    logger.warning("remote mail: %s refused to hand over mail for this install: %s", slug, exc)
                else:
                    logger.info("remote mail: connection %s not collecting (%s)", slug, exc)
                await asyncio.sleep(NOT_AN_INSTALL_RETRY_SECONDS)
            except Exception as exc:  # noqa: BLE001 - network or peer outage: back off, keep the report
                logger.warning("remote mail: collecting from %s failed (%s)", slug, type(exc).__name__)
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, MAX_BACKOFF_SECONDS)


async def run_remote_mail_poller(config: Any) -> None:
    """Keep one collector per enabled connection; reconcile the set every minute."""
    from ..integrations.mcp_servers.service import McpServers

    servers = McpServers(config)
    tasks: dict[str, asyncio.Task] = {}
    try:
        while True:
            try:
                enabled = {s.slug for s in await asyncio.to_thread(servers.store.list) if s.enabled}
            except Exception as exc:  # noqa: BLE001 - storage outage: keep current collectors
                logger.warning("remote mail: connection list unavailable (%s)", type(exc).__name__)
                enabled = set(tasks)
            try:
                await asyncio.to_thread(lambda: mail_store(config).prune())
            except Exception as exc:  # noqa: BLE001 - storage outage: next round
                logger.warning("remote mail: old mail not pruned (%s)", type(exc).__name__)
            for slug in list(tasks):
                if slug not in enabled or tasks[slug].done():
                    tasks.pop(slug).cancel()
            for slug in enabled - set(tasks):
                tasks[slug] = asyncio.create_task(_poll(config, servers, slug), name=f"remote-mail-{slug}")
            await asyncio.sleep(RECONCILE_SECONDS)
    finally:
        for task in tasks.values():
            task.cancel()
