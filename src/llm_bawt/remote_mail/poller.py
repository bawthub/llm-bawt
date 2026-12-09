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


async def _headers(servers, slug: str):
    server = await asyncio.to_thread(servers.get, slug)
    if not server.enabled:
        raise _Unusable("disabled")
    try:
        return server, await asyncio.to_thread(servers.headers, server)
    except Exception as exc:  # noqa: BLE001 - signed out or credential store outage
        raise _Unusable(type(exc).__name__) from None


async def _fetch_once(client, config, servers, slug: str, acks: list[str]) -> list[str]:
    """One long-poll; returns the ids to acknowledge on the next one."""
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
        "from": identity, "ack": acks, "wait_seconds": WAIT_SECONDS})
    if response.status_code != 200:
        raise _Unusable(f"fetch {response.status_code}")
    delivered: list[str] = []
    for raw in (response.json().get("mail") or [])[:50]:
        mail_id = raw.get("id") if isinstance(raw, dict) else None
        try:
            await receive(config, raw, connection_slug=slug, owner=server.updated_by)
        except MailError as exc:
            # Undeliverable here (unknown bot, malformed): acknowledge so it is not retried forever.
            logger.warning("remote mail %s from %s not delivered: %s", mail_id, slug, exc)
        if isinstance(mail_id, str):
            delivered.append(mail_id)
    return delivered


async def _poll(config, servers, slug: str) -> None:
    import httpx

    acks: list[str] = []
    backoff = 5.0
    async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS) as client:
        while True:
            try:
                acks = await _fetch_once(client, config, servers, slug, acks)
                backoff = 5.0
            except asyncio.CancelledError:
                raise
            except _Unusable as exc:
                logger.info("remote mail: connection %s not collecting (%s)", slug, exc)
                await asyncio.sleep(NOT_AN_INSTALL_RETRY_SECONDS)
            except Exception as exc:  # noqa: BLE001 - network or peer outage: back off, keep acks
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
            for slug in list(tasks):
                if slug not in enabled or tasks[slug].done():
                    tasks.pop(slug).cancel()
            for slug in enabled - set(tasks):
                tasks[slug] = asyncio.create_task(_poll(config, servers, slug), name=f"remote-mail-{slug}")
            await asyncio.sleep(RECONCILE_SECONDS)
    finally:
        for task in tasks.values():
            task.cancel()
