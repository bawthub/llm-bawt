"""App lifespan loop that finishes bot renames (TASK-4564).

Saving a name queues the change (``bot_renames.stage``) and wakes this loop; so
does every turn and delivery that ends, which is when a busy bot becomes idle.
Each step is safe to repeat, so a restart part-way just carries on:

1. ``pending``: once the bot has no call and nothing running, move everything
   here in one transaction and tell open windows.
2. ``moved``: BawtHub moves its own rows, stray rows are moved, then it is done.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from urllib.parse import quote

import httpx

from ...renaming import bot_renames, renamed_bots
from ...renaming.bot_renames import Impossible, NotYet, Rename

log = logging.getLogger(__name__)

#: How often to look again while a bot waits; a call ending wakes nothing here.
WAITING_SECONDS = 5.0
#: Every turn that ends wakes this loop; one pass serves all that arrive within this long.
COMBINE_SECONDS = 1.0


@dataclass(frozen=True)
class LiveBots:
    """How the profile routes make a changed bot live here and in open windows."""

    reload: Callable[..., None]
    announce: Callable[..., Awaitable[None]]


async def _bawthub(method: str, path: str, **kwargs) -> httpx.Response:
    from agent_bridge.shared_tls import shared_tls

    from ...bawthub_auth import service_auth
    from ...service_urls import web_url

    async with httpx.AsyncClient(verify=shared_tls()) as http:
        return await http.request(method, web_url() + path, headers={"X-Agent-Cron": "bot-rename"},
                                  timeout=20, auth=service_auth(), **kwargs)


async def require_no_call(slug: str) -> None:
    """Raise :class:`NotYet` while someone is on a call with the bot, or while that can't be told."""
    try:
        response = await _bawthub("GET", "/api/v1/internal/voice/sessions")
        if response.status_code in (502, 503, 504):
            return  # no voice service is running, so there is no call
        response.raise_for_status()
        sessions = response.json()["sessions"]
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise NotYet(f"open calls can't be checked ({type(exc).__name__})") from exc
    if any(str(row.get("bot_id") or "").strip().lower() == slug for row in sessions):
        raise NotYet(f"{slug} is on a call")


async def move_bawthub(rename: Rename) -> None:
    try:
        response = await _bawthub("POST", f"/api/system/bots/{quote(rename.old_slug, safe='')}/renamed",
                                  json={"slug": rename.new_slug})
        response.raise_for_status()
    except httpx.HTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        raise NotYet(f"BawtHub's own records are not moved yet ({status or type(exc).__name__})") from exc


async def _move(service, engine, rename: Rename, live: LiveBots) -> None:
    await require_no_call(rename.old_slug)
    try:
        moved = await asyncio.to_thread(bot_renames.move, engine, rename)
    except Impossible as why:
        log.warning("Bot %s keeps its ID: %s", rename.old_slug, why)
        await asyncio.to_thread(live.reload, service, rename.old_slug)
        await live.announce(service, rename.old_slug)
        return
    log.info("Bot %s is now %s; moved %s rows in %s places", rename.old_slug, rename.new_slug,
             sum(moved.values()), len(moved))

    def apply() -> None:
        renamed_bots.load(engine)
        live.reload(service, rename.old_slug, deleted=True)
        live.reload(service, rename.new_slug)

    await asyncio.to_thread(apply)
    await live.announce(service, rename.new_slug, renamed_from=rename.old_slug)
    service.dispatcher.wake(rename.new_slug)


async def _finish(service, engine, rename: Rename) -> None:
    from ...bot_reference_sweep import clear_redis_streams

    await move_bawthub(rename)
    await asyncio.to_thread(bot_renames.settle, engine, rename)
    await asyncio.to_thread(clear_redis_streams, rename.old_slug, service.config)

    def finish() -> None:
        with engine.begin() as conn:
            bot_renames.finish(conn, rename.id)

    await asyncio.to_thread(finish)


async def run_pass(service, engine, live: LiveBots) -> bool:
    """Take every unfinished rename as far as it goes now. True when one still waits."""
    def read() -> list[Rename]:
        with engine.connect() as conn:
            return bot_renames.unfinished(conn)

    waiting = False
    for rename in await asyncio.to_thread(read):
        try:
            if rename.status == bot_renames.PENDING:
                await _move(service, engine, rename, live)
                waiting = True  # the next pass finishes it
            else:
                await _finish(service, engine, rename)
        except NotYet as why:
            waiting = True
            await asyncio.to_thread(_note, engine, rename, str(why))
        except Exception as exc:  # one bot's failure never holds back another's rename
            waiting = True
            log.exception("Rename of bot %s to %s failed; it is tried again", rename.old_slug, rename.new_slug)
            await asyncio.to_thread(_note, engine, rename, type(exc).__name__)
    return waiting


def _note(engine, rename: Rename, why: str) -> None:
    with engine.begin() as conn:
        bot_renames.note_error(conn, rename.id, why)


async def run_bot_renames(service, live: LiveBots, *, idle_seconds: float = 30.0) -> str:
    from ...utils.background_loops import this_loop
    from ...utils.commit_wake import backstop, subscribe, wait_for_wake

    engine = service.dispatcher.store.engine
    if engine is None or engine.dialect.name != "postgresql":
        return "no PostgreSQL"
    health = this_loop()
    wake = subscribe(service)
    interval = backstop(service, idle_seconds)
    while True:
        waiting = True
        try:
            waiting = await run_pass(service, engine, live)
            health.succeeded()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            health.failed(exc)
        if await wait_for_wake(wake, WAITING_SECONDS if waiting else interval):
            await asyncio.sleep(COMBINE_SECONDS)
            wake.clear()  # the pass about to run covers these too


__all__ = ["LiveBots", "move_bawthub", "require_no_call", "run_bot_renames", "run_pass"]
