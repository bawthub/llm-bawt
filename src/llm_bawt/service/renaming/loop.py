"""App lifespan loop that finishes bot renames (TASK-4564).

Saving a name queues the change (``bot_renames.stage``) and wakes this loop; so
does every turn and delivery that ends, which is when a busy bot becomes idle.
Each step is safe to repeat, so a restart part-way just carries on:

1. ``pending``: once the bot has no call and nothing running, the voice service
   keeps new calls to it waiting while everything moves in one transaction,
   with BawtHub's own rows as its last step. If that fails, BawtHub puts its
   rows back and the bot is as it was. Then open windows are told.
2. ``moved``: rows written under the old ID meanwhile are moved, here and in
   BawtHub, then it is done.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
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


def _error_code(response: httpx.Response) -> object:
    try:
        body = response.json()
    except ValueError:
        return None
    return body.get("code") if isinstance(body, dict) else None


async def _voice(bot: str, action: str, **kwargs) -> httpx.Response | None:
    """Ask the voice service about calls with ``bot``; None when this installation has none, so no call either."""
    path = f"/api/v1/internal/voice/bots/{quote(bot, safe='')}/{action}"
    try:
        response = await _bawthub("POST", path, **kwargs)
    except httpx.HTTPError as exc:
        raise NotYet(f"open calls can't be checked ({type(exc).__name__})") from exc
    # Any other failure may hide a voice service that still takes calls.
    return None if response.status_code == 503 and _error_code(response) == "voice_not_configured" else response


@dataclass
class _Hold:
    """New calls to the bot wait, and at ``until`` they stop waiting."""

    until: float
    renamed_to: str | None = None


@asynccontextmanager
async def _calls_held(slug: str) -> AsyncIterator[_Hold]:
    """No call with the bot is open, and none starts, inside this block."""
    asked = time.monotonic()
    response = await _voice(slug, "hold-calls")
    if response is None:
        yield _Hold(until=float("inf"))
        return
    if response.status_code == 409:
        raise NotYet(f"{slug} is on a call")
    try:
        response.raise_for_status()
        hold = _Hold(until=asked + float(response.json()["seconds"]))
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise NotYet(f"open calls can't be checked ({type(exc).__name__})") from exc
    try:
        yield hold
    finally:
        try:
            await _voice(slug, "release-calls", json={"renamed_to": hold.renamed_to})
        except NotYet as why:
            log.warning("Calls to %s start again once their wait runs out: %s", slug, why)


async def move_bawthub(old: str, new: str) -> None:
    """Have BawtHub's own rows follow the bot from ``old`` to ``new``."""
    try:
        response = await _bawthub("POST", f"/api/system/bots/{quote(old, safe='')}/renamed", json={"slug": new})
        response.raise_for_status()
    except httpx.HTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        raise NotYet(f"BawtHub's own records can't be moved now ({status or type(exc).__name__})") from exc


def _write(engine, change: Callable[..., None], *args) -> None:
    with engine.begin() as conn:
        change(conn, *args)


async def _put_bawthub_back(engine, rename: Rename, slug: str) -> None:
    """BawtHub's rows return to the ID the bot still has."""
    await move_bawthub(slug, rename.old_slug)
    await asyncio.to_thread(_write, engine, bot_renames.set_bawthub_slug, rename.id, None)


async def _move_everything(engine, rename: Rename, hold: _Hold) -> dict[str, int]:
    """The move here and in BawtHub: both, or neither."""
    here = asyncio.get_running_loop()
    asked = False

    def last_step() -> None:
        nonlocal asked
        asked = True
        asyncio.run_coroutine_threadsafe(move_bawthub(rename.old_slug, rename.new_slug), here).result()
        if time.monotonic() >= hold.until:
            raise NotYet("it took too long to keep calls waiting")

    def moved_anyway() -> bool:
        with engine.connect() as conn:
            return bot_renames.has_moved(conn, rename.id)

    # Written first, so even a crash in the middle leaves a note of what to put back.
    await asyncio.to_thread(_write, engine, bot_renames.set_bawthub_slug, rename.id, rename.new_slug)
    try:
        return await asyncio.to_thread(bot_renames.move, engine, rename, last_step)
    except Exception:
        if asked:
            if await asyncio.to_thread(moved_anyway):
                return {}  # only the answer to the commit was lost
            await _put_bawthub_back(engine, rename, rename.new_slug)
        else:
            await asyncio.to_thread(_write, engine, bot_renames.set_bawthub_slug, rename.id, None)
        raise


async def _move(service, engine, rename: Rename, live: LiveBots) -> None:
    async with _calls_held(rename.old_slug) as hold:
        try:
            moved = await _move_everything(engine, rename, hold)
        except Impossible as why:
            log.warning("Bot %s keeps its ID: %s", rename.old_slug, why)
            await asyncio.to_thread(live.reload, service, rename.old_slug)
            await live.announce(service, rename.old_slug)
            return
        hold.renamed_to = rename.new_slug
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

    await move_bawthub(rename.old_slug, rename.new_slug)
    await asyncio.to_thread(bot_renames.settle, engine, rename)
    await asyncio.to_thread(clear_redis_streams, rename.old_slug, service.config)
    await asyncio.to_thread(_write, engine, bot_renames.finish, rename.id)


async def run_pass(service, engine, live: LiveBots) -> bool:
    """Take every unfinished rename as far as it goes now. True when one still waits."""
    def read() -> list[Rename]:
        with engine.connect() as conn:
            return bot_renames.unfinished(conn)

    waiting = False
    for rename in await asyncio.to_thread(read):
        try:
            if rename.bawthub_slug is not None:
                await _put_bawthub_back(engine, rename, rename.bawthub_slug)
            if rename.status == bot_renames.PENDING:
                await _move(service, engine, rename, live)
                waiting = True  # the next pass finishes it
            elif rename.status == bot_renames.MOVED:
                await _finish(service, engine, rename)
        except NotYet as why:
            waiting = True
            await asyncio.to_thread(_write, engine, bot_renames.note_error, rename.id, str(why))
        except Exception as exc:  # one bot's failure never holds back another's rename
            waiting = True
            log.exception("Rename of bot %s to %s failed; it is tried again", rename.old_slug, rename.new_slug)
            await asyncio.to_thread(_write, engine, bot_renames.note_error, rename.id, type(exc).__name__)
    return waiting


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


__all__ = ["LiveBots", "move_bawthub", "run_bot_renames", "run_pass"]
