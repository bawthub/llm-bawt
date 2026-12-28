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
from contextlib import asynccontextmanager, suppress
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
#: A bot with a long history takes minutes to move. Its calls are asked to wait again this
#: often meanwhile, well within the time one asking lasts.
RENEW_SECONDS = 15.0
#: A move that worked longer than ``WAITING_SECONDS`` and failed is not repeated before
#: this many times as long has passed.
RETRY_FACTOR = 10
#: When (``time.monotonic``) such a move may run again, by rename and new ID.
_retry_at: dict[tuple[int, str], float] = {}
#: BawtHub gives up on moving its rows after 60 s. Its answer is awaited longer than that, and
#: when none came, this long passes before anything relies on where the rows are.
BAWTHUB_SECONDS = 70.0
#: When (``time.monotonic``) BawtHub is surely done with what it was last asked, by rename.
_settled_at: dict[int, float] = {}


class OnCall(NotYet):
    """The voice service says a call with the bot is open."""


class Unanswered(NotYet):
    """BawtHub was asked to move its rows and may still do it."""


@dataclass(frozen=True)
class LiveBots:
    """How the profile routes make a changed bot live here and in open windows."""

    reload: Callable[..., None]
    announce: Callable[..., Awaitable[None]]


async def _bawthub(method: str, path: str, *, timeout: float = 20, **kwargs) -> httpx.Response:
    from agent_bridge.shared_tls import shared_tls

    from ...bawthub_auth import service_auth
    from ...service_urls import web_url

    async with httpx.AsyncClient(verify=shared_tls()) as http:
        return await http.request(method, web_url() + path, headers={"X-Agent-Cron": "bot-rename"},
                                  timeout=timeout, auth=service_auth(), **kwargs)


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


async def _hold_calls(slug: str) -> float:
    """Keep new calls to the bot waiting; returns until when.

    Asking again replaces the earlier hold, and calls already waiting keep waiting.
    """
    asked = time.monotonic()
    response = await _voice(slug, "hold-calls")
    if response is None:
        return float("inf")
    if response.status_code == 409:
        raise OnCall(f"{slug} is on a call")
    try:
        response.raise_for_status()
        return asked + float(response.json()["seconds"])
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise NotYet(f"open calls can't be checked ({type(exc).__name__})") from exc


async def _keep_holding(slug: str, hold: _Hold, over: asyncio.Event) -> None:
    while True:
        with suppress(TimeoutError):
            await asyncio.wait_for(over.wait(), RENEW_SECONDS)
            return
        try:
            hold.until = await _hold_calls(slug)
        except OnCall as why:  # the voice service lost the hold (a restart, say), so this move is off
            hold.until = float("-inf")
            log.warning("The ID change of %s stops: %s", slug, why)
            return
        except NotYet as why:  # the last hold still counts until it runs out
            log.warning("Calls to %s could not be kept waiting longer: %s", slug, why)


@asynccontextmanager
async def _calls_held(slug: str) -> AsyncIterator[_Hold]:
    """No call with the bot is open, and none starts, inside this block, however long it takes."""
    hold = _Hold(until=await _hold_calls(slug))
    if hold.until == float("inf"):
        yield hold
        return
    over = asyncio.Event()
    renewing = asyncio.create_task(_keep_holding(slug, hold, over))
    try:
        yield hold
    finally:
        # Not cancelled: a request on its way could hold calls again after the release.
        over.set()
        await renewing
        try:
            await _voice(slug, "release-calls", json={"renamed_to": hold.renamed_to})
        except NotYet as why:
            log.warning("Calls to %s start again once their wait runs out: %s", slug, why)


async def move_bawthub(old: str, new: str) -> None:
    """Have BawtHub's own rows follow the bot from ``old`` to ``new``."""
    try:
        response = await _bawthub("POST", f"/api/system/bots/{quote(old, safe='')}/renamed", json={"slug": new},
                                  timeout=BAWTHUB_SECONDS)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        # 502 and 504 come from a proxy that lost BawtHub, not from BawtHub.
        kind = Unanswered if status in (502, 504) else NotYet
        raise kind(f"BawtHub's own records can't be moved now ({status})") from exc
    except httpx.HTTPError as exc:
        kind = NotYet if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout)) else Unanswered
        raise kind(f"BawtHub's own records can't be moved now ({type(exc).__name__})") from exc


async def _move_rows(rename: Rename, old: str, new: str) -> None:
    """:func:`move_bawthub`, but never while an earlier request for this rename may still take effect."""
    if time.monotonic() < _settled_at.get(rename.id, 0):
        raise NotYet("BawtHub may still be moving its own records")
    _settled_at[rename.id] = 0
    try:
        await move_bawthub(old, new)
    except Unanswered:
        _settled_at[rename.id] = time.monotonic() + BAWTHUB_SECONDS
        raise


def _write(engine, change: Callable[..., None], *args) -> None:
    with engine.begin() as conn:
        change(conn, *args)


async def _put_bawthub_back(engine, rename: Rename, slug: str) -> None:
    """BawtHub's rows return to the ID the bot still has."""
    # Not known here: the app stopped part-way, perhaps with a request on its way.
    _settled_at.setdefault(rename.id, time.monotonic() + BAWTHUB_SECONDS)
    await _move_rows(rename, slug, rename.old_slug)
    await asyncio.to_thread(_write, engine, bot_renames.set_bawthub_slug, rename.id, None)


async def _move_everything(engine, rename: Rename, hold: _Hold) -> dict[str, int]:
    """The move here and in BawtHub: both, or neither."""
    here = asyncio.get_running_loop()
    asked = False

    def require_held() -> None:
        if time.monotonic() >= hold.until:
            raise NotYet("calls could not be kept waiting long enough")

    def last_step() -> None:
        nonlocal asked
        require_held()  # before BawtHub's rows move, so they needn't be put back
        asked = True
        asyncio.run_coroutine_threadsafe(_move_rows(rename, rename.old_slug, rename.new_slug), here).result()
        require_held()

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

    await _move_rows(rename, rename.old_slug, rename.new_slug)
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
                waiting = True  # the next pass finishes it, or tries again
                attempt, started = (rename.id, rename.new_slug), time.monotonic()
                if started < _retry_at.get(attempt, 0):
                    continue
                try:
                    await _move(service, engine, rename, live)
                except Exception:
                    if (took := time.monotonic() - started) > WAITING_SECONDS:
                        _retry_at[attempt] = time.monotonic() + took * RETRY_FACTOR
                    raise
                _retry_at.pop(attempt, None)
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
