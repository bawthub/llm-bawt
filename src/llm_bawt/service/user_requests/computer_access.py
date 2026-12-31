"""Every change to computer access and to the bots waiting for it (TASK-4073, TASK-4520).

Each one ends by sending every open window the whole new state, so Home needs
no read of its own. They run one at a time from the first write to that send, so
the board and the windows end where the database does.
"""
from __future__ import annotations

import asyncio
import functools
import logging
from collections.abc import Awaitable, Callable
from typing import Any

from ... import computer_access
from ...approvals import access_requests as requests
from ...delivery.notice import announcer
from ...utils.config import Config
from ...utils.db import get_shared_engine
from ..dependencies import get_service

log = logging.getLogger(__name__)

#: The app is one process with one event loop, so this orders every change.
_changing = asyncio.Lock()


def _one_at_a_time(change: Callable[..., Awaitable[Any]]) -> Callable[..., Awaitable[Any]]:
    @functools.wraps(change)
    async def in_turn(*args, **kwargs):
        async with _changing:
            return await change(*args, **kwargs)
    return in_turn


def state_of(conn) -> dict[str, Any]:
    """The switch, whether a person has ``decided``, and while it is off the ``requests`` waiting on it."""
    state = computer_access.read(conn)
    if state["changed_by"] is None and computer_access.is_new_install(conn):
        state["allowed"] = False  # setup is still going on; its first bot starts locked
    return {**state, "requests": [] if state["allowed"] else requests.waiting(conn)}


def read_state() -> dict[str, Any]:
    with get_shared_engine(Config()).connect() as conn:
        return state_of(conn)


async def _publish(state: dict[str, Any]) -> None:
    subscriber = getattr(get_service(), "_redis_subscriber", None)
    if subscriber is None:
        return
    try:
        await subscriber.publish_global_config_event({"_type": "computer_access_changed", "access": state})
    except Exception:  # noqa: BLE001 - the choice is saved; windows read it again on reconnect
        log.warning("computer_access_changed publish failed", exc_info=True)


@_one_at_a_time
async def set_allowed(allowed: bool, *, actor: str) -> dict[str, Any]:
    """A person's choice. Yes tells every bot that asked; no answers them all with "Not now"."""
    dispatcher = get_service().dispatcher

    def write():
        with get_shared_engine(Config()).begin() as conn:
            computer_access.set_allowed(conn, allowed, actor=actor)
            told = requests.tell_waiting(conn, dispatcher.store) if allowed else []
            if not allowed:
                requests.dismiss_all(conn)
            return state_of(conn), told

    state, told = await asyncio.to_thread(write)
    for request, record, duplicate in told:
        # The card first, so the bot's turn finds it as its own again.
        if request["task_ref"]:
            await asyncio.to_thread(requests.card_resumes, request["task_ref"])
        announcer(dispatcher)(record, duplicate)
    await _publish(state)
    return state


@_one_at_a_time
async def ask(*, bot_id: str, user_id: str, turn_id: str) -> dict[str, Any]:
    """Record a bot's request and show it; ``{status, task}``."""
    def write():
        with get_shared_engine(Config()).begin() as conn:
            if computer_access.hold(conn)["allowed"]:
                return None, None, None
            task, message_id = requests.add(conn, bot_id=bot_id, user_id=user_id, turn_id=turn_id)
            return task, message_id, state_of(conn)

    task, message_id, state = await asyncio.to_thread(write)
    if state is None:
        return {"status": "already_on", "task": None}
    if task:
        await asyncio.to_thread(requests.card_needs_user, task, bot_id, message_id)
    await _publish(state)
    return {"status": "requested", "task": task}


@_one_at_a_time
async def dismiss(*, turn_id: str, user_id: str) -> dict[str, Any]:
    """"Not now" to what that turn asked that person; the state, and whether a request was ``dismissed``."""
    def write():
        with get_shared_engine(Config()).begin() as conn:
            dismissed = requests.dismiss(conn, turn_id=turn_id, user_id=user_id)
            return state_of(conn), dismissed

    state, dismissed = await asyncio.to_thread(write)
    await _publish(state)
    return {**state, "dismissed": dismissed}


@_one_at_a_time
async def drop_unneeded(rows: list[dict[str, Any]]) -> None:
    """Forget requests whose chat was left or whose card closed."""
    def write():
        with get_shared_engine(Config()).begin() as conn:
            gone = [requests.drop(conn, bot_id=r["bot_id"], user_id=r["user_id"], turn_id=r["turn_id"])
                    for r in rows]
            return state_of(conn) if any(gone) else None

    state = await asyncio.to_thread(write) if rows else None
    if state is not None:
        await _publish(state)


async def drop_left(bot_id: str, user_id: str, left: Callable[[str], bool]) -> None:
    """Forget what the bot asked for in the plain chat this user left for a new one."""
    def find():
        with get_shared_engine(Config()).connect() as conn:
            rows = requests.from_chat(conn, bot_id=bot_id, user_id=user_id)
        return [row for row in rows if left(row["turn_id"])]

    await drop_unneeded(await asyncio.to_thread(find))


__all__ = ["ask", "dismiss", "drop_left", "drop_unneeded", "read_state", "set_allowed", "state_of"]
