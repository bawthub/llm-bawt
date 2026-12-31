"""Whose files are whose in the bots' workspace (TASK-5002).

A bot's folder and homes there go by a name from ``bot_workspaces``. The row moves with a
rename. It goes with the bot's data, in the same transaction, and leaves the name in
``deleted_workspaces``: a new bot under an old ID gets another name, and the workspace
deletes the files of the old one. See ``agent_bridge.bot_workspace.gone``.
"""
from __future__ import annotations

import asyncio
import logging
import secrets
from contextlib import closing

from sqlalchemy import text

from agent_bridge.bot_workspace.gone import ACTION, KEY, dump

from ..redis_clients import app_redis

log = logging.getLogger(__name__)

RETRY_SECONDS = 30.0
#: The app's loop and what wakes it, while :func:`run_workspace_files` runs.
_wake: tuple[asyncio.AbstractEventLoop, asyncio.Event] | None = None


def name_for(engine, bot_id: str) -> str:
    """The name of the bot's files, made on its first turn in the workspace.

    Random, not counted: a database restored from a backup must not give out one whose
    files are still there. Bots older than the table keep the ID they had then.
    """
    with engine.begin() as conn:
        which = {"bot": bot_id}
        found = conn.execute(text("SELECT name FROM bot_workspaces WHERE bot_id = :bot"), which).scalar()
        return found or conn.execute(text(
            "INSERT INTO bot_workspaces (bot_id, name) VALUES (:bot, :name)"
            " ON CONFLICT (bot_id) DO UPDATE SET bot_id = EXCLUDED.bot_id RETURNING name"),
            {**which, "name": f"bot-{secrets.token_hex(8)}"}).scalar_one()


def retire(conn, bot_id: str) -> None:
    """Have the bot's files deleted. In the transaction that deletes its data, before its rows go."""
    conn.execute(text("INSERT INTO deleted_workspaces SELECT name FROM bot_workspaces WHERE bot_id = :bot"
                      " ON CONFLICT DO NOTHING"), {"bot": bot_id})


def gone(engine) -> set[str]:
    with engine.connect() as conn:
        return set(conn.execute(text("SELECT name FROM deleted_workspaces")).scalars())


def say(engine, config=None) -> None:
    """Tell the workspace whose files to delete. Blocking."""
    from agent_bridge.houses import commands_stream

    client = app_redis(config)
    if client is None:
        return  # no bridge either, so no workspace
    with closing(client):
        client.set(KEY, dump(gone(engine)))
        # Only the main stream: the bridge the workspace belongs to reads that one.
        client.xadd(commands_stream(""), {"action": ACTION, "backend": "claude-code"},
                    maxlen=1000, approximate=True)


def say_again() -> None:
    """A bot's data was deleted. From any thread."""
    if _wake:
        loop, event = _wake
        loop.call_soon_threadsafe(event.set)


async def run_workspace_files(service) -> str:
    """Say it when the app starts and after each delete, until it was sent."""
    global _wake
    from ..utils.background_loops import this_loop

    engine = service.dispatcher.store.engine
    if engine is None or engine.dialect.name != "postgresql":
        return "no PostgreSQL"
    health = this_loop()
    event = asyncio.Event()
    _wake = asyncio.get_running_loop(), event
    try:
        while True:
            event.clear()
            try:
                await asyncio.to_thread(say, engine, service.config)
                health.succeeded()
            except Exception as exc:  # noqa: BLE001 - said again shortly
                health.failed(exc)
                await asyncio.sleep(RETRY_SECONDS)
                continue
            await event.wait()
    finally:
        _wake = None


__all__ = ["gone", "name_for", "retire", "run_workspace_files", "say", "say_again"]
