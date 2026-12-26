"""When a bot's memory was off. What was said then is never read later (TASK-4090).

One row of ``companion_memory_pauses`` per stretch of time, open while memory
is off. The nightly update leaves out every message inside one (:func:`not_paused`).
"""
from __future__ import annotations

import logging
import time
from typing import Any

from sqlalchemy import text

from . import companion_memories as memories

logger = logging.getLogger(__name__)

TABLE = "companion_memory_pauses"
#: The setting that turns memory on and off, as its writers know it.
SETTING = "companion_memory"


def not_paused(timestamp: str) -> str:
    """SQL: memory was on at ``timestamp`` for the bot bound as ``:b``."""
    return (f"NOT EXISTS (SELECT 1 FROM {TABLE} p WHERE p.bot_id = :b AND {timestamp} >= p.from_ts"
            f" AND (p.until_ts IS NULL OR {timestamp} < p.until_ts))")


def sync(config: Any, bot_id: str | None = None, *, now: float | None = None) -> None:
    """Start or end pauses so they match which chat bots have memory on, for one bot or all."""
    from ..bots import BotManager
    from ..utils.db import get_shared_engine

    now = time.time() if now is None else now
    bots = [b for b in BotManager(config).list_bots() if b.bot_type == "chat" and bot_id in (None, b.slug)]
    on = {b.slug: memories.memory_on(config, b) for b in bots}
    with get_shared_engine(config).begin() as conn:
        paused = set(conn.execute(text(f"SELECT bot_id FROM {TABLE} WHERE until_ts IS NULL")).scalars())
        for slug, is_on in on.items():
            if is_on and slug in paused:
                conn.execute(text(f"UPDATE {TABLE} SET until_ts = :now WHERE bot_id = :b AND until_ts IS NULL"),
                             {"b": slug, "now": now})
            elif not is_on and slug not in paused:
                conn.execute(text(f"INSERT INTO {TABLE} (bot_id, from_ts) VALUES (:b, :now) ON CONFLICT DO NOTHING"),
                             {"b": slug, "now": now})


def settings_changed(config: Any, bot_id: str | None = None) -> None:
    """After a save that may have switched memory. The save stands; the nightly check catches up a failure."""
    try:
        sync(config, bot_id)
    except Exception:  # noqa: BLE001
        logger.warning("Memory pauses not updated for %s", bot_id or "all bots", exc_info=True)


def paused_since(conn, bot_id: str) -> float | None:
    return conn.execute(text(f"SELECT from_ts FROM {TABLE} WHERE bot_id = :b AND until_ts IS NULL"),
                        {"b": bot_id}).scalar()
