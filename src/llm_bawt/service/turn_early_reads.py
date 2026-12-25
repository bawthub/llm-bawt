"""Start an agent turn's task-service reads while the turn is being set up (TASK-4250).

The prompt needs the bot's linked tasks and the board near the end of
preparation. Read there, one after the other, they were most of the app's
share of the wait before a reply. Started here, they overlap admission and
session setup; the prompt code still asks for them itself and gets the result,
or waits for the read already running. Nothing here can fail or hold a turn.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any

logger = logging.getLogger(__name__)

# The loop keeps only weak references to tasks.
_running: set[asyncio.Task] = set()


def in_background(work: Coroutine[Any, Any, Any]) -> asyncio.Task:
    """Run ``work`` beside the turn; it must handle its own failures."""
    task = asyncio.create_task(work)
    _running.add(task)
    task.add_done_callback(_running.discard)
    return task


def start_early_reads(engine, *, bot_id: str, user_id: str) -> None:
    """Begin the linked-task refresh and the board read for this turn's prompt."""
    if engine is None:
        return
    in_background(asyncio.to_thread(_refresh_linked_tasks, engine, bot_id, user_id))
    in_background(asyncio.to_thread(_read_board))


def _refresh_linked_tasks(engine, bot_id: str, user_id: str) -> None:
    from ..working_memory.service import PROMPT_REFRESH_AGE, WorkingMemoryService

    try:
        WorkingMemoryService(engine).reconcile(bot_id, user_id, max_age=PROMPT_REFRESH_AGE)
    except Exception:
        logger.debug("early linked-task refresh failed for %s", bot_id, exc_info=True)


def _read_board() -> None:
    from ..assigned_cards_notice import board_rows

    try:
        board_rows()
    except Exception:
        logger.debug("early board read failed", exc_info=True)
