"""The live ops-job ledger read: what every banner and the Operations strip show.

Shared by ``GET /v1/ops/jobs/live`` and the state watcher's ``ops_jobs_live``
event (TASK-3183), so a client that patches from the event and one that reloads
hold the same rows.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from ..task_refs import short_task_ref
from .quiesce_status import attach_members

logger = logging.getLogger(__name__)

#: Outcomes stay this long, so a short job can't finish and vanish between reads.
RECENT_TERMINAL_SECONDS = 60


def attach_caller_task(engine: Any, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Set ``caller.task`` (``TASK-N``) from the submitting turn's card (TASK-3250).

    Restart ops take no card argument, so the card the requesting turn was
    working on is the only way the UI can say which card a restart serves. The
    ops service calls this too and can't ask BawtHub, so turns store ``TASK-N``.
    """
    turn_ids = sorted({str(c["turn_id"]) for j in jobs
                       if isinstance(c := j.get("caller"), dict) and c.get("turn_id")})
    if not turn_ids:
        return jobs
    try:
        from ..turn_task import resolve_turn_tasks

        with engine.connect() as conn:
            found = resolve_turn_tasks(conn, turn_ids=turn_ids)
    except Exception:
        logger.debug("live jobs: caller task lookup failed", exc_info=True)
        return jobs
    by_turn: dict[str, str] = {}
    for turn in found:  # newest first per turn; keep the first
        by_turn.setdefault(turn.turn_id, turn.task_ref)
    for job in jobs:
        caller = job.get("caller")
        if isinstance(caller, dict) and (ref := by_turn.get(str(caller.get("turn_id") or ""))):
            caller["task"] = short_task_ref(ref)
    return jobs


def live_jobs_snapshot(store: Any) -> list[dict]:
    """All nonterminal jobs plus fresh outcomes, unpaginated."""
    since = datetime.now(timezone.utc) - timedelta(seconds=RECENT_TERMINAL_SECONDS)
    rows = store.find_active_jobs(limit=None, recent_terminal_since=since)
    jobs = [r.to_api(include_output=False) for r in rows]
    return attach_members(store.engine, attach_caller_task(store.engine, jobs))
