"""The live ops-job ledger read: what every banner and the Operations strip show.

Shared by ``GET /v1/ops/jobs/live`` and the state watcher's ``ops_jobs_live``
event (TASK-3183), so a client that patches from the event and one that reloads
hold the same rows.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any

from .quiesce_status import attach_members
from .release_status import attach_release_status

logger = logging.getLogger(__name__)

#: Outcomes stay this long, so a short job can't finish and vanish between reads.
RECENT_TERMINAL_SECONDS = 60

#: cuid -> ``TASK-N`` (or None when BawtHub didn't know it). A card's short id
#: never changes, so one lookup per card serves every later snapshot.
_SHORT_IDS: dict[str, str | None] = {}


def _short_id(ref: str) -> str | None:
    if ref.upper().startswith("TASK-"):
        return ref
    if ref in _SHORT_IDS:
        return _SHORT_IDS[ref]
    short: str | None = None
    try:
        import httpx

        from ..bawthub_auth import service_auth
        from ..bawthub_auth.task_api import API_PREFIX, task_api_url

        response = httpx.get(f"{task_api_url()}{API_PREFIX}/refs", params={"ref": ref},
                             auth=service_auth(), timeout=0.5)
        response.raise_for_status()
        match = (response.json().get("tasks") or {}).get(ref)
        if isinstance(match, dict) and match.get("shortId"):
            short = str(match["shortId"])
    except Exception:
        logger.debug("live jobs: no short id for %s", ref, exc_info=True)
        return None  # not cached: a transient failure retries next snapshot
    _SHORT_IDS[ref] = short
    return short


def attach_caller_task(engine: Any, jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Set ``caller.task`` (``TASK-N``) from the submitting turn's card (TASK-3250).

    Restart ops take no card argument, so the card the requesting turn was
    working on is the only way the UI can say which card a restart serves.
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
            caller["task"] = _short_id(ref)
    return jobs


def live_jobs_snapshot(store: Any) -> list[dict]:
    """All nonterminal jobs plus fresh outcomes, unpaginated."""
    since = datetime.now(timezone.utc) - timedelta(seconds=RECENT_TERMINAL_SECONDS)
    rows = store.find_active_jobs(limit=None, recent_terminal_since=since)
    jobs = attach_release_status(store.engine, [r.to_api(include_output=False) for r in rows])
    return attach_members(store.engine, attach_caller_task(store.engine, jobs))
