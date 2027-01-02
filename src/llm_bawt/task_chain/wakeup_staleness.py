"""Skip one-time task-tagged bot wake-ups whose task has moved on (TASK-2056).

A bot's wake-up ("check on TASK-N later") is stale when, by the time it fires,
the task is finished, waiting on the user, archived, or was handed off: the
target owned it when the wake-up was made and no longer does. In REVIEW the
owner's part is done, so only its own wake-ups are stale. Recurring and
user-created schedules are exempt: only one-time wake-ups with a proven
creator bot and a task are checked. A reminder the user asked for always fires.

Task state lives in BawtHub, so it is read outside the outbox locks. Any
lookup failure fails open: the wake-up fires as before.

A skipped wake-up is not silent (TASK-2294): its creator bot gets one system
notice with the reason and the original prompt, so work the wake-up was also
carrying (a window, a follow-up) is not stranded.
"""
from __future__ import annotations

import logging
from urllib.parse import quote

import httpx

from ..bawthub_auth import service_auth

logger = logging.getLogger(__name__)

_LOOKUP_TIMEOUT_S = 3.0
SKIPPED_NOTICE_KEY = "schedule.wakeup_skipped"
_DONE = {"COMPLETED": "completed", "CANCELLED": "cancelled", "NEEDS_USER": "waiting on the user"}


def checked(snapshot: dict, kind: str) -> bool:
    """Whether an occurrence is subject to the stale check at all."""
    return bool(
        kind == "scheduled"
        and snapshot.get("creator_bot_id")
        and not snapshot.get("for_user")
        and snapshot.get("task_id")
        and (snapshot.get("timing") or {}).get("kind") == "once"
    )


def stale_reason(snapshot: dict, task: dict | None) -> str | None:
    """Why this wake-up should not fire, or None to fire it."""
    if not isinstance(task, dict):
        return None
    ref = task.get("shortId") or snapshot.get("task_id")
    status = str(task.get("status") or "").upper()
    if task.get("archivedAt"):
        return f"Skipped: {ref} is archived"
    if status in _DONE:
        return f"Skipped: {ref} is {_DONE[status]}"
    owner = str(task.get("agentBotId") or "").strip().lower()
    target = str(snapshot.get("bot_id") or "").strip().lower()
    if status == "REVIEW" and target == owner:
        return f"Skipped: {ref} is in REVIEW"
    # Only a hand-off skips: the target owned the task when the wake-up was
    # made and no longer does. A contributor's wake-up (reviewer, integrator)
    # on someone else's task keeps firing.
    then = str(snapshot.get("task_owner_bot_id") or "").strip().lower()
    if then and then == target and owner != target:
        return f"Skipped: {ref} is now owned by {owner or 'nobody'}, not {target}"
    return None


class TaskMissing(LookupError):
    """BawtHub answered that it has no such task: deleted, or never a real reference."""


def read_task(task_ref: str, part: str = "") -> dict | None:
    """The task from BawtHub, or None when it can't be read now. Raises TaskMissing when there is none.

    Only BawtHub's own answer counts as missing: a proxy also says 404 while BawtHub restarts.
    """
    from ..bawthub_auth.task_api import API_PREFIX
    from ..service_urls import web_url

    try:
        with httpx.Client(base_url=web_url(), timeout=_LOOKUP_TIMEOUT_S, auth=service_auth()) as client:
            response = client.get(f"{API_PREFIX}/tasks/{quote(task_ref, safe='')}{part}")
        if response.status_code not in (200, 404):
            return None
        body = response.json()
    except Exception:
        logger.warning("Task lookup failed for %s%s", task_ref, part, exc_info=True)
        return None
    if response.status_code == 404:
        if isinstance(body, dict) and body.get("error") == "Task not found":
            raise TaskMissing(task_ref)
        return None
    return body if isinstance(body, dict) else None


def _read(task_ref: str, part: str = "") -> dict | None:
    try:
        return read_task(task_ref, part)
    except TaskMissing:
        return None


def fetch_task(task_ref: str) -> dict | None:
    """The task from BawtHub, or None when it is missing or can't be read (fail open)."""
    return _read(task_ref)


def fetch_reviews(task_ref: str) -> list[dict]:
    """The task's latest reviews, newest first; empty when they can't be read."""
    found = (_read(task_ref, "/reviews?limit=5") or {}).get("reviews")
    return [r for r in found if isinstance(r, dict)] if isinstance(found, list) else []


def wakeup_stale_reason(snapshot: dict, kind: str) -> str | None:
    if not checked(snapshot, kind):
        return None
    return stale_reason(snapshot, fetch_task(str(snapshot["task_id"])))


def skipped_notice(snapshot: dict, run_id: str, reason: str) -> str:
    """The notice body for the creator of a skipped wake-up."""
    import json

    from ..prompts.text import prompt_text

    body = prompt_text(SKIPPED_NOTICE_KEY, snapshot.get("creator_bot_id"))
    facts = {
        "reason": reason,
        "task_id": snapshot.get("task_id"),
        "occurrence_id": run_id,
        "scheduled_for": snapshot.get("scheduled_for"),
        "prompt": snapshot.get("prompt"),
    }
    return body + "\n" + json.dumps(facts, ensure_ascii=False, sort_keys=True, default=str)
