"""TASK-2878: warn an assigner when the target bot is already busy.

Coordinators assign from a fleet snapshot taken at the start of their turn,
so two of them can stack work on one bot minutes apart. tasks_create and
tasks_update still write the assignment; this only reads the target's other
IN_PROGRESS cards at that moment and names the newest in the result. WAITING
and QUEUED cards don't count: they are not the bot's one executable card.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

ApiGet = Callable[..., Awaitable[Any]]

_ASSIGNED = "task.assigned"
_CREATED = "task.created"


def _rows(payload: Any) -> list[dict]:
    rows = payload.get("tasks") if isinstance(payload, dict) else payload
    return [row for row in rows if isinstance(row, dict)] if isinstance(rows, list) else []


def _age(stamp: Any, now: datetime) -> str | None:
    if not isinstance(stamp, str):
        return None
    try:
        when = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    seconds = max(0, int((now - when).total_seconds()))
    if seconds < 90:
        return f"{seconds} s ago"
    if seconds < 90 * 60:
        return f"{round(seconds / 60)} min ago"
    if seconds < 36 * 3600:
        return f"{round(seconds / 3600)} h ago"
    return f"{round(seconds / 86400)} d ago"


def _assignment(activities: Any, target: str) -> dict | None:
    """The newest event that gave this card to ``target``: an assignment, else its creation."""
    rows = activities.get("activities") if isinstance(activities, dict) else None
    if not isinstance(rows, list):
        return None
    created = None
    for row in rows:  # newest first
        if not isinstance(row, dict):
            continue
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        if row.get("type") == _ASSIGNED and meta.get("botId") == target:
            return row
        if row.get("type") == _CREATED and created is None:
            created = row
    return created


async def busy_assignment_warning(
    api_get: ApiGet, target: str | None, written: Any, *, now: datetime | None = None,
) -> str | None:
    """One line naming ``target``'s other IN_PROGRESS card, or None.

    ``written`` is the task row the call just wrote; it never counts against
    itself. Any read failure returns None: the write already succeeded and a
    missing warning must not turn it into an error.
    """
    target = (target or "").strip()
    if not target:
        return None
    own = {str(written.get(key)) for key in ("id", "shortId") if isinstance(written, dict) and written.get(key)}
    try:
        payload = await api_get("/tasks", params={
            "agentBotId": target, "status": "IN_PROGRESS", "sort": "updated", "limit": "25",
        })
    except Exception:
        return None
    others = [
        row for row in _rows(payload)
        if row.get("agentBotId") in (None, target)  # an older BawtHub may ignore the filter
        and str(row.get("status") or "IN_PROGRESS").upper() == "IN_PROGRESS"
        and not own & {str(row.get("id")), str(row.get("shortId"))}
    ]
    if not others:
        return None
    card = others[0]
    ref = card.get("shortId") or card.get("id")
    line = f"{target} already has {ref} IN_PROGRESS"
    try:
        event = _assignment(await api_get("/activity", params={"taskId": str(card.get("id") or ref), "limit": "50"}), target)
    except Exception:
        event = None
    if event is not None:
        actor = event.get("actorId")
        age = _age(event.get("createdAt"), now or datetime.now(timezone.utc))
        if actor:
            line += f", assigned by {actor}"
        if age:
            line += f" {age}"
    if len(others) > 1:
        line += f" (+{len(others) - 1} more IN_PROGRESS)"
    return line + ". The assignment was saved; decide whether it should wait."
