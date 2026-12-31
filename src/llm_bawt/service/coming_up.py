"""What a person has coming up: their reminders and topic reports (TASK-4086).

The homepage panel shows only what the person asked for: schedules marked
``for_user``, ones they made by hand (no creator bot) and their topic reports,
each with its latest finished one until they open it.
A bot's own wake-ups never appear. A reminder whose latest run didn't go off
stays listed until the person dismisses it or a later run succeeds.

Every change goes out as ``coming_up_changed`` with the whole list, so open
pages never have to read it again.
"""
from __future__ import annotations

import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import or_, text
from sqlmodel import Session, select

from .scheduled_prompts.management import display_name
from .scheduled_prompts.models import PromptOccurrence, PromptSchedule
from .scheduled_prompts.store import db_utc
from .scheduler import ScheduledJob

log = logging.getLogger(__name__)

EVENT_TYPE = "coming_up_changed"
#: How long a reminder that didn't go off stays listed.
MISSED_FOR = timedelta(days=7)
#: Why it didn't, for the page to put into words.
MISSED = {"failed": "failed", "skipped": "late", "unknown": "unknown"}

#: What is listed before everything else, in order.
_FIRST = {"missed": 0, "new_report": 1}

_last_sent: dict[str, Any] = {}
_sending = threading.Lock()


def _persons():
    """The schedules a person asked for, or made by hand."""
    return or_(PromptSchedule.for_user.is_(True), PromptSchedule.creator_bot_id.is_(None))


def _iso(value: datetime) -> str:
    return db_utc(value).isoformat()


def _reminders(session: Session, user: str, now: datetime) -> tuple[list[dict], bool]:
    rows = session.exec(
        select(ScheduledJob, PromptSchedule).join(PromptSchedule, PromptSchedule.job_id == ScheduledJob.id)
        .where(PromptSchedule.owner_user_id == user, _persons())).all()
    items = []
    for job, schedule in rows:
        if schedule.lifecycle == "cancelled":
            continue
        shared = {"schedule_id": job.id, "title": display_name(schedule),
                  "bot_id": job.bot_id if schedule.target_mode == "specific" else None}
        last = session.exec(
            select(PromptOccurrence).where(PromptOccurrence.job_id == job.id, PromptOccurrence.kind == "scheduled")
            .order_by(PromptOccurrence.created_at.desc()).limit(1)).first()
        if (last is not None and last.state in MISSED and last.missed_dismissed_at is None
                and db_utc(last.scheduled_for) > now - MISSED_FOR):
            items.append({**shared, "id": f"run:{last.run_id}", "kind": "missed", "run_id": last.run_id,
                          "at": _iso(last.scheduled_for), "reason": MISSED[last.state]})
        if schedule.lifecycle == "active" and job.enabled and job.next_run_at is not None:
            timing = schedule.timing_json
            items.append({**shared, "id": job.id, "kind": "once" if timing["kind"] == "once" else "repeat",
                          "at": _iso(job.next_run_at), "cron": timing.get("cron_expression"),
                          "interval_seconds": timing.get("interval_seconds"), "ring": schedule.ring})
    return items, bool(rows)


def _reports(session: Session, user: str, now: datetime) -> list[dict]:
    from ..topic_reports.sources import resolve
    from ..topic_reports.store import next_at

    rows = session.connection().execute(text(
        "SELECT id, bot_id, topic, cadence, local_time, timezone, due_at, updated_at FROM topic_watches"
        " WHERE lower(user_id) = :user AND state = 'on' AND due_at IS NOT NULL"), {"user": user}).mappings()
    return [{"id": f"report:{row['id']}", "kind": "report", "title": f"{resolve(row['topic']).label} report",
             "bot_id": row["bot_id"], "at": _iso(next_at(row, now)), "cadence": row["cadence"],
             "local_time": row["local_time"], "timezone": row["timezone"]} for row in rows]


def _new_reports(session: Session, user: str, now: datetime) -> list[dict]:
    """Each watch's latest finished report, until the person opens it."""
    from ..topic_reports.sources import resolve
    from ..topic_reports.store import KEPT_DAYS

    done = "status NOT IN ('collecting', 'writing')"
    rows = session.connection().execute(text(
        "SELECT r.id, r.topic, r.status, r.updated_at, w.bot_id FROM topic_reports r"
        " JOIN topic_watches w ON w.id = r.watch_id"
        f" WHERE lower(w.user_id) = :user AND r.opened_at IS NULL AND r.slot >= :since AND r.{done}"
        f" AND NOT EXISTS (SELECT 1 FROM topic_reports n WHERE n.watch_id = r.watch_id AND n.slot > r.slot AND n.{done})"
        " ORDER BY r.updated_at DESC, r.id"),
        {"user": user, "since": now - timedelta(days=KEPT_DAYS)}).mappings()
    return [{"id": f"new-report:{row['id']}", "kind": "new_report", "title": f"{resolve(row['topic']).label} report",
             "bot_id": row["bot_id"], "at": _iso(row["updated_at"]), "report_id": row["id"], "status": row["status"]}
            for row in rows]


def read(engine, user: str, now: datetime | None = None) -> dict[str, Any]:
    """``{at, items, reminded}``: what didn't go off first, then new reports (newest first), then by next time.

    ``reminded``: whether the person ever had a reminder, so the page stops
    offering examples.
    """
    now, as_of = now or datetime.now(UTC), int(time.time() * 1000)
    with Session(engine) as session:
        reminders, reminded = _reminders(session, user, now)
        items = sorted(reminders + _reports(session, user, now), key=lambda item: (item["at"], item["id"]))
        items += _new_reports(session, user, now)
    items.sort(key=lambda item: _FIRST.get(item["kind"], len(_FIRST)))
    return {"at": as_of, "items": items, "reminded": reminded}


def dismiss_missed(engine, user: str, schedule_id: str, run_id: str, dismissed: bool) -> bool:
    """Hide a reminder that didn't go off, or bring it back. False when there is none."""
    with engine.begin() as conn:
        return conn.execute(text(
            "UPDATE prompt_occurrences SET missed_dismissed_at = :at WHERE run_id = :run AND job_id = :job"
            " AND EXISTS (SELECT 1 FROM prompt_schedules p WHERE p.job_id = :job AND p.owner_user_id = :user)"),
            {"at": datetime.now(UTC) if dismissed else None, "run": run_id, "job": schedule_id,
             "user": user}).rowcount == 1


def publish(engine, user: str) -> None:
    """Send this person's open pages the list, if it changed. Never raises."""
    from ..redis_clients import publish_ui_event

    try:
        # One at a time, so an older read can't go out after a newer one.
        with _sending:
            shown = read(engine, user)
            content = (shown["items"], shown["reminded"])
            if _last_sent.get(user) == content:
                return
            if publish_ui_event(None, user, {"_type": EVENT_TYPE, "user_id": user, **shown}):
                _last_sent[user] = content
    except Exception:  # noqa: BLE001 - pages read the list again when they reconnect
        log.warning("coming_up_changed could not be sent", exc_info=True)


def publish_all(engine) -> None:
    """After schedule runs moved: everyone who has reminders."""
    try:
        with Session(engine) as session:
            users = session.exec(select(PromptSchedule.owner_user_id).where(_persons()).distinct()).all()
    except Exception:  # noqa: BLE001 - as above
        log.warning("coming_up_changed could not be sent", exc_info=True)
        return
    for user in users:
        publish(engine, user)
