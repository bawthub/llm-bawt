"""Topic watches, their reports, and the stories each watch has already seen."""
from __future__ import annotations

import json
import re
import uuid
from datetime import UTC, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import text

from ..utils.prompt_timing import PromptTiming
from .sources import MAX_TOPIC, resolve, typed

#: How long a run may hold a watch before another takes it over.
CLAIM = timedelta(minutes=15)
#: After every source failed.
RETRY = timedelta(hours=1)
KEEP_STORIES = timedelta(days=45)
UNOPENED_FOR_WEEKLY = 3
FINISHED = ("written", "headlines", "nothing_new", "no_sources")
#: A report that showed stories. With "nothing_new" they are the headlines the model picked none of.
_TOLD = "(status IN ('written', 'headlines') OR (status = 'nothing_new' AND jsonb_array_length(items) > 0))"


class WatchError(ValueError):
    """The request can't be met; the text is for the person who made it."""


def check_topic(text: str) -> str:
    """The topic to keep for what someone picked or typed."""
    topic = typed(text)
    if not topic.id:
        raise WatchError("Say what the report should be about.")
    if len(topic.id) > MAX_TOPIC:
        raise WatchError(f"Keep the topic to {MAX_TOPIC} characters.")
    return topic.id


def check_choice(topic: str, local_time: str, timezone: str) -> str:
    """The topic to keep, once the whole choice works."""
    check_schedule(local_time, timezone)
    return check_topic(topic)


def check_schedule(local_time: str, timezone: str) -> None:
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", local_time):
        raise WatchError("Give the time as HH:MM, for example 07:00.")
    try:
        ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, ValueError) as error:
        raise WatchError("That time zone isn't known.") from error


def next_slot(watch: dict[str, Any], now: datetime, *, last: datetime | None = None) -> datetime:
    """The next report time after ``now``. A weekly watch keeps the day it was made weekly.

    ``last`` is when the latest report was made: a weekly one never comes twice in a day.
    """
    hour, minute = watch["local_time"].split(":")
    zone = ZoneInfo(watch["timezone"])
    if watch["cadence"] == "weekly" and last is not None:
        next_day = last.astimezone(zone).date() + timedelta(days=1)
        now = max(now, datetime.combine(next_day, time(), zone).astimezone(UTC))
    day = "*" if watch["cadence"] == "daily" else watch["updated_at"].astimezone(zone).isoweekday() % 7
    slot = PromptTiming(kind="cron", timezone=watch["timezone"],
                        cron_expression=f"{int(minute)} {int(hour)} * * {day}").next_after(now)
    assert slot is not None  # every day and every weekday comes again
    return slot


def next_at(watch: dict[str, Any], now: datetime) -> datetime | None:
    """When to say the next report comes: a due one is already being made, so the one after it."""
    due = watch["due_at"]
    return next_slot(watch, now, last=now) if due is not None and due <= now else due


def _slot_reached(watch: dict[str, Any], slot: datetime, now: datetime) -> datetime:
    """The latest report time already passed, counting on from ``slot``; ``slot`` itself if none has."""
    while (after := next_slot(watch, slot, last=slot)) <= now:
        slot = after
    return slot


def get(conn, bot_id: str, user_id: str, *, lock: bool = False) -> dict[str, Any] | None:
    row = conn.execute(text(
        "SELECT * FROM topic_watches WHERE bot_id = :bot AND user_id = :user"
        + (" FOR UPDATE" if lock else "")), {"bot": bot_id, "user": user_id}).mappings().first()
    return dict(row) if row else None


def start(conn, *, bot_id: str, user_id: str, topic: str, local_time: str, timezone: str,
          now: datetime) -> dict[str, Any]:
    """Begin reports, with the first one right away; a watch that exists is changed instead."""
    if get(conn, bot_id, user_id, lock=True) is not None:
        return change(conn, bot_id, user_id, state="on", topic=topic, local_time=local_time,
                      timezone=timezone, now=now)
    topic = check_choice(topic, local_time, timezone)
    conn.execute(text(
        "INSERT INTO topic_watches (id, bot_id, user_id, topic, local_time, timezone, due_at)"
        " VALUES (:id, :bot, :user, :topic, :time, :zone, :now) ON CONFLICT (bot_id, user_id) DO NOTHING"),
        {"id": str(uuid.uuid4()), "bot": bot_id, "user": user_id, "topic": topic, "time": local_time,
         "zone": timezone, "now": now})
    return get(conn, bot_id, user_id)  # type: ignore[return-value]


def change(conn, bot_id: str, user_id: str, *, now: datetime, state: str | None = None,
           topic: str | None = None, local_time: str | None = None, timezone: str | None = None,
           cadence: str | None = None) -> dict[str, Any]:
    """Apply a choice. A new topic or time takes effect with the next report."""
    watch = get(conn, bot_id, user_id, lock=True)
    if watch is None:
        raise WatchError("There are no daily reports yet.")
    chosen = {"state": state, "topic": topic, "local_time": local_time, "timezone": timezone, "cadence": cadence}
    updated = {**watch, **{key: value for key, value in chosen.items() if value is not None}}
    check_schedule(updated["local_time"], updated["timezone"])
    if topic is not None:
        updated["topic"] = check_topic(topic)
    if updated["state"] not in ("on", "paused", "stopped") or updated["cadence"] not in ("daily", "weekly"):
        raise WatchError("Reports can be on, paused or stopped, and daily or weekly.")
    if all(updated[key] == watch[key] for key in chosen):
        return watch
    updated["updated_at"] = now
    # A first report nobody has seen yet still comes right away.
    waiting = watch["state"] == "on" and watch["due_at"] is not None and watch["due_at"] <= now
    report = latest(conn, watch["id"])
    last = report["slot"] if report and report["status"] != "no_sources" else None
    due = None if updated["state"] != "on" else watch["due_at"] if waiting else next_slot(updated, now, last=last)
    conn.execute(text(
        "UPDATE topic_watches SET state = :state, topic = :topic, local_time = :local_time, timezone = :timezone,"
        " cadence = :cadence, due_at = :due, updated_at = :now WHERE id = :id"),
        {**{key: updated[key] for key in chosen}, "due": due, "now": now, "id": watch["id"]})
    return get(conn, bot_id, user_id)  # type: ignore[return-value]


def make_due(conn, bot_id: str, user_id: str, *, now: datetime, only_unanswered: bool = False) -> None:
    """Ask for a report now; ``only_unanswered`` when the last one got no source."""
    conn.execute(text(
        "UPDATE topic_watches w SET due_at = :now WHERE bot_id = :bot AND user_id = :user AND state = 'on'"
        " AND (NOT :only OR 'no_sources' = (SELECT status FROM topic_reports r WHERE r.watch_id = w.id"
        "                                   ORDER BY slot DESC LIMIT 1))"),
        {"now": now, "bot": bot_id, "user": user_id, "only": only_unanswered})


def set_phone_declined(conn, bot_id: str, user_id: str, declined: bool) -> None:
    conn.execute(text(
        "UPDATE topic_watches SET phone_declined_at = CASE WHEN :declined THEN now() END"
        " WHERE bot_id = :bot AND user_id = :user"), {"declined": declined, "bot": bot_id, "user": user_id})


def mark_opened(conn, bot_id: str, user_id: str, report_id: str) -> None:
    conn.execute(text(
        "UPDATE topic_reports r SET opened_at = now() FROM topic_watches w WHERE r.id = :id"
        " AND r.watch_id = w.id AND w.bot_id = :bot AND w.user_id = :user AND r.opened_at IS NULL"),
        {"id": report_id, "bot": bot_id, "user": user_id})


# ---- running -------------------------------------------------------------------


def due_watches(conn, now: datetime) -> list[tuple[str, str]]:
    return [(row.bot_id, row.user_id) for row in conn.execute(text(
        "SELECT bot_id, user_id FROM topic_watches WHERE state = 'on' AND due_at <= :now"
        " AND (claimed_until IS NULL OR claimed_until <= :now) ORDER BY due_at"), {"now": now})]


def claim(conn, bot_id: str, user_id: str, *, now: datetime) -> tuple[dict, dict] | None:
    """Hold a due watch and open its report, or take over the one left unfinished."""
    watch = get(conn, bot_id, user_id, lock=True)
    if (watch is None or watch["state"] != "on" or watch["due_at"] is None or watch["due_at"] > now
            or (watch["claimed_until"] is not None and watch["claimed_until"] > now)):
        return None
    watch["claimed_until"] = now + CLAIM
    conn.execute(text("UPDATE topic_watches SET claimed_until = :until WHERE id = :id"),
                 {"until": watch["claimed_until"], "id": watch["id"]})
    report = latest(conn, watch["id"])
    # A report nothing was found for is tried again until the next one is due; that one is its own.
    # A late run answers for the time it reached, or its own retry would cross that time again.
    retried = report is not None and report["status"] == "no_sources"
    slot = _slot_reached(watch, report["slot"] if retried else watch["due_at"], now)
    if (report is None or report["status"] in ("written", "headlines", "nothing_new")
            or (retried and slot > report["slot"])):
        report = {"id": str(uuid.uuid4()), "message_id": None}
        conn.execute(text(
            "INSERT INTO topic_reports (id, watch_id, topic, slot, status)"
            " VALUES (:id, :watch, :topic, :slot, 'collecting')"),
            {"id": report["id"], "watch": watch["id"], "topic": watch["topic"], "slot": slot})
    else:
        conn.execute(text("UPDATE topic_reports SET status = 'collecting', topic = :topic, updated_at = now()"
                          " WHERE id = :id"), {"id": report["id"], "topic": watch["topic"]})
    return watch, by_id(conn, report["id"])


def _held(conn, watch: dict) -> dict | None:
    """The watch as it is now, unless this run lost it."""
    row = conn.execute(text("SELECT * FROM topic_watches WHERE id = :id AND claimed_until = :until FOR UPDATE"),
                       {"id": watch["id"], "until": watch["claimed_until"]}).mappings().first()
    return dict(row) if row else None


def set_writing(conn, watch: dict, report_id: str, *, items: list[dict], missing: list[str]) -> bool:
    if _held(conn, watch) is None:
        return False
    _set_report(conn, report_id, "writing", items, missing)
    return True


def _set_report(conn, report_id: str, status: str, items: list[dict], missing: list[str]) -> None:
    conn.execute(text(
        "UPDATE topic_reports SET status = :status, items = CAST(:items AS jsonb),"
        " missing = CAST(:missing AS jsonb), updated_at = now() WHERE id = :id"),
        {"status": status, "items": json.dumps(items), "missing": json.dumps(missing), "id": report_id})


def finish(conn, watch: dict, report_id: str, *, status: str, items: list[dict], missing: list[str],
           seen: list[tuple[str, str, dict | None]], now: datetime) -> dict | None:
    """Save the outcome and set the next run. Returns the watch as it now is, or None if lost.

    ``seen`` is each story's key, its title, and its item if it was left out and may be shown later.
    """
    current = _held(conn, watch)
    if current is None:
        return None
    _set_report(conn, report_id, status, items, missing)
    if seen:
        conn.execute(text(
            "INSERT INTO topic_stories (watch_id, story_key, report_id, title, unshown)"
            " VALUES (:watch, :key, :report, :title, CAST(:unshown AS jsonb))"
            # Only a story shown after being left out is here already.
            " ON CONFLICT (watch_id, story_key) DO UPDATE SET unshown = NULL"),
            [{"watch": watch["id"], "key": key, "report": report_id, "title": title,
              "unshown": json.dumps(item) if item else None} for key, title, item in seen])
    conn.execute(text("DELETE FROM topic_stories WHERE watch_id = :id AND seen_at < :old"),
                 {"id": watch["id"], "old": now - KEEP_STORIES})
    due = None
    if current["state"] == "on":
        due = next_slot(current, now, last=now)
        if status == "no_sources":
            due = (min(due, now + RETRY) if resolve(watch["topic"]).sources  # its feeds are free
                   else _try_again(current, by_id(conn, report_id), RETRY, now))
        if (current["topic"] != watch["topic"] and current["due_at"] is not None
                and watch["due_at"] < current["due_at"] <= now):
            # Another topic was asked for right away while this report was being made.
            due = now
    conn.execute(text("UPDATE topic_watches SET due_at = :due, claimed_until = NULL WHERE id = :id"),
                 {"due": due, "id": watch["id"]})
    return {**current, "due_at": due, "claimed_until": None}


def release(conn, watch: dict, *, now: datetime) -> None:
    """Give an unexpected failure back to the scheduler, for another try later."""
    current = _held(conn, watch)
    if current is None:
        return
    report = latest(conn, watch["id"])
    _set_report(conn, report["id"], "no_sources", [], [])  # so the page doesn't say it's on its way
    due = _try_again(current, report, CLAIM, now) if current["state"] == "on" else None
    conn.execute(text("UPDATE topic_watches SET claimed_until = NULL, due_at = :due WHERE id = :id"),
                 {"due": due, "id": watch["id"]})


def _try_again(watch: dict[str, Any], report: dict[str, Any], least: timedelta, now: datetime) -> datetime:
    """When to try an unfinished report again: each wait is as long as all the trying so far.

    A try can cost a paid search and a model answer. Every report time starts over with short waits.
    """
    began = max(report["created_at"], _slot_reached(watch, report["slot"], now))
    return min(now + max(least, now - began), next_slot(watch, now, last=now))


# ---- reading -------------------------------------------------------------------


def by_id(conn, report_id: str) -> dict[str, Any]:
    return dict(conn.execute(text("SELECT * FROM topic_reports WHERE id = :id"), {"id": report_id}).mappings().one())


def latest(conn, watch_id: str) -> dict[str, Any] | None:
    row = conn.execute(text("SELECT * FROM topic_reports WHERE watch_id = :id ORDER BY slot DESC LIMIT 1"),
                       {"id": watch_id}).mappings().first()
    return dict(row) if row else None


def recent_told(conn, watch_id: str, limit: int = 3) -> list[dict[str, Any]]:
    """The latest reports that told something, newest first."""
    return [dict(row) for row in conn.execute(text(
        f"SELECT * FROM topic_reports WHERE watch_id = :id AND {_TOLD}"
        " ORDER BY slot DESC LIMIT :limit"), {"id": watch_id, "limit": limit}).mappings()]


def seen_stories(conn, watch_id: str) -> list[tuple[str, str]]:
    return [(row.story_key, row.title) for row in conn.execute(text(
        "SELECT story_key, title FROM topic_stories WHERE watch_id = :id"), {"id": watch_id})]


def unshown(conn, watch: dict, *, since: datetime) -> list[tuple[str, str, dict[str, Any]]]:
    """Stories on the watch's topic that a report had no room for, newest first: key, title and item."""
    return [(row.story_key, row.title, row.unshown) for row in conn.execute(text(
        "SELECT s.story_key, s.title, s.unshown FROM topic_stories s JOIN topic_reports r ON r.id = s.report_id"
        " CROSS JOIN LATERAL (SELECT coalesce((s.unshown->>'published')::timestamptz, s.seen_at) AS at) told"
        " WHERE s.watch_id = :id AND s.unshown IS NOT NULL AND r.topic = :topic AND told.at >= :since"
        " ORDER BY told.at DESC, s.story_key"), {"id": watch["id"], "topic": watch["topic"], "since": since})]


def offer_weekly(conn, watch: dict) -> bool:
    """Whether the last three reports went unopened. Asked once."""
    if watch["cadence"] != "daily" or watch["weekly_offered_at"] is not None:
        return False
    rows = conn.execute(text(
        f"SELECT opened_at FROM topic_reports WHERE watch_id = :id AND {_TOLD}"
        " ORDER BY slot DESC LIMIT :n"), {"id": watch["id"], "n": UNOPENED_FOR_WEEKLY}).scalars().all()
    if len(rows) < UNOPENED_FOR_WEEKLY or any(rows):
        return False
    conn.execute(text("UPDATE topic_watches SET weekly_offered_at = now() WHERE id = :id"), {"id": watch["id"]})
    return True


def view(conn, bot_id: str, user_id: str) -> dict[str, Any] | None:
    """What the page and the chat card show. Also the body of every live update."""
    watch = get(conn, bot_id, user_id)
    if watch is None:
        return None
    topic, report = resolve(watch["topic"]), latest(conn, watch["id"])
    told = [row for row in recent_told(conn, watch["id"], 2) if report is None or row["id"] != report["id"]]
    count = conn.execute(text("SELECT count(*) FROM topic_reports WHERE watch_id = :id"),
                         {"id": watch["id"]}).scalar_one()
    return {
        "bot_id": bot_id,
        "topic": topic.id, "label": topic.label, "noun": topic.noun,
        "state": watch["state"], "cadence": watch["cadence"], "local_time": watch["local_time"],
        "timezone": watch["timezone"], "next_at": _iso(next_at(watch, datetime.now(UTC))),
        "phone_declined": watch["phone_declined_at"] is not None,
        "weekly_offered": watch["weekly_offered_at"] is not None and watch["cadence"] == "daily",
        "first": count <= 1,
        "report": _shown(report), "previous": _shown(told[0]) if told else None,
    }


def _shown(report: dict[str, Any] | None) -> dict[str, Any] | None:
    if report is None:
        return None
    topic = resolve(report["topic"])
    return {
        "id": report["id"], "topic": topic.id, "label": topic.label, "noun": topic.noun,
        "status": report["status"], "slot": _iso(report["slot"]), "updated_at": _iso(report["updated_at"]),
        "items": report["items"], "source_count": len(topic.sources), "missing": report["missing"],
        "message_id": report["message_id"], "opened": report["opened_at"] is not None,
    }


def _iso(value: datetime | None) -> str | None:
    return value.astimezone(UTC).isoformat() if value else None
