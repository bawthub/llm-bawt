"""Alert the person when a reminder they asked for fires (TASK-4087).

A reminder's reply can land in a thread nobody is looking at, so the system
tells them: one bell entry, then a phone push unless they saw it. The bot isn't
relied on to do it, and ``notify_user`` stands down during a reminder's turn.

The alert is due when the run ends, and says what the bot replied. A run that
fails, or hasn't finished ``LATE_AFTER`` after it fired (the bot is busy), is
alerted with the reminder's name instead. ``user_alert`` on the occurrence
is the outbox: it is committed with the outcome and the scheduler sweep retries
what isn't sent, so a restart can't lose one. A repeat is harmless: the
bell entry upserts and the push is deduplicated on the run id.

"Call me at 5" rings their phone as a call from the bot instead (TASK-4242),
even while they have the chat open: they asked for the call. One that is late
comes as an ordinary push, and so does one no device of theirs can ring for,
which says so and why (TASK-4341).

The person picked the time, so an on-time push ignores quiet hours. One more
than ``ON_TIME`` late (BawtHub was down) respects them.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

from sqlalchemy import or_, text, update
from sqlmodel import Session, select

from .scheduled_prompts.models import NONTERMINAL, PromptOccurrence, PromptSchedule
from .scheduled_prompts.store import db_utc

logger = logging.getLogger(__name__)
LATE_AFTER = timedelta(minutes=2)
GIVE_UP_AFTER = timedelta(hours=2)
ON_TIME = timedelta(minutes=15)
RETRY_S = 60.0
# An open, visible chat marks its bot's bell entries read at once.
SEEN_WAIT_S = 3.0


@dataclass(frozen=True)
class Alert:
    run_id: str
    bot_id: str
    user_id: str
    message: str
    link: str
    give_up: bool = False
    on_time: bool = True
    ring: bool = False


def is_reminder_turn(engine, turn_id: str) -> bool:
    """Whether this turn is a reminder's run, which the system alerts for."""
    with engine.connect() as conn:
        return conn.execute(text("""
            SELECT 1 FROM prompt_occurrences o
            JOIN prompt_schedules p ON p.job_id = o.job_id
            JOIN inter_bot_deliveries d ON d.id = o.delivery_id
            WHERE d.turn_id = :turn AND p.for_user
        """), {"turn": turn_id}).first() is not None


class ReminderAlerts:
    def __init__(self, engine):
        self.engine = engine
        self._sending: dict[str, asyncio.Task] = {}

    async def send_due(self) -> None:
        """Start sending each due alert; never waits for one, so a sweep stays quick."""
        try:
            alerts = await asyncio.to_thread(self.due, datetime.now(timezone.utc))
        except Exception:
            logger.exception("Reminder alerts could not be read; retrying next sweep")
            return
        for alert in alerts:
            if alert.run_id not in self._sending:
                task = asyncio.create_task(self._send(alert))
                self._sending[alert.run_id] = task
                task.add_done_callback(lambda _, run_id=alert.run_id: self._sending.pop(run_id, None))

    def due(self, now: datetime, limit: int = 50) -> list[Alert]:
        with Session(self.engine) as session:
            rows = session.exec(
                select(PromptOccurrence).join(PromptSchedule, PromptSchedule.job_id == PromptOccurrence.job_id)
                .where(PromptSchedule.for_user.is_(True), or_(
                    PromptOccurrence.user_alert == "due",
                    PromptOccurrence.user_alert.is_(None) & PromptOccurrence.state.in_(NONTERMINAL)
                    & (PromptOccurrence.created_at <= now - LATE_AFTER),
                )).order_by(PromptOccurrence.created_at).limit(limit)).all()
            return [self._alert(session, row, now) for row in rows]

    def _alert(self, session, occurrence, now) -> Alert:
        from ..utils.speech_text import scrub_for_tts

        snapshot = occurrence.snapshot_json
        bot_id = str(snapshot["bot_id"])
        found = session.connection().execute(text("""
            SELECT t.response_text, t.assistant_message_id
            FROM inter_bot_deliveries d LEFT JOIN turn_logs t ON t.id = d.turn_id
            WHERE d.id = :id
        """), {"id": occurrence.delivery_id}).mappings().first() or {}
        reply = (found.get("response_text") or "").strip() if occurrence.state == "succeeded" else ""
        # The chat hides the reminder's prompt, so without a reply it opens the chat itself.
        message_id = found.get("assistant_message_id") if reply else None
        link = f"/chat/{quote(bot_id, safe='')}" + (
            f"?message={quote(message_id, safe='')}" if message_id else "")
        # The bell and the phone show plain text, so the reply loses its Markdown.
        message = scrub_for_tts(reply).strip() or f"Reminder: {snapshot['name']}"
        on_time = now - db_utc(occurrence.scheduled_for) <= ON_TIME
        return Alert(occurrence.run_id, bot_id, snapshot["owner_user_id"], message, link,
                     give_up=now - db_utc(occurrence.updated_at) > GIVE_UP_AFTER,
                     on_time=on_time, ring=on_time and bool(snapshot.get("ring")))

    def _mark(self, run_id: str, state: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(update(PromptOccurrence).where(PromptOccurrence.run_id == run_id)
                         .values(user_alert=state))

    async def _send(self, alert: Alert) -> None:
        try:
            if await self._deliver(alert):
                await asyncio.to_thread(self._mark, alert.run_id, "sent")
            elif alert.give_up:
                logger.error("Reminder alert for run %s could not be sent; giving up", alert.run_id)
                await asyncio.to_thread(self._mark, alert.run_id, "failed")
            else:
                await asyncio.sleep(RETRY_S)  # still in _sending: sweeps leave it alone
        except Exception:
            logger.exception("Reminder alert for run %s failed; retrying", alert.run_id)
            await asyncio.sleep(RETRY_S)

    async def _deliver(self, alert: Alert) -> bool:
        """Bell, then a ring, or a push unless they saw it. False means try again."""
        import httpx
        from agent_bridge.shared_tls import shared_tls

        from ..integrations import notify, notify_bell, notify_web_push
        from ..integrations.notify_store import NotifyStore
        from ..utils.config import Config

        config = Config()
        key = f"reminder-{alert.run_id}"
        sender = await asyncio.to_thread(notify.sender_name, alert.bot_id)
        unrung = alert.ring and await notify_web_push.can_ring(alert.user_id) is False
        title, shown = notify.push_text(alert.bot_id, None, alert.message, sender, unrung=unrung)
        async with notify_bell.bell_http() as http:
            belled = await notify_bell.record_push_bell(
                http, push_id=key, bot_id=alert.bot_id, user_id=alert.user_id, title=title,
                message=shown, urgency="normal", link=alert.link, result="reminder")
            if belled and not alert.ring:
                await asyncio.sleep(SEEN_WAIT_S)
                if await notify_bell.push_bell_read(http, push_id=key, user_id=alert.user_id):
                    return True
        # Without a bell entry the push still goes out now: a reminder is no use late.
        async with httpx.AsyncClient(verify=shared_tls()) as http:
            receipt = await notify.Notifier(config, NotifyStore(self.engine), http).notify(
                alert.bot_id, alert.message, urgency="high" if alert.on_time else "normal",
                link=alert.link, dedupe_key=key, user_id=alert.user_id, requested=True, ring=alert.ring,
                unrung=unrung)
        # A duplicate already went out. With no phone set up, or in quiet hours,
        # the bell entry is the alert.
        result = receipt["result"]
        return notify_bell.delivered(result) or result == "suppressed:dedupe" or (
            belled and result in {"not_configured", "unknown", "suppressed:quiet_hours"})
