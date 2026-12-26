"""A reminder the user asked for alerts them when it fires (TASK-4087)."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from datetime import timedelta

import httpx
import pytest
from sqlalchemy import text

from llm_bawt.integrations import notify, notify_bell, notify_web_push
from llm_bawt.service import reminder_alert
from llm_bawt.service.reminder_alert import GIVE_UP_AFTER, LATE_AFTER, ON_TIME, Alert, ReminderAlerts, is_reminder_turn
from tests.test_prompt_delivery import BOT, NOW, OWNER, end_wakeup, enqueue, occurrence, reserve, rig  # noqa: F401

SOON = NOW + timedelta(seconds=5)


@pytest.fixture
def anyio_backend():
    return "asyncio"


def fire(rig, outcome=None, **kwargs):  # noqa: F811
    _, run = reserve(rig, once=True, creator=BOT, **{"for_user": True, **kwargs})
    record = enqueue(rig, run)
    with rig.engine.begin() as conn:
        conn.execute(text("INSERT INTO turn_logs(id, response_text, assistant_message_id) VALUES (:id, 'Call the vet!', 'a 1')"),
                     {"id": record.turn_id})
    if outcome:
        end_wakeup(rig, run, record, outcome)
    return run, record


def test_a_finished_reminder_is_due_with_the_reply_and_a_link_to_it(rig):  # noqa: F811
    run, record = fire(rig, "succeeded")
    [alert] = ReminderAlerts(rig.engine).due(SOON)
    assert alert == Alert(run, BOT, OWNER, "Call the vet!", f"/chat/{BOT}?message=a%201")
    assert is_reminder_turn(rig.engine, record.turn_id)


def test_a_bots_own_wakeup_or_a_cancelled_reminder_alerts_nobody(rig):  # noqa: F811
    _, record = fire(rig, "succeeded", for_user=False)
    fire(rig, "cancelled")
    assert ReminderAlerts(rig.engine).due(SOON + LATE_AFTER) == []
    assert not is_reminder_turn(rig.engine, record.turn_id)


def test_a_failed_reminder_still_says_what_it_was(rig):  # noqa: F811
    fire(rig, "failed")
    [alert] = ReminderAlerts(rig.engine).due(SOON)
    assert (alert.message, alert.link) == ("Reminder: Automation", f"/chat/{BOT}")


def test_a_busy_bot_delays_the_alert_only_briefly_and_never_doubles_it(rig):  # noqa: F811
    run, record = fire(rig)
    alerts = ReminderAlerts(rig.engine)
    created = reminder_alert.db_utc(occurrence(rig, run).created_at)
    assert alerts.due(created + LATE_AFTER / 2) == []
    [alert] = alerts.due(created + LATE_AFTER + timedelta(seconds=1))
    assert alert.message == "Reminder: Automation"
    alerts._mark(run, "sent")
    end_wakeup(rig, run, record, "succeeded")
    assert occurrence(rig, run).user_alert == "sent"
    assert alerts.due(SOON + LATE_AFTER) == []


@pytest.mark.parametrize("reply,shown", [
    ("**Time to stretch!** See [this](https://example.test)", "Time to stretch! See this"),
    ("```\ncode only\n```", "Reminder: Automation"),
])
def test_the_reply_is_alerted_as_plain_text(rig, reply, shown):  # noqa: F811
    _, record = fire(rig, "succeeded")
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET response_text = :r WHERE id = :id"), {"r": reply, "id": record.turn_id})
    [alert] = ReminderAlerts(rig.engine).due(SOON)
    assert alert.message == shown and alert.link.endswith("a%201")


def test_a_reminder_is_on_time_for_a_quarter_of_an_hour(rig):  # noqa: F811
    run, _ = fire(rig, "succeeded")
    planned = reminder_alert.db_utc(occurrence(rig, run).scheduled_for)
    alerts = ReminderAlerts(rig.engine)
    assert alerts.due(planned + ON_TIME)[0].on_time and not alerts.due(planned)[0].ring
    assert not alerts.due(planned + ON_TIME + timedelta(seconds=1))[0].on_time


def test_a_call_that_is_late_does_not_ring(rig):  # noqa: F811
    run, _ = fire(rig, "succeeded", ring=True)
    planned = reminder_alert.db_utc(occurrence(rig, run).scheduled_for)
    alerts = ReminderAlerts(rig.engine)
    assert alerts.due(planned + ON_TIME)[0].ring
    assert not alerts.due(planned + ON_TIME + timedelta(seconds=1))[0].ring


def test_an_alert_that_cannot_be_sent_gives_up_eventually(rig):  # noqa: F811
    fire(rig, "succeeded")
    alerts = ReminderAlerts(rig.engine)
    assert not alerts.due(SOON)[0].give_up
    assert alerts.due(SOON + GIVE_UP_AFTER)[0].give_up


class Bell:
    def __init__(self, monkeypatch):
        self.status, self.read, self.entries, self.pushes, self.result = 200, False, [], [], "sent"
        self.can_ring = True
        bell = self

        async def can_ring(user_id):
            assert user_id == OWNER
            return bell.can_ring

        def handler(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                bell.entries.append(request)
                return httpx.Response(bell.status, json={"ok": True})
            return httpx.Response(200, json={"items": [{"read": bell.read}]})

        class Notifier:
            def __init__(self, *args):
                pass

            async def notify(self, bot_id, message, **kwargs):
                bell.pushes.append((bot_id, message, kwargs))
                return {"result": bell.result, "id": "x"}

        monkeypatch.setattr(notify_bell, "bell_http", lambda: httpx.AsyncClient(
            base_url="http://bell.example.test", transport=httpx.MockTransport(handler)))
        monkeypatch.setattr(notify, "Notifier", Notifier)
        monkeypatch.setattr(notify_web_push, "can_ring", can_ring)
        monkeypatch.setattr(notify, "sender_name", lambda bot_id: "Sample")
        monkeypatch.setattr(reminder_alert, "SEEN_WAIT_S", 0)


@pytest.fixture
def bell(monkeypatch):
    return Bell(monkeypatch)


ALERT = Alert("run-1", BOT, OWNER, "Call the vet!", f"/chat/{BOT}?message=a1")


@pytest.mark.anyio
async def test_the_bell_comes_first_then_a_push(rig, bell):  # noqa: F811
    assert await ReminderAlerts(rig.engine)._deliver(ALERT)
    assert b'"reminder-run-1"' in bell.entries[0].content and b'"reminder"' in bell.entries[0].content
    [(bot_id, message, kwargs)] = bell.pushes
    assert (bot_id, message) == (BOT, "Call the vet!")
    assert kwargs == {"urgency": "high", "link": ALERT.link, "dedupe_key": "reminder-run-1",
                      "user_id": OWNER, "requested": True, "ring": False, "unrung": False}


@pytest.mark.anyio
async def test_a_call_rings_even_while_the_chat_is_open(rig, bell):  # noqa: F811
    bell.read = True
    assert await ReminderAlerts(rig.engine)._deliver(replace(ALERT, ring=True))
    assert len(bell.entries) == 1 and bell.pushes[0][2]["ring"] is True
    assert bell.pushes[0][2]["unrung"] is False


@pytest.mark.anyio
@pytest.mark.parametrize("ring,can_ring,says_so", [(True, False, True), (True, None, False), (False, False, False)])
async def test_only_a_call_no_device_can_ring_says_so(rig, bell, ring, can_ring, says_so):  # noqa: F811
    bell.can_ring = can_ring
    assert await ReminderAlerts(rig.engine)._deliver(replace(ALERT, ring=ring))
    entry = json.loads(bell.entries[0].content)
    assert entry["message"].startswith("Couldn't ring you. Call the vet!\nNone of your devices") is says_so
    assert (entry["message"] == "Call the vet!") is not says_so
    assert bell.pushes[0][1] == "Call the vet!" and bell.pushes[0][2]["unrung"] is says_so


@pytest.mark.anyio
async def test_a_late_push_can_wait_for_quiet_hours(rig, bell):  # noqa: F811
    bell.result = "suppressed:quiet_hours"
    assert await ReminderAlerts(rig.engine)._deliver(replace(ALERT, on_time=False))
    assert len(bell.entries) == 1 and bell.pushes[0][2]["urgency"] == "normal"


@pytest.mark.anyio
async def test_no_push_when_the_open_chat_already_showed_it(rig, bell):  # noqa: F811
    bell.read = True
    assert await ReminderAlerts(rig.engine)._deliver(ALERT)
    assert bell.pushes == []


@pytest.mark.anyio
@pytest.mark.parametrize("status,result,done", [
    (200, "not_configured", True),  # no phone set up: the bell is the alert
    (200, "ha_error:503", False),
    (400, "sent", True),  # no bell entry never holds up the push
    (503, "suppressed:dedupe", True),  # it was pushed before a restart
    (503, "not_configured", False),  # neither: try both again
])
async def test_what_counts_as_alerted(rig, bell, status, result, done):  # noqa: F811
    bell.status, bell.result = status, result
    assert await ReminderAlerts(rig.engine)._deliver(ALERT) is done


@pytest.mark.anyio
async def test_a_sweep_sends_each_due_alert_once(rig, bell):  # noqa: F811
    run, _ = fire(rig, "succeeded")
    alerts = ReminderAlerts(rig.engine)
    deliver, release = alerts._deliver, asyncio.Event()

    async def held(alert):
        await release.wait()
        return await deliver(alert)

    alerts._deliver = held
    await alerts.send_due()
    await alerts.send_due()  # the first is still on its way
    release.set()
    await next(iter(alerts._sending.values()))
    await alerts.send_due()
    assert len(bell.pushes) == 1 and occurrence(rig, run).user_alert == "sent"
