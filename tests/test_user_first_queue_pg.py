"""PostgreSQL tests for TASK-3257: after a restart the user goes before bots.

Replay of the incident: while a turn ran, a bot delivery queued, the user sent
two messages, the ops resume notice queued, more bot deliveries queued and the
user sent one more as a steer. The queue drained in plain creation order, so
the bot rows ran first and the user's newest message steered in ahead of his
older ones. Now the resume heads, then the user's messages in order, then bots.
"""
from __future__ import annotations

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.inter_bot_preclaim import head_candidate
from tests.test_delivery_claim_gate_pg import _enqueue
from tests.test_steer_order_pg import _send
from tests.test_turn_gates_pg import _open, gated  # noqa: F401  (gated is a fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def _set(engine, delivery_id, sql):
    with engine.begin() as conn:
        conn.execute(sa_text(f"UPDATE inter_bot_deliveries SET {sql} WHERE id=:id"),
                     {"id": delivery_id})


def _head(engine, bot):
    with engine.connect() as conn:
        row = head_candidate(conn, bot)
    return row and row["id"]


def test_resume_then_user_in_order_then_bots(gated):
    bot = gated.bot()
    turn = _open(gated.store, bot)  # the turn running before the restart
    deliveries, early_bot = _enqueue(gated, bot, "bot delivery queued during the turn")
    _, user_one = _send(gated, bot, "first message during the hold")
    _, user_two = _send(gated, bot, "second message during the hold")
    for row in (user_one, user_two):  # the hold queued them as their own turns
        _set(deliveries.engine, row,
             "payload_json=payload_json || '{\"prefer_steer\": false}'::jsonb")
    _, resume = _enqueue(gated, bot, "ops resume")
    _set(deliveries.engine, resume.id, "message_kind='OPS_RESUME'")
    _, late_bot = _enqueue(gated, bot, "handoff after the restart")
    _, user_three = _send(gated, bot, "what is going on")  # a ready steer row
    with deliveries.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET ended_at=now() WHERE id=:id"), {"id": turn})

    order = []
    for _ in range(6):
        head = _head(deliveries.engine, bot)
        order.append(head)
        _set(deliveries.engine, head, "status='DELIVERED'")
    assert order == [resume.id, user_one, user_two, user_three, early_bot.id, late_bot.id]
    assert _head(deliveries.engine, bot) is None


def test_a_users_newer_steer_never_jumps_their_older_queued_message(gated):
    bot = gated.bot()
    _open(gated.store, bot)  # a bot delivery's turn is running
    deliveries, _ = _enqueue(gated, bot, "bot row")
    _, older = _send(gated, bot, "queued for after the turn")
    _set(deliveries.engine, older,
         "payload_json=payload_json || '{\"prefer_steer\": false}'::jsonb")
    _, newer = _send(gated, bot, "sent a minute later")
    _set(deliveries.engine, newer,
         "payload_json=payload_json || '{\"prefer_steer\": true}'::jsonb")

    deliveries.claim_next(bot, claim_owner="worker", steer_capable=True)
    with deliveries.engine.connect() as conn:
        status = conn.execute(sa_text(
            "SELECT status FROM inter_bot_deliveries WHERE id=:id"), {"id": newer}).scalar_one()
    assert status == "QUEUED"
