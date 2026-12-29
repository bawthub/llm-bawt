"""PostgreSQL tests for TASK-4807: on a live call the caller's words go first."""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.assigned_cards_notice import user_queue_line
from llm_bawt.delivery import live_call_hold
from llm_bawt.delivery.live_call_hold import WAITING_FOR_CALL
from llm_bawt.memory.client import get_memory_client
from llm_bawt.delivery.sent_times import sent_times
from tests.support.gates import _open, gated  # noqa: F401  (gated is a fixture)
from tests.test_delivery_claim_gate_pg import _enqueue
from tests.test_steer_order_pg import _send

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture(autouse=True)
def _no_holds_left():
    yield
    live_call_hold._until.clear()


def _claim(deliveries, bot):
    return deliveries.claim_next(bot, claim_owner="worker", steer_capable=True)


def _col(deliveries, delivery_id, column):
    with deliveries.engine.connect() as conn:
        return conn.execute(sa_text(f"SELECT {column} FROM inter_bot_deliveries WHERE id=:id"),
                            {"id": delivery_id}).scalar_one()


def _bind(store, turn_id, bot):
    """The turn's conversation is saved and its run is ready."""
    memory = get_memory_client(config=store.config, bot_id=bot, user_id="operator")
    memory.add_message("user", "callback")
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            UPDATE turn_logs SET trigger_message_id=(SELECT m.id FROM messages m JOIN sessions s
                ON s.id=m.session_id WHERE s.bot_id=:bot) WHERE id=:id
        """), {"id": turn_id, "bot": bot})
        conn.execute(sa_text("""
            UPDATE turn_logs SET agent_request_id='req-1', agent_backend='claude-code',
                agent_session_key='key', agent_steer_caps='next' WHERE id=:id
        """), {"id": turn_id})


def test_a_delivery_waits_for_the_call_and_the_callers_words_do_not(gated):
    bot = gated.bot()
    live_call_hold.hold(bot, "call-1", 60)
    deliveries, news = _enqueue(gated, bot, "loopy is done")
    assert _claim(deliveries, bot) is None
    assert _col(deliveries, news.id, "last_error") == WAITING_FOR_CALL

    _, said = _send(gated, bot, "how is it going", voice=True)
    claimed = _claim(deliveries, bot)
    assert claimed is not None and claimed.id == said


def test_the_delivery_goes_once_every_call_lets_go(gated):
    bot = gated.bot()
    live_call_hold.hold(bot, "call-1", 60)
    live_call_hold.hold(bot, "call-2", 60)
    deliveries, news = _enqueue(gated, bot, "loopy is done")
    assert live_call_hold.hold(bot, "call-1", 0) is False
    assert _claim(deliveries, bot) is None
    assert live_call_hold.hold(bot, "call-2", 0) is True
    claimed = _claim(deliveries, bot)
    assert claimed is not None and claimed.id == news.id


def test_a_call_with_one_bot_leaves_the_others_alone(gated):
    bot, other = gated.bot(), gated.bot()
    live_call_hold.hold(bot, "call-1", 60)
    deliveries, news = _enqueue(gated, other, "loopy is done")
    claimed = _claim(deliveries, other)
    assert claimed is not None and claimed.id == news.id


def test_words_said_as_a_turn_starts_wait_for_its_run(gated):
    """The delivery's turn had begun but no run was bound: the words were written off to
    a turn of their own, behind the whole delivery."""
    bot = gated.bot()
    turn = _open(gated.store, bot)
    deliveries, said = _send(gated, bot, "are you there", voice=True)
    assert _claim(deliveries, bot) is None
    assert _col(deliveries, said, "delivery_mode") != "steer_rejected"
    assert _col(deliveries, said, "payload_json->>'prefer_steer'") == "true"

    _bind(gated.store, turn, bot)
    claimed = _claim(deliveries, bot)
    assert claimed is not None and claimed.id == said
    assert claimed.target_turn_id == turn


def test_the_running_turn_reads_what_the_user_said(gated):
    bot = gated.bot()
    _open(gated.store, bot)
    _send(gated, bot, "first   thing\nsaid")
    _send(gated, bot, "someone else's words", user="visitor")
    line = user_queue_line(gated.store.engine, bot, "operator")
    assert line.startswith("[User messages queued for you: 2, ")
    assert "ago: first thing said\n" in line
    assert "someone else's words" not in line
    assert "ago:" not in user_queue_line(gated.store.engine, bot)


def test_an_unmarked_row_from_a_private_chat_is_only_counted(gated):
    """An earlier version queued private rows with their words and no marker."""
    bot, private = gated.bot(), str(uuid.uuid4())
    _open(gated.store, bot)
    deliveries, said = _send(gated, bot, "just between us", session_id=private)
    with deliveries.engine.begin() as conn:
        conn.execute(sa_text("INSERT INTO sessions (id, bot_id, user_id, status, is_private)"
                             " VALUES (:id, :bot, 'operator', 'archived', true)"), {"id": private, "bot": bot})
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET message='just between us',"
                             " payload_json=payload_json - 'private_prompt_key' WHERE id=:id"), {"id": said})
    line = user_queue_line(gated.store.engine, bot, "operator")
    assert line.startswith("[User messages queued for you: 1, ")
    assert "between us" not in line


def test_a_waiting_message_keeps_the_time_it_was_sent(gated):
    bot = gated.bot()
    _open(gated.store, bot)
    deliveries, said = _send(gated, bot, "when did I say this")
    _, news = _enqueue(gated, bot, "from a bot")
    message_id = _col(deliveries, said, "user_message_id")
    sent = sent_times(gated.store.engine, [message_id, _col(deliveries, news.id, "user_message_id") or "none"])
    assert list(sent) == [message_id]
    assert sent[message_id] == pytest.approx(_col(deliveries, said, "created_at").timestamp())
