"""A house move's follow-up turn against an isolated PostgreSQL DB (TASK-3935).

One system delivery per moving turn, pinned to its thread and user, claimed
only after that turn ends; dropped at claim after a user Stop or once another
message already started the next turn. Fixture bots only.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.bot_identities import SYSTEM_BOT_ID
from llm_bawt.delivery import house_continuation as follow
from tests.test_approval_fanout_pg import fan  # noqa: F401
from tests.test_bot_grants_pg import grant_api  # noqa: F401
from tests.test_bot_tag_api_pg import api  # noqa: F401
from tests.test_bot_tags_pg import rig  # noqa: F401
from tests.test_ops_approvals_pg import HOLDER, USER, ops  # noqa: F401

pytestmark = pytest.mark.integration

MOVING = "turn-" + "a" * 32
THREAD = "11111111-1111-4111-8111-111111111111"


@pytest.fixture
def move(fan, monkeypatch):  # noqa: F811
    from llm_bawt import turn_task

    # The rig has no tool-call or association tables; attribution has its own tests.
    monkeypatch.setattr(turn_task, "resolve_turn_tasks",
                        lambda conn, turn_ids: [SimpleNamespace(task_ref="TASK-1")])
    with fan.deliveries.engine.begin() as conn:
        # Admission asks whether the selected conversation is private.
        conn.execute(text("CREATE TABLE IF NOT EXISTS sessions "
                          "(id text PRIMARY KEY, is_private boolean NOT NULL DEFAULT false)"))
    announced = []
    dispatcher = SimpleNamespace(store=fan.deliveries, announce_admitted=announced.append,
                                 wake=announced.append)

    def turn(turn_id, *, ended=True, lane="main", status=None, request=None, at=None):
        from llm_bawt.sessions.turn_log_schema import TurnLog

        at = at or datetime.now(timezone.utc)
        with fan.deliveries.engine.begin() as conn:
            conn.execute(TurnLog.__table__.insert().values(
                id=turn_id, bot_id=HOLDER, user_id=USER, lane=lane, created_at=at,
                ended_at=at if ended else None, status=status or ("ok" if ended else "streaming"),
                history_session_id=THREAD, request_json=json.dumps(request or {})))

    def end(turn_id, **values):
        with fan.deliveries.engine.begin() as conn:
            conn.execute(text("UPDATE turn_logs SET ended_at=now(), status='ok',"
                              " request_json=:request WHERE id=:id"),
                         {"id": turn_id, "request": json.dumps(values)})

    def enqueue(turn_id=MOVING, *, identity_only=False):
        return follow.enqueue(dispatcher, SimpleNamespace(
            turn_id=turn_id, bot_id=HOLDER, user_id=USER, identity_only=identity_only), "h1")

    def claim():
        return fan.deliveries.claim_next(HOLDER, claim_owner="fixture", steer_capable=True)

    def row(record):
        with fan.deliveries.engine.connect() as conn:
            return conn.execute(text("SELECT * FROM inter_bot_deliveries WHERE id=:id"),
                                {"id": record.id}).mappings().one()

    return SimpleNamespace(turn=turn, end=end, enqueue=enqueue, claim=claim, row=row,
                           announced=announced, engine=fan.deliveries.engine)


def test_one_follow_up_waits_for_the_moving_turn_then_runs_in_its_thread(move):
    move.turn(MOVING, ended=False)
    record = move.enqueue()
    assert move.enqueue().id == record.id  # a second move in the turn adds nothing

    row = move.row(record)
    assert (row["sender_bot_id"], row["author_entity_type"]) == (SYSTEM_BOT_ID, "bot")
    assert (row["message_kind"], row["task_id"]) == (follow.MESSAGE_KIND, "TASK-1")
    assert row["payload_json"]["session_id"] == THREAD and row["payload_json"]["user"] == USER
    assert "house h1" in row["message"] and "{house}" not in row["message"]

    assert move.claim() is None and move.row(record)["status"] == "QUEUED"
    move.end(MOVING)
    claimed = move.claim()
    assert claimed.id == record.id and claimed.status == "DISPATCHING"


@pytest.mark.parametrize("make", [
    lambda move: move.turn(MOVING, ended=False, lane="side"),
    lambda move: move.turn(MOVING, ended=False, request={"abort_request": {"source": "chat_stop"}}),
    lambda move: None,
], ids=["side-chat", "stopped", "unknown-turn"])
def test_nothing_is_queued_without_a_main_turn_to_continue(move, make):
    make(move)
    assert move.enqueue() is None and move.announced == []


def test_an_identity_only_caller_gets_no_follow_up(move):
    move.turn(MOVING, ended=False)
    assert move.enqueue(identity_only=True) is None


def test_a_user_stop_after_the_move_drops_it(move):
    move.turn(MOVING, ended=False)
    record = move.enqueue()
    move.end(MOVING, abort_request={"source": "chat_stop"})
    assert move.claim() is None
    assert (move.row(record)["status"], move.row(record)["last_error"]) == ("CANCELLED", follow.STOPPED)


def test_a_stop_that_only_left_its_queue_hold_drops_it(move):
    from llm_bawt.delivery.user_stop_hold import hold_quietly

    move.turn(MOVING, ended=False)
    record = move.enqueue()
    move.end(MOVING)
    with move.engine.begin() as conn:
        hold_quietly(conn, HOLDER, 60)
    assert move.claim() is None
    assert move.row(record)["status"] == "CANCELLED"


def test_a_system_stop_keeps_it(move):
    move.turn(MOVING, ended=False)
    record = move.enqueue()
    move.end(MOVING, abort_request={"source": "quiesce"})
    assert move.claim().id == record.id


def test_another_message_that_already_ran_the_next_turn_drops_it(move):
    move.turn(MOVING, ended=False)
    record = move.enqueue()
    move.end(MOVING)
    move.turn("turn-" + "b" * 32, at=datetime.now(timezone.utc) + timedelta(seconds=1))
    assert move.claim() is None
    assert (move.row(record)["status"], move.row(record)["last_error"]) == (
        "CANCELLED", follow.ALREADY_CONTINUED)


@pytest.mark.parametrize("other", [
    {"lane": "side"}, {"status": "error"}, {"at": datetime(2020, 1, 1, tzinfo=timezone.utc)},
], ids=["side-chat", "failed", "earlier"])
def test_a_turn_that_did_not_carry_on_the_work_keeps_it(move, other):
    move.turn(MOVING, ended=False)
    record = move.enqueue()
    move.end(MOVING)
    move.turn("turn-" + "c" * 32, **{"at": datetime.now(timezone.utc) + timedelta(seconds=1), **other})
    assert move.claim().id == record.id
