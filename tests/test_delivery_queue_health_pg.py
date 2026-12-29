"""TASK-1458: deliveries.queue health on a private PostgreSQL (fixture bots only).

The real claim authorities decide each wait: open turn_logs rows through the
admission classifier, a live hold gate through ``gate_blocks``, and real
timestamptz columns. Only rows for this test's bots are asserted, because the
check reads the whole queue.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.delivery import live_call_hold
from llm_bawt.service.health.delivery_queue import DeliveryQueueHealth
from llm_bawt.delivery.turn_gates import GateScope, GateSpec, insert_gate
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def rig():
    from types import SimpleNamespace

    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.runtime_settings import BotProfileStore

    config = require_test_db_config()
    deliveries = InterBotDeliveryStore(config)  # also provisions the gate schema
    profiles = BotProfileStore(config)
    assert deliveries.engine is not None
    tag = uuid.uuid4().hex[:12]
    ctx = SimpleNamespace(engine=deliveries.engine, deliveries=deliveries, bots=[],
                          owner=f"job-queue-health-{tag}", gate_owners=[])

    def bot():
        slug = f"test-qh-{tag}-{len(ctx.bots)}"
        profiles.upsert({"slug": slug, "name": slug, "bot_type": "agent",
                         "agent_backend": "claude-code"})
        ctx.bots.append(slug)
        return slug

    ctx.bot = bot
    yield ctx
    with ctx.engine.begin() as conn:
        for owner in (ctx.owner, *ctx.gate_owners):
            conn.execute(sa_text("DELETE FROM system_gates WHERE owner_id=:o"), {"o": owner})
        for slug in ctx.bots:
            for sql in (
                "DELETE FROM inter_bot_deliveries WHERE target_bot_id=:b",
                "DELETE FROM tool_call_records WHERE bot_id=:b",
                "DELETE FROM turn_logs WHERE bot_id=:b",
                "DELETE FROM bot_profiles WHERE slug=:b",
            ):
                conn.execute(sa_text(sql), {"b": slug})


def _turn(engine, bot, *, age="1 minute", turn_id=None):
    with engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status,
                                   user_prompt, response_text)
            VALUES (:id, now() - CAST(:age AS interval), '/test', true, :bot, 'fixture-user',
                    'streaming', '', '')
        """), {"id": turn_id or f"turn-{uuid.uuid4().hex}", "bot": bot, "age": age})


def _tool(engine, bot, turn_id, *, started, ended=None):
    with engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO tool_call_records (turn_id, bot_id, tool_name, iteration, created_at, ended_at)
            VALUES (:turn, :bot, 'Bash', 1, now() - CAST(:started AS interval),
                    extract(epoch FROM now() - CAST(:ended AS interval)))
        """), {"turn": turn_id, "bot": bot, "started": started, "ended": ended})


def _queued(rig, sender, target, *, task_id=None, age="5 minutes"):
    record, _ = rig.deliveries.enqueue(
        sender_bot_id=sender, target_bot_id=target, message="handoff", task_id=task_id,
        payload={"messages": [{"role": "user", "content": "handoff"}], "bot_id": target,
                 "user": "fixture-user", "stream": True},
    )
    with rig.engine.begin() as conn:
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries
            SET created_at = now() - CAST(:age AS interval), available_at = now() - CAST(:age AS interval)
            WHERE id = :id
        """), {"id": record.id, "age": age})
    return record.id


def _items(rig):
    row = DeliveryQueueHealth(rig.engine).check(datetime.now(UTC))
    return {item["target"]: item for item in row.get("items", ()) if item["target"] in rig.bots}


def test_each_wait_is_classified_by_the_claim_authorities(rig):
    sender, busy, held, idle, stuck_turn, leased = (rig.bot() for _ in range(6))
    _turn(rig.engine, busy)
    _turn(rig.engine, stuck_turn, age="3 hours")
    with rig.engine.begin() as conn:
        insert_gate(conn, GateSpec(owner_kind="job", owner_id=rig.owner, mode="hold",
                                   scope=GateScope.for_bots(held), ttl_seconds=600,
                                   reason="fixture hold"))
    for target in (busy, held, idle, stuck_turn):
        _queued(rig, sender, target, task_id="TASK-1")
    lease = _queued(rig, sender, leased)
    with rig.engine.begin() as conn:
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET status='DISPATCHING',
                lease_expires_at = now() - interval '90 seconds' WHERE id=:id
        """), {"id": lease})

    items = _items(rig)

    assert {bot: items[bot]["wait"] for bot in items} == {
        busy: "busy", held: "held", idle: "idle", stuck_turn: "long_turn", leased: "lease_expired",
    }
    assert items[busy]["detail"] == "target busy: executing"
    assert items[held]["detail"] == f"held by hold gate (job {rig.owner})"
    assert items[stuck_turn]["detail"] == "behind a turn open 3h, no tool activity for 3h"
    assert items[busy]["sender"] == sender and items[busy]["task_id"] == "TASK-1"
    assert 290 <= items[idle]["age_seconds"] <= 400
    assert [items[bot]["degraded"] for bot in (busy, held, idle, stuck_turn, leased)] == [
        False, False, True, True, True]


def test_a_wait_for_a_live_call_is_not_a_fault(rig):
    """TASK-4807"""
    sender, target = rig.bot(), rig.bot()
    _queued(rig, sender, target)
    live_call_hold.hold(target, "call-1", 60)
    try:
        item = _items(rig)[target]
    finally:
        live_call_hold.hold(target, "call-1", 0)
    assert (item["wait"], item["degraded"]) == ("held", False)
    assert item["detail"] == "held while the user is on a live call"


def test_a_fresh_wait_is_not_reported(rig):
    sender, target = rig.bot(), rig.bot()
    _queued(rig, sender, target, age="30 seconds")
    assert _items(rig) == {}


def _rows(rig):
    row = DeliveryQueueHealth(rig.engine).check(datetime.now(UTC))
    return {item["id"]: item for item in row.get("items", ()) if item["target"] in rig.bots}


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("protocol,age,ended,mode,running", [
    ("open", "20 minutes", False, "turn", True),
    ("open", "20 minutes", True, "turn", False),
    ("open", "3 hours", False, "turn", False),
    ("open", "20 minutes", False, "steer", False),
    ("reserved", "20 minutes", False, "turn", False),
    (None, "20 minutes", False, "turn", False),
])
def test_an_expired_lease_is_in_flight_only_while_its_reattached_turn_runs(
        rig, protocol, age, ended, mode, running, accepted):
    """TASK-3730: an app restart expires the lease while the bridge runs on."""
    sender, target = rig.bot(), rig.bot()
    head = _queued(rig, sender, target, age="20 minutes")
    behind = _queued(rig, sender, target)
    turn_id = f"turn-{uuid.uuid4().hex}"
    _turn(rig.engine, target, age=age, turn_id=turn_id)
    with rig.engine.begin() as conn:
        conn.execute(sa_text("""
            UPDATE turn_logs SET terminal_protocol_state=:protocol,
                ended_at = CASE WHEN :ended THEN now() END WHERE id=:id
        """), {"protocol": protocol, "ended": ended, "id": turn_id})
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET status='DISPATCHING', delivery_mode=:mode,
                turn_id=:turn, lease_expires_at = now() - interval '90 seconds',
                transport_accepted_at = CASE WHEN :accepted THEN now() END WHERE id=:id
        """), {"mode": mode, "turn": turn_id, "accepted": accepted, "id": head})

    items = _rows(rig)

    if running:
        assert (items[head]["wait"], items[head]["detail"], items[head]["degraded"]) == (
            "in_flight", "running, reattached after restart", False)
        assert items[behind]["degraded"] is False
    else:
        assert (items[head]["wait"], items[head]["degraded"]) == ("lease_expired", True)
    if not accepted:  # still the FIFO head, so the row behind takes its verdict
        assert (items[behind]["wait"], items[behind]["behind"]) == (items[head]["wait"], head)


@pytest.mark.parametrize("started,ended,active", [
    ("5 minutes", None, True),  # still running
    ("2 hours", "5 minutes", True),  # a long call that just finished
    ("2 hours", None, False),
    ("170 minutes", "2 hours", False),
])
def test_an_old_turn_is_stuck_only_once_its_tools_go_quiet(rig, started, ended, active):
    """TASK-3900: a working turn over the age ceiling read as fleet down."""
    sender, busy, reattached = rig.bot(), rig.bot(), rig.bot()
    waiting = _queued(rig, sender, busy)
    claimed = _queued(rig, sender, reattached)
    turns = {bot: f"turn-{uuid.uuid4().hex}" for bot in (busy, reattached)}
    for bot, turn_id in turns.items():
        _turn(rig.engine, bot, age="3 hours", turn_id=turn_id)
        _tool(rig.engine, bot, turn_id, started=started, ended=ended)
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET terminal_protocol_state='open' WHERE id=:id"),
                     {"id": turns[reattached]})
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET status='DISPATCHING', delivery_mode='turn',
                turn_id=:turn, lease_expires_at = now() - interval '90 minutes' WHERE id=:id
        """), {"turn": turns[reattached], "id": claimed})

    items = _rows(rig)

    assert (items[waiting]["wait"], items[waiting]["degraded"]) == (
        ("busy", False) if active else ("long_turn", True))
    assert (items[claimed]["wait"], items[claimed]["degraded"]) == (
        ("in_flight", False) if active else ("lease_expired", True))


def test_a_due_row_behind_a_delayed_head_waits_on_it_as_the_claim_does(rig):
    """Codex r1 Blocker 1: strict FIFO holds a due row behind a head in backoff."""
    sender, target = rig.bot(), rig.bot()
    head = _queued(rig, sender, target, age="10 minutes")
    with rig.engine.begin() as conn:
        conn.execute(sa_text(
            "UPDATE inter_bot_deliveries SET available_at=now() + interval '1 hour' WHERE id=:id"
        ), {"id": head})
    behind = _queued(rig, sender, target, task_id="TASK-2")

    assert rig.deliveries.claim_next(target, claim_owner="health-test", steer_capable=False) is None
    item = _rows(rig)[behind]
    assert (item["wait"], item["degraded"], item["behind"]) == ("backoff", False, head)
    assert item["detail"].startswith(f"behind {head[:17]}: retry due in ")


def test_a_user_chat_row_past_a_user_stop_hold_is_judged_as_the_claim_judges_it(rig):
    """Codex r1 Blocker 2: the hold lets the user's own chat run ahead, so an
    idle target that hasn't claimed it is stuck; the bot backlog is held."""
    from llm_bawt.message_authorship import AuthorReference
    from llm_bawt.delivery.user_stop_hold import hold_owner, open_or_extend

    sender, target = rig.bot(), rig.bot()
    backlog = _queued(rig, sender, target)
    user, _ = rig.deliveries.enqueue(
        sender_bot_id=target, target_bot_id=target, author=AuthorReference.user("fixture-user"),
        message="chat", metadata={"ordinary_chat": {"session_id": None, "stream": True}},
        payload={"messages": [{"role": "user", "content": "chat"}], "bot_id": target,
                 "user": "fixture-user", "stream": True},
    )
    with rig.engine.begin() as conn:
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET created_at = now() - interval '5 minutes',
                available_at = now() - interval '5 minutes' WHERE id = :id
        """), {"id": user.id})
        open_or_extend(conn, target, 600)
    rig.gate_owners.append(hold_owner(target))

    items = _rows(rig)
    assert (items[user.id]["wait"], items[user.id]["degraded"]) == ("idle", True)
    # TASK-3257: the user's chat heads the queue, so the backlog waits behind it.
    assert items[backlog]["wait"] == "idle"
    assert items[backlog]["detail"].startswith(f"behind {user.id[:17]}")

    claimed = rig.deliveries.claim_next(target, claim_owner="health-test", steer_capable=False)
    assert claimed is not None and claimed.id == user.id
