"""Durable receipts for inter-bot delivery transitions (TASK-1745).

Each winning status write stages its row; the connection's commit hook appends
one ``system_events`` row per (delivery, revision), after every domain write.
"""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from sqlalchemy import text as sa_text
from sqlmodel import Session

from llm_bawt.inter_bot_delivery_ledger import DeliveryTransitionEvents
from llm_bawt.message_authorship import AuthorReference
from llm_bawt.profiles import EntityProfile, EntityType
from tests.bot_tag_fixtures import clear_tags, make_private
from tests.pg_lock_wait import wait_blocked_by
from tests.test_inter_bot_dispatcher_supervision import _make_dispatcher
from tests.test_turn_gates_pg import gated  # noqa: F401  (gated is a fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def ledger(gated, monkeypatch):  # noqa: F811  (imported pytest fixture)
    from llm_bawt.inter_bot_delivery import InterBotDeliveryStore
    from llm_bawt.utils.config import config

    gated.deliveries = InterBotDeliveryStore(gated.store.config)
    engine = gated.deliveries.engine
    EntityProfile.__table__.create(engine, checkfirst=True)
    gated.user = f"evt-user-{gated.tag}"
    with Session(engine) as session:
        session.add(EntityProfile(entity_type=EntityType.USER, entity_id=gated.user))
        session.commit()
    monkeypatch.setattr(config, "DEFAULT_USER", gated.user, raising=False)
    yield gated
    with engine.begin() as conn:
        conn.execute(sa_text(
            "DELETE FROM system_events WHERE subject_type='delivery' AND subject_id IN"
            " (SELECT id FROM inter_bot_deliveries WHERE sender_bot_id = ANY(:s))"
        ), {"s": gated.senders})
        conn.execute(sa_text("DELETE FROM entity_profiles WHERE entity_type='USER' AND entity_id=:u"),
                     {"u": gated.user})
        clear_tags(conn, *gated.bots)


def _send(ctx, sender, target, **extra):
    if sender not in ctx.senders:
        ctx.senders.append(sender)
    record, duplicate = ctx.deliveries.enqueue(
        sender_bot_id=sender, target_bot_id=target, message="run the check",
        payload={"messages": [{"role": "user", "content": "run the check"}], "bot_id": target,
                 "user": ctx.user, "stream": True},
        **extra,
    )
    return record, duplicate


def _events(ctx, delivery_id):
    with ctx.deliveries.engine.connect() as conn:
        return [dict(row) for row in conn.execute(sa_text(
            "SELECT * FROM system_events WHERE event_key LIKE :key ORDER BY id"
        ), {"key": f"inter_bot:{delivery_id}:%"}).mappings()]


def _row(conn, delivery_id, *, lock=False):
    return dict(conn.execute(sa_text(
        "SELECT * FROM inter_bot_deliveries WHERE id=:id" + (" FOR UPDATE" if lock else "")
    ), {"id": delivery_id}).mappings().one())


def _cancel(ctx, delivery_id, reason="user_stop"):
    from llm_bawt.inter_bot_delivery import InterBotDeliveryStore

    with ctx.deliveries.engine.begin() as conn:
        row = InterBotDeliveryStore.cancel_unaccepted_locked(conn, _row(conn, delivery_id, lock=True), reason)
        assert row is not None
        return row


def test_enqueue_and_terminal_transitions_each_get_one_receipt(ledger):
    sender, target = ledger.bot(), ledger.bot()
    record, duplicate = _send(ledger, sender, target)
    assert not duplicate
    assert ledger.deliveries.mark_failed(record.id, "validation exploded: secret text") is not None
    events = _events(ledger, record.id)
    assert [e["event_key"] for e in events] == [
        f"inter_bot:{record.id}:QUEUED:0",
        f"inter_bot:{record.id}:FAILED:{events[1]['event_key'].rsplit(':', 1)[1]}",
    ]
    assert int(events[1]["event_key"].rsplit(":", 1)[1]) > 0
    queued, failed = events
    assert queued["kind"] == "inter_bot_delivery" and queued["source"] == "delivery"
    assert queued["visibility"] == "user_feed" and queued["user_id"] == ledger.user
    assert queued["bot_id"] == sender and queued["subject_id"] == record.id
    assert queued["payload"] == {"phase": "QUEUED"} and queued["tone"] == "info"
    assert failed["tone"] == "error" and failed["payload"] == {"phase": "FAILED"}
    assert "secret" not in failed["summary"]


@pytest.mark.asyncio
async def test_periodic_lease_recovery_commit_leaves_loop_responsive(ledger):
    store = ledger.deliveries
    record, _ = _send(ledger, ledger.bot(), ledger.bot())
    claim = store.claim_next(record.target_bot_id, claim_owner="old-owner", steer_capable=False)
    assert claim is not None and claim.id == record.id
    before_events = _events(ledger, record.id)

    def expire():
        with store.engine.begin() as conn:
            conn.execute(sa_text("""
                UPDATE inter_bot_deliveries SET lease_expires_at=now() - interval '1 second'
                WHERE id=:id
            """), {"id": record.id})
            conn.execute(sa_text("""
                UPDATE turn_logs SET status='pending', terminal_protocol_state=NULL WHERE id=:id
            """), {"id": claim.turn_id})

    def snapshot():
        with store.engine.connect() as conn:
            delivery = _row(conn, record.id)
            turn_status = conn.execute(sa_text(
                "SELECT status FROM turn_logs WHERE id=:id"
            ), {"id": claim.turn_id}).scalar_one()
        return delivery, turn_status, _events(ledger, record.id)

    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    entered, scheduled = asyncio.Event(), asyncio.Event()
    release_commit, committed = threading.Event(), threading.Event()
    original_commit = store.engine.dialect.do_commit
    commit_patch = pytest.MonkeyPatch()
    commit_threads = []

    def held_commit(dbapi_connection):
        # Arm after startup so this holds the periodic recovery transaction only.
        if commit_threads:
            return original_commit(dbapi_connection)
        thread = threading.get_ident()
        commit_threads.append(thread)
        loop.call_soon_threadsafe(entered.set)
        # Fail via the loop's thread assertion, not a hang, on the old code.
        if thread != loop_thread and not release_commit.wait(timeout=10):
            raise TimeoutError("test did not release recovery commit")
        original_commit(dbapi_connection)
        committed.set()

    async def after_initial_recovery(*, stop):
        await asyncio.to_thread(expire)
        commit_patch.setattr(store.engine.dialect, "do_commit", held_commit)

    async def confirmed():
        return True

    dispatcher = _make_dispatcher()
    dispatcher.store = store
    dispatcher._leadership_confirmed = confirmed
    dispatcher._recovery = SimpleNamespace(run_once=after_initial_recovery)
    dispatch_after_commit = []

    def schedule(_eligible=None):
        dispatch_after_commit.append(committed.is_set())
        scheduled.set()
        dispatcher._stop_event.set()

    dispatcher._schedule_eligible_targets = schedule
    task = asyncio.create_task(dispatcher.run())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert commit_threads[0] != loop_thread
        # A second connection can read the old state while the loop drives it.
        before, turn_status, events = await asyncio.to_thread(snapshot)
        assert before["status"] == "DISPATCHING" and turn_status == "pending"
        assert events == before_events and not scheduled.is_set() and not committed.is_set()
        release_commit.set()
        await asyncio.wait_for(scheduled.wait(), timeout=5)
        assert dispatch_after_commit == [True]
        after, turn_status, events = await asyncio.to_thread(snapshot)
        assert after["status"] == "QUEUED" and turn_status == "reserved"
        assert after["turn_id"] == claim.turn_id and after["attempt_count"] == claim.attempt_count
        assert after["claim_token"] is None and after["lease_expires_at"] is None
        assert events[:-1] == before_events
        assert events[-1]["payload"] == {"phase": "QUEUED", "reason_code": "lease_recovery"}
    finally:
        release_commit.set()
        dispatcher._stop_event.set()
        dispatcher._wake_event.set()
        try:
            await asyncio.wait_for(task, timeout=5)
        finally:
            commit_patch.undo()


@pytest.mark.parametrize(("code", "kept"), [("user_stop", True), ("Stopped by user: secret", False)])
def test_only_a_slug_reason_code_reaches_the_payload(ledger, code, kept):
    record, _ = _send(ledger, ledger.bot(), ledger.bot())
    with ledger.deliveries.engine.begin() as conn:
        row = conn.execute(sa_text(
            "UPDATE inter_bot_deliveries SET status='CANCELLED', updated_at=now() WHERE id=:id RETURNING *"
        ), {"id": record.id}).mappings().one()
        DeliveryTransitionEvents.stage(conn, row, reason_code=code)
    (cancelled,) = [e for e in _events(ledger, record.id) if e["payload"]["phase"] == "CANCELLED"]
    assert cancelled["tone"] == "warning"
    assert cancelled["payload"] == ({"phase": "CANCELLED", "reason_code": code} if kept
                                    else {"phase": "CANCELLED"})


def test_a_cancel_appends_one_receipt(ledger):
    record, _ = _send(ledger, ledger.bot(), ledger.bot())
    _cancel(ledger, record.id, "Stopped by user")
    assert [e["payload"]["phase"] for e in _events(ledger, record.id)] == ["QUEUED", "CANCELLED"]


def test_a_started_stop_receipt_is_a_warning_not_a_success(ledger):
    record, _ = _send(ledger, ledger.bot(), ledger.bot())
    with ledger.deliveries.engine.begin() as conn:
        row = conn.execute(sa_text("""
            UPDATE inter_bot_deliveries
            SET status='DELIVERED', delivered_at=now(), last_error='Stopped by user after it ran',
                metadata_json=jsonb_set(COALESCE(metadata_json, '{}'::jsonb),
                                        '{stopped_after_start}', 'true'::jsonb),
                revision=revision+1, updated_at=now()
            WHERE id=:id RETURNING *
        """), {"id": record.id}).mappings().one()
        DeliveryTransitionEvents.stage(conn, row, reason_code="user_stop_after_start")
    (stopped,) = [e for e in _events(ledger, record.id) if e["payload"]["phase"] == "DELIVERED"]
    assert stopped["tone"] == "warning"
    assert stopped["payload"] == {"phase": "DELIVERED", "reason_code": "user_stop_after_start",
                                  "stopped_after_start": True}
    assert "stopped after it ran" in stopped["summary"]


@pytest.mark.parametrize("case", ["unstarted", "started", "no_stop"])
def test_ambiguous_reset_writes_and_stages_only_its_final_status(ledger, case):
    from llm_bawt.service.session_lifecycle.recovery import NewSessionRecovery

    record, _ = _send(ledger, ledger.bot(), ledger.bot())
    claim = ledger.deliveries.claim_next(record.target_bot_id, claim_owner="fixture", steer_capable=False)
    assert claim is not None and claim.id == record.id
    engine = ledger.deliveries.engine
    with engine.begin() as conn:
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET session_policy='reset_retain_history',
                transport_accepted_at=now() WHERE id=:id
        """), {"id": record.id})
        conn.execute(sa_text("""
            UPDATE turn_logs SET terminal_protocol_state=NULL, status='cancelling',
                request_json=:audit, agent_request_id=:request WHERE id=:turn
        """), {"turn": record.turn_id,
               "audit": json.dumps({} if case == "no_stop" else {"abort_request": {"source": "chat_stop"}}),
               "request": "fixture-started" if case == "started" else None})
        before_revision = _row(conn, record.id)["revision"]
    before_events = _events(ledger, record.id)
    with engine.begin() as conn:
        result = NewSessionRecovery.mark_ambiguous(
            conn, delivery_id=record.id, claim_token=claim.claim_token,
            reason="accepted reset ambiguous; never replay",
        )
    expected = {"unstarted": "CANCELLED", "started": "DELIVERED", "no_stop": "FAILED"}[case]
    assert result.status == expected
    # One metadata-only evidence merge and one terminal UPDATE, never an
    # intermediate FAILED transition (which would also fire batch settlement).
    assert result.revision == before_revision + 2
    events = _events(ledger, record.id)
    assert events[:-1] == before_events
    assert len(events) == len(before_events) + 1
    assert events[-1]["payload"]["phase"] == expected
    assert events[-1]["payload"]["reason_code"] == {
        "unstarted": "user_stop", "started": "user_stop_after_start", "no_stop": "reset_ambiguous",
    }[case]
    assert result.metadata["new_session_ambiguous"] is True


def test_a_replayed_enqueue_appends_nothing_new(ledger):
    sender, target = ledger.bot(), ledger.bot()
    first, _ = _send(ledger, sender, target, idempotency_key=f"evt-{ledger.tag}")
    again, duplicate = _send(ledger, sender, target, idempotency_key=f"evt-{ledger.tag}")
    assert duplicate and again.id == first.id
    assert len(_events(ledger, first.id)) == 1


def test_staging_one_row_twice_appends_once(ledger):
    record, _ = _send(ledger, ledger.bot(), ledger.bot())
    with ledger.deliveries.engine.begin() as conn:
        row = _row(conn, record.id)
        DeliveryTransitionEvents.stage(conn, row, row)
        DeliveryTransitionEvents.stage(conn, row)
    assert len(_events(ledger, record.id)) == 1


def test_a_rolled_back_transition_leaves_no_receipt(ledger):
    record, _ = _send(ledger, ledger.bot(), ledger.bot())
    from llm_bawt.inter_bot_delivery import InterBotDeliveryStore

    conn = ledger.deliveries.engine.connect()
    try:
        tx = conn.begin()
        InterBotDeliveryStore.cancel_unaccepted_locked(conn, _row(conn, record.id, lock=True), "user_stop")
        tx.rollback()
        # The next transaction on the same connection must not inherit the staged row.
        with conn.begin():
            conn.execute(sa_text("SELECT 1"))
    finally:
        conn.close()
    assert [e["payload"]["phase"] for e in _events(ledger, record.id)] == ["QUEUED"]
    with ledger.deliveries.engine.connect() as check:
        assert _row(check, record.id)["status"] == "QUEUED"


def test_a_rolled_back_savepoint_drops_only_its_own_rows(ledger):
    sender, target = ledger.bot(), ledger.bot()
    kept, _ = _send(ledger, sender, target)
    released, _ = _send(ledger, sender, target)
    dropped, _ = _send(ledger, sender, target)
    from llm_bawt.inter_bot_delivery import InterBotDeliveryStore

    def cancel(conn, record):
        InterBotDeliveryStore.cancel_unaccepted_locked(conn, _row(conn, record.id, lock=True), "user_stop")

    with ledger.deliveries.engine.begin() as conn:
        cancel(conn, kept)
        with conn.begin_nested():
            cancel(conn, released)
        outer = conn.begin_nested()
        with conn.begin_nested():  # released inside a savepoint that then rolls back
            cancel(conn, dropped)
        outer.rollback()
    assert [e["payload"]["phase"] for e in _events(ledger, kept.id)] == ["QUEUED", "CANCELLED"]
    assert [e["payload"]["phase"] for e in _events(ledger, released.id)] == ["QUEUED", "CANCELLED"]
    assert [e["payload"]["phase"] for e in _events(ledger, dropped.id)] == ["QUEUED"]


def test_without_a_default_user_a_bot_relay_reaches_its_delivery_user(ledger, monkeypatch):
    """TASK-3812: an install without DEFAULT_USER still shows relays to their user."""
    from llm_bawt.utils.config import config

    monkeypatch.setattr(config, "DEFAULT_USER", None, raising=False)
    sender = ledger.bot()
    record, _ = _send(ledger, sender, ledger.bot())
    (event,) = _events(ledger, record.id)
    assert event["visibility"] == "user_feed" and event["user_id"] == ledger.user
    assert event["bot_id"] == sender and event["payload"] == {"phase": "QUEUED"}


def test_a_bot_relay_with_no_user_at_all_is_audit_only(ledger, monkeypatch):
    from llm_bawt.utils.config import config

    monkeypatch.setattr(config, "DEFAULT_USER", None, raising=False)
    monkeypatch.setattr(ledger, "user", None)
    record, _ = _send(ledger, ledger.bot(), ledger.bot())
    (event,) = _events(ledger, record.id)
    assert event["visibility"] == "audit_only" and event["user_id"] is None
    assert event["bot_id"] is None and event["payload"] == {}


@pytest.mark.parametrize("side", ["sender", "target"])
def test_a_private_party_makes_the_receipt_audit_only(ledger, side):
    sender, target = ledger.bot(), ledger.bot()
    with ledger.deliveries.engine.begin() as conn:
        make_private(conn, sender if side == "sender" else target, "tag")
    record, _ = _send(ledger, sender, target)
    (event,) = _events(ledger, record.id)
    assert event["visibility"] == "audit_only" and event["user_id"] is None
    assert event["summary"] == "Restricted operational event"


def test_an_ordinary_chat_send_belongs_to_its_user(ledger, monkeypatch):
    from llm_bawt.utils.config import config

    # Not the default user: the receipt must follow the author.
    monkeypatch.setattr(config, "DEFAULT_USER", f"someone-else-{ledger.tag}", raising=False)
    sender, target = ledger.bot(), ledger.bot()
    record, _ = _send(ledger, sender, target, author=AuthorReference.user(ledger.user),
                      producer="ordinary", user_message_id=str(uuid.uuid4()),
                      metadata={"ordinary_chat": {"session_id": f"s-{ledger.tag}"}})
    # TASK-1786: an ordinary chat turn is not a relay, so no QUEUED receipt.
    assert _events(ledger, record.id) == []
    assert ledger.deliveries.mark_failed(record.id, "boom") is not None
    (event,) = _events(ledger, record.id)
    assert event["visibility"] == "user_feed" and event["user_id"] == ledger.user
    assert event["bot_id"] == target
    assert event["summary"] == f"You → {target} · failed"


def test_a_cancelled_ordinary_chat_send_gets_one_user_receipt(ledger, monkeypatch):
    from llm_bawt.utils.config import config

    monkeypatch.setattr(config, "DEFAULT_USER", f"someone-else-{ledger.tag}", raising=False)
    sender, target = ledger.bot(), ledger.bot()
    record, _ = _send(ledger, sender, target, author=AuthorReference.user(ledger.user),
                      producer="ordinary", user_message_id=str(uuid.uuid4()),
                      metadata={"ordinary_chat": {"session_id": f"s-{ledger.tag}"}})
    assert _events(ledger, record.id) == []
    assert ledger.deliveries.cancel(record.id) is not None
    (event,) = _events(ledger, record.id)
    assert event["visibility"] == "user_feed" and event["user_id"] == ledger.user
    assert event["summary"] == f"You → {target} · cancelled"


def test_a_bot_created_wakeup_is_the_creators_relay_for_the_owner(ledger, monkeypatch):
    """TASK-1790: the scheduler sends it, the creating bot authors it, the owner sees it."""
    from llm_bawt.utils.config import config

    from llm_bawt.inter_bot_delivery_ledger import scheduler_sender_id
    from llm_bawt.service.inter_bot_delivery_events import delivery_event

    monkeypatch.setattr(config, "DEFAULT_USER", f"someone-else-{ledger.tag}", raising=False)
    creator, target = ledger.bot(), ledger.bot()
    record, _ = _send(ledger, scheduler_sender_id(ledger.user), target,
                      author=AuthorReference.bot(creator), producer="schedule",
                      metadata={"prompt_schedule": {"schedule_id": f"j-{ledger.tag}",
                                                    "owner_user_id": ledger.user}})
    (event,) = _events(ledger, record.id)
    assert event["visibility"] == "user_feed" and event["user_id"] == ledger.user
    assert event["bot_id"] == target
    assert event["actor_type"] == "bot" and event["actor_id"] == creator
    assert event["summary"] == f"{creator} → {target} (scheduled) · queued"
    # The live relay graphic and bot-bar pulse read sender_bot_id.
    live = delivery_event(record, default_user=config.DEFAULT_USER)
    assert (live["sender_bot_id"], live["target_bot_id"]) == (creator, target)
    assert (live["user_id"], live["bot_id"]) == (ledger.user, target)


def test_a_claimed_schedule_owner_never_routes_a_receipt_to_that_user(ledger):
    """TASK-1790: only a scheduler-produced row of that owner's scheduler reaches them."""
    victim, bot, target = f"evt-victim-{ledger.tag}", ledger.bot(), ledger.bot()
    engine = ledger.deliveries.engine
    with Session(engine) as session:  # a real second user the forgery could reach
        session.add(EntityProfile(entity_type=EntityType.USER, entity_id=victim))
        session.commit()
    try:
        _check_claimed_owner(ledger, victim, bot, target)
    finally:
        with engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM entity_profiles WHERE entity_type='USER' AND entity_id=:u"),
                         {"u": victim})


def _check_claimed_owner(ledger, victim, bot, target):
    from llm_bawt.inter_bot_delivery_ledger import scheduler_sender_id
    from llm_bawt.service.inter_bot_delivery_events import delivery_event

    claim = {"prompt_schedule": {"schedule_id": f"j-{ledger.tag}", "owner_user_id": victim}}
    forged = [
        # A bot's own send naming another user as the schedule owner.
        _send(ledger, bot, target, metadata=claim)[0],
        # Wearing that user's scheduler sender without the server's producer stamp.
        _send(ledger, scheduler_sender_id(victim), target, author=AuthorReference.bot(bot),
              metadata=claim, idempotency_key=f"forged-{ledger.tag}")[0],
        # A real scheduler row whose metadata names a different owner.
        _send(ledger, scheduler_sender_id(ledger.user), target, author=AuthorReference.bot(bot),
              producer="schedule", metadata=claim, idempotency_key=f"mismatch-{ledger.tag}")[0],
    ]
    for record in forged:
        (event,) = _events(ledger, record.id)
        live = delivery_event(record, default_user=ledger.user)
        # The default relay audience; a scheduler-named sender is no known bot,
        # so its receipt fails closed to audit-only (no user at all).
        assert live["user_id"] == ledger.user, record.sender_bot_id
        assert event["user_id"] in (ledger.user, None) and event["user_id"] != victim
        assert "(scheduled)" not in event["summary"] and "prompt_schedule" not in live
        assert live["sender_bot_id"] == record.sender_bot_id
    real, _ = _send(ledger, scheduler_sender_id(victim), target, author=AuthorReference.bot(bot),
                    producer="schedule", metadata=claim, idempotency_key=f"real-{ledger.tag}")
    (event,) = _events(ledger, real.id)
    assert event["user_id"] == delivery_event(real, default_user=ledger.user)["user_id"] == victim


def test_competing_multi_row_cancels_never_deadlock_on_the_event_lock(ledger):
    """A holds X's receipt staged while it waits on Y; B cancels Y and commits.

    Were the receipt appended at the write (taking the event-order lock while
    A still waits on a row lock), B's commit would wait on A's event lock while
    A waits on B's row lock: a deadlock. Appended at commit, B finishes first.
    """
    from llm_bawt.inter_bot_delivery import InterBotDeliveryStore

    sender, target = ledger.bot(), ledger.bot()
    x, _ = _send(ledger, sender, target)
    y, _ = _send(ledger, sender, target)
    engine = ledger.deliveries.engine
    b_locked, b_go = threading.Event(), threading.Event()
    b_pid = {}

    def run_b():
        with engine.begin() as conn:
            conn.execute(sa_text("SET LOCAL lock_timeout = '15s'"))
            b_pid["pid"] = conn.execute(sa_text("SELECT pg_backend_pid()")).scalar_one()
            row = _row(conn, y.id, lock=True)
            b_locked.set()
            assert b_go.wait(30)
            assert InterBotDeliveryStore.cancel_unaccepted_locked(conn, row, "user_stop") is not None

    def run_a():
        with engine.begin() as conn:
            conn.execute(sa_text("SET LOCAL lock_timeout = '15s'"))
            row = _row(conn, x.id, lock=True)
            assert InterBotDeliveryStore.cancel_unaccepted_locked(conn, row, "user_stop") is not None
            # Waits on B's row lock with X's transition staged.
            assert _row(conn, y.id, lock=True)["status"] == "CANCELLED"

    with ThreadPoolExecutor(max_workers=2) as pool:
        b = pool.submit(run_b)
        assert b_locked.wait(30)
        a = pool.submit(run_a)
        wait_blocked_by(engine, b_pid["pid"], a)
        b_go.set()
        b.result(timeout=60)
        a.result(timeout=60)
    (x_event,) = [e for e in _events(ledger, x.id) if e["payload"]["phase"] == "CANCELLED"]
    (y_event,) = [e for e in _events(ledger, y.id) if e["payload"]["phase"] == "CANCELLED"]
    assert y_event["id"] < x_event["id"]  # commit order


def test_an_ops_event_never_deadlocks_a_committing_delivery_transition(ledger):
    """A quiesce failure (A) records its job transition, then needs a delivery
    row (``release_job_gates`` → ``cancel_pending_controls``) that B holds while
    B's transition commits.

    Were the ops event appended at the write, A would hold the event-order
    lock while waiting on B's row lock, and B's commit hook would wait on A's
    event lock: a deadlock. Staged for commit, B commits first and A follows.
    """
    from types import SimpleNamespace

    from llm_bawt.inter_bot_delivery import InterBotDeliveryStore
    from llm_bawt.ops.events import append_job_transition
    from llm_bawt.system_events import SystemEventEmitter

    y, _ = _send(ledger, ledger.bot(), ledger.bot())
    engine = ledger.deliveries.engine
    emitter = SystemEventEmitter(engine)
    job = SimpleNamespace(id=f"job-{ledger.tag}", operation_slug="test.quiesce", state="failed",
                          caller_bot_id=None, caller_user_id=ledger.user, caller_actor="test",
                          display_args_json="{}")
    b_locked, b_go = threading.Event(), threading.Event()
    b_pid = {}

    def run_b():
        with engine.begin() as conn:
            conn.execute(sa_text("SET LOCAL lock_timeout = '15s'"))
            b_pid["pid"] = conn.execute(sa_text("SELECT pg_backend_pid()")).scalar_one()
            row = _row(conn, y.id, lock=True)
            b_locked.set()
            assert b_go.wait(30)
            assert InterBotDeliveryStore.cancel_unaccepted_locked(conn, row, "user_stop") is not None

    def run_a():
        with engine.begin() as conn:
            conn.execute(sa_text("SET LOCAL lock_timeout = '15s'"))
            append_job_transition(emitter, conn, job)
            # Waits on B's row lock with the ops event staged.
            assert _row(conn, y.id, lock=True)["status"] == "CANCELLED"

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            b = pool.submit(run_b)
            assert b_locked.wait(30)
            a = pool.submit(run_a)
            wait_blocked_by(engine, b_pid["pid"], a)
            b_go.set()
            b.result(timeout=60)
            a.result(timeout=60)
        (y_event,) = [e for e in _events(ledger, y.id) if e["payload"]["phase"] == "CANCELLED"]
        with engine.connect() as conn:
            ops_id = conn.execute(sa_text("SELECT id FROM system_events WHERE event_key=:k"),
                                  {"k": f"ops:{job.id}:failed"}).scalar_one()
        assert y_event["id"] < ops_id  # commit order
    finally:
        with engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM system_events WHERE event_key=:k"),
                         {"k": f"ops:{job.id}:failed"})


def test_known_refusal_commits_failed_with_the_row_and_replay_keeps_it(ledger):
    """TASK-2552: admission runs in a worker the request may abandon, so a
    known refusal is settled in the enqueue transaction, never as a later write."""
    sender, target = ledger.bot(), ledger.bot()
    record, duplicate = _send(ledger, sender, target, idempotency_key=f"refused-{ledger.tag}",
                              refusal="target is not durable-capable")
    assert not duplicate and record.status == "FAILED"
    with ledger.deliveries.engine.connect() as conn:
        row = _row(conn, record.id)
    assert row["status"] == "FAILED" and row["last_error"] == "target is not durable-capable"
    replay, duplicate = _send(ledger, sender, target, idempotency_key=f"refused-{ledger.tag}")
    assert duplicate and replay.id == record.id and replay.status == "FAILED"
    assert [e["event_key"].split(":")[2] for e in _events(ledger, record.id)] == ["QUEUED", "FAILED"]
