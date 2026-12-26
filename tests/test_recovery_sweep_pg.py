"""TASK-1232 Phase 2: the recovery sweep against real PostgreSQL."""
from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.service.recovery.sweep import RECOVERY_LOCK_KEY, RecoverySweep, StartupRecoveryCheck
from llm_bawt.service.turn_logs import TurnLogStore
from tests.test_inter_bot_delivery import _enqueue, delivery_store  # noqa: F401  (fixture)
from tests.test_purge_ops_pg import _dispatching, _ops_run

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture(autouse=True)
def approvals(delivery_store):  # noqa: F811
    """Bootstraps every table the sweep reads, as the app does at startup."""
    from llm_bawt.approvals.policy_store import ToolApprovalPolicyStore
    from llm_bawt.ops.store import OpsStore

    store, _, _ = delivery_store
    approvals = ToolApprovalPolicyStore(store.config)
    OpsStore(store.config)
    assert approvals.engine is not None
    yield approvals
    with approvals.engine.begin() as conn:
        conn.execute(sa_text("DELETE FROM ops_jobs"))
        conn.execute(sa_text("DELETE FROM tool_approval_requests"))


def _old_turn(store, bot, *, status="streaming", request_id="req-orphan", age_seconds=900, turn_id=None,
              backend=None):
    turn_id = turn_id or f"turn-{uuid.uuid4().hex}"
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,
                                   response_text, agent_backend, agent_session_key, agent_request_id, ended_at)
            VALUES (:id, now() - make_interval(secs => :age), '/test', true, :bot, 'operator', :status, '', '',
                    :backend, :key, :req, NULL)
        """), {"id": turn_id, "age": age_seconds, "bot": bot, "status": status, "backend": backend,
               "key": f"{bot}:operator" if request_id else None, "req": request_id})
    return turn_id


def _step(report, name):
    return next(step for step in report["steps"] if step["step"] == name)


def _ids(entries, key="turn_id"):
    return [entry[key] for entry in entries]


def _old_protocol_turn(store, bot):
    from llm_bawt.service.turn_logs import TurnLog
    from llm_bawt.service.turn_terminal_protocol import protocol_insert_fields

    turn_id = f"turn-{uuid.uuid4().hex}"
    with store.engine.begin() as conn:
        fields = protocol_insert_fields(
            connection=conn, assistant_message_id=str(uuid.uuid4()),
            history_session_id=str(uuid.uuid4()),
        )
        # Simulate an expired follower, not a healthy newly admitted turn.
        fields["follower_lease_until"] = datetime.now(timezone.utc) - timedelta(minutes=1)
        conn.execute(TurnLog.__table__.insert().values(
            id=turn_id, bot_id=bot, user_id="operator", status="streaming",
            created_at=datetime.now(timezone.utc) - timedelta(minutes=15),
            response_text="durable protocol partial", agent_backend="claude-code",
            agent_session_key=f"{bot}:operator", agent_request_id=f"req-{uuid.uuid4().hex}",
            **fields,
        ))
    return turn_id


def test_the_upgrade_ends_what_an_older_version_left_open_and_no_leased_turn(delivery_store):  # noqa: F811
    from llm_bawt.utils import alembic_state

    store, _, target = delivery_store
    protocol_turn = _old_protocol_turn(store, target)
    legacy_turn = _old_turn(store, target, status="error")
    legacy_open = _old_turn(store, target)
    legacy_reserved = _old_turn(store, target, status="reserved", request_id=None)
    with store.engine.begin() as conn:
        # Deliberately incomplete protocol state: the revision must not repair
        # terminal truth outside the protocol's own immutable commit path.
        conn.execute(sa_text(
            "UPDATE turn_logs SET status='error', end_reason='error' WHERE id=:id"
        ), {"id": protocol_turn})
        alembic_state._script().get_revision("0020_turn_logs").module._settle_old_turns(conn)
    turns = TurnLogStore(store.config)
    assert turns.get_turn(protocol_turn).ended_at is None
    assert turns.get_turn(protocol_turn).terminal_snapshot_json is None
    assert turns.get_turn(legacy_turn).ended_at is not None
    row = turns.get_turn(legacy_open)
    assert (row.status, row.end_reason) == ("aborted", "aborted") and row.ended_at is not None
    assert turns.get_turn(legacy_reserved) is None  # its producer can insert the turn id again


def _reserved_for(store, bot, owner):
    turn_id = f"turn-{uuid.uuid4().hex}"
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,
                                   request_json, response_text, ended_at)
            VALUES (:id, now(), '/v1/chat/completions', false, :bot, 'operator', 'reserved', '', :j, '', NULL)
        """), {"id": turn_id, "bot": bot, "j": json.dumps({"reservation_owner": owner})})
    return turn_id


def _lapse(store, request_id):
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE tool_approval_requests SET continuation_next_attempt_at ="
                             " now() - interval '10 minutes' WHERE id=:id"), {"id": request_id})


def test_a_stalled_continuations_reservation_is_released_only_after_its_claim_is_revoked(delivery_store, approvals):  # noqa: F811
    store, _, target = delivery_store
    request_id, token = _dispatching(approvals)
    turn_id = _reserved_for(store, target, token)
    _lapse(store, request_id)
    step = _step(asyncio.run(RecoverySweep(store.engine).run(
        dry_run=False, bots=[target], steps=["reservations"])), "reservations")
    assert _ids(step["done"]) == [turn_id] and step["done"][0]["action"] == "revoke_and_release"
    assert TurnLogStore(store.config).get_turn(turn_id) is None
    row = approvals.requests.get_request(request_id)
    assert (row.continuation_state, row.continuation_claim_token) == ("pending", None)
    # The stalled claimant resumes: its fence fails, so it can't consume anything.
    with store.engine.begin() as conn:
        assert not approvals.mcp.continuation_claim_fence(request_id, token)(conn)


def test_a_renewal_between_detect_and_apply_is_a_reported_no_op(delivery_store, approvals):  # noqa: F811
    from llm_bawt.service.recovery.base import SweepScope
    from llm_bawt.service.recovery.reservations import OrphanedReservationsStep
    from datetime import datetime, timezone

    store, _, target = delivery_store
    request_id, token = _dispatching(approvals)
    turn_id = _reserved_for(store, target, token)
    _lapse(store, request_id)
    step = OrphanedReservationsStep()
    scope = SweepScope(engine=store.engine, now=datetime.now(timezone.utc), dry_run=False, bots=frozenset([target]))
    [candidate] = asyncio.run(step.detect(scope))
    plan = asyncio.run(step.plan(scope, candidate))
    assert plan.action == "revoke_and_release"
    assert approvals.mcp.renew_continuation_claim(request_id, token)
    assert asyncio.run(step.apply(scope, candidate, plan)) is None
    assert TurnLogStore(store.config).get_turn(turn_id).status == "reserved"
    assert approvals.requests.get_request(request_id).continuation_claim_token == token


def test_loopy_a_reservation_consumed_between_detect_and_apply_keeps_its_live_claim(delivery_store, approvals):  # noqa: F811
    """Loopy B1: the claimant started the turn after detect, so its claim is live
    although its lease looked stale. The revoke used to run before the turn row
    was locked and commit when the release then failed."""
    from llm_bawt.service.recovery.base import SweepScope
    from llm_bawt.service.recovery.reservations import OrphanedReservationsStep
    from datetime import datetime, timezone

    store, _, target = delivery_store
    request_id, token = _dispatching(approvals)
    turn_id = _reserved_for(store, target, token)
    _lapse(store, request_id)
    step = OrphanedReservationsStep()
    scope = SweepScope(engine=store.engine, now=datetime.now(timezone.utc), dry_run=False, bots=frozenset([target]))
    [candidate] = asyncio.run(step.detect(scope))
    plan = asyncio.run(step.plan(scope, candidate))
    assert plan.action == "revoke_and_release"
    before = approvals.requests.get_request(request_id)
    with store.engine.begin() as conn:  # the claimant consumes the reservation and starts its turn
        conn.execute(sa_text("UPDATE turn_logs SET status='streaming', agent_session_key='k',"
                             " agent_request_id='r' WHERE id=:id"), {"id": turn_id})
    assert asyncio.run(step.apply(scope, candidate, plan)) is None
    after = approvals.requests.get_request(request_id)
    assert (after.continuation_state, after.continuation_claim_token, after.continuation_last_error) == (
        before.continuation_state, token, before.continuation_last_error)
    assert TurnLogStore(store.config).get_turn(turn_id).status == "streaming"
    # The claimant's heartbeat still holds its claim.
    assert approvals.mcp.renew_continuation_claim(request_id, token)


def test_a_cancelled_deliverys_reservation_is_released_and_a_live_claim_kept(delivery_store):  # noqa: F811
    store, sender, target = delivery_store
    live, _ = _enqueue(store, sender, target, "live claim")
    assert store.claim_next(target, claim_owner="owner", steer_capable=False)
    sweep = RecoverySweep(store.engine)
    step = _step(asyncio.run(sweep.run(dry_run=False, bots=[target], steps=["reservations"])), "reservations")
    assert step["done"] == [] and TurnLogStore(store.config).get_turn(live.turn_id).status == "reserved"
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET status='CANCELLED', claim_token=NULL WHERE id=:id"),
                     {"id": live.id})
    step = _step(asyncio.run(sweep.run(dry_run=False, bots=[target], steps=["reservations"])), "reservations")
    assert _ids(step["done"]) == [live.turn_id]
    assert TurnLogStore(store.config).get_turn(live.turn_id) is None


def test_a_requeued_deliverys_reservation_keeps_its_place(delivery_store):  # noqa: F811
    """Vex S2: recover_expired re-arms a QUEUED delivery's turn to reserved on
    purpose; releasing it would let an ordinary chat jump the queue."""
    store, sender, target = delivery_store
    requeued, _ = _enqueue(store, sender, target, "lease expired, requeued")
    assert store.claim_next(target, claim_owner="dead-app", steer_capable=False, lease_seconds=60)
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET lease_expires_at=now() - interval '1 second'"
                             " WHERE id=:id"), {"id": requeued.id})
    assert [row.status for row in store.recover_expired() if row.id == requeued.id] == ["QUEUED"]
    assert TurnLogStore(store.config).get_turn(requeued.turn_id).status == "reserved"
    step = _step(asyncio.run(RecoverySweep(store.engine).run(
        dry_run=False, bots=[target], steps=["reservations"])), "reservations")
    assert step["done"] == [] and step["ambiguous"] == []
    assert TurnLogStore(store.config).get_turn(requeued.turn_id).status == "reserved"


def test_failed_continuations_are_reported_as_one_bounded_summary(delivery_store, approvals):  # noqa: F811
    """Vex S1: failed rows are history; never list every one on every pass."""
    from llm_bawt.service.recovery.maintenance import FAILED_SAMPLE_LIMIT

    store, _, _ = delivery_store
    failed = []
    for _ in range(FAILED_SAMPLE_LIMIT + 2):
        request_id, token = _dispatching(approvals)
        approvals.mcp.mark_continuation_failed(request_id, error="boom", max_attempts=1, claim_token=token)
        assert approvals.requests.get_request(request_id).continuation_state == "failed"
        failed.append(request_id)
    step = _step(asyncio.run(RecoverySweep(store.engine).run(dry_run=False, steps=["continuations"])),
                 "continuations")
    [summary] = step["ambiguous"]
    # Other files' rows may share the database; ours are the newest.
    assert summary["count"] >= len(failed) and len(summary["newest"]) == FAILED_SAMPLE_LIMIT
    assert set(summary["newest"]) <= set(failed) and step["done"] == []


def test_one_query_by_run_id_rebuilds_the_sweep_report(delivery_store, approvals):  # noqa: F811
    """Snark ruling (a): every row a sweep writes carries its actor and run id,
    and rows_for_run finds exactly those rows (a deleted reservation's stamp is
    on its producer)."""
    from llm_bawt.service.recovery.audit import rows_for_run
    from llm_bawt.sessions.tool_call_store import ToolCallStore

    store, sender, target = delivery_store
    # Claim first: a delivery claim reserves only an idle target.
    cancelled, _ = _enqueue(store, sender, target, "cancelled after its claim")
    assert store.claim_next(target, claim_owner="owner", steer_capable=False)
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET status='CANCELLED', claim_token=NULL WHERE id=:id"),
                     {"id": cancelled.id})
    request_id, token = _dispatching(approvals)
    # Its own target: release_reservation needs an otherwise idle target.
    other = f"{target}-approval"
    stalled = _reserved_for(store, other, token)
    _lapse(store, request_id)
    tools = _old_turn(store, target, request_id=None)
    ToolCallStore(store.engine).save_start(turn_id=tools, bot_id=target, user_id="operator", call_id="c1", tool_name="Bash")
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='error', ended_at=now() WHERE id=:id"), {"id": tools})

    report = asyncio.run(RecoverySweep(store.engine).run(
        dry_run=False, bots=[target, other], actor="operator"))
    assert report["actor"] == "operator"
    done = {step["step"]: step["done"] for step in report["steps"]}
    assert _ids(done["unresolved_tools"]) == [tools]
    assert sorted(_ids(done["reservations"])) == sorted([cancelled.turn_id, stalled])

    rows = rows_for_run(store.engine, report["sweep_run_id"])
    assert _ids(rows["turns"], "id") == [tools]
    assert _ids(rows["approvals"], "id") == [request_id]
    assert _ids(rows["deliveries"], "id") == [cancelled.id]
    assert rows["deliveries"][0]["recovery"]["released_reservation"] == cancelled.turn_id
    assert rows["jobs"] == []
    tool_stamp = next(r for r in rows["turns"] if r["id"] == tools)["recovery"]["tools_interrupted"]
    assert (tool_stamp["count"], tool_stamp["actor"]) == (1, "operator")


def test_an_unowned_ordinary_reservation_is_reported_never_released(delivery_store):  # noqa: F811
    store, _, target = delivery_store
    turn_id = f"turn-{uuid.uuid4().hex}"
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,
                                   request_json, response_text, ended_at)
            VALUES (:id, now(), '/v1/chat/completions', false, :bot, 'operator', 'reserved', '', '{}', '', NULL)
        """), {"id": turn_id, "bot": target})
    step = _step(asyncio.run(RecoverySweep(store.engine).run(
        dry_run=False, bots=[target], steps=["reservations"])), "reservations")
    assert _ids(step["ambiguous"]) == [turn_id] and step["done"] == []
    assert TurnLogStore(store.config).get_turn(turn_id).status == "reserved"


def test_a_purged_continuation_whose_claimant_went_quiet_is_suppressed(delivery_store, approvals):  # noqa: F811
    from llm_bawt.service.recovery.audit import RunStamp, rows_for_run
    from llm_bawt.service.recovery.purge_ops import purge_ops

    store, _, _ = delivery_store
    request_id, _ = _dispatching(approvals)
    purge_ops(store.engine, stamp=RunStamp.new("snark"))
    sweep = RecoverySweep(store.engine)
    step = _step(asyncio.run(sweep.run(dry_run=False, steps=["continuations"])), "continuations")
    assert step["found"] == []  # lease still fresh: the claimant's own writer suppresses it
    _lapse(store, request_id)
    report = asyncio.run(sweep.run(dry_run=False, steps=["continuations"]))
    assert _ids(_step(report, "continuations")["done"], "id") == [request_id]
    row = approvals.requests.get_request(request_id)
    assert (row.continuation_state, row.continuation_claim_token) == ("suppressed", None)
    assert _ids(rows_for_run(store.engine, report["sweep_run_id"])["approvals"], "id") == [request_id]


def test_open_tool_calls_on_an_ended_turn_are_interrupted(delivery_store):  # noqa: F811
    from llm_bawt.sessions.tool_call_store import ToolCallStore

    store, _, target = delivery_store
    turn_id = _old_turn(store, target)
    calls = ToolCallStore(store.engine)
    calls.save_start(turn_id=turn_id, bot_id=target, user_id="operator", call_id="c1", tool_name="Bash")
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='error', ended_at=now() WHERE id=:id"), {"id": turn_id})
    step = _step(asyncio.run(RecoverySweep(store.engine).run(
        dry_run=False, bots=[target], steps=["unresolved_tools"])), "unresolved_tools")
    assert step["done"] == [{"turn_id": turn_id, "bot_id": target, "open_tools": 1, "action": "interrupt",
                             "interrupted": 1}]
    with store.engine.connect() as conn:
        ended, complete = conn.execute(sa_text(
            "SELECT ended_at, result_complete FROM tool_call_records WHERE turn_id=:id"), {"id": turn_id}).one()
    assert ended is not None and complete is False


def test_post_check_reports_each_bots_admission_state(delivery_store):  # noqa: F811
    store, _, target = delivery_store
    turn_id = _old_turn(store, target, age_seconds=10)
    step = _step(asyncio.run(RecoverySweep(store.engine).run(
        dry_run=True, bots=[target], steps=["post_check"])), "post_check")
    assert step["found"] == [{"bot_id": target, "state": "executing", "blocking_turn_id": turn_id}]


def test_purge_runs_only_when_asked(delivery_store, approvals):  # noqa: F811
    store, _, _ = delivery_store
    card = _ops_run(approvals, approved=False)
    sweep = RecoverySweep(store.engine)
    report = asyncio.run(sweep.run(dry_run=False))
    assert "purge_ops" not in {step["step"] for step in report["steps"]}
    assert approvals.requests.get_request(card).status == "pending"
    step = _step(asyncio.run(sweep.run(dry_run=False, purge_ops=True, actor="operator", steps=["post_check"])), "purge_ops")
    assert _ids(step["done"], "id") == [card]
    assert approvals.requests.get_request(card).status == "cancelled"


def test_a_mutating_pass_skips_while_another_holds_the_sweep(delivery_store):  # noqa: F811
    store, _, target = delivery_store
    sweep = RecoverySweep(store.engine)
    with store.engine.connect() as holder, holder.begin():
        assert holder.execute(sa_text("SELECT pg_try_advisory_xact_lock(hashtext(:key))"),
                              {"key": RECOVERY_LOCK_KEY}).scalar()
        assert asyncio.run(sweep.run(dry_run=False, bots=[target])) == {"dry_run": False, "busy": True, "steps": []}
        # A dry run takes no lock.
        assert asyncio.run(sweep.run(dry_run=True, bots=[target]))["busy"] is False


def test_the_sweep_lock_is_held_outside_a_transaction(delivery_store):  # noqa: F811
    """An open one is ended by the idle-transaction timeout midway through a slow pass (TASK-4364)."""
    store, _, _ = delivery_store
    sweep = RecoverySweep(store.engine)
    hold = sweep._try_cluster_lock()
    pid = hold.execute(sa_text("SELECT pg_backend_pid()")).scalar()
    with store.engine.connect() as conn:
        assert conn.execute(sa_text("SELECT state FROM pg_stat_activity WHERE pid = :pid"),
                            {"pid": pid}).scalar() == "idle"
    assert sweep._try_cluster_lock() is None
    sweep._release_cluster_lock(hold)
    again = sweep._try_cluster_lock()
    assert again is not None
    sweep._release_cluster_lock(again)


def test_unknown_steps_are_refused(delivery_store):  # noqa: F811
    store, _, _ = delivery_store
    with pytest.raises(ValueError, match="unknown recovery steps"):
        asyncio.run(RecoverySweep(store.engine).run(dry_run=True, steps=["purge_everything"]))


def test_a_check_skipped_as_busy_leaves_a_trace(caplog):
    class Sweep:
        async def run(self, **kwargs):
            return {"dry_run": False, "busy": True, "steps": []}

    with caplog.at_level("INFO", logger="llm_bawt.service.recovery.sweep"):
        asyncio.run(StartupRecoveryCheck(Sweep()).run_at_startup())
    assert "startup recovery check skipped" in caplog.text


def _consume_inside_the_lock_window(monkeypatch, store, turn_id):
    """Start the turn on another connection after the revoke's unlocked head
    read and before its target lock: the window only the under-lock
    re-check of ``_lock_open_reservation`` closes (Loopy S2)."""
    from llm_bawt.delivery import turn_admission
    from llm_bawt.utils import bot_lock

    real_lock_target = bot_lock.lock_target
    consumed = []

    def lock_target(conn, bot_id):
        if not consumed:
            with store.engine.begin() as other:
                other.execute(sa_text("UPDATE turn_logs SET status='streaming', agent_session_key='k',"
                                      " agent_request_id='r' WHERE id=:id"), {"id": turn_id})
            consumed.append(turn_id)
        real_lock_target(conn, bot_id)

    monkeypatch.setattr(bot_lock, "lock_target", lock_target)
    monkeypatch.setattr(turn_admission, "lock_target", lock_target)
    return consumed


def _claim(approvals, request_id):
    row = approvals.requests.get_request(request_id)
    return row.continuation_state, row.continuation_claim_token, row.continuation_last_error


def test_a_sweep_revoke_racing_the_claimants_start_inside_the_lock_window_keeps_the_claim(
        delivery_store, approvals, monkeypatch):  # noqa: F811
    from datetime import datetime, timezone

    from llm_bawt.delivery.turn_admission import requeue_stale_reservation

    store, _, target = delivery_store
    request_id, token = _dispatching(approvals)
    turn_id = _reserved_for(store, target, token)
    _lapse(store, request_id)
    before = _claim(approvals, request_id)
    consumed = _consume_inside_the_lock_window(monkeypatch, store, turn_id)
    with store.engine.begin() as conn:
        assert requeue_stale_reservation(
            conn, turn_id, owner=token, approval_id=request_id,
            stale_before=datetime.now(timezone.utc), reason="recovery: test") is False
    assert consumed == [turn_id]  # the race ran inside the window
    assert _claim(approvals, request_id) == before
    assert TurnLogStore(store.config).get_turn(turn_id).status == "streaming"
    assert approvals.mcp.renew_continuation_claim(request_id, token)


def test_a_user_stop_racing_the_claimants_start_inside_the_lock_window_leaves_the_producer(
        delivery_store, approvals, monkeypatch):  # noqa: F811
    """Slice A's B1 on the user-Stop path: a reservation consumed after the
    head read is no longer a reservation, so its producer keeps its claim."""
    from llm_bawt.delivery.turn_admission import revoke_reservation

    store, _, target = delivery_store
    request_id, token = _dispatching(approvals)
    turn_id = _reserved_for(store, target, token)
    before = _claim(approvals, request_id)
    consumed = _consume_inside_the_lock_window(monkeypatch, store, turn_id)
    assert revoke_reservation(store.engine, turn_id, disposition="user_stop", audit={"source": "chat_stop"}) is None
    assert consumed == [turn_id]
    assert _claim(approvals, request_id) == before
    turn = TurnLogStore(store.config).get_turn(turn_id)
    assert (turn.status, turn.ended_at) == ("streaming", None)
    assert approvals.mcp.renew_continuation_claim(request_id, token)


def test_a_stale_claim_is_not_revoked_for_a_reservation_another_owner_holds(delivery_store, approvals):  # noqa: F811
    """The ``owner=`` contract: the sweep observed ``token``, but the turn is
    now reserved for another claimant, so nothing is written."""
    from datetime import datetime, timezone

    from llm_bawt.delivery.turn_admission import requeue_stale_reservation

    store, _, target = delivery_store
    request_id, token = _dispatching(approvals)
    turn_id = _reserved_for(store, target, f"other-{uuid.uuid4().hex}")
    _lapse(store, request_id)
    before = _claim(approvals, request_id)
    with store.engine.begin() as conn:
        assert requeue_stale_reservation(
            conn, turn_id, owner=token, approval_id=request_id,
            stale_before=datetime.now(timezone.utc), reason="recovery: test") is False
    assert _claim(approvals, request_id) == before
    assert TurnLogStore(store.config).get_turn(turn_id).status == "reserved"


def _idle(store, target):
    from llm_bawt.delivery.turn_admission import classify_target

    with store.engine.connect() as conn:
        return classify_target(conn, target, exclude_turn_id=None).idle


def test_a_requeued_reservation_whose_delivery_was_cancelled_frees_the_queue(delivery_store):  # noqa: F811
    store, sender, target = delivery_store
    from llm_bawt.sessions.tool_call_store import ToolCallRecord
    ToolCallRecord.__table__.create(store.engine, checkfirst=True)
    delivery, _ = _enqueue(store, sender, target, "claimed, never ran")
    assert store.claim_next(target, claim_owner="dead-app", steer_capable=False, lease_seconds=60)
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET lease_expires_at=now() - interval '1 second'"
                             " WHERE id=:id"), {"id": delivery.id})
    store.recover_expired()
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET status='CANCELLED' WHERE id=:id"), {"id": delivery.id})
    step = _step(asyncio.run(RecoverySweep(store.engine).run(
        dry_run=False, bots=[target], steps=["reservations"])), "reservations")
    assert _ids(step["done"]) == [delivery.turn_id]
    assert TurnLogStore(store.config).get_turn(delivery.turn_id) is None  # never ran
    assert _idle(store, target)


def test_a_non_json_turn_row_does_not_stop_the_sweep_or_its_report(delivery_store):  # noqa: F811
    """TASK-1260: a turn_logs row whose request_json isn't JSON is skipped, not fatal."""
    from llm_bawt.service.recovery.audit import rows_for_run

    store, _, target = delivery_store
    bad = _reserved_for(store, target, "owner")
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET request_json='not json' WHERE id=:id"), {"id": bad})
    report = asyncio.run(RecoverySweep(store.engine).run(dry_run=False, bots=[target]))
    assert all(step.get("error") is None for step in report["steps"]), report
    assert rows_for_run(store.engine, report["sweep_run_id"])["turns"] == []
    with store.engine.begin() as conn:
        conn.execute(sa_text("DELETE FROM turn_logs WHERE id=:id"), {"id": bad})


def test_two_runs_releasing_one_deliverys_reservations_each_find_it(delivery_store):  # noqa: F811
    """TASK-1260: a later release keeps the earlier run's stamp."""
    from llm_bawt.service.recovery.audit import rows_for_run

    store, sender, target = delivery_store
    delivery, _ = _enqueue(store, sender, target, "cancelled twice over")
    assert store.claim_next(target, claim_owner="owner", steer_capable=False)
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET status='CANCELLED', claim_token=NULL WHERE id=:id"),
                     {"id": delivery.id})
    sweep = RecoverySweep(store.engine)
    first = asyncio.run(sweep.run(dry_run=False, bots=[target], steps=["reservations"]))
    assert _ids(_step(first, "reservations")["done"]) == [delivery.turn_id]
    again = f"turn-{uuid.uuid4().hex}"
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,
                                   request_json, response_text, ended_at,
                                   terminal_protocol_state, assistant_message_id)
            VALUES (:id, now(), '/v1/chat/completions', false, :bot, 'operator', 'reserved', '', :j, '', NULL,
                    'reserved', :assistant)
        """), {"id": again, "assistant": str(uuid.uuid4()), "bot": target, "j": json.dumps({"inter_bot_delivery_id": delivery.id})})
    second = asyncio.run(sweep.run(dry_run=False, bots=[target], steps=["reservations"]))
    assert _ids(_step(second, "reservations")["done"]) == [again]
    for run, turn in ((first, delivery.turn_id), (second, again)):
        [row] = rows_for_run(store.engine, run["sweep_run_id"])["deliveries"]
        assert (row["id"], row["recovery"]["released_reservation"]) == (delivery.id, turn)
