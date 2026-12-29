"""Private-PostgreSQL regressions for initiating-bot failure notices.

No dispatcher workers, model calls, sleeps or live database are involved. Every
origin has a real owned session, trigger message and matching initiating turn.
"""
from __future__ import annotations

import json
import uuid

import pytest
from sqlalchemy import text

from llm_bawt.bot_identities import SYSTEM_BOT_ID
from llm_bawt.bot_session_state import BotSessionState
from llm_bawt.delivery.store import DeliveryRecord, InterBotDeliveryStore
from llm_bawt.delivery.failure import DECISION, NOTICE_KEY_PREFIX, NOTICE_KIND, ORIGIN, FailureOrigin
from llm_bawt.memory.postgresql import (
    PARENT_TABLES, _sanitize_table_name, ensure_bot_partitions, partition_name,
)
from llm_bawt.delivery.failure_notice import FailureNoticePump
from llm_bawt.delivery.failure_notice import PROMPT_KEY
from llm_bawt.task_turn_context import TaskTurnContext
from tests.bot_tag_fixtures import PRIVATE_MODES, clear_tags, make_private
from tests.delivery_support import fail_queued
from tests.support.gates import _activate, _spec, gated  # noqa: F401 -- shared fixture

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg", "one_connection_at_a_time")]
SECRET = "private-secret-do-not-forward"
TOOL_ARG = "tool_args={delete_path:/sensitive/customer-data}"


def _origin(ctx, bot, *, status="archived"):
    caller = TaskTurnContext(
        bot_id=bot, user_id="initiating-owner", session_id=str(uuid.uuid4()),
        turn_id=f"turn-{uuid.uuid4().hex}", trigger_message_id=str(uuid.uuid4()), issued_at=123,
    )
    with ctx.store.engine.begin() as conn:
        ensure_bot_partitions(conn, bot)
        conn.execute(text("""
            INSERT INTO sessions (id, bot_id, user_id, status)
            VALUES (:session, :bot, :user, :status)
        """), {"session": caller.session_id, "bot": bot, "user": caller.user_id, "status": status})
        conn.execute(text("""
            INSERT INTO messages (bot_id, id, role, content, timestamp, session_id)
            VALUES (:partition, :message, 'user', 'delegate work', 1, :session)
        """), {"partition": _sanitize_table_name(bot), "message": caller.trigger_message_id,
               "session": caller.session_id})
        conn.execute(text("""
            INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id,
                user_id, status, user_prompt, response_text, trigger_message_id)
            VALUES (:turn, now(), now(), '/test', true, :bot, :user,
                'completed', 'delegate work', '', :message)
        """), {"turn": caller.turn_id, "bot": bot, "user": caller.user_id,
               "message": caller.trigger_message_id})
    return caller


@pytest.fixture
def notices(gated):  # noqa: F811 -- imported pytest fixture
    # The shared fixture removes source rows; notices are system-authored. This
    # module owns its entire private DB, so tracking the system sender is safe.
    gated.senders.append(SYSTEM_BOT_ID)
    gated.deliveries = InterBotDeliveryStore(gated.store.config)
    gated.pump = FailureNoticePump(gated.deliveries)
    gated.sender, gated.target = gated.bot(), gated.bot()
    gated.origin = _origin(gated, gated.sender)
    gated.current = _origin(gated, gated.sender, status="active")
    with gated.store.engine.begin() as conn:
        BotSessionState.accept(conn, bot_id=gated.sender, session_id=gated.current.session_id)
    yield gated
    with gated.store.engine.begin() as conn:
        clear_tags(conn, *gated.bots)
        for bot in gated.bots:
            for parent in PARENT_TABLES:
                conn.execute(text(f"DROP TABLE IF EXISTS {partition_name(parent, bot)}"))
            conn.execute(text("DELETE FROM sessions WHERE bot_id=:bot"), {"bot": bot})


def _send(ctx, *, caller=None, sender=None, target=None, metadata=None, **extra):
    caller = caller or ctx.origin
    sender, target = sender or caller.bot_id, target or ctx.target
    if sender not in ctx.senders:
        ctx.senders.append(sender)
    return ctx.deliveries.enqueue(
        sender_bot_id=sender, target_bot_id=target,
        message=f"do work {SECRET} {TOOL_ARG}",
        payload={"bot_id": target, "user": "worker-owner", "stream": True,
                 "messages": [{"role": "user", "content": f"do work {SECRET} {TOOL_ARG}"}]},
        sender_turn_id=caller.turn_id,
        metadata={ORIGIN: FailureOrigin.capture(caller), **(metadata or {})}, **extra,
    )


def _claim(ctx, record, *, steer=False):
    claim = ctx.deliveries.claim_next(record.target_bot_id, claim_owner="test-worker", steer_capable=steer)
    assert claim is not None and claim.id == record.id
    return claim


def _delivered(ctx, claim):
    assert ctx.deliveries.mark_transport_accepted(claim.id, claim.claim_token)
    delivered = ctx.deliveries.mark_delivered(
        claim.id, claim.claim_token, response_model=None, response_chars=0,
    )
    assert delivered is not None and delivered.status == "DELIVERED"
    return delivered


def _end(ctx, turn_id, *, status="error", error=None):
    with ctx.store.engine.begin() as conn:
        assert conn.execute(text("""
            UPDATE turn_logs SET status=:status, ended_at=now(), error_text=:error
            WHERE id=:turn
        """), {"turn": turn_id, "status": status,
               "error": f"ChatGPTEventTimeout: {SECRET} {TOOL_ARG}" if error is None else error}).rowcount == 1


def _row(ctx, delivery_id):
    with ctx.store.engine.connect() as conn:
        return dict(conn.execute(text("SELECT * FROM inter_bot_deliveries WHERE id=:id"),
                                 {"id": delivery_id}).mappings().one())


def _notices_for(ctx, delivery_id):
    with ctx.store.engine.connect() as conn:
        return [dict(row) for row in conn.execute(text(
            "SELECT * FROM inter_bot_deliveries WHERE idempotency_key=:key"
        ), {"key": f"{NOTICE_KEY_PREFIX}{delivery_id}"}).mappings()]


def _assert_notice(ctx, source, notice, *, error_code):
    stored = _row(ctx, notice.id)
    payload = stored["payload_json"]
    assert (stored["sender_bot_id"], stored["target_bot_id"], stored["message_kind"], stored["status"]) == (
        SYSTEM_BOT_ID, ctx.sender, NOTICE_KIND, "QUEUED",
    )
    # Never pin the origin session (archived here after the delegation); an
    # unset session_id lets normal delivery target the current active session.
    assert payload["session_id"] is None
    assert payload["user"] == ctx.origin.user_id != "worker-owner"
    assert payload["bot_id"] == ctx.sender and payload["prefer_steer"] is False
    assert payload["augment_memory"] is False
    assert stored["metadata_json"]["failed_delivery_id"] == source.id
    assert stored["metadata_json"]["error_code"] == error_code
    assert stored["metadata_json"]["initiating_turn_id"] == ctx.origin.turn_id
    assert ORIGIN not in stored["metadata_json"]  # the callback cannot spawn a callback
    assert _row(ctx, source.id)["metadata_json"][DECISION] == {
        "outcome": "enqueued", "notice_delivery_id": notice.id,
    }
    forwarded = json.dumps({"message": stored["message"], "metadata": stored["metadata_json"],
                            "payload": payload})
    assert SECRET not in forwarded and TOOL_ARG not in forwarded
    assert source.id in stored["message"] and ctx.target in stored["message"]
    return stored


@pytest.mark.parametrize("accepted", [False, True], ids=["before-acceptance", "after-acceptance"])
def test_failed_delivery_from_an_archived_origin_routes_to_the_active_session(notices, accepted):
    source, _ = _send(notices, task_id="TASK-1946", project_id="project-test")
    claim = _claim(notices, source)
    if accepted:
        assert notices.deliveries.mark_transport_accepted(source.id, claim.claim_token)
    failed = notices.deliveries.fail_claim(source.id, claim.claim_token, f"TimeoutError: {SECRET} {TOOL_ARG}")
    assert failed is not None and failed.status == "FAILED"

    result = notices.pump.run_pass()

    assert (len(result.notified), result.skipped, result.errors) == (1, 0, 0)
    stored = _assert_notice(notices, source, result.notified[0], error_code="timeout")
    assert (stored["task_id"], stored["project_id"]) == ("TASK-1946", "project-test")
    assert bool(_row(notices, source.id)["transport_accepted_at"]) is accepted
    with notices.store.engine.connect() as conn:
        assert BotSessionState.resolve(conn, bot_id=notices.sender)["id"] == notices.current.session_id


def test_failed_delivery_from_a_still_active_origin_is_not_pinned_either(notices):
    source, _ = _send(notices, caller=notices.current)
    claim = _claim(notices, source)
    assert notices.deliveries.fail_claim(source.id, claim.claim_token, "TimeoutError")

    [notice] = notices.pump.run_pass().notified

    stored = _row(notices, notice.id)
    assert stored["target_bot_id"] == notices.sender
    assert stored["payload_json"]["session_id"] is None
    assert stored["metadata_json"]["initiating_turn_id"] == notices.current.turn_id
    with notices.store.engine.connect() as conn:
        assert conn.execute(text("SELECT status FROM sessions WHERE id=:id"),
                            {"id": notices.origin.session_id}).scalar_one() == "archived"


@pytest.mark.parametrize("status", ["error", "timeout"])
def test_delivered_owning_turn_failure_notifies_only_its_initiator(notices, status):
    source, _ = _send(notices)
    claim = _claim(notices, source)
    _delivered(notices, claim)
    _end(notices, claim.turn_id, status=status)

    result = notices.pump.run_pass()

    assert (len(result.notified), result.skipped, result.errors) == (1, 0, 0)
    stored = _assert_notice(notices, source, result.notified[0], error_code="upstream_event_timeout")
    assert stored["metadata_json"]["failed_turn_id"] == claim.turn_id
    assert stored["metadata_json"]["turn_status"] == status
    assert notices.deliveries.get(source.id).status == "DELIVERED"


def test_shared_delivered_steers_do_not_broadcast_the_owning_turn_failure(notices):
    source, _ = _send(notices)
    claim = _claim(notices, source, steer=True)
    _delivered(notices, claim)
    with notices.store.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET status='streaming' WHERE id=:id"), {"id": claim.turn_id})
    steers = []
    for _ in range(2):
        caller = _origin(notices, notices.bot())
        steer, _ = _send(notices, caller=caller)
        accepted = _claim(notices, steer, steer=True)
        assert (accepted.delivery_mode, accepted.target_turn_id) == ("steer", claim.turn_id)
        _delivered(notices, accepted)
        steers.append(steer)
    _end(notices, claim.turn_id)

    result = notices.pump.run_pass()

    assert (len(result.notified), result.skipped, result.errors) == (1, 0, 0)
    _assert_notice(notices, source, result.notified[0], error_code="upstream_event_timeout")
    for steer in steers:
        assert DECISION not in _row(notices, steer.id)["metadata_json"]
        assert _notices_for(notices, steer.id) == []


def test_a_steers_own_failed_send_notifies_its_sender_without_blaming_the_shared_turn(notices):
    source, _ = _send(notices)
    claim = _claim(notices, source, steer=True)
    _delivered(notices, claim)
    with notices.store.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET status='streaming' WHERE id=:id"), {"id": claim.turn_id})
    caller = _origin(notices, notices.bot())
    steer, _ = _send(notices, caller=caller)
    accepted = _claim(notices, steer, steer=True)
    assert accepted.delivery_mode == "steer"
    assert notices.deliveries.mark_transport_accepted(steer.id, accepted.claim_token)
    assert notices.deliveries.fail_claim(steer.id, accepted.claim_token, "delivery persistence failed")
    [notice] = notices.pump.run_pass().notified
    stored = _row(notices, notice.id)
    assert stored["target_bot_id"] == caller.bot_id
    assert stored["payload_json"]["session_id"] is None
    assert stored["metadata_json"]["failed_delivery_id"] == steer.id
    assert stored["metadata_json"]["failed_turn_id"] == claim.turn_id
    assert stored["metadata_json"]["turn_status"] == "unattributed"
    assert _notices_for(notices, source.id) == []
    assert notices.store.get_turn(claim.turn_id).ended_at is None


@pytest.mark.parametrize("settlement", ["failed", "delivered", "stopped-after-start"])
def test_executed_stop_audit_never_becomes_a_failure_restart_notice(notices, settlement):
    from llm_bawt.service.turn_termination import TurnAbortCoordinator

    source, _ = _send(notices)
    claim = _claim(notices, source)
    assert notices.deliveries.mark_transport_accepted(source.id, claim.claim_token)
    with notices.store.engine.begin() as conn:
        conn.execute(text("""
            UPDATE turn_logs SET status='streaming', agent_request_id='test-started-request'
            WHERE id=:id
        """), {"id": claim.turn_id})
    assert TurnAbortCoordinator(notices.store).request(claim.turn_id, source="chat_stop", peer=None)
    if settlement == "failed":
        # A worker settles its owned claim; preclaim validation must not
        # overwrite a claimed delivery merely by knowing its ID.
        assert fail_queued(notices.deliveries, source.id, "late worker error") is None
        assert notices.deliveries.fail_claim(source.id, claim.claim_token, "late worker error")
    elif settlement == "delivered":
        _delivered(notices, claim)
    else:
        stopped = notices.deliveries.cancel_stopped_claim(source.id, claim.claim_token)
        assert stopped is not None and stopped.metadata["stopped_after_start"] is True
    # A late error finalizer must not erase the meaning of the executed Stop.
    _end(notices, claim.turn_id)
    audit = json.loads(notices.store.get_turn(claim.turn_id).request_json)["abort_request"]
    assert audit["source"] == "chat_stop"

    result = notices.pump.run_pass()

    assert (result.notified, result.skipped, result.errors) == ([], 1, 0)
    assert _row(notices, source.id)["metadata_json"][DECISION]["outcome"] == "ineligible"
    assert _notices_for(notices, source.id) == []


@pytest.mark.parametrize("excluded", ["user", "self", "scheduled"])
def test_non_delegated_sources_are_not_notified(notices, excluded):
    from llm_bawt.message_authorship import AuthorReference

    extra = {}
    if excluded == "user":
        extra["author"] = AuthorReference.user("initiating-owner")
    elif excluded == "self":
        extra["target"] = notices.sender
    else:
        extra["metadata"] = {"prompt_schedule": {"schedule_id": "fixture"}}
    source, _ = _send(notices, **extra)
    assert fail_queued(notices.deliveries, source.id, "failure")
    assert notices.pump.run_pass().notified == []
    # TASK-2886: never eligible, so it leaves the undecided set unnotified.
    assert _row(notices, source.id)["metadata_json"][DECISION] == {"outcome": "settled"}


@pytest.mark.parametrize("kind", [NOTICE_KIND, "DELIVERY_CANCELLED"])
def test_failed_notice_kinds_never_create_notice_loops(notices, kind):
    source, _ = _send(notices, message_kind=kind)
    assert fail_queued(notices.deliveries, source.id, "notice failed")

    result = notices.pump.run_pass()

    assert (result.notified, result.skipped, result.errors) == ([], 0, 0)
    assert _row(notices, source.id)["metadata_json"][DECISION] == {"outcome": "settled"}
    assert _notices_for(notices, source.id) == []


@pytest.mark.parametrize("side", ["sender", "target"])
@pytest.mark.parametrize("mode", [*PRIVATE_MODES, "no-profile"])
def test_private_or_unprofiled_bot_is_never_notified_or_decided(notices, side, mode):
    source, _ = _send(notices)
    assert fail_queued(notices.deliveries, source.id, "failure")
    bot = getattr(notices, side)
    with notices.store.engine.begin() as conn:
        if mode == "no-profile":
            conn.execute(text("DELETE FROM bot_profiles WHERE slug=:bot"), {"bot": bot})
        else:
            make_private(conn, bot, mode)

    result = notices.pump.run_pass()

    assert (result.notified, result.skipped, result.errors) == ([], 0, 0)
    assert DECISION not in _row(notices, source.id)["metadata_json"]
    assert _notices_for(notices, source.id) == []


@pytest.mark.parametrize("broken", [
    "deleted-session", "missing-session", "foreign-session-bot", "foreign-session-user",
    "missing-turn", "foreign-turn-bot", "foreign-turn-user", "mismatched-turn-trigger",
    "missing-trigger", "foreign-trigger-session", "sender-turn-mismatch", "chat-profile",
])
def test_sender_context_requires_matching_turn_trigger_and_owned_session(notices, broken):
    source, _ = _send(notices)
    assert fail_queued(notices.deliveries, source.id, "failure")
    caller = notices.origin
    statements = {
        "deleted-session": "UPDATE sessions SET status='deleted' WHERE id=:session",
        "missing-session": "DELETE FROM sessions WHERE id=:session",
        "foreign-session-bot": "UPDATE sessions SET bot_id=:other WHERE id=:session",
        "foreign-session-user": "UPDATE sessions SET user_id='foreign-owner' WHERE id=:session",
        "missing-turn": "DELETE FROM turn_logs WHERE id=:turn",
        "foreign-turn-bot": "UPDATE turn_logs SET bot_id=:other WHERE id=:turn",
        "foreign-turn-user": "UPDATE turn_logs SET user_id='foreign-owner' WHERE id=:turn",
        "mismatched-turn-trigger": "UPDATE turn_logs SET trigger_message_id=:random WHERE id=:turn",
        "missing-trigger": "DELETE FROM messages WHERE bot_id=:partition AND id=:trigger",
        "foreign-trigger-session":
            "UPDATE messages SET session_id=:current WHERE bot_id=:partition AND id=:trigger",
        "sender-turn-mismatch": "UPDATE inter_bot_deliveries SET sender_turn_id=:random WHERE id=:delivery",
        "chat-profile": "UPDATE bot_profiles SET bot_type='chat', harness='chat' WHERE slug=:sender",
    }
    sql = statements[broken]
    with notices.store.engine.begin() as conn:
        if broken == "missing-session":
            # Preserve the trigger but release its real FK before removing the
            # recorded origin session. No constraint bypass in the fixture.
            conn.execute(text("UPDATE messages SET session_id=:current WHERE session_id=:session"), {
                "current": notices.current.session_id, "session": caller.session_id,
            })
        conn.execute(text(sql), {
            "session": caller.session_id, "turn": caller.turn_id, "trigger": caller.trigger_message_id,
            "partition": _sanitize_table_name(caller.bot_id), "other": notices.target,
            "current": notices.current.session_id, "random": str(uuid.uuid4()),
            "sender": notices.sender, "delivery": source.id,
        })

    result = notices.pump.run_pass()

    assert (result.notified, result.skipped, result.errors) == ([], 1, 0)
    assert _notices_for(notices, source.id) == []
    assert _row(notices, source.id)["metadata_json"][DECISION]["outcome"] == "ineligible"


def test_legacy_delivery_without_trusted_origin_does_not_guess_a_current_session(notices):
    source, _ = _send(notices)
    with notices.store.engine.begin() as conn:
        conn.execute(text("UPDATE inter_bot_deliveries SET metadata_json=metadata_json - :origin WHERE id=:id"),
                     {"id": source.id, "origin": ORIGIN})
    assert fail_queued(notices.deliveries, source.id, "failure")

    result = notices.pump.run_pass()

    assert (result.notified, result.skipped, result.errors) == ([], 0, 0)
    assert DECISION not in _row(notices, source.id)["metadata_json"]
    assert _notices_for(notices, source.id) == []


def test_duplicate_admission_and_restarted_pump_keep_one_logical_notice(notices):
    key = f"failure-test:{uuid.uuid4().hex}"
    source, duplicate = _send(notices, idempotency_key=key)
    assert not duplicate
    replay, duplicate = _send(notices, caller=notices.current, idempotency_key=key)
    assert duplicate and replay.id == source.id
    assert fail_queued(notices.deliveries, source.id, "worker error")

    [notice] = notices.pump.run_pass().notified
    _assert_notice(notices, source, notice, error_code="worker_error")
    assert notices.pump.run_pass().notified == []
    assert FailureNoticePump(notices.deliveries).run_pass().notified == []
    assert len(_notices_for(notices, source.id)) == 1


@pytest.mark.parametrize("failure", ["render", "enqueue"])
def test_render_or_enqueue_failure_rolls_back_the_notice_and_source_decision(notices, monkeypatch, caplog, failure):
    source, _ = _send(notices)
    assert fail_queued(notices.deliveries, source.id, f"worker error: {SECRET} {TOOL_ARG}")
    before = _row(notices, source.id)["metadata_json"]
    original_enqueue = notices.deliveries.enqueue
    seen = []

    def broken_render(key, bot_id, variables):
        seen.append((key, bot_id, variables))
        raise RuntimeError(f"registry error: {SECRET} {TOOL_ARG}")

    def broken_enqueue(**kwargs):
        # Raise after inserting inside the supplied transaction: a real rollback
        # must undo the notice, not merely leave the source unstamped.
        original_enqueue(**kwargs)
        raise RuntimeError(f"enqueue error: {SECRET} {TOOL_ARG}")

    with monkeypatch.context() as patch:
        if failure == "enqueue":
            patch.setattr(notices.deliveries, "enqueue", broken_enqueue)
        else:
            patch.setattr("llm_bawt.prompts.text.prompt_text", broken_render)
        failed = notices.pump.run_pass()

    assert (failed.notified, failed.skipped, failed.errors) == ([], 0, 1)
    assert _row(notices, source.id)["metadata_json"] == before
    assert _notices_for(notices, source.id) == []
    assert SECRET not in caplog.text and TOOL_ARG not in caplog.text
    if seen:
        assert seen[0][:2] == (PROMPT_KEY, notices.sender)
        assert SECRET not in json.dumps(seen) and TOOL_ARG not in json.dumps(seen)
    # A fresh pump has no process-local backoff and retries durable pending work.
    [notice] = FailureNoticePump(notices.deliveries).run_pass().notified
    _assert_notice(notices, source, notice, error_code="worker_error")
    assert len(_notices_for(notices, source.id)) == 1


def test_concurrent_pumps_commit_only_one_logical_notice(notices):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    source, _ = _send(notices)
    assert fail_queued(notices.deliveries, source.id, "worker error")
    barrier = Barrier(2)
    candidate = {"id": source.id, "sender_bot_id": notices.sender, "target_bot_id": notices.target}

    def decide():
        barrier.wait(timeout=10)
        return FailureNoticePump(notices.deliveries)._decide(candidate)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: decide(), range(2)))
    assert sum(isinstance(decided, DeliveryRecord) for decided in results) == 1
    assert len(_notices_for(notices, source.id)) == 1


@pytest.mark.parametrize("terminal", [None, "ok", "completed"])
def test_open_or_successful_owning_turn_never_produces_a_failure_notice(notices, terminal):
    source, _ = _send(notices)
    claim = _claim(notices, source)
    _delivered(notices, claim)
    if terminal:
        _end(notices, claim.turn_id, status=terminal, error="")
    assert notices.pump.run_pass().notified == []
    metadata = _row(notices, source.id)["metadata_json"]
    # TASK-2886: an open turn stays undecided; a successful one is settled.
    assert metadata.get(DECISION) == ({"outcome": "settled"} if terminal else None)


def test_manual_retry_preserves_origin_but_not_the_parent_decision(notices):
    from llm_bawt.delivery.retry import retry_failed_delivery

    source, _ = _send(notices)
    assert fail_queued(notices.deliveries, source.id, "first failure")
    [first_notice] = notices.pump.run_pass().notified
    child, _ = retry_failed_delivery(notices.deliveries, source.id)
    assert child.sender_turn_id == source.sender_turn_id
    assert child.metadata[ORIGIN] == source.metadata[ORIGIN]
    assert DECISION not in child.metadata
    assert fail_queued(notices.deliveries, child.id, "second failure")
    [second_notice] = notices.pump.run_pass().notified
    assert first_notice.id != second_notice.id
    assert _row(notices, second_notice.id)["metadata_json"]["original_delivery_id"] == source.id
    assert len(_notices_for(notices, source.id)) == len(_notices_for(notices, child.id)) == 1


def _killed_by_restart(notices):
    """A delivery failed because its host shut down, before any restart retry."""
    from agent_bridge.abort_contract import ABORT_CAUSE_KEY, HOST_SHUTDOWN

    source, _ = _send(notices)
    claim = _claim(notices, source)
    _end(notices, claim.turn_id, status="aborted", error="host shutdown")
    with notices.store.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET request_json=:audit WHERE id=:id"), {
            "audit": json.dumps({ABORT_CAUSE_KEY: {"cause": HOST_SHUTDOWN}}), "id": claim.turn_id,
        })
    assert notices.deliveries.fail_claim(source.id, claim.claim_token, "host shutdown")
    return source


@pytest.mark.parametrize("ends", ["delivered", "failed"])
def test_restart_retried_delivery_notifies_only_if_the_retry_fails(notices, ends):
    from llm_bawt.delivery.retry import restart_retry_delivery

    source = _killed_by_restart(notices)
    # Invoke the existing retry producer explicitly in the fixture. The
    # failure producer must neither create nor execute another worker attempt.
    child, duplicate = restart_retry_delivery(notices.deliveries, source.id)
    assert not duplicate and child.author_entity_id == SYSTEM_BOT_ID

    result = notices.pump.run_pass()  # the retry is still queued
    assert (result.notified, result.skipped, result.errors) == ([], 1, 0)
    assert _row(notices, source.id)["metadata_json"][DECISION]["outcome"] == "restart_retried"
    assert notices.deliveries.get(child.id).status == "QUEUED"

    if ends == "delivered":
        claim = _claim(notices, child)
        _delivered(notices, claim)
        _end(notices, claim.turn_id, status="ok", error="")
        assert notices.pump.run_pass().notified == []
        assert _notices_for(notices, child.id) == []
    else:
        assert fail_queued(notices.deliveries, child.id, "child worker error")
        [child_notice] = notices.pump.run_pass().notified
        stored = _assert_notice(notices, child, child_notice, error_code="worker_error")
        assert stored["metadata_json"]["original_delivery_id"] == source.id
    assert notices.pump.run_pass().notified == []
    assert _notices_for(notices, source.id) == []


def _restart(notices, claim):
    """The target's host shuts down mid-turn; returns the restart retry, if any."""
    from agent_bridge.abort_contract import ABORT_CAUSE_KEY, HOST_SHUTDOWN
    from llm_bawt.delivery.retry import fail_claim_with_restart_retry

    _end(notices, claim.turn_id, status="aborted", error="host shutdown")
    with notices.store.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET request_json=:audit WHERE id=:id"), {
            "audit": json.dumps({ABORT_CAUSE_KEY: {"cause": HOST_SHUTDOWN}}), "id": claim.turn_id})
    failed, child = fail_claim_with_restart_retry(
        notices.deliveries, claim, claim.claim_token, "host shutdown")
    assert failed.status == "FAILED"
    return child


def _carried_batch(notices):
    """Two senders' messages ride one turn, which a restart kills: (head, carried, retry)."""
    from llm_bawt.runtime_settings import RuntimeSettingsStore

    RuntimeSettingsStore(notices.store.config).set_value("bot", notices.target, "inbox_batch", True)
    head, _ = _send(notices)
    carried, _ = _send(notices, caller=_origin(notices, notices.bot()))
    child = _restart(notices, _claim(notices, head))
    row = _row(notices, carried.id)
    assert (row["status"], row["metadata_json"]["batch_carried_by"]) == ("FAILED", child.id)
    return head, carried, child


def test_messages_a_restart_retry_carries_send_no_notice(notices):
    """TASK-4706: each carried message told its sender it had failed."""
    _, carried, child = _carried_batch(notices)
    assert notices.pump.run_pass().notified == []
    assert _decision(notices, carried.id) is None  # the retry hasn't ended

    claim = _claim(notices, child)
    assert notices.pump.run_pass().notified == []
    _delivered(notices, claim)
    _end(notices, claim.turn_id, status="ok", error="")
    assert notices.pump.run_pass().notified == []
    assert _decision(notices, carried.id) == {"outcome": "settled"}


@pytest.mark.parametrize("ends", ["send_failed", "turn_error", "killed_again", "cancelled"])
def test_a_retry_that_ends_badly_tells_each_sender_about_their_own_message(notices, ends):
    head, carried, child = _carried_batch(notices)
    assert notices.pump.run_pass().notified == []
    if ends == "send_failed":
        assert fail_queued(notices.deliveries, child.id, "second failure")
    elif ends == "cancelled":
        assert notices.deliveries.cancel(child.id).status == "CANCELLED"
    else:
        claim = _claim(notices, child)
        if ends == "turn_error":
            _delivered(notices, claim)
            _end(notices, claim.turn_id)
        else:
            assert _restart(notices, claim) is None  # one restart retry, no chain

    sent = {notice.target_bot_id: _row(notices, notice.id)["metadata_json"]
            for notice in notices.pump.run_pass().notified}
    own = sent.pop(carried.sender_bot_id)
    assert (own["failed_delivery_id"], own["failed_turn_id"]) == (carried.id, child.turn_id)
    if ends == "cancelled":  # its own sender gets the cancel notice
        assert own["delivery_status"] == "CANCELLED" and sent == {}
    else:
        assert sent[head.sender_bot_id]["original_delivery_id"] == head.id and len(sent) == 1
    assert notices.pump.run_pass().notified == []


def test_a_retry_carried_by_a_second_restart_still_decides_the_first_messages(notices):
    _, carried, first = _carried_batch(notices)
    ahead, _ = _send(notices)
    with notices.store.engine.begin() as conn:  # another message heads the retry's turn
        conn.execute(text("""
            UPDATE inter_bot_deliveries SET ordinal=(SELECT min(ordinal)-1 FROM inter_bot_deliveries)
            WHERE id=:id
        """), {"id": ahead.id})
    second = _restart(notices, _claim(notices, ahead))
    assert second.metadata["batch_carried_ids"] == [first.id, carried.id]
    assert _row(notices, carried.id)["metadata_json"]["batch_carried_by"] == second.id
    assert notices.pump.run_pass().notified == []

    assert fail_queued(notices.deliveries, second.id, "third failure")
    named = {_row(notices, notice.id)["metadata_json"]["failed_delivery_id"]
             for notice in notices.pump.run_pass().notified}
    assert named == {carried.id, first.id, second.id}


@pytest.mark.parametrize("again", [None, "restart", "manual"])
def test_a_retry_inherits_the_origin_of_every_message_it_carries(notices, again):
    """TASK-4710: a retried batch only inherited its first message's sender."""
    from types import SimpleNamespace

    from llm_bawt.content_provenance import ContentTurn
    from llm_bawt.delivery.retry import retry_failed_delivery
    from llm_bawt.service.content_lineage import delivery_sources

    head, carried, retry = _carried_batch(notices)
    senders = {head.sender_bot_id, carried.sender_bot_id}
    if again == "manual":
        assert fail_queued(notices.deliveries, retry.id, "second failure")
        retry, _ = retry_failed_delivery(notices.deliveries, retry.id)
    elif again == "restart":  # a second restart kills the turn the retry was batched into
        ahead, _ = _send(notices, caller=_origin(notices, notices.bot()))
        _sql(notices, "UPDATE inter_bot_deliveries SET ordinal=(SELECT min(ordinal)-1"
                      " FROM inter_bot_deliveries) WHERE id=:id", id=ahead.id)
        retry = _restart(notices, _claim(notices, ahead))
        senders.add(ahead.sender_bot_id)
    claim = _claim(notices, retry)
    sources = delivery_sources(
        SimpleNamespace(dispatcher=SimpleNamespace(store=notices.deliveries)), claim.id,
        ContentTurn(notices.target, "initiating-owner", claim.turn_id, claim.user_message_id))
    assert {source.bot_id for source in sources} == senders
    assert carried.sender_turn_id in {source.turn_id for source in sources}


def test_a_sender_cannot_mark_its_own_message_as_carried(notices):
    other, _ = _send(notices)
    source, _ = _send(notices, metadata={"batch_carried_by": other.id})
    assert fail_queued(notices.deliveries, source.id, "failure")
    assert len(notices.pump.run_pass().notified) == 1


def _sql(ctx, statement, **params):
    with ctx.store.engine.begin() as conn:
        return conn.execute(text(statement), params)


def _quiesced_batch(notices, *, started=True, held=True):
    """Two senders' messages ride one turn, which an ops job's quiesce ends: (head, rider, job id)."""
    from llm_bawt.delivery.retry import fail_claim_with_restart_retry
    from llm_bawt.delivery.turn_gates import GateScope
    from llm_bawt.runtime_settings import RuntimeSettingsStore

    RuntimeSettingsStore(notices.store.config).set_value("bot", notices.target, "inbox_batch", True)
    head, _ = _send(notices)
    rider, _ = _send(notices, caller=_origin(notices, notices.bot()))
    claim = _claim(notices, head)
    assert notices.deliveries.mark_transport_accepted(claim.id, claim.claim_token)
    _sql(notices, "UPDATE turn_logs SET status='streaming' WHERE id=:t", t=claim.turn_id)
    if started:
        _started(notices, head.id)
    job = notices.owner()
    _sql(notices, """
        INSERT INTO ops_jobs (id, operation_slug, operation_version, operation_script_hash, args_json,
            display_args_json, state, submitted_at, dispatched_at, idempotency_key, retry_count)
        VALUES (:j, 'demo.restart', 1, 'h', '{}', '{}', 'running', now(), now(), :j, 0)""", j=job)
    _activate(notices.store, _spec(job, GateScope.for_bots(notices.target)))
    assert _sql(notices, """
        UPDATE gate_members SET disposition='running', control_state=:state WHERE turn_id=:t
    """, t=claim.turn_id, state="cancelled" if held else "not_needed").rowcount == 1
    _end(notices, claim.turn_id, status="aborted", error="")
    _sql(notices, "UPDATE turn_logs SET request_json=:audit WHERE id=:t", t=claim.turn_id,
         audit=json.dumps({"abort_request": {"source": "quiesce_abort", "outcome": "cancelled"}}))
    failed, child = fail_claim_with_restart_retry(
        notices.deliveries, claim, claim.claim_token, "target turn ended unsuccessfully")
    assert (failed.status, child, _row(notices, rider.id)["status"]) == ("FAILED", None, "FAILED")
    return head, rider, job


def _started(notices, delivery_id):
    _sql(notices, "INSERT INTO delivery_events (delivery_id, attempt_no, kind) VALUES (:d, 1, 'STARTED')"
                  " ON CONFLICT DO NOTHING", d=delivery_id)


def _job_ends(notices, job, state="succeeded", *, ago="0 hours"):
    _sql(notices, "UPDATE ops_jobs SET state=:s, finished_at=now() - CAST(:ago AS interval) WHERE id=:j",
         s=state, j=job, ago=ago)


def _resume_mark(notices, job, *, delivery_id=None):
    bot, kind = (notices.target, "resume") if delivery_id else ("*", "done")
    _sql(notices, "INSERT INTO ops_resume_notices (job_id, bot_id, kind, delivery_id) VALUES (:j, :b, :k, :d)",
         j=job, b=bot, k=kind, d=delivery_id)


def _notified_of(notices):
    return {_row(notices, notice.id)["metadata_json"]["failed_delivery_id"]
            for notice in notices.pump.run_pass().notified}


@pytest.mark.parametrize("ends", ["read", "failed", "cancelled"])
def test_a_turn_a_quiesce_ended_is_decided_by_its_resume(notices, ends):
    """TASK-4706: every message in a turn a restart stopped told its sender it had failed."""
    head, rider, job = _quiesced_batch(notices)
    assert _notified_of(notices) == set()  # the job is still running
    _job_ends(notices, job)
    assert _notified_of(notices) == set()  # its resume isn't sent yet
    _sql(notices, "UPDATE system_gates SET released_at=now() WHERE owner_id=:j", j=job)
    note, _ = notices.deliveries.enqueue(
        sender_bot_id=SYSTEM_BOT_ID, target_bot_id=notices.target, message="resume",
        payload={"bot_id": notices.target, "user": "worker-owner", "stream": True,
                 "messages": [{"role": "user", "content": "resume"}]}, message_kind="OPS_RESUME")
    _resume_mark(notices, job, delivery_id=note.id)
    _resume_mark(notices, job)
    assert _notified_of(notices) == set()  # sent, not read
    assert _decision(notices, rider.id) is None

    if ends == "read":
        claim = _claim(notices, note)
        assert notices.deliveries.mark_transport_accepted(claim.id, claim.claim_token)
        assert _notified_of(notices) == set()  # accepted, but it can still die unread
        assert _decision(notices, rider.id) is None
        _started(notices, note.id)
        assert _notified_of(notices) == set()
        assert _decision(notices, head.id)["outcome"] == _decision(notices, rider.id)["outcome"] == "resumed"
    else:
        if ends == "failed":
            assert fail_queued(notices.deliveries, note.id, "model offline")
        else:
            assert notices.deliveries.cancel(note.id).status == "CANCELLED"
        assert _notified_of(notices) == {head.id, rider.id}
    assert _notified_of(notices) == set()


@pytest.mark.parametrize("state, ago, done, ack, told", [
    ("succeeded", "0 hours", True, "finished", False),  # it said nothing was left to resume
    ("succeeded", "0 hours", True, None, True),
    ("failed", "0 hours", True, None, True),      # the target may be down: nobody is resumed
    ("succeeded", "7 hours", False, None, True),  # too old for a resume to still come
])
def test_a_quiesced_turn_without_a_resume_note(notices, state, ago, done, ack, told):
    head, rider, job = _quiesced_batch(notices)
    _sql(notices, "UPDATE gate_members SET ack_status=:a WHERE bot_id=:b", a=ack, b=notices.target)
    _job_ends(notices, job, state, ago=ago)
    if done:
        _resume_mark(notices, job)
    assert _notified_of(notices) == ({head.id, rider.id} if told else set())


@pytest.mark.parametrize("read", [True, False])
def test_the_jobs_own_caller_is_resumed_by_its_receipt(notices, read):
    """The caller gets no resume note, and the job can be marked done before its receipt exists."""
    head, rider, job = _quiesced_batch(notices)
    _sql(notices, "UPDATE ops_jobs SET receipt_callback_json=:c WHERE id=:j", j=job,
         c=json.dumps({"bot_id": notices.target}))
    _job_ends(notices, job)
    _resume_mark(notices, job)
    assert _notified_of(notices) == set()  # no receipt yet
    _sql(notices, "UPDATE system_gates SET released_at=now() WHERE owner_id=:j", j=job)
    receipt, _ = notices.deliveries.enqueue(
        sender_bot_id=SYSTEM_BOT_ID, target_bot_id=notices.target, message="receipt",
        payload={"bot_id": notices.target, "user": "worker-owner", "stream": True,
                 "messages": [{"role": "user", "content": "receipt"}]}, message_kind="OPS_RECEIPT")
    _sql(notices, "UPDATE ops_jobs SET receipt_callback_delivery_id=:d WHERE id=:j", d=receipt.id, j=job)
    assert _notified_of(notices) == set()  # sent, not read
    assert _decision(notices, rider.id) is None
    if read:
        _started(notices, receipt.id)
        assert _notified_of(notices) == set()
        assert _decision(notices, rider.id)["outcome"] == "resumed"
    else:
        assert fail_queued(notices.deliveries, receipt.id, "model offline")
        assert _notified_of(notices) == {head.id, rider.id}


@pytest.mark.parametrize("state, turn, told", [
    ("delivered", True, False),
    ("delivered", False, True),  # a steer nobody saw land
    ("failed", True, True),
])
def test_an_approved_jobs_caller_is_resumed_by_its_approval_result(notices, state, turn, told):
    head, rider, job = _quiesced_batch(notices)
    request = f"approval-{job}"
    _sql(notices, """
        INSERT INTO tool_approval_requests (id, created_at, bot_id, user_id, turn_id, backend, tool_name,
            tool_arguments_json, subject, grant_key, severity, prompt, status, request_kind,
            continuation_capable, execution_state, execution_attempts, continuation_state,
            continuation_attempts, resolution_message, continuation_owner, continuation_id, grant_state,
            resolved_via)
        VALUES (:r, now(), :b, 'worker-owner', :t, 'demo', 'ops_run', '{}', 's', 'g', 'low', 'p', 'approved',
            'mcp', true, 'succeeded', 1, 'pending', 0, '', 'server', :r, 'pending', 'user')
    """, r=request, b=notices.target, t=head.turn_id)
    _sql(notices, "UPDATE ops_jobs SET approval_request_id=:r, caller_bot_id=:b WHERE id=:j",
         r=request, b=notices.target, j=job)
    _job_ends(notices, job)
    _resume_mark(notices, job)
    assert _notified_of(notices) == set()  # its result isn't delivered yet
    assert _decision(notices, rider.id) is None
    if turn:
        _sql(notices, """
            INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id, status,
                user_prompt, response_text)
            VALUES (:t, now(), now(), '/test', true, :b, 'worker-owner', 'completed', 'result', '')
        """, t=f"turn-{request}", b=notices.target)
    _sql(notices, "UPDATE tool_approval_requests SET continuation_state=:s WHERE id=:r", s=state, r=request)
    assert _notified_of(notices) == ({head.id, rider.id} if told else set())


@pytest.mark.parametrize("case", [{"started": False}, {"held": False}])
def test_a_quiesce_excuses_only_a_turn_it_stopped_and_the_bot_had_read(notices, case):
    head, rider, job = _quiesced_batch(notices, **case)
    _job_ends(notices, job)
    _resume_mark(notices, job)
    sent = notices.pump.run_pass().notified
    named = {_row(notices, n.id)["metadata_json"]["failed_delivery_id"]: _row(notices, n.id)["metadata_json"]
             for n in sent}
    assert set(named) == {head.id, rider.id}
    assert named[rider.id]["failed_turn_id"] == head.turn_id  # the turn it rode, not its own unused one


@pytest.mark.parametrize("deferred", [False, True])
def test_undecided_restart_retry_holds_the_notice_until_it_is_decided_or_errors(notices, deferred):
    from llm_bawt.delivery.recovery import RESTART_RETRY_PENDING
    from llm_bawt.delivery.retry import _defer_restart_retry

    source = _killed_by_restart(notices)
    with notices.store.engine.begin() as conn:
        conn.execute(text("""
            UPDATE inter_bot_deliveries
            SET metadata_json=metadata_json || jsonb_build_object(CAST(:key AS text), true) WHERE id=:id
        """), {"key": RESTART_RETRY_PENDING, "id": source.id})
    if deferred:
        _defer_restart_retry(notices.deliveries, source.id)

    assert len(notices.pump.run_pass().notified) == int(deferred)
    assert (DECISION in _row(notices, source.id)["metadata_json"]) is deferred


def test_failure_notice_is_queued_under_a_deny_gate_and_claims_only_after_release(notices):
    from llm_bawt.delivery.turn_gates import GateScope, release_gates
    from tests.support.gates import _activate, _spec

    source, _ = _send(notices)
    assert fail_queued(notices.deliveries, source.id, "failure")
    owner = notices.owner()
    _activate(notices.store, _spec(owner, GateScope.for_bots(notices.sender), mode="deny"))

    [notice] = notices.pump.run_pass().notified

    assert notice.status == "QUEUED"
    assert notices.deliveries.claim_next(notices.sender, claim_owner="worker", steer_capable=False) is None
    assert notices.deliveries.get(notice.id).attempt_count == 0
    with notices.store.engine.begin() as conn:
        release_gates(conn, owner_id=owner)
    claimed = _claim(notices, notice)
    assert claimed.status == "DISPATCHING" and claimed.attempt_count == 1
    assert len(_notices_for(notices, source.id)) == 1


def _decision(ctx, delivery_id):
    return _row(ctx, delivery_id)["metadata_json"].get(DECISION)


def _set(ctx, delivery_id, assignments):
    with ctx.store.engine.begin() as conn:
        conn.execute(text(f"UPDATE inter_bot_deliveries SET {assignments} WHERE id=:id"), {"id": delivery_id})


def test_settled_deliveries_leave_the_undecided_set_only_once_final(notices):
    """TASK-2886: the pass stamps final non-failures so its index stays small."""
    cancelled, _ = _send(notices)
    assert notices.deliveries.cancel(cancelled.id).status == "CANCELLED"
    source, _ = _send(notices)
    claim = _claim(notices, source, steer=True)
    _delivered(notices, claim)
    with notices.store.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET status='streaming' WHERE id=:id"), {"id": claim.turn_id})
    steer, _ = _send(notices, caller=_origin(notices, notices.bot()))
    accepted = _claim(notices, steer, steer=True)
    assert accepted.delivery_mode == "steer"
    _delivered(notices, accepted)
    _end(notices, claim.turn_id, status="completed", error="")
    reset, _ = _send(notices)
    reset_claim = _claim(notices, reset)
    _delivered(notices, reset_claim)
    _end(notices, reset_claim.turn_id, status="completed", error="")
    _set(notices, reset.id, "session_policy='reset_retain_history'")

    assert notices.pump.run_pass().notified == []

    assert _decision(notices, cancelled.id) == {"outcome": "settled"}
    assert _decision(notices, source.id) == {"outcome": "settled"}
    # A steer may still be reopened by a late not-run proof; a reset may still
    # fail for a missing receipt. Neither is final yet.
    assert _decision(notices, steer.id) is None
    assert _decision(notices, reset.id) is None
    _set(notices, steer.id, "updated_at=now() - interval '2 days'")
    _set(notices, reset.id, "metadata_json=metadata_json || '{\"new_session_receipt\": {}}'::jsonb")

    assert notices.pump.run_pass().notified == []

    assert _decision(notices, steer.id) == {"outcome": "settled"}
    assert _decision(notices, reset.id) == {"outcome": "settled"}


@pytest.mark.parametrize("side", ["sender", "target"])
def test_private_bots_settled_rows_are_never_stamped(notices, side):
    source, _ = _send(notices)
    claim = _claim(notices, source)
    _delivered(notices, claim)
    _end(notices, claim.turn_id, status="completed", error="")
    with notices.store.engine.begin() as conn:
        make_private(conn, getattr(notices, side), PRIVATE_MODES[0])

    assert notices.pump.run_pass().notified == []

    assert _decision(notices, source.id) is None


def test_sweep_indexes_exist(notices):
    with notices.store.engine.connect() as conn:
        names = set(conn.execute(text(
            "SELECT indexname FROM pg_indexes WHERE tablename='inter_bot_deliveries'")).scalars())
    assert {"ix_inter_bot_delivery_failure_pending", "ix_inter_bot_delivery_reset_receipt_pending",
            "ix_inter_bot_delivery_status_updated", "ix_inter_bot_delivery_sender_created"} <= names
