"""System gates on a real database: hold, open, bind and end turns."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import text as sa_text
from agent_bridge.mcp_call_context import canonical_invocation_hash
from llm_bawt.approvals.models import REQ_APPROVED
from llm_bawt.service.schemas import ChatCompletionRequest
from llm_bawt.delivery.turn_admission import (
    activate_hold,
)
from llm_bawt.delivery.turn_gates import (
    GateActor,
    GateSpec,
    gate_blocks,
    gate_drain_status,
)
from tests.pg_isolation import isolated_pg_store
from tests.support.terminal_turns import current_lease, start_run


def _mcp_claim(store, request_id="req-mcp-1"):
    args = {"operation": "demo", "args": {}}
    context = {
        "session_id": "session-1", "turn_id": "turn-1",
        "trigger_message_id": "message-1", "bot_id": "snark", "user_id": "operator",
        "issued_at": 1, "agent_request_id": "agent-request-1",
        "session_key": "snark:operator", "backend": "claude-code", "tool_use_id": "toolu-1",
    }
    row = store.mcp.record_mcp_request(
        request_id=request_id, tool_use_id="toolu-1", mcp_server="bawthub",
        bot_id="snark", user_id="operator", turn_id="turn-1",
        trigger_message_id="message-1", session_key="snark:operator",
        backend="claude-code", tool_name="generic", tool_arguments=args,
        subject="subject", grant_key="g", policy_id=None, severity="high",
        prompt="Approve?", invocation_hash=canonical_invocation_hash("generic", args),
        continuation_capable=True, caller_context_json=json.dumps(context),
    )
    store.requests.resolve_request(row.id, status=REQ_APPROVED)
    claimed = store.mcp.claim_mcp_execution(row.id)
    store.mcp.complete_mcp_execution(
        row.id, result_json='{"answer": 42}', is_error=False,
        claim_token=claimed.execution_claim_token,
    )
    store.mcp.enqueue_continuation(row.id)
    return store.mcp.claim_continuation(row.id)


@pytest.fixture
def gated():
    """A TurnLogStore, one agent bot profile, and cleanup of every gate this test owns."""
    from llm_bawt.runtime_settings import BotProfileStore
    from llm_bawt.service.turn_logs import TurnLogStore

    store = isolated_pg_store(TurnLogStore)
    if store.engine is None:
        pytest.skip("PostgreSQL unavailable")
    profiles = BotProfileStore(store.config)
    assert profiles.engine is not None
    tag = uuid.uuid4().hex
    ctx = SimpleNamespace(store=store, tag=tag, bots=[], owners=[], senders=[])

    def bot(*, bot_type="agent", backend="claude-code"):
        slug = f"test-gate-{tag}-{len(ctx.bots)}"
        now = datetime.now(timezone.utc)
        with store.engine.begin() as conn:
            conn.execute(sa_text("""
                INSERT INTO bot_profiles (slug, name, description, system_prompt, requires_memory,
                    voice_optimized, uses_tools, uses_search, uses_home_assistant, bot_type,
                    harness, created_at, updated_at)
                VALUES (:slug, :slug, '', '', false, false, false, false, false, :type, :backend,
                    :now, :now)
            """), {"slug": slug, "type": bot_type, "backend": backend or "chat", "now": now})
        ctx.bots.append(slug)
        return slug

    def owner():
        owner_id = f"job-{tag}-{len(ctx.owners)}"
        ctx.owners.append(owner_id)
        return owner_id

    ctx.bot, ctx.owner = bot, owner
    yield ctx
    with store.engine.begin() as conn:
        for owner_id in ctx.owners:
            conn.execute(sa_text(
                "DELETE FROM gate_members WHERE gate_id IN (SELECT id FROM system_gates WHERE owner_id=:o)"
            ), {"o": owner_id})
            conn.execute(sa_text("DELETE FROM system_gates WHERE owner_id=:o"), {"o": owner_id})
        for sender in ctx.senders:
            conn.execute(sa_text("DELETE FROM inter_bot_deliveries WHERE sender_bot_id=:s"), {"s": sender})
        for slug in ctx.bots:
            conn.execute(sa_text("DELETE FROM turn_logs WHERE bot_id=:b"), {"b": slug})
            conn.execute(sa_text("DELETE FROM bot_profiles WHERE slug=:b"), {"b": slug})


def _spec(owner_id, scope, *, mode="hold", owner_kind="job", ttl=600, allow=frozenset()):
    return GateSpec(owner_kind=owner_kind, owner_id=owner_id, mode=mode, scope=scope,
                    ttl_seconds=ttl, reason="test gate", allow_actors=allow)


def _activate(store, spec):
    with store.engine.begin() as conn:
        return activate_hold(conn, spec)


def _blocks(store, bot, kind="save_turn", turn_id=None):
    from llm_bawt.utils.bot_lock import lock_target

    with store.engine.begin() as conn:
        lock_target(conn, bot)
        return gate_blocks(conn, bot, GateActor(kind, turn_id))


def _open(store, bot, status="streaming", *, request_id=None):
    turn_id = f"turn-{uuid.uuid4().hex}"
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status,
                                   user_prompt, response_text, ended_at, agent_request_id)
            VALUES (:id, now(), '/test', true, :bot, 'operator', :status, '', '', NULL, :req)
        """), {"id": turn_id, "bot": bot, "status": status, "req": request_id})
    if status in ("streaming", "cancelling"):
        start_run(store.engine, turn_id, status=status)
    return turn_id


def _save(store, bot, *, turn_id=None, admission=None, claim=None):
    payload = {"messages": []}
    if admission:
        payload["admission"] = admission
    turn_id = turn_id or f"turn-{uuid.uuid4().hex}"
    store.save_turn(
        turn_id=turn_id, request_id="r", path="/v1/chat/completions", stream=True, model="m",
        bot_id=bot, user_id="operator", status="streaming", latency_ms=None, user_prompt="hi",
        request_payload=payload, response_text="", tool_calls=None, admission_claim=claim, assistant_message_id=str(uuid.uuid4()),
    )
    return turn_id


def _exit(store, turn_id, *, ended=False, **record):
    """Stamp a turn's execution_exit (the writer's top-level ATTEMPT_KEY); optionally end the row."""
    with store.engine.begin() as conn:
        payload = json.loads(conn.execute(sa_text("SELECT request_json FROM turn_logs WHERE id=:id"),
                                          {"id": turn_id}).scalar_one() or "{}")
        if record:
            payload["execution_exit"] = {"backend": None, "boot_id": "boot-1", "source": "a",
                                         "at": "2026-10-22T15:00:00+00:00", **record}
        conn.execute(sa_text(
            "UPDATE turn_logs SET request_json=:json, ended_at=CASE WHEN :ended THEN now() END WHERE id=:id"
        ), {"json": json.dumps(payload), "ended": ended, "id": turn_id})


def _members(store, gate_id):
    with store.engine.connect() as conn:
        return {row["turn_id"]: dict(row) for row in conn.execute(sa_text(
            "SELECT * FROM gate_members WHERE gate_id=:g"
        ), {"g": gate_id}).mappings()}


def _claimed_delivery(ctx, bot, **enqueue):
    from llm_bawt.delivery.store import InterBotDeliveryStore

    deliveries = InterBotDeliveryStore(ctx.store.config)
    sender = f"test-gate-sender-{uuid.uuid4().hex}"
    ctx.senders.append(sender)
    record, _ = deliveries.enqueue(
        sender_bot_id=sender, target_bot_id=bot, message="callback",
        payload={"messages": [{"role": "user", "content": "callback"}],
                 "bot_id": bot, "user": "operator", "stream": True},
        **enqueue,
    )
    claimed = deliveries.claim_next(bot, claim_owner="worker", steer_capable=False)
    assert claimed and claimed.id == record.id and claimed.status == "DISPATCHING"
    return deliveries, claimed


def _delivery_claim(deliveries, claimed):
    from llm_bawt.service.inter_bot_claims import turn_admission_claim

    request = ChatCompletionRequest.model_validate({
        **deliveries.payload(claimed.id), "inter_bot_claim_token": claimed.claim_token,
    })
    service = SimpleNamespace(dispatcher=SimpleNamespace(store=deliveries))
    return turn_admission_claim(service, request)


def _approval_reservation(store, approvals, bot, request_id):
    """An approval continuation claimed and holding a reservation on ``bot``."""
    row = _mcp_claim(approvals, request_id=request_id)
    fence = approvals.mcp.continuation_claim_fence(row.id, row.continuation_claim_token)
    turn_id = f"turn-approval-{uuid.uuid4().hex}"
    store.reserve_idle_turn(turn_id=turn_id, bot_id=bot, user_id="operator", user_prompt="c",
                            request_json={"admission": "idle_only"},
                            trigger_message_id=str(uuid.uuid4()), assistant_message_id=str(uuid.uuid4()),
                            owner=row.continuation_claim_token, fence=fence)
    return row, turn_id


def _bind(store, turn_id, request_id):
    store.bind_agent_bridge(turn_id=turn_id, backend="claude-code", session_key="s", request_id=request_id,
                            follower_lease=current_lease(store.engine, turn_id))


def _delete_turns(store, *turn_ids):
    with store.engine.begin() as conn:
        conn.execute(sa_text("DELETE FROM turn_logs WHERE id = ANY(:ids)"), {"ids": list(turn_ids)})


def _drain(store, gate_id):
    with store.engine.connect() as conn:
        return {s.turn_id: (s.drained, s.reason) for s in gate_drain_status(conn, gate_id)}
