from __future__ import annotations

import asyncio
import json

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import create_engine

from agent_bridge.mcp_call_context import canonical_invocation_hash
from llm_bawt.approvals.models import CONT_DELIVERED, CONT_PENDING, REQ_APPROVED
from llm_bawt.service.approval_continuations import (
    MCP_RESULT_ENVELOPE_PREFIX,
    _terminal_ops_result,
    dispatch_due_continuations_once,
    dispatch_mcp_result_continuation,
)
from tests.approval_tables import create_approval_tables, unprepared_approval_store
from tests.turn_fakes import finished_turn
from tests.store_tables import create_store_tables
from tests.service_stub import ServiceStub


async def dispatch_pass(service, store):
    """One outbox pass, returning once the deliveries it started have ended."""
    async with asyncio.TaskGroup() as deliveries:
        return await dispatch_due_continuations_once(service, store, deliveries=deliveries, admitting={})


def _store():
    store = unprepared_approval_store()
    store.engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    create_approval_tables(store.engine)
    FakeTurnStore.default_engine = store.engine
    return store


def _ready_row(store, *, tool_name="ops_run", result=None):
    args = {"operation": "llm-bawt.restart-app", "args": {}}
    caller_context = {
        "session_id": "session-1", "turn_id": "turn-1",
        "trigger_message_id": "message-1", "bot_id": "snark",
        "user_id": "operator", "issued_at": 1,
        "agent_request_id": "agent-request-1", "session_key": "snark:operator",
        "backend": "claude-code", "tool_use_id": "toolu-1",
    }
    row = store.mcp.record_mcp_request(
        request_id="req-mcp-1",
        tool_use_id="toolu-1",
        mcp_server="bawthub",
        bot_id="snark",
        user_id="operator",
        turn_id="turn-1",
        trigger_message_id="message-1",
        session_key="snark:operator",
        backend="claude-code",
        tool_name=tool_name,
        tool_arguments=args,
        subject="operation=llm-bawt.restart-app args={}",
        grant_key="grant",
        policy_id="policy",
        severity="medium",
        prompt="Approve?",
        invocation_hash=canonical_invocation_hash("ops_run", args),
        continuation_capable=True,
        caller_context_json=json.dumps(caller_context),
    )
    store.requests.resolve_request(row.id, status=REQ_APPROVED)
    store.mcp.claim_mcp_execution(row.id)
    store.mcp.complete_mcp_execution(
        row.id,
        result_json=json.dumps(result or {"job_id": "job-1", "state": "queued"}),
        is_error=False,
    )
    store.mcp.enqueue_continuation(row.id)
    return store.mcp.claim_continuation(row.id)


class FakeService(ServiceStub):
    def __init__(self, error=None):
        from llm_bawt.content_provenance import ContentProvenanceStore

        self.requests = []
        self.error = error
        self.config = None
        self._turn_log_store = FakeTurnStore()
        self._content_provenance_store = (
            ContentProvenanceStore(create_store_tables(FakeTurnStore.default_engine))
            if FakeTurnStore.default_engine is not None else None
        )

    def get_memory_client(self, bot_id, user_id):
        from types import SimpleNamespace
        return SimpleNamespace(get_session=lambda session_id: {
            "id": session_id, "bot_id": bot_id, "user_id": user_id,
            "status": "active", "session_metadata": {},
        })

    async def start_turn(self, request):
        self.requests.append(request)
        if self.error:
            raise self.error
        self._turn_log_store.finish()
        return finished_turn()


class FakeTurnStore:
    """Turn store double for the shared admission authority (TASK-1082).

    Honors the same fences as ``turn_admission``: claim fences run against the
    approval store's real (SQLite) engine, so a superseded claim is refused
    here exactly as in the database. ``reservations``/``released`` record only
    effects the real store would have applied. Without ``engine=``, fences run
    on ``default_engine`` (the approval store most recently built by the test).
    """

    default_engine = None

    def __init__(self, turn=None, busy=None, *, engine=None):
        self.turn = turn
        self.busy = busy
        self.engine = engine
        self.reservations = []
        self.released = []
        self.owners = {}

    def get_turn(self, turn_id):
        return self.turn() if callable(self.turn) else self.turn

    def finish(self, status="ok", error_text=None):
        """What the real stream's save_turn does on completion."""
        from types import SimpleNamespace

        self.turn = SimpleNamespace(ended_at=1, status=status, error_text=error_text)

    def _holds(self, fence):
        if fence is None:
            return True
        engine = self.engine or self.default_engine
        assert engine is not None, "wire engine= to evaluate claim fences"
        with engine.connect() as conn:
            return fence(conn)

    def reserve_idle_turn(self, *, fence=None, **kwargs):
        from llm_bawt.delivery.turn_admission import AdmissionFenceLost, TargetBusy

        if not self._holds(fence):
            raise AdmissionFenceLost(f"claim for turn '{kwargs['turn_id']}' is no longer held")
        if self.busy:
            raise TargetBusy(self.busy)
        self.reservations.append(kwargs)
        self.owners[kwargs["turn_id"]] = kwargs["owner"]
        return True

    def release_reservation(self, turn_id, *, owner, fence=None):
        if self.owners.get(turn_id) != owner or not self._holds(fence):
            return False
        del self.owners[turn_id]
        self.released.append(turn_id)
        return True


class FakeOps:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def get_job_status(self, job_id, **kwargs):
        self.calls.append((job_id, kwargs))
        return self.result


class OpsServiceHost(FakeService):
    def __init__(self, result):
        super().__init__()
        self._ops_service = FakeOps(result)


def test_outbox_does_not_claim_ops_continuation_before_job_is_terminal(monkeypatch):
    store = _store()
    row = _ready_row(store, result={"job_id": "job-1", "state": "accepted"})
    # Put the fixture back into a due, unclaimed outbox state.
    store.mcp.mark_continuation_failed(
        row.id, error="fixture reset", backoff_seconds=0,
        claim_token=row.continuation_claim_token,
    )
    service = OpsServiceHost({"job_id": "job-1", "state": "running", "terminal": False})
    monkeypatch.setattr(
        "llm_bawt.service.approval_continuations.recover_approval_requests",
        lambda _store: asyncio.sleep(0),
    )

    asyncio.run(dispatch_pass(service, store))

    current = store.requests.get_request(row.id)
    assert current.continuation_state == CONT_PENDING
    assert service.requests == []


def test_outbox_dispatches_ops_continuation_once_after_terminal_receipt(monkeypatch):
    store = _store()
    row = _ready_row(store, result={"job_id": "job-1", "state": "accepted"})
    store.mcp.mark_continuation_failed(
        row.id, error="fixture reset", backoff_seconds=0,
        claim_token=row.continuation_claim_token,
    )
    terminal = {
        "job_id": "job-1",
        "operation": "llm-bawt.restart-app",
        "state": "succeeded",
        "terminal": True,
        "exit_code": 0,
    }
    service = OpsServiceHost(terminal)
    monkeypatch.setattr(
        "llm_bawt.service.approval_continuations.recover_approval_requests",
        lambda _store: asyncio.sleep(0),
    )

    asyncio.run(dispatch_pass(service, store))
    asyncio.run(dispatch_pass(service, store))

    current = store.requests.get_request(row.id)
    assert current.continuation_state == CONT_DELIVERED
    assert len(service.requests) == 1
    assert service.requests[0].continuation_payload.result == {
        "job_id": "job-1", "operation": "llm-bawt.restart-app", "state": "succeeded"}


def test_ops_continuation_waits_for_terminal_job_receipt():
    store = _store()
    row = _ready_row(store, result={"job_id": "job-1", "state": "accepted"})
    service = OpsServiceHost({"job_id": "job-1", "state": "running", "terminal": False})

    assert _terminal_ops_result(service, row) is None
    # S1 (TASK-1220): the app reads the ops-owned receipt; the reconciler, not
    # the continuation outbox, reconciles active jobs.
    assert service._ops_service.calls == [(
        "job-1",
        {"output_tail_bytes": 4096, "reconcile_if_active": False},
    )]


def test_blocked_ops_warning_is_deduped_without_consuming_terminal_receipt(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    store = _store()
    row = _ready_row(store, result={"job_id": "job-1", "state": "queued"})
    store.mcp.mark_continuation_failed(row.id, error="fixture reset", backoff_seconds=0,
                                   claim_token=row.continuation_claim_token)
    blocked = {"job_id": "job-1", "operation": "app.restart", "state": "queued",
               "terminal": False, "error_text": "receipt volume missing"}
    service = OpsServiceHost(blocked)
    admitted = {}
    calls = []

    def enqueue(**kwargs):
        calls.append(kwargs)
        key = kwargs["idempotency_key"]
        duplicate = key in admitted
        if duplicate:
            assert admitted[key] == kwargs  # identity payload remains stable
        admitted[key] = kwargs
        return SimpleNamespace(id=key, target_bot_id=kwargs["target_bot_id"]), duplicate

    dispatcher = SimpleNamespace(store=SimpleNamespace(enqueue=enqueue, engine=None),
                                 announce_admitted=Mock(), wake=Mock())
    service.dispatcher = dispatcher
    monkeypatch.setattr("llm_bawt.service.approval_continuations.recover_approval_requests",
                        lambda _store: asyncio.sleep(0))
    asyncio.run(dispatch_pass(service, store))
    asyncio.run(dispatch_pass(service, store))
    assert len(calls) == 2 and len(admitted) == 1
    assert dispatcher.announce_admitted.call_count == 1
    assert store.requests.get_request(row.id).continuation_state == CONT_PENDING
    assert service.requests == []
    warning = calls[0]
    assert warning["target_bot_id"] == "snark"
    assert warning["payload"]["session_id"] is None  # not pinned to the origin thread
    assert warning["payload"]["prefer_steer"] is False
    assert "receipt volume missing" in warning["message"]
    assert "Don't submit another job" in warning["message"]

    # A different blocker is new evidence, not an endless repeat of one alert.
    blocked["error_text"] = "worker image missing"
    asyncio.run(dispatch_pass(service, store))
    assert len(admitted) == 2
    service._ops_service.result = {"job_id": "job-1", "state": "succeeded", "terminal": True}
    asyncio.run(dispatch_pass(service, store))
    asyncio.run(dispatch_pass(service, store))
    assert len(service.requests) == 1
    assert store.requests.get_request(row.id).continuation_state == CONT_DELIVERED


def test_blocked_ops_warning_failure_leaves_receipt_pending_for_retry(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    store = _store()
    row = _ready_row(store, result={"job_id": "job-1", "state": "queued"})
    store.mcp.mark_continuation_failed(row.id, error="fixture reset", backoff_seconds=0,
                                   claim_token=row.continuation_claim_token)
    service = OpsServiceHost({"job_id": "job-1", "state": "queued", "terminal": False,
                              "error_text": "missing mount"})
    enqueue = Mock(side_effect=RuntimeError("outbox temporarily unavailable"))
    service.dispatcher = SimpleNamespace(store=SimpleNamespace(enqueue=enqueue))
    monkeypatch.setattr("llm_bawt.service.approval_continuations.recover_approval_requests",
                        lambda _store: asyncio.sleep(0))
    asyncio.run(dispatch_pass(service, store))
    asyncio.run(dispatch_pass(service, store))
    assert enqueue.call_count == 2
    assert store.requests.get_request(row.id).continuation_state == CONT_PENDING
    assert service.requests == []


@pytest.mark.parametrize("state,error", [("queued", None), ("running", "transport ambiguous"),
                                          ("accepted", "transport ambiguous")])
def test_nonblocked_ops_never_enqueue_preflight_warning(state, error):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from llm_bawt.service.ops_blocked_notification import OpsBlockedNotifier

    enqueue = Mock()
    service = ServiceStub(dispatcher=SimpleNamespace(store=SimpleNamespace(enqueue=enqueue)))
    OpsBlockedNotifier(service).notify(SimpleNamespace(), {"state": state, "error_text": error})
    enqueue.assert_not_called()


def test_terminal_ops_receipt_replaces_initial_accepted_result():
    store = _store()
    row = _ready_row(store, result={"job_id": "job-1", "state": "accepted"})
    terminal = {
        "job_id": "job-1",
        "operation": "llm-bawt.restart-app",
        "state": "succeeded",
        "terminal": True,
        "exit_code": 0,
    }
    service = OpsServiceHost(terminal)

    final = _terminal_ops_result(service, row)
    assert final == terminal
    asyncio.run(
        dispatch_mcp_result_continuation(
            service, store, row, result_override=final,
        )
    )
    assert service.requests[0].continuation_payload.result == {
        "job_id": "job-1", "operation": "llm-bawt.restart-app", "state": "succeeded"}
    assert service.requests[0].continuation_payload.is_error is False
    assert '"state": "succeeded"' in service.requests[0].messages[0].content


def test_failed_terminal_ops_receipt_marks_continuation_result_error():
    store = _store()
    row = _ready_row(store, result={"job_id": "job-1", "state": "accepted"})
    failed = {
        "job_id": "job-1",
        "operation": "llm-bawt.restart-app",
        "state": "failed",
        "terminal": True,
        "error_text": "restart refused",
    }
    service = OpsServiceHost(failed)

    asyncio.run(
        dispatch_mcp_result_continuation(
            service, store, row, result_override=failed,
        )
    )
    assert service.requests[0].continuation_payload.is_error is True


def test_dispatch_delivers_actual_result_envelope_and_marks_done():
    store = _store()
    row = _ready_row(store)
    service = FakeService()

    asyncio.run(dispatch_mcp_result_continuation(service, store, row))

    request = service.requests[0]
    prompt = request.messages[0].content
    assert prompt.startswith(MCP_RESULT_ENVELOPE_PREFIX)
    assert '"job_id": "job-1"' in prompt
    assert "Do not retry or re-issue the tool" in prompt
    assert request.parent_turn_id == "turn-1"
    assert request.continuation_payload.approval_request_id == "req-mcp-1"
    assert request.continuation_payload.result == {"job_id": "job-1", "state": "queued"}
    persisted = store.requests.get_request(row.id)
    assert persisted.continuation_state == CONT_DELIVERED
    assert persisted.continuation_delivered_at is not None


def test_dispatch_requires_persisted_success_before_ack():
    from types import SimpleNamespace
    from llm_bawt.service.approval_continuations import _continuation_identity

    store = _store()
    row = _ready_row(store)
    identity = _continuation_identity(row)

    class PersistedService(FakeService):
        def __init__(self):
            super().__init__()
            self.turn = None
            self._turn_log_store = FakeTurnStore(lambda: self.turn, engine=store.engine)

        async def start_turn(self, request):
            assert request.user_message_id == identity["user_message_id"]
            assert request.assistant_message_id == identity["assistant_message_id"]
            assert len(request.user_message_id) == len(request.assistant_message_id) == 36
            self.turn = SimpleNamespace(ended_at=1, status="ok", error_text=None)
            return finished_turn()

    service = PersistedService()
    asyncio.run(dispatch_mcp_result_continuation(service, store, row))
    assert store.requests.get_request(row.id).continuation_state == CONT_DELIVERED


def _stream_service(error=None):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    service = FakeService(error)
    service._redis_subscriber = SimpleNamespace(shorten_run_streams=AsyncMock())
    return service, service._redis_subscriber.shorten_run_streams


def test_settled_continuation_shortens_its_run_stream():
    """TASK-3899: no delivery row exists for these, so nothing else would."""
    from llm_bawt.service.approval_continuations import _continuation_identity
    from llm_bawt.service.run_stream_retention import SETTLED_RUN_STREAM_TTL_S

    store = _store()
    row = _ready_row(store)
    service, shorten = _stream_service()
    asyncio.run(dispatch_mcp_result_continuation(service, store, row))
    assert store.requests.get_request(row.id).continuation_state == CONT_DELIVERED
    shorten.assert_awaited_once_with(
        [_continuation_identity(row)["inter_bot_bridge_request_id"]], SETTLED_RUN_STREAM_TTL_S)


def test_requeued_continuation_keeps_its_run_stream():
    from llm_bawt.approvals.models import CONT_FAILED

    store = _store()
    row = _ready_row(store)
    service, shorten = _stream_service(RuntimeError("bridge down"))
    with pytest.raises(RuntimeError, match="bridge down"):
        asyncio.run(dispatch_mcp_result_continuation(service, store, row))
    assert store.requests.get_request(row.id).continuation_state not in (CONT_DELIVERED, CONT_FAILED)
    shorten.assert_not_awaited()


@pytest.mark.parametrize("error", [None, RuntimeError("late failure")])
def test_lost_claim_leaves_the_replacements_run_stream(error):
    """The replacement claim runs under the same request id."""
    from sqlmodel import Session
    from llm_bawt.approvals.models import CONT_DISPATCHING, ToolApprovalRequest

    store = _store()
    row = _ready_row(store)
    service, shorten = _stream_service()
    finish = service._turn_log_store.finish

    async def stream(request):
        finish()
        with Session(store.engine) as session:
            saved = session.get(ToolApprovalRequest, row.id)
            saved.continuation_claim_token = "replacement"
            session.add(saved)
            session.commit()
        if error:
            raise error
        return finished_turn()

    service.start_turn = stream
    try:
        asyncio.run(dispatch_mcp_result_continuation(service, store, row))
    except RuntimeError as raised:
        assert raised is error
    saved = store.requests.get_request(row.id)
    assert (saved.continuation_state, saved.continuation_claim_token) == (CONT_DISPATCHING, "replacement")
    shorten.assert_not_awaited()


def test_existing_failed_turn_is_never_replayed():
    from types import SimpleNamespace

    store = _store()
    row = _ready_row(store)
    service = FakeService()
    service._turn_log_store = FakeTurnStore(SimpleNamespace(
        ended_at=1, status="error", error_text="prior persistence failure",
        terminal_protocol_state=None), engine=store.engine)
    with pytest.raises(RuntimeError, match="manual reconciliation"):
        asyncio.run(dispatch_mcp_result_continuation(service, store, row))
    assert not service.requests
    assert store.requests.get_request(row.id).continuation_state != CONT_DELIVERED


def test_dispatch_failure_reschedules_for_retry():
    store = _store()
    row = _ready_row(store)
    service = FakeService(RuntimeError("bridge offline"))

    with pytest.raises(RuntimeError, match="bridge offline"):
        asyncio.run(dispatch_mcp_result_continuation(service, store, row))

    persisted = store.requests.get_request(row.id)
    assert persisted.continuation_state == CONT_PENDING
    assert persisted.continuation_last_error == "bridge offline"
    assert persisted.continuation_next_attempt_at is not None


class ResetService(FakeService):
    def __init__(self, store):
        super().__init__()
        self._tool_approval_policy_store = store
        self.sessions = {
            "session-1": {"status": "archived", "session_metadata": {
                "reset_successor_id": "session-2", "agent_session_keys": {"claude_code": "old-huge-sdk"}}},
            "session-2": {"status": "active", "session_metadata": {
                "reset_predecessor_ids": ["session-1"], "agent_session_keys": {"claude_code": "fresh-sdk"}}},
        }

    def get_memory_client(self, bot_id, user_id):
        from types import SimpleNamespace
        assert (bot_id, user_id) == ("snark", "operator")
        return SimpleNamespace(get_session=lambda id: {
            "id": id, "bot_id": bot_id, "user_id": user_id, **self.sessions[id],
        })

    async def start_turn(self, request):
        from llm_bawt.service.approval_continuations import validate_approval_continuation_claim
        validate_approval_continuation_claim(self, request, request._internal_approval_claim)
        return await super().start_turn(request)


def test_pending_restart_result_follows_new_without_rebinding_original_authority():
    store = _store()
    row = _ready_row(store)
    original_context = row.caller_context_json
    service = ResetService(store)
    asyncio.run(dispatch_mcp_result_continuation(service, store, row))
    request = service.requests[0]
    assert request.session_id == "session-2"
    assert request.parent_turn_id == row.turn_id
    assert request.continuation_payload.original_tool_use_id == row.tool_use_id
    assert request.continuation_payload.result == {"job_id": "job-1", "state": "queued"}
    assert "/new" in request.messages[0].content
    from llm_bawt.mcp_result_envelope import is_mcp_result_envelope
    assert is_mcp_result_envelope(request.messages[0].content)
    assert "old-huge-sdk" not in request.model_dump_json()
    saved = store.requests.get_request(row.id)
    assert saved.caller_context_json == original_context
    assert saved.execution_attempts == 1
    assert saved.continuation_state == CONT_DELIVERED


def test_reset_again_between_dispatch_and_validation_rejects_stale_target():
    from llm_bawt.service.approval_continuations import validate_approval_continuation_claim
    store = _store()
    row = _ready_row(store)

    class RacingResetService(ResetService):
        async def start_turn(self, request):
            assert request.session_id == "session-2"
            self.sessions["session-2"]["session_metadata"]["reset_successor_id"] = "session-3"
            self.sessions["session-3"] = {"status": "active", "session_metadata": {"reset_predecessor_ids": ["session-2"]}}
            validate_approval_continuation_claim(self, request, request._internal_approval_claim)
            return finished_turn()

    with pytest.raises(ValueError, match="Invalid or stale"):
        asyncio.run(dispatch_mcp_result_continuation(RacingResetService(store), store, row))
    assert store.requests.get_request(row.id).continuation_state == CONT_PENDING


def test_already_started_continuation_is_not_replayed_in_another_session():
    from datetime import datetime, timezone
    from types import SimpleNamespace
    store = _store()
    row = _ready_row(store)
    service = ResetService(store)
    service._turn_log_store = FakeTurnStore(
        SimpleNamespace(ended_at=None, status="streaming", created_at=datetime.now(timezone.utc)),
        engine=store.engine)
    asyncio.run(dispatch_mcp_result_continuation(service, store, row))
    assert service.requests == []
    assert store.requests.get_request(row.id).continuation_state == CONT_PENDING


def test_restart_during_a_running_followup_waits_without_spending_attempts(monkeypatch):
    """TASK-3823: more passes than max_attempts, then one delivery when it ends."""
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from sqlmodel import Session
    from llm_bawt.approvals.models import ToolApprovalRequest
    from llm_bawt.service import approval_continuations

    steers = []
    monkeypatch.setattr(approval_continuations, "request_steer", lambda *a: steers.append(a))
    store = _store()
    row = _ready_row(store)
    attempts = row.continuation_attempts

    def reclaim():
        with Session(store.engine) as session:
            saved = session.get(ToolApprovalRequest, row.id)
            saved.continuation_next_attempt_at = datetime.now(timezone.utc) - timedelta(minutes=10)
            session.add(saved)
            session.commit()
        return store.mcp.claim_continuation(row.id)

    # The old process died holding the claim; its turn kept running, for hours
    # but within the limit restart recovery can still settle it in.
    started = datetime.now(timezone.utc) - timedelta(
        seconds=approval_continuations.STARTED_TURN_LIMIT_S - 600)
    service = FakeService()
    service._turn_log_store = FakeTurnStore(
        SimpleNamespace(ended_at=None, status="streaming", error_text=None, created_at=started),
        engine=store.engine)
    for _ in range(7):
        asyncio.run(dispatch_mcp_result_continuation(service, store, reclaim()))
        saved = store.requests.get_request(row.id)
        assert saved.continuation_state == CONT_PENDING
        assert saved.continuation_attempts == attempts
        assert saved.continuation_next_attempt_at is not None

    service._turn_log_store.finish()
    asyncio.run(dispatch_mcp_result_continuation(service, store, reclaim()))
    assert store.requests.get_request(row.id).continuation_state == CONT_DELIVERED
    assert service.requests == [] and steers == []
    assert service._turn_log_store.reservations == []


def test_followup_turn_open_past_the_recovery_limit_fails_once_and_is_not_resent(monkeypatch):
    """TASK-3823: nothing will ever end this turn's row, so waiting must stop."""
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from llm_bawt.approvals.models import CONT_FAILED
    from llm_bawt.service import approval_continuations

    steers = []
    monkeypatch.setattr(approval_continuations, "request_steer", lambda *a: steers.append(a))
    store = _store()
    row = _ready_row(store)
    started = datetime.now(timezone.utc) - timedelta(
        seconds=approval_continuations.STARTED_TURN_LIMIT_S + 60)
    service, shorten = _stream_service()
    service._turn_log_store = FakeTurnStore(
        SimpleNamespace(ended_at=None, status="streaming", error_text=None, created_at=started),
        engine=store.engine)
    asyncio.run(dispatch_mcp_result_continuation(service, store, row))

    saved = store.requests.get_request(row.id)
    assert saved.continuation_state == CONT_FAILED
    shorten.assert_awaited_once()
    assert "manual reconciliation required" in saved.continuation_last_error
    assert saved.continuation_next_attempt_at is None
    assert store.mcp.claim_continuation(row.id) is None
    assert row.id not in {r.id for r in store.mcp.find_pending_continuations(limit=20)}
    assert service.requests == [] and steers == []
    assert service._turn_log_store.reservations == []


def test_new_target_retry_retains_deterministic_identity_and_original_execution():
    from datetime import datetime, timedelta, timezone
    from sqlmodel import Session
    from llm_bawt.approvals.models import ToolApprovalRequest
    store = _store()
    row = _ready_row(store)
    service = ResetService(store)
    service.error = RuntimeError("offline before dispatch")
    with pytest.raises(RuntimeError, match="offline"):
        asyncio.run(dispatch_mcp_result_continuation(service, store, row))
    with Session(store.engine) as session:
        saved = session.get(ToolApprovalRequest, row.id)
        saved.continuation_next_attempt_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        session.add(saved)
        session.commit()
    retried = store.mcp.claim_continuation(row.id)
    service.error = None
    asyncio.run(dispatch_mcp_result_continuation(service, store, retried))
    first, second = service.requests
    assert first.session_id == second.session_id == "session-2"
    assert first.user_message_id == second.user_message_id
    assert first.inter_bot_turn_id == second.inter_bot_turn_id
    assert store.requests.get_request(row.id).execution_attempts == 1


def test_admission_failure_result_is_written_to_the_tool_card(monkeypatch):
    """TASK-1220: an approved ops_run's resolve left the card as a placeholder;
    the outbox writes the admission outcome before continuing."""
    from types import SimpleNamespace
    from llm_bawt.service import approval_continuations as module

    store = _store()
    failure = {"status": "failed", "error": "[admission_expired] approved but not admitted"}
    row = _ready_row(store, result=failure)
    store.mcp.mark_continuation_failed(row.id, error="fixture reset", backoff_seconds=0,
                                   claim_token=row.continuation_claim_token)
    written, continued = [], []

    class FakeToolCallStore:
        def __init__(self, engine):
            pass

        def resolve_approval_result(self, **kwargs):
            written.append(kwargs)

    async def continue_turn(service, store, claimed, *, result_override=None, on_admitted=None):
        continued.append((claimed.id, result_override))

    monkeypatch.setattr(module, "ToolCallStore", FakeToolCallStore)
    monkeypatch.setattr(module, "dispatch_mcp_result_continuation", continue_turn)
    monkeypatch.setattr(module, "recover_approval_requests", lambda _store: asyncio.sleep(0))
    service = FakeService()
    service._turn_log_store = SimpleNamespace(engine=object())
    service._ops_service = SimpleNamespace(get_job_status=lambda *a, **k: pytest.fail("no job to read"))

    asyncio.run(dispatch_pass(service, store))

    assert written == [{"tool_use_id": "toolu-1", "approval_request_id": row.id,
                        "approval_status": REQ_APPROVED, "result": failure, "is_error": True}]
    assert continued == [(row.id, None)]


# TASK-2108: the loop is woken by commits, so ready work must notify and due work must not wait the backstop.

def test_continuation_ready_commits_notify(monkeypatch):
    import llm_bawt.approvals.mcp_store as mcp_store
    import llm_bawt.approvals.request_store as request_store

    sent = []
    monkeypatch.setattr(mcp_store, "notify_in_transaction", lambda conn, payload="", **_: sent.append(payload))
    monkeypatch.setattr(request_store, "notify_in_transaction", lambda conn, payload="", **_: sent.append(payload))
    store = _store()
    _ready_row(store)  # complete_mcp_execution + enqueue_continuation
    assert sent.count("continuation") >= 2


def test_already_due_retry_schedules_an_immediate_pass_unless_parked():
    store = _store()
    row = _ready_row(store)
    store.mcp.mark_continuation_failed(row.id, error="target busy", backoff_seconds=0,
                                   claim_token=row.continuation_claim_token)
    assert store.mcp.seconds_until_next_continuation() == 0.0
    assert store.mcp.seconds_until_next_continuation(exclude_ids={row.id}) is None


def test_retry_due_later_is_scheduled_for_then():
    store = _store()
    row = _ready_row(store)
    store.mcp.mark_continuation_failed(row.id, error="target busy", backoff_seconds=30,
                                   claim_token=row.continuation_claim_token)
    due = store.mcp.seconds_until_next_continuation()
    assert due is not None and 25 < due <= 30


def test_pass_parks_continuations_waiting_on_an_active_ops_job(monkeypatch):
    store = _store()
    row = _ready_row(store, result={"job_id": "job-1", "state": "accepted"})
    store.mcp.mark_continuation_failed(row.id, error="fixture reset", backoff_seconds=0,
                                   claim_token=row.continuation_claim_token)
    service = OpsServiceHost({"job_id": "job-1", "state": "running", "terminal": False})
    monkeypatch.setattr("llm_bawt.service.approval_continuations.recover_approval_requests",
                        lambda _store: asyncio.sleep(0))
    parked = asyncio.run(dispatch_pass(service, store))
    assert set(parked) == {row.id}
    assert store.mcp.seconds_until_next_continuation(exclude_ids=parked) is None  # no spin


def test_retry_rescheduled_during_the_drain_is_not_held(monkeypatch):
    """Codex r3: a row inspected earlier gets a persisted 30s backoff, then a
    later callback runs past it; the matured retry must schedule a pass now."""
    import llm_bawt.approvals.mcp_store as mcp_store
    from datetime import timedelta

    store = _store()
    row = _ready_row(store)
    store.mcp.mark_continuation_failed(row.id, error="fixture reset", backoff_seconds=0,
                                   claim_token=row.continuation_claim_token)
    inspected = store.requests.get_request(row.id).continuation_next_attempt_at
    claimed = store.mcp.claim_continuation(row.id)
    store.mcp.mark_continuation_failed(row.id, error="target busy", backoff_seconds=30,
                                   claim_token=claimed.continuation_claim_token)
    held = {row.id: inspected}
    retry_at = store.requests.get_request(row.id).continuation_next_attempt_at
    assert retry_at > inspected  # the persisted backoff rewrote the stamp
    later = retry_at.replace(tzinfo=mcp_store._utcnow().tzinfo) + timedelta(seconds=10)
    monkeypatch.setattr(mcp_store, "_utcnow", lambda: later)  # a later callback ran past it
    assert store.mcp.seconds_until_next_continuation(exclude_ids=held) == 0.0
    assert [r.id for r in store.mcp.find_pending_continuations(limit=20, exclude_ids=held)] == [row.id]
    # Unchanged since inspection: still held, so it can't spin the drain.
    held = {row.id: store.requests.get_request(row.id).continuation_next_attempt_at}
    assert store.mcp.seconds_until_next_continuation(exclude_ids=held) is None


class KeyedTurnStore(FakeTurnStore):
    """Turns by id, so a resend under a new id is told apart from the failed one."""

    def __init__(self, engine):
        super().__init__(engine=engine)
        self.turns = {}

    def get_turn(self, turn_id):
        return self.turns.get(turn_id)


class SetupFailsService(FakeService):
    """The first ``failures`` turns end with ``turn``'s fields; later ones succeed."""

    def __init__(self, store, failures=1, **turn):
        super().__init__()
        self._turn_log_store = KeyedTurnStore(store.engine)
        self.failures, self.turn = failures, turn

    async def start_turn(self, request):
        from types import SimpleNamespace

        self.requests.append(request)
        failed = len(self.requests) <= self.failures
        self._turn_log_store.turns[request.inter_bot_turn_id] = SimpleNamespace(**{
            "ended_at": 1, "status": "error" if failed else "ok",
            "error_text": "Failed to connect to MCP server" if failed else None,
            "agent_request_id": None, "terminal_protocol_state": "published",
            "request_json": '{"in_process_run": {"state": "unstarted"}}',
            "response_text": "⚠️ **Turn failed** — Failed to connect to MCP server" if failed else "done",
            **(self.turn if failed else {}),
        })
        return finished_turn()


def _dispatch_until_settled(service, store, row, passes=8):
    from datetime import datetime, timedelta, timezone
    from sqlmodel import Session
    from llm_bawt.approvals.models import ToolApprovalRequest

    for _ in range(passes):
        try:
            asyncio.run(dispatch_mcp_result_continuation(service, store, row))
        except RuntimeError:
            pass
        with Session(store.engine) as session:
            saved = session.get(ToolApprovalRequest, row.id)
            if saved.continuation_state != CONT_PENDING:
                return saved
            saved.continuation_next_attempt_at = datetime.now(timezone.utc) - timedelta(seconds=1)
            session.add(saved)
            session.commit()
        row = store.mcp.claim_continuation(row.id)
    raise AssertionError("continuation never settled")


@pytest.mark.parametrize("failures", [1, 3])
def test_result_is_resent_once_when_its_turn_died_before_the_bridge(failures):
    """TASK-3826: each unsent turn gets a new identity; the result lands once."""
    from llm_bawt.task_turn_context import is_approval_continuation_turn_id

    store = _store()
    row = _ready_row(store)
    service = SetupFailsService(store, failures)
    saved = _dispatch_until_settled(service, store, row)

    assert saved.continuation_state == CONT_DELIVERED
    assert saved.execution_attempts == 1
    turn_ids = [r.inter_bot_turn_id for r in service.requests]
    assert len(turn_ids) == len(set(turn_ids)) == failures + 1
    assert all(is_approval_continuation_turn_id(turn_id) for turn_id in turn_ids)
    assert len({r.user_message_id for r in service.requests}) == failures + 1
    assert service.requests[-1].continuation_payload.result == {"job_id": "job-1", "state": "queued"}


def test_unsent_resends_stop_at_the_attempt_limit():
    from llm_bawt.approvals.models import CONT_FAILED

    store = _store()
    row = _ready_row(store)
    service = SetupFailsService(store, failures=99)
    assert _dispatch_until_settled(service, store, row).continuation_state == CONT_FAILED
    assert len(service.requests) == 5


@pytest.mark.parametrize("turn", [
    {"agent_request_id": "req-1"},
    {"agent_request_id": "req-1",
     "request_json": '{"bridge_command": {"request_id": "req-1", "state": "sending"}}'},
    {"terminal_protocol_state": None},
    {"status": "aborted"},
    {"request_json": '{"abort_request": {"source": "user"}}'},
    # Moved to an in-process model after approval: generation had started.
    {"request_json": '{"in_process_run": {"state": "started"}}'},
    # Admitted before the record existed: it may have generated in-process.
    {"request_json": "{}"},
])
def test_result_is_not_resent_when_its_turn_may_have_started(turn):
    from llm_bawt.approvals.models import CONT_FAILED

    store = _store()
    service = SetupFailsService(store, failures=99, **turn)
    saved = _dispatch_until_settled(service, store, _ready_row(store))
    assert saved.continuation_state == CONT_FAILED
    assert "manual reconciliation required" in saved.continuation_last_error
    assert len(service.requests) == 1


def test_harness_resend_keeps_the_request_id_its_grant_is_bound_to():
    from types import SimpleNamespace
    from llm_bawt.approvals.models import KIND_HARNESS
    from llm_bawt.approvals.request_store import _continuation_id
    from llm_bawt.service.approval_continuations import _continuation_identity

    first = _continuation_id("approval-1")
    before, after = (_continuation_identity(SimpleNamespace(
        id="approval-1", request_kind=KIND_HARNESS, continuation_id=cid))
        for cid in (first, _continuation_id(first)))
    assert before["inter_bot_bridge_request_id"] == after["inter_bot_bridge_request_id"]
    assert before["inter_bot_turn_id"] != after["inter_bot_turn_id"]
    assert before["user_message_id"] != after["user_message_id"]


@pytest.mark.parametrize("private", [True, False])
def test_a_busy_private_session_keeps_its_result_out_of_the_steer_queue(monkeypatch, private):
    """TASK-3968: a steer row would save the result; it waits for idle instead."""
    from llm_bawt.service import approval_continuations

    steers = []
    monkeypatch.setattr(approval_continuations, "request_steer", lambda *a: steers.append(a))
    monkeypatch.setattr(approval_continuations, "is_private_session", lambda _sid: private)
    store = _store()
    row = _ready_row(store)
    service = FakeService()
    service._turn_log_store = FakeTurnStore(busy="executing", engine=store.engine)
    asyncio.run(dispatch_mcp_result_continuation(service, store, row))
    assert store.requests.get_request(row.id).continuation_state == CONT_PENDING
    assert service.requests == [] and len(steers) == (0 if private else 1)


class Deliveries:
    """The inter-bot dispatcher as the approval notices use it."""

    def __init__(self, engine, error=None):
        self.engine, self.error, self.sent, self.announced = engine, error, [], []
        self.store = self

    def enqueue(self, **kwargs):
        from types import SimpleNamespace

        if self.error:
            raise self.error
        self.sent.append(kwargs)
        return SimpleNamespace(target_bot_id=kwargs["target_bot_id"]), False

    def announce_admitted(self, record):
        self.announced.append(record)


def _failed_after(turn, *, error=None, failures=99):
    store = _store()
    service = SetupFailsService(store, failures=failures, **turn)
    service.dispatcher = Deliveries(store.engine, error)
    row = _ready_row(store)
    return row, _dispatch_until_settled(service, store, row), service.dispatcher


def test_the_bot_is_told_once_when_its_result_could_not_be_delivered(monkeypatch):
    from llm_bawt.approvals.models import CONT_FAILED
    from llm_bawt.service import approval_continuations

    monkeypatch.setattr(approval_continuations, "steer_lane", lambda *a: "none")
    row, saved, deliveries = _failed_after({"agent_request_id": "req-1"})

    assert saved.continuation_state == CONT_FAILED
    [notice] = deliveries.sent
    assert len(deliveries.announced) == 1
    assert notice["target_bot_id"] == row.bot_id
    assert notice["idempotency_key"] == f"approval-result-failed:{row.id}"
    assert row.id in notice["message"] and row.tool_name in notice["message"]
    assert "job-1" not in notice["message"]  # the result is read, never resent


@pytest.mark.parametrize("case", ["delivered", "stopped", "private"])
def test_no_failure_notice_when_none_is_due(monkeypatch, case):
    from llm_bawt.service import approval_continuations

    monkeypatch.setattr(approval_continuations, "steer_lane", lambda *a: "none")
    monkeypatch.setattr(approval_continuations, "is_private_session", lambda _sid: case == "private")
    turn = {"agent_request_id": "req-1", **({"status": "aborted"} if case == "stopped" else {})}
    _row, _saved, deliveries = _failed_after(turn, failures=0 if case == "delivered" else 99)
    assert deliveries.sent == []


def test_a_failure_notice_that_cannot_be_queued_leaves_the_outcome_alone(monkeypatch):
    from llm_bawt.approvals.models import CONT_FAILED
    from llm_bawt.service import approval_continuations

    monkeypatch.setattr(approval_continuations, "steer_lane", lambda *a: "none")
    _row, saved, _deliveries = _failed_after({"agent_request_id": "req-1"}, error=RuntimeError("db down"))
    assert saved.continuation_state == CONT_FAILED
