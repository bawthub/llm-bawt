"""TASK-861: SQLite concurrency, immutable snapshots, strict CRUD and APIs.

Run with LLM_BAWT_ENV_FILE=/dev/null and empty Postgres credentials; all stores
explicitly receive local SQLite engines and executors are fakes.
"""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import json
import threading
import time

import pytest
from sqlmodel import Session

from llm_bawt.ops.executor import DispatchResult, Executor, ExecutorError, ReconcileResult, ReleaseImagePulling
from llm_bawt.ops.service import OpsDispatchError, OpsService
from llm_bawt.ops.store import OpsStore
from llm_bawt.ops.validation import ArgValidationError, validate_args, validate_catalog
from tests.sqlite_support import fast_sqlite_engine
from tests.ops_tables import create_ops_tables
from llm_bawt.service.routes.service_auth import require_service_token


class FakeExecutor(Executor):
    def __init__(self):
        self.calls = []
        self.result = ReconcileResult(None)
    def kind(self):
        return "docker"
    def available(self):
        return True
    def dispatch(self, **kwargs):
        self.calls.append(kwargs)
        return DispatchResult("llm-bawt-ops-" + kwargs["job_id"], terminal_state="succeeded", exit_code=0)
    def reconcile(self, **kwargs):
        return self.result

    def target_compose_identity(self, spec, args):
        return ("test", "fake")  # not a GPU voice service (TASK-1171)


@pytest.fixture
def system(tmp_path):
    # The test exercises SQL-level locking/revisions, not disk fsync.
    engine = create_ops_tables(fast_sqlite_engine(tmp_path / "ops.sqlite", check_same_thread=False, timeout=10))
    store = OpsStore(None, engine=engine)
    executor = FakeExecutor()
    service = OpsService(store, executor=executor)
    op = store.create_operation({"slug": "test", "enabled": True,
        "command_script": '{"action":"restart","container_name_from_arg":"name"}',
        "args_schema_json": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        "args_defaults_json": {"name": "original"}}, actor="creator")
    return store, service, executor, op


def test_new_invocations_have_fresh_keys_and_explicit_replay_conflicts(system):
    store, service, executor, op = system
    a = service.dispatch_job(operation_slug=op.slug, args={})
    b = service.dispatch_job(operation_slug=op.slug, args={})
    assert a["id"] != b["id"]
    assert a["state"] == "accepted"  # Ignore executor's premature terminal hint.
    assert a["id"] == a["job_id"]
    replay = service.dispatch_job(operation_slug=op.slug, args={}, idempotency_key=a["idempotency_key"])
    assert replay["id"] == a["id"]
    with pytest.raises(OpsDispatchError, match="different invocation"):
        service.dispatch_job(operation_slug=op.slug, args={"name": "different"}, idempotency_key=a["idempotency_key"])
    assert len(executor.calls) == 2


def test_approval_refuses_changed_revision_and_existing_replay_remains_a_read(system):
    store, service, executor, op = system
    snapshot = service.prepare_invocation(op.slug, {})
    encoded = json.dumps(snapshot)
    result = service.dispatch_job(operation_slug=op.slug, args={}, approved_snapshot=snapshot)
    store.update_operation(op.slug, {"args_defaults_json": {"name": "edited"}, "timeout_seconds": 71,
                                   "command_script": '{"action":"stop","container_name_from_arg":"name"}'}, actor="editor")
    with pytest.raises(OpsDispatchError) as error:
        service.dispatch_job(operation_slug=op.slug, args={}, approved_snapshot=json.loads(encoded))
    assert error.value.code == "operation_changed"
    submitted = executor.calls[0]["snapshot"]
    assert submitted["resolved_args"] == {"name": "original"}
    assert submitted["execution"]["timeout_seconds"] == 300
    assert submitted["spec"]["action"] == "restart"
    assert result["operation_version"] == 1
    assert json.loads(store.get_job(result["id"]).invocation_snapshot_json) == snapshot
    assert len(executor.calls) == 1 and store.count_jobs() == 1
    store.update_operation(op.slug, {"enabled": False})
    with pytest.raises(OpsDispatchError, match="disabled"):
        service.dispatch_job(operation_slug=op.slug, args={}, approved_snapshot=snapshot)
    # Existing replay remains a read, even disabled and after edits.
    assert service.dispatch_job(operation_slug=op.slug, args={}, idempotency_key=result["idempotency_key"])["id"] == result["id"]


def test_snapshot_tampering_and_input_mismatch_rejected(system):
    _, service, executor, op = system
    snapshot = service.prepare_invocation(op.slug, {})
    snapshot["spec"]["action"] = "stop"
    with pytest.raises(OpsDispatchError, match="hash"):
        service.dispatch_job(operation_slug=op.slug, args={}, approved_snapshot=snapshot)
    snapshot = service.prepare_invocation(op.slug, {})
    with pytest.raises(OpsDispatchError, match="match requested"):
        service.dispatch_job(operation_slug=op.slug, args={"name": "other"}, approved_snapshot=snapshot)
    assert not executor.calls


def test_atomic_claim_and_queued_replay_dispatch_once(system, monkeypatch):
    store, service, executor, op = system
    original = store.claim_job
    monkeypatch.setattr(store, "claim_job", lambda *a, **kw: False)
    queued = service.dispatch_job(operation_slug=op.slug, args={}, idempotency_key="one")
    monkeypatch.setattr(store, "claim_job", original)
    assert queued["state"] == "queued"
    # Replay is read-only, including queued.
    assert service.dispatch_job(operation_slug=op.slug, args={}, idempotency_key="one")["state"] == "queued"
    assert not executor.calls
    barrier = threading.Barrier(2)
    def dispatch():
        barrier.wait()
        OpsService(store, executor=executor)._dispatch_queued(store.get_job(queued["id"]))
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda _: dispatch(), range(2)))
    assert len(executor.calls) == 1


def test_a_downloading_release_image_is_progress_not_a_blocked_job(system):
    """TASK-4168: health and the blocked notice both read ``error_text``."""
    store, service, executor, op = system
    answers = [ReleaseImagePulling("downloading the release image"), ExecutorError("registry away"),
               ReleaseImagePulling("downloading the release image"), None]

    def preflight(_snapshot):
        if (answer := answers.pop(0)) is not None:
            raise answer

    executor.preflight = preflight
    downloading = {"state": "waiting", "detail": "downloading the release image"}
    job = service.dispatch_job(operation_slug=op.slug, args={})
    shown = [(job["state"], job["error_text"], job.get("progress"))]
    for _ in range(3):
        service._dispatch_queued(store.get_job(job["id"]))
        row = store.get_job(job["id"]).to_api()
        shown.append((row["state"], row["error_text"], row.get("progress")))
    assert shown == [("queued", None, downloading), ("queued", "registry away", None),
                     ("queued", None, downloading), ("accepted", None, None)]


def test_concurrent_same_key_insert_has_single_job(system):
    store, _, executor, op = system
    barrier = threading.Barrier(2)
    def dispatch():
        barrier.wait()
        return OpsService(store, executor=executor).dispatch_job(operation_slug=op.slug, args={}, idempotency_key="same")
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: dispatch(), range(2)))
    assert results[0]["id"] == results[1]["id"]
    assert store.count_jobs() == 1
    assert len(executor.calls) == 1


def test_catalog_edit_fails_queued_job_without_substituting_new_settings(system):
    store, service, executor, op = system
    store.update_operation(op.slug, {"max_concurrent": 1})
    a = service.dispatch_job(operation_slug=op.slug, args={})
    b = service.dispatch_job(operation_slug=op.slug, args={})
    assert b["state"] == "queued"
    store.update_operation(op.slug, {"args_defaults_json": {"name": "new"}, "max_concurrent": 8})
    assert service.get_job_status(b["id"])["state"] == "failed"
    assert "operation_changed" in store.get_job(b["id"]).error_text
    store.mark_terminal(a["id"], state="succeeded", exit_code=0)
    service.get_job_status(b["id"])
    assert len(executor.calls) == 1
    assert json.loads(store.get_job(b["id"]).invocation_snapshot_json)["resolved_args"] == {"name": "original"}


def test_concurrent_terminal_and_running_cas_never_regresses(system):
    store, service, _, op = system
    job = service.dispatch_job(operation_slug=op.slug, args={})
    barrier = threading.Barrier(3)
    def transition(state):
        barrier.wait()
        if state == "running":
            store.mark_running(job["id"])
        else:
            store.mark_terminal(job["id"], state=state, exit_code=0 if state == "succeeded" else 1)
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(transition, ["succeeded", "failed", "running"]))
    final = store.get_job(job["id"])
    assert final.state in ("succeeded", "failed")
    assert final.exit_code == (0 if final.state == "succeeded" else 1)
    store.mark_accepted(job["id"])
    assert store.get_job(job["id"]).state == final.state


def test_reconcile_receipt_timestamps_and_output_retention(system):
    store, service, executor, op = system
    job = service.dispatch_job(operation_slug=op.slug, args={})
    executor.result = ReconcileResult("succeeded", 0, "abcdef", None,
                                    "2026-01-01T00:00:00Z", "2026-01-01T00:00:05Z")
    status = service.get_job_status(job["id"], output_tail_bytes=2)
    assert status["output_tail"] == "ef"
    assert store.get_job(job["id"]).output_tail == "abcdef"
    assert status["started_at"].startswith("2026-01-01T00:00:00")


def test_legacy_active_job_is_lost_without_replay(system):
    store, service, executor, op = system
    job = store.create_job(operation=op, args_json="{}", display_args_json="{}", idempotency_key="legacy")
    assert service.get_job_status(job.id)["state"] == "lost"
    assert not executor.calls


def test_revision_audit_full_history_and_pagination(system):
    store, service, _, op = system
    store.update_operation(op.slug, {"description": "new description"}, actor="editor")
    store.update_operation(op.slug, {"enabled": False}, actor="disabler")
    store.soft_delete_operation(op.slug, actor="deleter")
    rows, total = store.list_revisions(op.slug, limit=2, offset=1)
    assert total == 4
    assert [r.version for r in rows] == [3, 2]
    assert rows[0].to_api()["actor"] == "disabler"
    assert rows[1].to_api()["operation"]["description"] == "new description"
    assert store.count_operations() == 0
    assert store.count_operations(include_disabled=True, include_soft_deleted=True) == 1
    assert store.list_operations(include_disabled=True, include_soft_deleted=True, limit=1, offset=9) == []


@pytest.mark.parametrize("change", [{"args_schema_json": []}, {"args_defaults_json": []},
    {"args_schema_json": {"properties": {"x": {"type": "bad"}}}},
    {"args_defaults_json": {"unknown": 1}}, {"args_defaults_json": {"name": 1}},
    {"timeout_seconds": 0}, {"max_concurrent": 0}, {"start_delay_seconds": -1},
    {"command_script": "echo bad"}, {"target_host": "ssh-host"}])
def test_crud_invalid_update_is_atomic(system, change):
    store, _, _, op = system
    with pytest.raises(ValueError):
        store.update_operation(op.slug, change)
    assert store.get_operation(op.id).version == 1
    assert store.list_revisions(op.slug)[1] == 1


@pytest.mark.parametrize("schema", ["[]", "null", '"x"', '{"type":"invalid"}',
    '{"required":"x"}', '{"properties":[]}', '{"properties":{"x":null}}',
    '{"properties":{"x":{"type":"string","pattern":"["}}}',
    '{"properties":{"x":{"type":"array"}}}', '{"$ref":"remote"}'])
def test_malformed_schema_rejected(schema):
    with pytest.raises(ArgValidationError):
        validate_catalog(schema)


def test_empty_schema_is_closed_and_nested_array_values_checked():
    assert validate_args({}, "{}") == {}
    with pytest.raises(ArgValidationError, match="unknown"):
        validate_args({"unknown": 1}, "{}")
    schema = json.dumps({"properties": {"items": {"type": "array", "items": {
        "type": "object", "properties": {"count": {"type": "integer"}}, "required": ["count"]}}}})
    with pytest.raises(ArgValidationError, match="integer"):
        validate_args({"items": [{"count": True}]}, schema)


def test_mcp_dispatch_does_not_block_loop_and_uses_fresh_keys(system, monkeypatch):
    from llm_bawt.mcp_server import ops_tools
    store, service, executor, op = system
    op = store.update_operation(op.id, {"approval_required": False})
    monkeypatch.setattr(ops_tools, "_get_ops_service", lambda: service)
    original = executor.dispatch
    def slow(**kwargs):
        time.sleep(0.05)
        return original(**kwargs)
    executor.dispatch = slow
    async def exercise():
        ran = []
        async def ticker():
            await asyncio.sleep(0.01)
            ran.append(True)
        fn = getattr(ops_tools.ops_run, "fn", ops_tools.ops_run)
        task = asyncio.create_task(fn(operation=op.slug, args={}))
        await ticker()
        assert ran and not task.done()
        a = await task
        b = await fn(operation=op.slug, args={})
        assert a["id"] != b["id"]
    asyncio.run(exercise())


def test_opening_the_store_records_only_the_current_revision(tmp_path):
    from llm_bawt.ops.models import OpsOperation
    engine = create_ops_tables(fast_sqlite_engine(tmp_path / "legacy.sqlite"))
    with Session(engine) as session:
        session.add(OpsOperation(id="legacy-op", slug="legacy", version=7,
            command_script='{"action":"start","container_name":"test"}', updated_by="old-editor"))
        session.commit()
    store = OpsStore(None, engine=engine)
    rows, total = store.list_revisions("legacy")
    assert total == 1
    assert rows[0].version == 7
    assert rows[0].to_api()["operation"]["command_script"] == '{"action":"start","container_name":"test"}'
    OpsStore._schema_guard.reset_for_tests(engine)
    OpsStore(None, engine=engine)
    assert store.list_revisions("legacy")[1] == 1


def test_http_pagination_attribution_and_conflict(system, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from llm_bawt.service import approval_resolution
    from llm_bawt.service.routes import ops as routes
    store, service, _, op = system
    op = store.update_operation(op.id, {"approval_required": False})
    monkeypatch.setattr(routes, "_store", lambda: store)
    monkeypatch.setattr(routes, "_service", lambda: service)
    app = FastAPI()
    app.dependency_overrides[require_service_token] = lambda: None  # BawtHub's bearer (TASK-2370)
    app.include_router(routes.router)
    with TestClient(app) as client:
        result = client.post("/v1/ops/jobs", json={"operation": op.slug, "actor": "operator", "caller_user_id": "fixture-user", "idempotency_key": "http"})
        assert result.status_code == 202
        job = result.json()
        assert job["id"] == job["job_id"]
        assert job["caller"]["actor"] == "operator"
        assert job["caller"]["user_id"] == "fixture-user"
        response = client.get("/v1/ops/jobs?limit=1&offset=3").json()
        assert response == {"jobs": [], "total": 1, "limit": 1, "offset": 3}
        live = client.get("/v1/ops/jobs/live")
        assert live.status_code == 200
        assert [row["id"] for row in live.json()["jobs"]] == [job["id"]]
        response = client.get("/v1/ops/operations?limit=1&offset=3").json()
        assert response == {"operations": [], "total": 1, "limit": 1, "offset": 3}
        conflict = client.post("/v1/ops/jobs", json={"operation": op.slug, "args": {"name": "other"}, "idempotency_key": "http"})
        assert conflict.status_code == 409
        assert client.get(f"/v1/ops/operations/{op.slug}/revisions").json()["total"] == 2


def test_http_live_jobs_retains_short_outcome_beyond_idle_poll(system, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from llm_bawt.service import approval_resolution
    from llm_bawt.service.routes import ops as routes
    from llm_bawt.ops import JOB_FAILED, JOB_SUCCEEDED

    store, _, _, op = system
    monkeypatch.setattr(routes, "_store", lambda: store)
    active = store.create_job(operation=op, args_json="{}", display_args_json="{}", idempotency_key="active")
    recent = store.create_job(operation=op, args_json="{}", display_args_json="{}", idempotency_key="recent")
    expired = store.create_job(operation=op, args_json="{}", display_args_json="{}", idempotency_key="expired")
    now = datetime.now(timezone.utc)
    store.mark_terminal(recent.id, state=JOB_SUCCEEDED, finished_at=now - timedelta(seconds=35))
    store.mark_terminal(expired.id, state=JOB_FAILED, finished_at=now - timedelta(seconds=75))
    app = FastAPI()
    app.dependency_overrides[require_service_token] = lambda: None  # BawtHub's bearer (TASK-2370)
    app.include_router(routes.router)
    with TestClient(app) as client:
        response = client.get("/v1/ops/jobs/live")
    assert response.status_code == 200
    rows = {row["id"]: row for row in response.json()["jobs"]}
    assert set(rows) == {active.id, recent.id}
    assert rows[recent.id]["terminal"] is True
    assert all("output_tail" not in row for row in rows.values())


@pytest.fixture
def ops_gate(system, monkeypatch):
    """Real interception + SQLite approval ledger; returns (approvals, call).

    ``call(args, tool_use_id)`` issues one trusted ``ops_run`` transport call.
    """
    from cryptography.fernet import Fernet
    from agent_bridge.mcp_call_context import MCP_CALL_CONTEXT_KEY, mint_mcp_call_context
    from llm_bawt import task_turn_context as codec
    from tests.approval_tables import approval_store
    from llm_bawt.mcp_server import ops_tools, registry, server, task_association

    monkeypatch.setattr("llm_bawt.computer_access.tools_held", lambda: False)
    store, service, executor, op = system
    approvals = approval_store(store.engine)
    service.approval_store = approvals
    server.ensure_tools_registered()
    monkeypatch.setattr(ops_tools, "_get_ops_service", lambda: service)
    monkeypatch.setattr(registry.mcp, "_approval_store_provider", lambda: approvals)
    monkeypatch.setattr(registry.mcp, "_approval_publisher", lambda payload: None)
    # Use the production requester and catalog snapshot, not policy evaluation.
    monkeypatch.setattr(registry.mcp, "_operations_requester", None)
    from llm_bawt.ops import invocation_attestation
    monkeypatch.setattr(invocation_attestation, "control_token", lambda: "fixture-control")
    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(codec, "_get_fernet", lambda: fernet)
    import uuid

    def call(args, tool_use_id="toolu_ops"):
        capability = codec.mint_task_turn_context(session_id=str(uuid.uuid4()),
            turn_id="turn-" + uuid.uuid4().hex, trigger_message_id=str(uuid.uuid4()),
            bot_id="ops-test", user_id="unit-user")
        stamp = mint_mcp_call_context(capability=capability, tool_name="ops_run", tool_input=args,
            tool_use_id=tool_use_id, agent_request_id="req_ops", session_key="ops-test:unit-user",
            backend="claude-code")
        token = task_association.set_current_task_turn_capability(capability)
        try:
            return asyncio.run(registry.mcp.call_tool(
                "ops_run", {**args, MCP_CALL_CONTEXT_KEY: stamp})).structured_content
        finally:
            task_association.reset_current_task_turn_capability(token)

    return approvals, call


@pytest.fixture
def approved_ops(system, ops_gate):
    """Real interception, SQLite approval ledger, replay, and ops implementation."""
    store, service, executor, op = system
    approvals, call = ops_gate
    pending = call({"operation": op.slug, "args": {}})
    assert pending["status"] == "approval_required"
    assert not executor.calls and store.count_jobs() == 0
    row = approvals.requests.get_request(pending["approval_request_id"])
    assert json.loads(row.operations_snapshot_json)["resolved_args"] == {"name": "original"}
    return approvals, row


def _admit(approvals, service, **kwargs):
    """Run the reconciler's admission step (TASK-1220) once."""
    from llm_bawt.ops.approved_admission import ApprovedOpsAdmission

    return ApprovedOpsAdmission(approvals, service, **kwargs).admit_due()


def test_real_interception_approval_ops_execution_preserves_snapshot(system, approved_ops, monkeypatch):
    """TASK-1220: the app records the decision; the reconciler admits the job."""
    from llm_bawt.mcp_server.approval_interceptor import current_approved_caller_context
    from llm_bawt.approvals.models import EXEC_PENDING, EXEC_SUCCEEDED, CONT_PENDING

    store, service, executor, op = system
    approvals, row = approved_ops
    data = _approve_via_route(approvals, row.id, monkeypatch)
    assert data["ok"] is True and data["execution_state"] == EXEC_PENDING
    assert data["awaiting_admission"] is True and "result" not in data
    assert not executor.calls and store.count_jobs() == 0
    again = _approve_via_route(approvals, row.id, monkeypatch)
    assert again["already_resolved"] is True and again["awaiting_admission"] is True
    assert "result" not in again

    assert _admit(approvals, service) == 1
    assert _admit(approvals, service) == 0
    assert current_approved_caller_context() is None
    assert len(executor.calls) == 1
    snapshot = executor.calls[0]["snapshot"]
    assert snapshot == json.loads(row.operations_snapshot_json)
    assert snapshot["spec"]["action"] == "restart"
    assert executor.calls[0]["env_args"] == {"name": "original"}
    job = store.get_job_by_key(row.id)
    assert job.operation_version == 1 and job.caller_bot_id == "ops-test"
    assert job.approval_request_id == row.id and job.caller_user_id == "unit-user"
    final = approvals.requests.get_request(row.id)
    assert final.continuation_state == CONT_PENDING
    assert final.execution_state == EXEC_SUCCEEDED and not final.result_is_error
    assert json.loads(final.result_json)["state"] == "accepted"
    stored = _approve_via_route(approvals, row.id, monkeypatch)
    assert stored["ok"] is True and stored["result"]["job_id"] == job.id
    assert "awaiting_admission" not in stored
    executor.result = ReconcileResult("succeeded", 0)
    assert service.get_job_status(job.id)["terminal"] is True


@pytest.mark.parametrize("edit", [
    {"timeout_seconds": 71},
    {"start_delay_seconds": 9},
    {"max_output_bytes": 2048},
    {"args_defaults_json": {"name": "edited"}},
    {"quiesce_enabled": True},
    {"description": "metadata edit also needs a new approval"},
])
def test_edit_supersedes_pending_card_and_enqueues_typed_refusal(system, approved_ops, monkeypatch, edit):
    store, service, executor, op = system
    approvals, row = approved_ops
    store.update_operation(op.slug, edit)
    final = approvals.requests.get_request(row.id)
    assert final.status == "superseded" and final.execution_state == "failed"
    assert final.continuation_state == "pending"
    assert "[operation_changed]" in final.execution_error
    data = _approve_via_route(approvals, row.id, monkeypatch)
    assert not data["ok"] and data["status"] == "superseded"
    assert "[operation_changed]" in data["result"]["error"]
    assert _admit(approvals, service) == 0
    assert not executor.calls and store.count_jobs() == 0


def test_edit_after_decision_is_refused_during_durable_admission(system, approved_ops, monkeypatch):
    store, service, executor, op = system
    approvals, row = approved_ops
    _approve_via_route(approvals, row.id, monkeypatch)
    store.update_operation(op.slug, {"timeout_seconds": 71})
    assert _admit(approvals, service) == 1
    final = approvals.requests.get_request(row.id)
    assert final.status == "approved" and final.execution_state == "failed"
    assert "[operation_changed]" in final.execution_error
    assert not executor.calls and store.count_jobs() == 0


def test_stale_snapshot_recorded_after_edit_is_refused_at_approval(system, ops_gate, monkeypatch):
    store, service, executor, op = system
    approvals, call = ops_gate
    snapshot = service.prepare_invocation(op.slug, {})
    store.update_operation(op.slug, {"timeout_seconds": 71})
    monkeypatch.setattr(service, "prepare_invocation", lambda *args: snapshot)
    pending = call({"operation": op.slug, "args": {}})
    row = approvals.requests.get_request(pending["approval_request_id"])
    assert row.status == "pending"
    data = _approve_via_route(approvals, row.id, monkeypatch)
    assert not data["ok"] and data["status"] == "superseded"
    assert "[operation_changed]" in data["result"]["error"]
    assert not executor.calls and store.count_jobs() == 0


def test_edit_between_admission_check_and_insert_is_refused(system, monkeypatch):
    store, service, executor, op = system
    snapshot = service.prepare_invocation(op.slug, {})
    create = store.create_job

    def changed(**kwargs):
        store.update_operation(op.slug, {"timeout_seconds": 71})
        return create(**kwargs)

    monkeypatch.setattr(store, "create_job", changed)
    with pytest.raises(OpsDispatchError) as error:
        service.dispatch_job(operation_slug=op.slug, args={}, approved_snapshot=snapshot)
    assert error.value.code == "operation_changed"
    assert not executor.calls and store.count_jobs() == 0


def test_edit_during_preflight_cannot_claim_old_job(system, monkeypatch):
    store, service, executor, op = system
    monkeypatch.setattr(executor, "preflight", lambda snapshot: store.update_operation(
        op.slug, {"timeout_seconds": 71}))
    result = service.dispatch_job(operation_slug=op.slug, args={})
    assert result["state"] == "queued" and not executor.calls
    assert service.get_job_status(result["id"])["state"] == "failed"
    assert "operation_changed" in store.get_job(result["id"]).error_text
    assert not executor.calls


def test_ops_card_names_frozen_revision_and_safety_settings(approved_ops):
    _, row = approved_ops
    assert "Operation version: v1" in row.prompt
    assert "Quiesce: off" in row.prompt
    assert "Execution timeout: 300s" in row.prompt


def test_invalid_catalog_edit_does_not_invalidate_pending_card(system, approved_ops):
    store, _, _, op = system
    approvals, row = approved_ops
    with pytest.raises(ValueError):
        store.update_operation(op.slug, {"timeout_seconds": 0})
    assert approvals.requests.get_request(row.id).status == "pending"
    assert store.get_operation_by_slug(op.slug).version == 1


def test_catalog_edit_leaves_unrelated_pending_card_untouched(system, ops_gate):
    store, _, _, op = system
    approvals, call = ops_gate
    other = store.create_operation({
        "slug": "another-operation", "enabled": True,
        "command_script": '{"action":"restart","container_name":"other"}',
    })
    original = call({"operation": op.slug, "args": {}}, "first")
    unrelated = call({"operation": other.slug, "args": {}}, "second")
    store.update_operation(op.slug, {"timeout_seconds": 71})
    assert approvals.requests.get_request(original["approval_request_id"]).status == "superseded"
    assert approvals.requests.get_request(unrelated["approval_request_id"]).status == "pending"


def _approve_via_route(approvals, request_id, monkeypatch, decision="approve"):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from llm_bawt.service import approval_resolution
    from llm_bawt.service.routes import approval_policies as routes
    from types import SimpleNamespace

    monkeypatch.setattr(routes, "_store", lambda: approvals)
    monkeypatch.setattr(routes, "approval_subscriber", lambda: None)
    monkeypatch.setattr(approval_resolution, "approval_subscriber", lambda: None)
    monkeypatch.setattr(routes, "get_turn_log_store", lambda: SimpleNamespace(set_approval_status=lambda **kwargs: None))
    monkeypatch.setattr(approval_resolution, "get_turn_log_store", lambda: SimpleNamespace(set_approval_status=lambda **kwargs: None))
    app = FastAPI()
    app.dependency_overrides[require_service_token] = lambda: None  # BawtHub's bearer (TASK-2370)
    app.include_router(routes.router)
    with TestClient(app) as client:
        response = client.post(f"/v1/chat/approvals/{request_id}/resolve", json={
            "user_id": approvals.requests.get_request(request_id).user_id, "decision": decision})
    assert response.status_code == 200
    return response.json()


def test_identical_pending_ops_run_is_refused_not_duplicated(system, ops_gate):
    """TASK-959: a re-sent identical call gets the existing approval, no new one."""
    store, _, executor, op = system
    approvals, call = ops_gate
    args = {"operation": op.slug, "args": {}, "idempotency_key": "TASK-958-restart-app-1"}
    first = call(args, tool_use_id="toolu_first")
    second = call(args, tool_use_id="toolu_second")
    assert first["status"] == "approval_required"
    assert second["status"] == "approval_pending" and second["is_error"] is True
    assert second["approval_request_id"] == first["approval_request_id"]
    assert approvals.requests.count_requests(status="pending") == 1
    different = call({**args, "idempotency_key": "other-key"}, tool_use_id="toolu_third")
    assert different["status"] == "approval_required"
    assert not executor.calls and store.count_jobs() == 0


def test_caller_key_survives_approval_and_collapses_repeat_to_one_job(system, ops_gate, monkeypatch):
    """TASK-959: approved replays keep the caller's key, so ops dedupes them."""
    store, service, executor, op = system
    approvals, call = ops_gate
    args = {"operation": op.slug, "args": {}, "idempotency_key": "TASK-958-restart-app-1"}
    first = call(args, tool_use_id="toolu_first")
    _approve_via_route(approvals, first["approval_request_id"], monkeypatch)
    assert _admit(approvals, service) == 1
    receipt = json.loads(approvals.requests.get_request(first["approval_request_id"]).result_json)
    assert receipt["idempotency_key"] == "TASK-958-restart-app-1"
    job = store.get_job_by_key("TASK-958-restart-app-1")
    assert job is not None and job.approval_request_id == first["approval_request_id"]
    # After resolution an identical call may ask again; if approved it must
    # land on the same job, not dispatch a second one.
    again = call(args, tool_use_id="toolu_second")
    assert again["status"] == "approval_required"
    assert again["approval_request_id"] != first["approval_request_id"]
    _approve_via_route(approvals, again["approval_request_id"], monkeypatch)
    assert _admit(approvals, service) == 1
    replay = json.loads(approvals.requests.get_request(again["approval_request_id"]).result_json)
    assert replay["job_id"] == job.id
    assert len(executor.calls) == 1 and store.count_jobs() == 1


@pytest.mark.parametrize("snapshot_json", [None, "", "{}", "null", "[]"])
def test_admission_missing_or_empty_snapshot_fails_without_dispatch(system, approved_ops, snapshot_json):
    from llm_bawt.approvals.models import ToolApprovalRequest, REQ_APPROVED, EXEC_FAILED, CONT_PENDING

    store, service, executor, _ = system
    approvals, row = approved_ops
    approvals.requests.resolve_request(row.id, status=REQ_APPROVED, continuation_owner="server")
    with Session(approvals.engine) as session:
        current = session.get(ToolApprovalRequest, row.id)
        current.operations_snapshot_json = snapshot_json
        session.add(current)
        session.commit()
    assert _admit(approvals, service) == 1
    final = approvals.requests.get_request(row.id)
    assert final.execution_state == EXEC_FAILED and final.result_is_error
    assert json.loads(final.result_json)["error"].startswith("[snapshot_invalid]")
    assert final.continuation_state == CONT_PENDING
    assert store.count_jobs() == 0 and not executor.calls


def test_app_recovery_leaves_approved_ops_run_to_admission(system, approved_ops):
    """M2: the app's recovery never executes an approved ops_run."""
    from datetime import datetime, timedelta, timezone
    from llm_bawt.approvals.models import ToolApprovalRequest, REQ_APPROVED, EXEC_PENDING
    from llm_bawt.service.approval_continuations import recover_approval_requests

    store, service, executor, _ = system
    approvals, row = approved_ops
    approvals.requests.resolve_request(row.id, status=REQ_APPROVED, continuation_owner="server")
    with Session(approvals.engine) as session:
        current = session.get(ToolApprovalRequest, row.id)
        current.resolved_at = datetime.now(timezone.utc) - timedelta(seconds=30)
        session.add(current)
        session.commit()
    asyncio.run(recover_approval_requests(approvals))
    assert approvals.requests.get_request(row.id).execution_state == EXEC_PENDING
    assert store.count_jobs() == 0 and not executor.calls
    assert _admit(approvals, service) == 1 and store.count_jobs() == 1


def test_app_recovery_still_completes_denied_ops_run(system, approved_ops):
    """M2: only APPROVED ops_run is excluded; a stranded denial still completes."""
    from llm_bawt.approvals.models import REQ_DENIED, EXEC_PENDING, EXEC_SKIPPED
    from llm_bawt.service.approval_continuations import recover_approval_requests

    store, service, executor, _ = system
    approvals, row = approved_ops
    denied = approvals.requests.resolve_request(row.id, status=REQ_DENIED, continuation_owner="server")
    assert denied.execution_state == EXEC_PENDING
    assert approvals.mcp.find_admittable_ops_requests() == []
    asyncio.run(recover_approval_requests(approvals))
    final = approvals.requests.get_request(row.id)
    assert final.execution_state == EXEC_SKIPPED and final.result_is_error
    assert json.loads(final.result_json)["status"] == "denied"
    assert store.count_jobs() == 0 and not executor.calls


def test_admission_after_job_acceptance_reuses_durable_snapshot_job(system, approved_ops, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from llm_bawt.approvals.models import ToolApprovalRequest, REQ_APPROVED, EXEC_RUNNING, EXEC_SUCCEEDED

    store, service, executor, op = system
    approvals, row = approved_ops
    approvals.requests.resolve_request(row.id, status=REQ_APPROVED, continuation_owner="server")
    original = approvals.mcp.complete_mcp_execution
    def unavailable(*args, **kwargs):
        raise RuntimeError("simulated result-commit crash")
    monkeypatch.setattr(approvals.mcp, "complete_mcp_execution", unavailable)
    # Per-row isolation: the crash is logged, not raised out of the tick.
    assert _admit(approvals, service) == 0
    assert len(executor.calls) == 1
    assert approvals.requests.get_request(row.id).execution_state == EXEC_RUNNING
    # Within the lease the claim is still owned: no re-entry.
    monkeypatch.setattr(approvals.mcp, "complete_mcp_execution", original)
    assert _admit(approvals, service) == 0
    with Session(approvals.engine) as session:
        current = session.get(ToolApprovalRequest, row.id)
        current.execution_started_at = datetime.now(timezone.utc) - timedelta(seconds=301)
        session.add(current)
        session.commit()
    store.update_operation(op.slug, {"args_defaults_json": {"name": "edited"}})
    assert _admit(approvals, service) == 1
    final = approvals.requests.get_request(row.id)
    assert final.execution_state == EXEC_SUCCEEDED
    assert final.execution_attempts == 2
    assert len(executor.calls) == 1 and store.count_jobs() == 1
    assert json.loads(final.result_json)["job_id"] == store.get_job_by_key(row.id).id


def _backdate_resolution(approvals, request_id, seconds):
    from datetime import datetime, timedelta, timezone
    from llm_bawt.approvals.models import ToolApprovalRequest

    with Session(approvals.engine) as session:
        current = session.get(ToolApprovalRequest, request_id)
        current.resolved_at = datetime.now(timezone.utc) - timedelta(seconds=seconds)
        session.add(current)
        session.commit()


def test_admission_expires_unadmitted_approval_without_dispatch(system, approved_ops):
    """M1: an approval not admitted within the window never fires late."""
    from llm_bawt.approvals.models import REQ_APPROVED, EXEC_FAILED, CONT_PENDING

    store, service, executor, _ = system
    approvals, row = approved_ops
    approvals.requests.resolve_request(row.id, status=REQ_APPROVED, continuation_owner="server")
    _backdate_resolution(approvals, row.id, 601)
    assert _admit(approvals, service) == 1
    final = approvals.requests.get_request(row.id)
    assert final.execution_state == EXEC_FAILED and final.result_is_error
    assert json.loads(final.result_json)["error"].startswith("[admission_expired]")
    assert final.continuation_state == CONT_PENDING
    assert store.count_jobs() == 0 and not executor.calls


def test_admission_reports_existing_job_even_after_window(system, approved_ops):
    """M1: the job read precedes expiry, so an accepted job is always reported."""
    from llm_bawt.approvals.models import REQ_APPROVED, EXEC_SUCCEEDED

    store, service, executor, op = system
    approvals, row = approved_ops
    job = service.dispatch_job(operation_slug=op.slug, args={}, idempotency_key=row.id,
        approved_snapshot=json.loads(row.operations_snapshot_json))
    approvals.requests.resolve_request(row.id, status=REQ_APPROVED, continuation_owner="server")
    _backdate_resolution(approvals, row.id, 3600)
    assert _admit(approvals, service) == 1
    final = approvals.requests.get_request(row.id)
    assert final.execution_state == EXEC_SUCCEEDED
    assert json.loads(final.result_json)["job_id"] == job["id"]
    assert len(executor.calls) == 1 and store.count_jobs() == 1


def test_two_admitters_produce_one_job(system, approved_ops):
    """M7: concurrent admitters are fenced by the claim and the job key."""
    from llm_bawt.approvals.models import REQ_APPROVED, EXEC_SUCCEEDED
    from llm_bawt.ops.approved_admission import ApprovedOpsAdmission

    store, service, executor, _ = system
    approvals, row = approved_ops
    approvals.requests.resolve_request(row.id, status=REQ_APPROVED, continuation_owner="server")
    admitters = [ApprovedOpsAdmission(approvals, service) for _ in range(2)]
    barrier = threading.Barrier(2)

    def run(admitter):
        barrier.wait()
        return admitter.admit_due()

    with ThreadPoolExecutor(2) as pool:
        counts = list(pool.map(run, admitters))
    assert sorted(counts) == [0, 1]
    assert approvals.requests.get_request(row.id).execution_state == EXEC_SUCCEEDED
    assert len(executor.calls) == 1 and store.count_jobs() == 1


def test_superseded_admission_claim_is_logged_not_raised(system, approved_ops, caplog):
    """M7: a claim lost to a newer claimant leaves the result to its owner."""
    from datetime import datetime, timedelta, timezone
    from llm_bawt.approvals.models import ToolApprovalRequest, REQ_APPROVED, EXEC_RUNNING, EXEC_SUCCEEDED
    from llm_bawt.ops.approved_admission import ApprovedOpsAdmission

    store, service, executor, _ = system
    approvals, row = approved_ops
    approved = approvals.requests.resolve_request(row.id, status=REQ_APPROVED, continuation_owner="server")
    original_claim = approvals.mcp.claim_mcp_execution
    newer = {}

    def stalled_claim(request_id, **kwargs):
        claimed = original_claim(request_id, **kwargs)
        # This admitter stalls past its lease and a second one re-claims.
        with Session(approvals.engine) as session:
            current = session.get(ToolApprovalRequest, request_id)
            current.execution_started_at = datetime.now(timezone.utc) - timedelta(seconds=301)
            session.add(current)
            session.commit()
        newer["row"] = original_claim(request_id, **kwargs)
        assert newer["row"].execution_claim_token != claimed.execution_claim_token
        return claimed

    approvals.mcp.claim_mcp_execution = stalled_claim
    try:
        with caplog.at_level("WARNING"):
            assert ApprovedOpsAdmission(approvals, service).admit(approved) is False
    finally:
        approvals.mcp.claim_mcp_execution = original_claim
    assert "superseded" in caplog.text
    # The stale result was fenced out; the newer owner still holds the claim.
    assert approvals.requests.get_request(row.id).execution_state == EXEC_RUNNING
    owner = ApprovedOpsAdmission(approvals, service)
    outcome = owner._decide(newer["row"])
    approvals.mcp.complete_mcp_execution(row.id, result_json=json.dumps(outcome.payload),
        is_error=outcome.is_error, error=outcome.error, claim_token=newer["row"].execution_claim_token)
    assert approvals.requests.get_request(row.id).execution_state == EXEC_SUCCEEDED
    assert len(executor.calls) == 1 and store.count_jobs() == 1


def _stall_before_job_creation(approvals, stall):
    """Run ``stall()`` once, after admission has read the job key and checked the
    stored invocation, just before the transaction that would create the job."""
    real_fence = approvals.mcp.execution_fence
    stalled = []

    def fence_with_stall(*args, **kwargs):
        guard = real_fence(*args, **kwargs)

        def stalled_guard(session):
            if not stalled:
                stalled.append(True)
                stall()
            guard(session)

        return stalled_guard

    approvals.mcp.execution_fence = fence_with_stall
    return lambda: setattr(approvals.mcp, "execution_fence", real_fence)


def _backdate_lease(approvals, request_id, seconds):
    from datetime import datetime, timedelta, timezone
    from llm_bawt.approvals.models import ToolApprovalRequest

    with Session(approvals.engine) as session:
        current = session.get(ToolApprovalRequest, request_id)
        current.execution_started_at = datetime.now(timezone.utc) - timedelta(seconds=seconds)
        session.add(current)
        session.commit()


def test_stale_admitter_cannot_create_job_after_newer_claimant_expired_it(system, approved_ops, caplog):
    """A stalls past its lease just before creating the job. B re-claims and
    commits [admission_expired]. When A resumes it must not create a job: the
    creation fence, not the later completion, is what stops it."""
    from llm_bawt.approvals.models import REQ_APPROVED, EXEC_FAILED
    from llm_bawt.ops.approved_admission import ApprovedOpsAdmission

    store, service, executor, _ = system
    approvals, row = approved_ops
    approved = approvals.requests.resolve_request(row.id, status=REQ_APPROVED, continuation_owner="server")

    def newer_claimant_expires_it():
        _backdate_resolution(approvals, row.id, 601)
        _backdate_lease(approvals, row.id, 301)
        assert ApprovedOpsAdmission(approvals, service).admit(approvals.requests.get_request(row.id)) is True

    restore = _stall_before_job_creation(approvals, newer_claimant_expires_it)
    try:
        with caplog.at_level("WARNING"):
            assert ApprovedOpsAdmission(approvals, service).admit(approved) is False
    finally:
        restore()
    assert "superseded" in caplog.text
    final = approvals.requests.get_request(row.id)
    assert final.execution_state == EXEC_FAILED
    assert json.loads(final.result_json)["error"].startswith("[admission_expired]")
    assert store.count_jobs() == 0 and not executor.calls


def test_lone_admitter_that_stalls_past_the_window_creates_no_job(system, approved_ops):
    """No competitor: A is inside the window when it starts, stalls past the
    cutoff, then resumes. The deadline is checked in the creating transaction,
    so A completes the row [admission_expired] itself and dispatches nothing."""
    from llm_bawt.approvals.models import REQ_APPROVED, EXEC_FAILED, CONT_PENDING

    store, service, executor, _ = system
    approvals, row = approved_ops
    approvals.requests.resolve_request(row.id, status=REQ_APPROVED, continuation_owner="server")
    restore = _stall_before_job_creation(
        approvals, lambda: _backdate_resolution(approvals, row.id, 601))
    try:
        assert _admit(approvals, service) == 1
    finally:
        restore()
    final = approvals.requests.get_request(row.id)
    assert final.execution_state == EXEC_FAILED and final.result_is_error
    assert json.loads(final.result_json)["error"].startswith("[admission_expired]")
    assert final.continuation_state == CONT_PENDING
    assert store.count_jobs() == 0 and not executor.calls


def test_execution_fence_renews_a_held_claim_and_refuses_a_lost_one(system, approved_ops):
    from datetime import datetime, timedelta, timezone
    from llm_bawt.approvals.models import ApprovalPersistError, ExecutionDeadlinePassed, REQ_APPROVED

    approvals, row = approved_ops
    approvals.requests.resolve_request(row.id, status=REQ_APPROVED, continuation_owner="server")
    claimed = approvals.mcp.claim_mcp_execution(row.id)
    token = claimed.execution_claim_token
    _backdate_lease(approvals, row.id, 200)
    old = datetime.now(timezone.utc) - timedelta(seconds=199)
    window = timedelta(seconds=600)
    with Session(approvals.engine) as session:
        approvals.mcp.execution_fence(row.id, token, approved_within=window)(session)
        session.commit()
    renewed = approvals.requests.get_request(row.id).execution_started_at
    assert renewed.replace(tzinfo=renewed.tzinfo or timezone.utc) > old
    with Session(approvals.engine) as session, pytest.raises(ApprovalPersistError):
        approvals.mcp.execution_fence(row.id, "someone-else", approved_within=window)(session)
    # Held claim, closed window: a distinct refusal, and nothing is renewed.
    _backdate_resolution(approvals, row.id, 601)
    with Session(approvals.engine) as session, pytest.raises(ExecutionDeadlinePassed):
        approvals.mcp.execution_fence(row.id, token, approved_within=window)(session)
    with Session(approvals.engine) as session:
        approvals.mcp.execution_fence(row.id, token)(session)  # no window: ownership only


@pytest.mark.parametrize("state,is_error", [("succeeded", False), ("failed", True),
    ("timed_out", True), ("lost", True), ("cancelled", True)])
def test_admitted_terminal_ops_job_has_truthful_approval_result(system, approved_ops, state, is_error):
    from llm_bawt.approvals.models import REQ_APPROVED, EXEC_FAILED, EXEC_SUCCEEDED
    from llm_bawt.service.approval_resolution import _stored_mcp_resolution

    store, service, executor, op = system
    approvals, row = approved_ops
    # Simulate an accepted worker whose terminal receipt was reconciled before
    # the admitter could persist the approval result.
    job = service.dispatch_job(operation_slug=op.slug, args={}, idempotency_key=row.id,
        approved_snapshot=json.loads(row.operations_snapshot_json))
    store.mark_terminal(job["id"], state=state, exit_code=0 if state == "succeeded" else None)
    approvals.requests.resolve_request(row.id, status=REQ_APPROVED, continuation_owner="server")
    assert _admit(approvals, service) == 1
    result = _stored_mcp_resolution(approvals.requests.get_request(row.id))
    assert result["result"]["state"] == state
    assert result["result_is_error"] is is_error
    assert result["ok"] is (not is_error)
    assert result["execution_state"] == (EXEC_FAILED if is_error else EXEC_SUCCEEDED)
    assert len(executor.calls) == 1


def test_active_job_pagination_eventually_reconciles_beyond_first_page(system):
    from llm_bawt.ops.reconciler import OpsReconciler

    store, service, executor, op = system
    jobs = [service.dispatch_job(operation_slug=op.slug, args={}) for _ in range(5)]
    reconciler = OpsReconciler(service, batch_size=2)
    executor.result = ReconcileResult("succeeded", 0)
    # Transitions shrink the active set; a subsequent cycle must pick up rows
    # skipped by offset shifts rather than starving them permanently.
    for _ in range(5):
        reconciler.tick()
    assert all(store.get_job(job["id"]).state == "succeeded" for job in jobs)
    assert len(executor.calls) == 5
