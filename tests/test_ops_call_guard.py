"""TASK-4244: a restart waits for a live call to end instead of cutting into it."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from llm_bawt.ops import JOB_FAILED, OpsDispatchError, OpsService
from llm_bawt.ops import call_guard
from llm_bawt.ops.approval_prompt import approval_text
from llm_bawt.ops.call_guard import FRONTENDS, GAVE_UP, IGNORE_LIVE_CALL, WAITING, target_service
from llm_bawt.ops.executor import DockerExecutor, ExecutorError
from llm_bawt.ops.seeds import SEEDS
from tests.support.stores import ops_store
from tests.test_ops_service import FakeExecutor, _op_data
from tests.test_release_executor import ARGS, RELEASE, release_rig

OVERRIDE = {IGNORE_LIVE_CALL: True}


class CallExecutor(FakeExecutor):
    calls = 0
    preflight_error = None

    def live_calls(self, services):
        self.asked = set(services)
        return self.calls

    def preflight(self, snapshot):
        if self.preflight_error:
            raise ExecutorError(self.preflight_error)


@pytest.fixture
def rig():
    store, executor = ops_store(), CallExecutor()
    service = OpsService(store, executor=executor, restart_announcer=lambda: True)

    def add(slug="llm-bawt.restart-app", **spec):
        spec = {"action": "restart", "compose_project": "p", "compose_service": "app"} | spec
        store.create_operation(_op_data(slug=slug, command_script=json.dumps(spec), args_schema_json=json.dumps(
            {"type": "object", "additionalProperties": False, "properties": {}})))
        return slug

    return SimpleNamespace(store=store, executor=executor, service=service, add=add)


def _again(rig, job):
    rig.service._dispatch_queued(rig.store.get_job(job["id"]))
    return rig.store.get_job(job["id"]).to_api()


def _back_date(rig, job, seconds):
    progress = json.loads(rig.store.get_job(job["id"]).progress_json)
    progress["since"] = (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()
    rig.store.note_queued_progress(job["id"], progress)


def test_a_restart_waits_for_the_call_and_then_runs_by_itself(rig):
    slug = rig.add()
    rig.executor.calls = 1
    job = rig.service.dispatch_job(operation_slug=slug, args={})
    assert (job["state"], job["error_text"], job["progress"]["detail"]) == ("queued", None, WAITING)
    since = job["progress"]["since"]
    assert _again(rig, job)["progress"]["since"] == since and rig.executor.dispatch_calls == []
    rig.executor.calls = 0
    job = _again(rig, job)
    assert job["state"] == "accepted" and "progress" not in job and len(rig.executor.dispatch_calls) == 1


def test_a_call_that_never_ends_fails_the_job_plainly(rig):
    rig.executor.calls = 1
    job = rig.service.dispatch_job(operation_slug=rig.add(), args={})
    _back_date(rig, job, call_guard.LIMIT_SECONDS - 60)
    assert _again(rig, job)["state"] == "queued"
    _back_date(rig, job, call_guard.LIMIT_SECONDS)
    job = _again(rig, job)
    assert (job["state"], job["error_text"]) == (JOB_FAILED, GAVE_UP) and rig.executor.dispatch_calls == []


def test_the_wait_does_not_use_up_the_time_a_failing_check_gets(rig, monkeypatch):
    deadlines = []
    monkeypatch.setattr(rig.store, "fail_stale_queued", lambda _id, deadline_seconds: deadlines.append(deadline_seconds))
    rig.executor.calls = 1
    job = rig.service.dispatch_job(operation_slug=rig.add(), args={})
    _back_date(rig, job, 1000)
    rig.executor.calls, rig.executor.preflight_error = 0, "checkout is dirty"
    assert _again(rig, job)["error_text"] == "checkout is dirty"
    _again(rig, job)
    assert [round(d) for d in deadlines] == [1300, 1300]


def test_the_override_skips_the_wait_and_is_on_the_card_and_the_job(rig):
    slug = rig.add()
    rig.executor.calls = 1
    snapshot = rig.service.prepare_invocation(slug, OVERRIDE)
    assert call_guard.CARD_LINE in approval_text(snapshot)
    assert call_guard.CARD_LINE not in approval_text(rig.service.prepare_invocation(slug, {}))
    job = rig.service.dispatch_job(operation_slug=slug, args=OVERRIDE, approved_snapshot=snapshot)
    assert job["state"] == "accepted" and job["args"] == OVERRIDE
    assert rig.executor.dispatch_calls[0]["env_args"] == {}  # The worker's arguments don't change.
    # An approval without it can't be used with it, nor the other way round.
    for approved, sent in ((snapshot, {}), (rig.service.prepare_invocation(slug, {}), OVERRIDE)):
        with pytest.raises(OpsDispatchError):
            rig.service.verify_snapshot(approved, slug, sent)


def test_only_operations_that_wait_take_the_override(rig):
    rig.add()
    rig.add("p.restart-tts", compose_service="tts")
    listed = {row["slug"]: row["args_schema"]["properties"] for row in rig.service.list_operations_for_agent()}
    assert IGNORE_LIVE_CALL in listed["llm-bawt.restart-app"] and IGNORE_LIVE_CALL not in listed["p.restart-tts"]
    for slug, args in (("p.restart-tts", OVERRIDE), ("llm-bawt.restart-app", {IGNORE_LIVE_CALL: "yes"})):
        with pytest.raises(OpsDispatchError) as refused:
            rig.service.prepare_invocation(slug, args)
        assert refused.value.code == "args_invalid"
    rig.executor.calls = 1
    assert rig.service.dispatch_job(operation_slug="p.restart-tts", args={})["state"] == "accepted"


@pytest.mark.parametrize("spec, args, service", [
    ({"action": "restart", "compose_service": "app"}, {}, "app"),
    ({"action": "restart", "container_name_from_arg": "c"}, {"c": "bawthub-frontend-1"}, "frontend"),
    ({"action": "restart", "container_name_from_arg": "c"}, {"c": "bawthub-nocodb-1"}, None),
    ({"action": "restart", "compose_project": "p", "compose_service_from_arg": "s"}, {"s": "voice-backend"},
     "voice-backend"),
    ({"action": "restart", "compose_project": "p", "compose_service_from_arg": "s"}, {}, None),
    ({"action": "stop", "container_name": "llm-bawt-app"}, {}, "app"),
    ({"action": "reconcile_app_config", "container_name": "x", "compose_service": "backend"}, {}, "backend"),
    ({"action": "deploy_image", "container_name": "bawthub-frontend-prod-1"}, {}, "frontend-prod"),
    ({"action": "rollback_image", "container_name": "bawthub-frontend-prod-1"}, {}, "frontend-prod"),
    ({"action": "start", "compose_service": "app"}, {}, None),
    ({"action": "pull", "container_name": "llm-bawt-app"}, {}, None),
    ({"action": "restart", "compose_service": "house-h1"}, {}, None),
    ({"action": "test_run"}, {}, None)])
def test_what_a_live_call_runs_through(spec, args, service):
    assert target_service(spec, args) == service


def test_every_shipped_operation_on_a_call_service_is_covered():
    """A row that starts restarting or replacing one of them must show up here."""
    covered = {seed["slug"] for seed in SEEDS
               if IGNORE_LIVE_CALL in call_guard.advertise(
                   {"args_schema": json.loads(seed["args_schema_json"])}, seed["command_script"])["args_schema"]
               .get("properties", {})}
    assert covered == {"llm-bawt.restart-app", "llm-bawt.recreate-app", "bawthub.restart-backend",
                       "bawthub.restart-frontend", "llm-bawt.operation-sequence"}


def test_a_web_app_waits_only_for_its_own_calls(rig):
    for slug, service, asked in (("p.app", "app", FRONTENDS), ("p.dev", "frontend", {"frontend"}),
                                 ("p.prod", "frontend-prod", {"frontend-prod"})):
        rig.service.dispatch_job(operation_slug=rig.add(slug, compose_service=service), args={})
        assert rig.executor.asked == asked


def test_a_sequence_waits_for_any_step_and_shows_each_override():
    def step(**extra):
        return {"snapshot": {"spec": {"action": "restart", "compose_service": "app"}, "resolved_args": {}, **extra}}
    plain, cut = {"sequence": {"steps": [step()]}}, {"sequence": {"steps": [step(**OVERRIDE)]}}
    assert call_guard.interrupts(plain) == {"app"} and call_guard.interrupts(cut) == set()
    assert call_guard.interrupts({**plain, **OVERRIDE}) == set()
    assert call_guard.card_lines(plain) == [] and call_guard.card_lines(cut) == [f"Step 1: {call_guard.CARD_LINE}"]


def _container(output=b'{"calls":2}', exit_code=0, labels=None):
    return SimpleNamespace(labels=labels or {}, exec_run=lambda *_a, **_k: SimpleNamespace(
        exit_code=exit_code, output=output))


def test_unreadable_counts_never_hold_a_job():
    def executor(containers):
        return DockerExecutor(worker_image="w", client_factory=lambda: SimpleNamespace(
            containers=SimpleNamespace(list=containers)))
    each = executor(lambda filters: [_container()])
    assert each.live_calls(FRONTENDS) == 4 and each.live_calls({"frontend"}) == 2
    for bad in (_container(exit_code=1), _container(b"<html>"), _container(b"{}")):
        assert executor(lambda filters, bad=bad: [bad]).live_calls(FRONTENDS) == 0

    def down(filters):
        raise ConnectionError("docker is away")
    assert executor(down).live_calls(FRONTENDS) == 0


def _release(args):
    from sqlmodel import Session
    from llm_bawt.approvals.models import REQ_APPROVED, ToolApprovalRequest

    rig = release_rig()
    rig.docker.live = 1
    rig.docker.live_calls = lambda services: rig.docker.live
    snapshot = rig.ops.prepare_invocation(RELEASE, args)
    with Session(rig.engine) as session:
        session.add(ToolApprovalRequest(
            id="approved", bot_id="test-bot", user_id="test-user", turn_id="turn-1", backend="claude-code",
            tool_name="ops_run", request_kind="mcp", status=REQ_APPROVED, subject=f"operation={RELEASE}",
            grant_key="approval", tool_arguments_json=json.dumps({"operation": RELEASE, "args": args}),
            operations_snapshot_json=json.dumps(snapshot)))
        session.commit()
    job = rig.ops.dispatch_job(operation_slug=RELEASE, args=args, approved_snapshot=snapshot,
                               idempotency_key="release", caller_backend="claude-code", caller_bot_id="test-bot",
                               caller_user_id="test-user", caller_turn_id="turn-1", approval_request_id="approved")
    return rig, job["id"]


def test_a_release_builds_during_the_call_and_deploys_after_it():
    rig, job_id = _release(ARGS)
    job = rig.poll(job_id, 3)
    assert len(rig.docker.builds) == 1 and rig.docker.dispatches == []
    assert (job["state"], job["release"]["state"], job["release"]["error_text"]) == ("running", "deploying", WAITING)
    assert job["release"]["error_code"] == "live_call"
    rig.docker.live = 0
    assert rig.poll(job_id)["release"]["state"] == "deployed" and len(rig.docker.dispatches) == 1


def test_a_release_hands_its_override_to_the_deploy():
    rig, job_id = _release({**ARGS, **OVERRIDE})
    assert rig.poll(job_id)["release"]["state"] == "deployed" and rig.docker.live == 1
