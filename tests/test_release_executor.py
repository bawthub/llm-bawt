"""TASK-4055: a release job runs the approved commit's build script, then deploys. No live I/O."""
from datetime import datetime, timedelta, timezone
import io
import json
import tarfile
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, create_engine

from llm_bawt.approvals.models import REQ_APPROVED, ToolApprovalRequest
from llm_bawt.ops import release_view
from llm_bawt.ops.executor import ConfigCheckError, DispatchResult, Executor, ExecutorError, ReconcileResult
from llm_bawt.ops.github_client import GitHubWorkflowError
from llm_bawt.ops.image_deploy import DEPLOY_SCHEMA
from llm_bawt.ops.release import ReleaseVerificationError, ReleaseVerifier
from llm_bawt.ops.release_executor import ReleaseExecutor
from llm_bawt.ops.release_spec import release_request_id
from llm_bawt.ops.service import OpsDispatchError, OpsService
from llm_bawt.ops.store import OpsStore
from llm_bawt.ops.job_protocol import OPS_JOB_LABEL
from llm_bawt.service.routes import ops as routes
from tests.approval_tables import approval_store
from tests.ops_install_rows import SEEDS
from tests.ops_tables import create_ops_tables

BASE, SOURCE = "2" * 40, "1" * 40
DIGEST = "sha256:" + "d" * 64
OLD, NEW = "sha256:" + "a" * 64, "sha256:" + "b" * 64
IMAGE_REPO = "ghcr.io/bawthub/frontend"
RELEASE, DEPLOY = "bawthub.release-prod", "bawthub.deploy-prod-image"
RUN, TOKEN, SCRIPT_SOURCE = "123456", "test-token", b"print('build')\n"
ARGS = {"release_task": "TASK-1030"}
CHECK_FIRST = f"Check what production runs; if it is not v0.1.63 ({DIGEST}), run {DEPLOY} with workflow_run_id={RUN}."


def line(**values):
    run = {"github_run_id": RUN, "github_run_attempt": 1, "github_run_url": f"https://example.test/{RUN}",
           "rerun_count": 0}
    return {"at": datetime.now(timezone.utc).isoformat(), **run, **values}


def step(event="run_found", state="building", **values):
    return line(event=event, state=state, message=event, **values)


def ending(outcome="built", code=None, text=None, **values):
    return line(outcome=outcome, error_code=code, error_text=text, **values)


class FakeContainer:
    def __init__(self, docker, image, kwargs):
        self.docker, self.image, self.kwargs, self.name = docker, image, kwargs, kwargs["name"]
        self.status, self.lines, self.stdin, self.files = "created", [], b"", {}
        self.attrs = {"State": {"StartedAt": "0001-01-01T00:00:00Z"}}

    def put_archive(self, path, data):
        with tarfile.open(fileobj=io.BytesIO(data)) as tar:
            self.files = {path + member.name: tar.extractfile(member).read() for member in tar}
        return True

    def attach_socket(self, params):
        assert self.status == "created" and params["stdin"], "attach before the start"
        return SimpleNamespace(sendall=self._receive, shutdown=lambda how: None,
                               close=lambda: None)

    def _receive(self, data):
        assert self.status == "running"
        self.stdin += data
        if self.docker.script is not None:
            self.finish(*self.docker.script)

    def start(self):
        self.status = "running"
        self.attrs["State"] = {"StartedAt": datetime.now(timezone.utc).isoformat()}
        self.docker.builds.append(self)

    def finish(self, *lines, code=0):
        self.lines, self.status = list(lines), "exited"
        self.attrs["State"] |= {"FinishedAt": self.docker.clock().isoformat(), "ExitCode": code}

    def reload(self):
        pass

    def kill(self):
        self.finish(*self.lines, code=137)

    def remove(self, v, force):
        assert not force and self.status != "running"
        self.docker.containers.pop(self.name)

    def logs(self, stdout, stderr):
        assert stdout and not stderr, "stderr could carry the token"
        return "".join(json.dumps(row) + "\n" for row in self.lines).encode()


class FakeDocker(Executor):
    """The docker executor: runs the build container and the child deploy."""

    def __init__(self):
        self.dispatches, self.builds, self.containers = [], [], {}
        self.current, self.config_checks, self.config_error = OLD, [], None
        self.script = (step(), ending())  # What a started build prints; None keeps it running.
        self.create_error = None
        self.deploy = lambda: ReconcileResult("succeeded", 0, json.dumps(deployed()))
        self.clock = lambda: datetime.now(timezone.utc)
        self.client = SimpleNamespace(containers=SimpleNamespace(create=self._create))

    def _create(self, image, **kwargs):
        if self.create_error:
            raise self.create_error
        assert "environment" not in kwargs and "detach" not in kwargs
        self.containers[kwargs["name"]] = FakeContainer(self, image, kwargs)
        return self.containers[kwargs["name"]]

    def _get_worker(self, name):
        return self.containers.get(name)

    def _check_prerequisites(self, settings):
        assert settings["worker_image"] == "worker@sha"

    def execution_settings(self, spec=None, *, verify=False):
        return {"worker_image": "worker@sha"}

    def kind(self):
        return "docker"

    def target_compose_identity(self, spec, args):
        return ("test", "fake")  # not a GPU voice service (TASK-1171)

    def available(self):
        return True

    def inspect_target_image(self, spec):
        return self.current

    def inspect_target_health(self, spec):
        return "healthy"

    def config_check(self, spec, image_ref=None):
        self.config_checks.append(image_ref)
        if self.config_error:
            raise self.config_error

    def dispatch(self, **kwargs):
        self.dispatches.append(kwargs)
        return DispatchResult(host_unit_name="fake-worker", status_file_path="fake-receipt")

    def reconcile(self, **kwargs):
        result = self.deploy()
        if result.state == "succeeded":
            self.current = NEW
        return result


def deployed(**changes):
    return {"schema": DEPLOY_SCHEMA, "phase": "done", "action": "deploy",
            "deployed": {"image_id": NEW, "image_ref": f"{IMAGE_REPO}@{DIGEST}",
                         "release": {"version": "0.1.63", "source_sha": SOURCE, "workflow_run_id": RUN}},
            "health": {"status": "healthy", "release": {"version": "0.1.63", "sourceSha": SOURCE,
                                                        "workflowRunId": RUN}}, **changes}


class FakeGitHub:
    def __init__(self):
        self.reads, self.error, self.head = [], None, BASE

    def token(self):
        if self.error:
            raise self.error
        return TOKEN

    def resolve_branch_head(self, repo, branch):
        return self.head

    def file_bytes(self, repo, path, sha):
        self.reads.append((path, sha))
        return SCRIPT_SOURCE


class FakeVerifier(ReleaseVerifier):
    def __init__(self, docker, **changes):
        self.docker, self.changes, self.error = docker, changes, None

    def verify(self, spec, args):
        if self.error:
            raise self.error
        command = self.docker.builds[0].kwargs["command"]
        return {**args, "workflow_run_attempt": "1", "workflow_run_url": f"https://example.test/{RUN}",
                "trigger_sha": BASE, "source_sha": SOURCE, "version": "0.1.63", "tag": "v0.1.63", "digest": DIGEST,
                "image_repository": IMAGE_REPO, "image_ref": f"{IMAGE_REPO}@{DIGEST}",
                "release_request_id": command[command.index("--release-request-id") + 1], **self.changes}


def release_rig():
    engine = create_ops_tables(
        create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool))
    store, approvals, now = OpsStore(None, engine=engine), approval_store(engine), [datetime.now(timezone.utc)]
    for slug in (RELEASE, DEPLOY):
        store.create_operation({**next(row for row in SEEDS if row["slug"] == slug), "enabled": True})
    docker, github = FakeDocker(), FakeGitHub()
    docker.clock = lambda: now[0]
    ops = OpsService(store, executor=docker, release_verifier=FakeVerifier(docker))

    def restart():
        ops.register_executor(ReleaseExecutor(ops, docker, lambda: approvals, github=github, clock=lambda: now[0]))
    restart()

    def poll(job_id, times=5):
        for _ in range(times):
            now[0] += timedelta(seconds=30)
            result = ops.get_job_status(job_id)
            if result["terminal"]:
                break
        return result

    return SimpleNamespace(engine=engine, store=store, approvals=approvals, now=now, docker=docker, github=github,
                           ops=ops, restart=restart, poll=poll)


@pytest.fixture
def rig():
    rig = release_rig()

    def start(*, approve=True, caller_backend="claude-code"):
        snapshot = rig.ops.prepare_invocation(RELEASE, ARGS)
        if approve:
            with Session(rig.engine) as session:
                session.add(ToolApprovalRequest(
                    id="approved", bot_id="test-bot", user_id="test-user", turn_id="turn-1",
                    backend="claude-code", tool_name="ops_run", request_kind="mcp", status=REQ_APPROVED,
                    subject=f"operation={RELEASE}", grant_key="approval",
                    tool_arguments_json=json.dumps({"operation": RELEASE, "args": ARGS}),
                    operations_snapshot_json=json.dumps(snapshot)))
                session.commit()
        rig.parent = rig.ops.dispatch_job(
            operation_slug=RELEASE, args=ARGS, approved_snapshot=snapshot, idempotency_key="release",
            caller_backend=caller_backend, caller_bot_id="test-bot", caller_user_id="test-user",
            caller_turn_id="turn-1", approval_request_id="approved" if approve else None)
        return rig.parent

    def end(times=5):
        job = rig.poll(rig.parent["id"], times)
        return job, release_view.release_run(rig.store.get_job(job["id"]))

    rig.start, rig.end = start, end
    return rig


def tamper(rig):
    with Session(rig.engine) as session:
        request = session.get(ToolApprovalRequest, "approved")
        request.tool_arguments_json = json.dumps({"operation": DEPLOY, "args": {}})
        session.add(request)
        session.commit()


def test_one_approval_builds_once_and_deploys_the_built_digest_once(rig, monkeypatch):
    parent = rig.start()
    job, release = rig.end()
    assert (job["state"], release["state"], release["tag"], release["digest"]) == (
        "succeeded", "deployed", "v0.1.63", DIGEST)
    [build], [deploy] = rig.docker.builds, rig.docker.dispatches
    assert rig.docker.current == NEW and deploy["snapshot"]["resolved_args"] == {"workflow_run_id": RUN}
    assert rig.store.get_job(release["deploy_job_id"]).approval_request_id == "approved"
    # TASK-1518: approval checked the config at the running ref; the deploy at the built ref.
    assert rig.docker.config_checks[0] is None and f"{IMAGE_REPO}@{DIGEST}" in rig.docker.config_checks
    # The script is the approved commit's, and the token only ever travels on stdin.
    assert build.files == {"/release_build.py": SCRIPT_SOURCE} and build.stdin == f"{TOKEN}\n".encode()
    assert rig.github.reads == [("scripts/release_build.py", BASE)]
    assert TOKEN not in json.dumps(build.kwargs) and build.kwargs["labels"][OPS_JOB_LABEL] == parent["id"]
    command = dict(zip(build.kwargs["command"][::2], build.kwargs["command"][1::2]))
    assert command == {"--repository": "bawthub/bawthub", "--workflow": "release-frontend.yml", "--branch": "main",
                       "--expected-sha": BASE, "--bump": "patch", "--release-task": "TASK-1030",
                       "--release-request-id": release_request_id(parent["id"])}
    # The Releases page reads it all from the job.
    monkeypatch.setattr(routes, "_store", lambda: rig.store)
    listing = routes.list_releases(limit=25, offset=0)
    assert listing["total"] == 1 and listing["releases"] == [release]  # the deploy job is not a release
    assert routes.list_releases(limit=1, offset=1)["releases"] == []
    detail = routes.get_release(parent["id"])
    assert [event["event_type"] for event in detail["events"]] == ["run_found", "deploy_started", "finished"]
    assert detail["production_identity"] == {
        "version": "0.1.63", "source_sha": SOURCE, "digest": DIGEST, "workflow_run_id": RUN,
        "verified_at": release["finished_at"]}
    for unknown in ("b" * 32, release["deploy_job_id"]):
        with pytest.raises(HTTPException) as missing:
            routes.get_release(unknown)
        assert missing.value.status_code == 404


def test_steps_show_while_the_build_runs_and_survive_a_service_restart(rig):
    rig.docker.script = None
    parent = rig.start()
    [build] = rig.docker.builds
    build.lines = [step()]
    rig.poll(parent["id"], 1)
    rig.restart()
    job = rig.poll(parent["id"], 2)
    assert job["state"] == "running" and "progress" not in job
    assert job["release"] == {"id": parent["id"], "state": "building", "terminal": False,
                              "error_code": None, "error_text": None}
    build.finish(step(), ending())
    assert rig.end()[1]["state"] == "deployed" and len(rig.docker.builds) == 1


@pytest.mark.parametrize("caller_backend, change", [
    ("claude-code", "missing_approval"), ("claude-code", "tampered_approval"),
    ("http-operator", "missing_approval"), ("http-operator", "borrowed_approval")])
def test_a_release_without_recorded_authority_builds_nothing(rig, monkeypatch, caller_backend, change):
    if change == "tampered_approval":
        dispatch = rig.ops._dispatch_queued
        monkeypatch.setattr(rig.ops, "_dispatch_queued", lambda job: (tamper(rig), dispatch(job)))
    rig.start(approve=change != "missing_approval", caller_backend=caller_backend)
    job, release = rig.end()
    assert (job["state"], release["state"], release["error_code"]) == (
        "failed", "build_failed_safe", "release_authority_invalid")
    assert rig.docker.builds == rig.docker.dispatches == [] and not rig.docker.containers


@pytest.mark.parametrize("change, state, expected", [
    ("baseline", "deploy_declined", "production_baseline_moved"),
    ("operation", "deploy_declined", "deploy_operation_changed"),
    ("tampered_approval", "deploy_declined", "release_authority_invalid"),
    ("other_release", "lost_requires_inspection", "deploy_binding_mismatch"),
    ("other_commit", "lost_requires_inspection", "deploy_binding_mismatch")])
def test_nothing_deploys_when_something_changed_during_the_build(rig, change, state, expected):
    rig.docker.script = None
    rig.start()
    if change == "baseline":
        rig.docker.current = "sha256:" + "c" * 64
    elif change == "operation":
        rig.store.update_operation(DEPLOY, {"title": "Changed deploy revision"})
    elif change == "tampered_approval":
        tamper(rig)
    else:
        rig.ops.release_verifier.changes = (
            {"release_request_id": "release-other"} if change == "other_release" else {"trigger_sha": "4" * 40})
    rig.docker.builds[0].finish(ending())
    _job, release = rig.end()
    assert (release["state"], release["error_code"], release["deploy_job_id"]) == (state, expected, None)
    assert rig.docker.dispatches == []
    # Condition 1: one step deploys the finished build, unless it isn't this release's build.
    assert (f"run {DEPLOY} with workflow_run_id={RUN}" in release["error_text"]) == (state == "deploy_declined")


def test_a_deploy_that_cannot_be_prepared_waits_then_declines_with_the_way_forward(rig):
    rig.start()
    rig.docker.config_error = ConfigCheckError("config_drift", "config_drift: (env:+EXAMPLE_NAME)")
    job, release = rig.end()
    assert (job["state"], release["state"], release["error_code"]) == ("running", "build_complete", "config_drift")
    rig.now[0] += timedelta(minutes=31)
    job, release = rig.end(1)
    assert (job["state"], release["state"]) == ("cancelled", "deploy_declined")
    assert f"v0.1.63 is built ({DIGEST})" in release["error_text"] and "EXAMPLE_NAME" in release["error_text"]


@pytest.mark.parametrize("outcome, state, release_state", [
    ("failed_safe", "failed", "build_failed_safe"), ("cancelled", "cancelled", "build_cancelled"),
    ("lost", "lost", "lost_requires_inspection"), ("something-new", "lost", "lost_requires_inspection")])
def test_a_build_that_did_not_finish_never_deploys(rig, outcome, state, release_state):
    rig.ops.release_verifier.error = ReleaseVerificationError("the run failed")
    rig.docker.script = (step(), ending(outcome, "some_code", "what happened"))
    rig.start()
    job, release = rig.end()
    assert (job["state"], release["state"], release["error_code"]) == (state, release_state, "some_code")
    assert release["error_text"].startswith("what happened") and rig.docker.dispatches == []
    assert ("Once run 123456 has finished successfully" in release["error_text"]) == (state == "lost")


@pytest.mark.parametrize("how, code, hint", [
    ("vanished", "build_container_missing", "v0.1.63 is built"),
    ("vanished before the run was found", "build_container_missing", "Release frontend release-"),
    ("finished without naming the run", "build_result_invalid", "Release frontend release-"),
    ("killed", "build_script_died", "v0.1.63 is built"),
    ("hung", "build_timeout", "v0.1.63 is built")])
def test_losing_the_script_says_how_to_recover_and_never_builds_again(rig, how, code, hint):
    rig.docker.script = None
    parent = rig.start()
    [build] = rig.docker.builds
    build.lines = [] if how == "vanished before the run was found" else [step()]
    rig.poll(parent["id"], 1)
    if how.startswith("vanished"):
        rig.restart()
        rig.docker.containers.clear()
    elif how == "finished without naming the run":
        build.finish(ending(github_run_id=None))
    elif how == "killed":
        build.finish(step(), code=137)
    else:
        rig.now[0] += timedelta(days=2)
    job, release = rig.end()
    assert (job["state"], release["error_code"]) == ("lost", code) and hint in release["error_text"]
    assert build.status == "exited" or how.startswith("vanished")
    assert len(rig.docker.builds) == 1 and rig.docker.dispatches == []


def test_a_container_that_never_started_is_a_safe_failure(rig, monkeypatch):
    monkeypatch.setattr(FakeContainer, "start", lambda self: (_ for _ in ()).throw(RuntimeError("no start")))
    rig.start()
    job, release = rig.end()
    assert (job["state"], release["error_code"]) == ("failed", "build_not_started") and not rig.docker.containers


def test_a_credential_that_fails_after_the_claim_starts_nothing(rig):
    tokens = [TOKEN]
    rig.github.token = lambda: tokens.pop() if tokens else (_ for _ in ()).throw(
        GitHubWorkflowError("credential_unavailable", "not connected"))
    rig.start()
    job, release = rig.end()
    assert (job["state"], release["error_code"]) == ("failed", "preflight_credential_unavailable")
    assert rig.docker.builds == []


@pytest.mark.parametrize("result, state, code", [
    (ReconcileResult("failed", 1, json.dumps(deployed(phase="swap", restored=True, error="unhealthy"))),
     "deploy_failed_restored", "deploy_restored"),
    (ReconcileResult("failed", 1, json.dumps(deployed(phase="swap", restored=False))),
     "lost_requires_inspection", "deploy_outcome_unknown"),
    (ReconcileResult("failed", 1, json.dumps(deployed(phase="verify-image", restored=False, error="wrong label"))),
     "deploy_declined", "deploy_refused_unchanged"),
    (ReconcileResult("failed", 1, json.dumps(deployed(phase="persist-pin", restored=False, error="set the pin"))),
     "lost_requires_inspection", "deploy_pin_not_persisted"),
    (ReconcileResult("failed", 1, "no record"), "lost_requires_inspection", "deploy_receipt_missing"),
    (ReconcileResult("lost", None, None, "worker missing"), "lost_requires_inspection", "deploy_lost"),
    (ReconcileResult("succeeded", 0, json.dumps(deployed(health={"status": "healthy"}))),
     "lost_requires_inspection", "deploy_verification_failed")])
def test_a_deploy_that_did_not_succeed_is_reported_for_what_it_is(rig, result, state, code):
    rig.docker.deploy = lambda: result
    rig.start()
    _job, release = rig.end()
    assert (release["state"], release["error_code"]) == (state, code) and release["deploy_job_id"]
    # A pin that was not saved carries the worker's own repair instruction.
    uncertain = state == "lost_requires_inspection" and code != "deploy_pin_not_persisted"
    assert release["error_text"].endswith(CHECK_FIRST) == uncertain
    assert len(rig.docker.dispatches) == 1


def test_the_deploy_is_followed_even_after_the_build_container_is_gone(rig):
    rig.docker.deploy = lambda: ReconcileResult("running")
    parent = rig.start()
    rig.poll(parent["id"], 2)
    rig.docker.containers.clear()
    rig.restart()
    rig.docker.deploy = lambda: ReconcileResult("succeeded", 0, json.dumps(deployed()))
    job, release = rig.end()
    assert (job["state"], release["state"], release["github_run_id"]) == ("succeeded", "deployed", RUN)


def test_unreadable_production_is_retried_then_lost(rig, monkeypatch):
    rig.start()
    def unreadable(_spec):
        raise ExecutorError("daemon away")
    monkeypatch.setattr(rig.docker, "inspect_target_health", unreadable)
    assert rig.end()[1]["error_code"] == "deploy_inspection"
    rig.now[0] += timedelta(minutes=31)
    job, release = rig.end()
    assert (job["state"], release["error_code"]) == ("lost", "deploy_inspection_timeout")
    assert release["error_text"].endswith(CHECK_FIRST)


@pytest.mark.parametrize("blocked", ["config", "credential"])
def test_approval_is_refused_when_the_release_could_not_run(rig, blocked):
    if blocked == "config":
        rig.docker.config_error = ConfigCheckError("config_drift", "config_drift: (env:+EXAMPLE_NAME)")
    else:
        rig.github.resolve_branch_head = lambda *_: (_ for _ in ()).throw(
            GitHubWorkflowError("credential_unavailable", "not connected"))
    with pytest.raises(OpsDispatchError):
        rig.ops.prepare_invocation(RELEASE, ARGS)
    assert rig.docker.builds == []


def test_a_release_from_before_this_change_still_lists():
    summary = {"schema": release_view.RELEASE_OUTPUT_SCHEMA, "state": "deployed", "version": "0.1.60", "tag": "v0.1.60"}
    job = SimpleNamespace(host_unit_name="release:older", output_tail=json.dumps(summary), progress_json=None,
                          finished_at=datetime.now(timezone.utc), id="e" * 32, error_text=None)
    assert release_view.release_status(job)["state"] == "deployed" and release_view.release_events(job) == []
