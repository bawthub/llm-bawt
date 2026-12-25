"""Runs a repository's release build script, then deploys what it built (TASK-4055).

A ``release`` job is one throwaway container running the script the catalog
names, taken from the approved commit. The script starts the GitHub build and
follows it; its last output line says how that ended. The GitHub token reaches
it on stdin only.

The script never decides what gets deployed. After a finished build the
ordinary deploy operation reads the GitHub run's own receipt, and that deploy
runs as a child job under the release's one approval, only if the build came
from the approved commit and production still runs what the approver saw.

Everything is read back from the container and the child job, so a restart of
this service changes nothing. What can't be read back ends ``lost``: a build
is never started twice.
"""
from __future__ import annotations

import io
import json
import logging
import socket
import tarfile
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from ..approvals.models import KIND_MCP, REQ_APPROVED
from ..providers.github_deploy import GitHubReleaseDispatchAdapter
from ..utils.config import Config
from . import actions, call_guard
from . import release_view as view
from .actions import IGNORE_LIVE_CALL
from .executor import DispatchResult, Executor, ExecutorError, ReconcileResult
from .executor_types import OpsDispatchError
from .freeze_executor import FreezeExecutor
from .github_client import GitHubClient, GitHubWorkflowError
from .image_deploy import parse_deployment
from .job_protocol import OPS_JOB_LABEL
from .models import JOB_CANCELLED, JOB_FAILED, JOB_LOST, JOB_RUNNING, JOB_SUCCEEDED, JOB_TERMINAL_STATES
from .operator_run import operator_authority_matches
from .release import ReleaseVerificationError
from .release_spec import RELEASE_ACTION, RELEASE_EXECUTOR_KIND, release_request_id
from .service import OpsService
from .store import OpsStore
from .test_run_executor import TestRunExecutor
from .validation import canonical_json
from .worker_launch import container_worker_name

logger = logging.getLogger(__name__)

SCRIPT = "release_build.py"
MAX_SCRIPT_BYTES = 256 * 1024
#: How long a finished build waits for the deploy to be prepared, and a
#: finished deploy for production to be readable.
RETRY_WINDOW = timedelta(minutes=30)
#: Nothing was created, and asking again won't change that.
_DEPLOY_REFUSALS = {"operation_disabled", "operation_not_found", "operation_changed", "snapshot_invalid", "args_invalid"}
_JOB_STATES = {view.DEPLOYED: JOB_SUCCEEDED, view.BUILD_FAILED_SAFE: JOB_FAILED, view.DEPLOY_RESTORED: JOB_FAILED,
               view.BUILD_CANCELLED: JOB_CANCELLED, view.DEPLOY_DECLINED: JOB_CANCELLED, view.LOST: JOB_LOST}
_OUTCOMES = {"failed_safe": view.BUILD_FAILED_SAFE, "cancelled": view.BUILD_CANCELLED, "lost": view.LOST}

_RUN_FIELDS = ("github_run_id", "github_run_attempt", "github_run_url", "rerun_count")


class _End(Exception):
    """The release is over. ``recover`` adds how to deploy the build by hand;
    ``check`` does too, but only after looking at what production runs."""

    def __init__(self, state: str, code: str | None = None, text: str | None = None, *, at: str | None = None,
                 recover: bool = False, check: bool = False):
        self.state, self.code, self.text, self.at = state, code, text, at
        self.recover, self.check = recover, check
        super().__init__(text or state)


class _Later(Exception):
    """Not decidable right now; the next pass looks again."""

    def __init__(self, code: str, text: str):
        self.code, self.text = code, text
        super().__init__(text)


def _loads(raw: str | None) -> dict:
    try:
        value = json.loads(raw or "{}")
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return (value if value.tzinfo else value.replace(tzinfo=timezone.utc)).isoformat()


def _stored_dispatch_token() -> str:
    from . import secret_exports

    try:
        if secret_exports.read_dir() is not None:  # the reconciler: the app's export (TASK-2386)
            token = secret_exports.read(secret_exports.GITHUB_RELEASE_DISPATCH)
        else:
            token = GitHubReleaseDispatchAdapter(Config()).api_key()
    except Exception as exc:  # noqa: BLE001 - credential-store errors are surfaced safely
        raise GitHubWorkflowError("credential_unavailable",
                                  f"GitHub release dispatch credential unavailable: {type(exc).__name__}") from exc
    if not token:
        raise GitHubWorkflowError("credential_unavailable", "GitHub release dispatch credential is not connected")
    return token


class ReleaseExecutor(Executor):
    def __init__(self, ops: OpsService, docker, approvals: Callable[[], Any], *, github: GitHubClient | None = None,
                 clock=lambda: datetime.now(timezone.utc)):
        self.ops, self.docker, self._approvals, self._clock = ops, docker, approvals, clock
        self.github = github or GitHubClient(_stored_dispatch_token, observe_as="github-release-dispatch")
        self._refused: dict[str, tuple[str, str]] = {}  # Jobs stopped before their container existed.
        self._script: tuple[tuple, bytes] | None = None  # The last one read, by (repository, path, commit).

    def kind(self) -> str:
        return RELEASE_EXECUTOR_KIND

    def readiness(self) -> str | None:
        return self.docker.readiness()

    def available(self) -> bool:
        return self.readiness() is None

    def execution_settings(self, spec=None, *, verify=False) -> dict:
        return self.docker.execution_settings(spec, verify=verify)

    # ── before the approval ──────────────────────────────────────────────
    def _deploy_operation(self, spec: dict):
        operation = self.ops.store.get_operation_by_slug(spec["deploy_operation"])
        if operation is None or not operation.enabled or operation.soft_deleted_at is not None:
            raise ExecutorError(f"deploy operation {spec['deploy_operation']} is unavailable or disabled")
        return operation

    def check_target(self, spec: dict, args: dict) -> None:
        self._deploy_operation(spec)

    def approval_source(self, spec: dict, args: dict) -> dict:
        """Freeze the source and production baseline for one end-to-end approval."""
        try:
            head = self.github.resolve_branch_head(spec["github_repository"], spec["canonical_branch"])
            self._read_script(spec, head)
        except GitHubWorkflowError as exc:
            raise ExecutorError(f"release source unavailable: {exc}") from exc
        operation = self._deploy_operation(spec)
        try:
            target = actions.validate_spec(operation.command_script)
        except ValueError as exc:
            raise ExecutorError(f"release deploy target invalid: {exc}") from exc
        if target.get("action") != "deploy_image":
            raise ExecutorError("release deploy operation does not target an image deploy")
        executor = self.ops._resolve_executor(operation.executor_kind)
        current = executor.inspect_target_image(target)
        if not current or not current.startswith("sha256:") or len(current) != 71:
            raise ExecutorError("production image identity is unavailable")
        # TASK-1518: never approve a release whose deploy would refuse on
        # configuration drift. Checked at the running ref, since the new
        # digest does not exist yet; the deploy re-checks at the built ref
        # under the target lock.
        executor.config_check(target)
        return {"expected_sha": head, "deploy_authorization": "after_verified_build",
                "expected_current_image_id": current, "deploy_operation_id": operation.id,
                "deploy_operation_version": operation.version,
                "deploy_operation_script_hash": operation.script_hash}

    def _read_script(self, spec: dict, sha: str) -> bytes:
        key = (spec["github_repository"], spec["script_path"], sha)
        if self._script is None or self._script[0] != key:
            script = self.github.file_bytes(*key)
            if not 0 < len(script) <= MAX_SCRIPT_BYTES:
                raise GitHubWorkflowError("github_contract", f"{spec['script_path']} is empty or too large")
            self._script = (key, script)
        return self._script[1]

    # ── starting the build ───────────────────────────────────────────────
    def preflight(self, snapshot: dict) -> None:
        self.docker._check_prerequisites(snapshot["execution"])
        try:
            self.github.token()
            self._read_script(snapshot["spec"], snapshot["release_source"]["expected_sha"])
        except GitHubWorkflowError as exc:
            raise ExecutorError(f"release source unavailable: {exc}") from exc

    def _command(self, job_id: str, snapshot: dict) -> list[str]:
        spec, args = snapshot["spec"], snapshot["resolved_args"]
        return ["--repository", spec["github_repository"], "--workflow", spec["workflow_path"].rsplit("/", 1)[-1],
                "--branch", spec["canonical_branch"], "--expected-sha", snapshot["release_source"]["expected_sha"],
                "--bump", args["bump"], "--release-task", args["release_task"],
                "--release-request-id", release_request_id(job_id)]

    def dispatch(self, *, job_id: str, snapshot: dict, **_kwargs) -> DispatchResult:
        """Any failure leaves the claimed job to :meth:`reconcile`, never to a second start."""
        try:
            self._authority(job_id, snapshot)
            token = self.github.token()
            script = self._read_script(snapshot["spec"], snapshot["release_source"]["expected_sha"])
        except ValueError as exc:
            self._refused[job_id] = ("release_authority_invalid", str(exc))
        except GitHubWorkflowError as exc:
            self._refused[job_id] = (f"preflight_{exc.code}", str(exc))
        else:
            try:
                self._start(job_id, snapshot, script, token)
            except Exception as exc:  # noqa: BLE001 - the container says what happened
                logger.warning("release %s did not start cleanly: %s: %s", job_id, type(exc).__name__, exc)
        return DispatchResult(host_unit_name=f"{view.RELEASE_UNIT_PREFIX}{job_id}")

    def _start(self, job_id: str, snapshot: dict, script: bytes, token: str) -> None:
        container = self.docker.client.containers.create(
            snapshot["execution"]["worker_image"], entrypoint=["python3", "-I", f"/{SCRIPT}"],
            command=self._command(job_id, snapshot), name=container_worker_name(job_id),
            stdin_open=True, user="65534:65534", working_dir="/", network_mode="bridge",
            cap_drop=["ALL"], security_opt=["no-new-privileges:true"], restart_policy={"Name": "no"},
            mem_limit="256m", pids_limit=32,
            log_config={"Type": "json-file", "Config": {"max-size": "5m", "max-file": "1"}},
            # Never a Compose target, whatever labels the image carries.
            labels={"com.docker.compose.project": "llm-bawt-ops-worker",
                    "com.docker.compose.service": "ops-release", OPS_JOB_LABEL: job_id})
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w") as tar:
            info = tarfile.TarInfo(SCRIPT)
            info.size, info.mode = len(script), 0o444
            tar.addfile(info, io.BytesIO(script))
        if not container.put_archive("/", archive.getvalue()):
            raise ExecutorError("the build script could not be placed in its container")
        # Attached before the start: shutting this connection down ends the
        # script's stdin (StdinOnce, which docker-py drops for detach=True), so
        # a token that was never sent can't leave it waiting.
        stream = container.attach_socket(params={"stdin": 1, "stream": 1})
        connection = getattr(stream, "_sock", stream)
        try:
            container.start()
            connection.sendall(f"{token}\n".encode())
        finally:
            try:
                connection.shutdown(socket.SHUT_WR)
            finally:
                stream.close()

    def _authority(self, job_id: str, snapshot: dict):
        """The release job, if its own approval covers build and deploy: an
        exact approved bot invocation, or an authenticated operator Run."""
        parent = self.ops.store.get_job(job_id)
        if (parent is None or snapshot["spec"].get("action") != RELEASE_ACTION
                or parent.operation_slug != snapshot["operation"]["slug"]
                or canonical_json(_loads(parent.invocation_snapshot_json)) != canonical_json(snapshot)):
            raise ValueError("the release job differs from what is running")
        request = self._approvals().requests.get_request(parent.approval_request_id) if parent.approval_request_id else None
        if (request is None or request.status != REQ_APPROVED or request.operations_snapshot_json is None
                or canonical_json(_loads(request.operations_snapshot_json)) != canonical_json(snapshot)
                or request.user_id != parent.caller_user_id or request.turn_id != parent.caller_turn_id):
            raise ValueError("the release has no matching build-and-deploy approval")
        by_bot = (request.request_kind == KIND_MCP and request.tool_name == "ops_run"
                  and request.bot_id == parent.caller_bot_id and parent.caller_backend != "http-operator")
        if not (by_bot or operator_authority_matches(request, parent)):
            raise ValueError("the release has no matching build-and-deploy approval")
        args = _loads(request.tool_arguments_json)
        if (args.get("operation") != parent.operation_slug
                or canonical_json(args.get("args") or {}) != canonical_json(snapshot.get("input_args") or {})):
            raise ValueError("the approved arguments differ from the release job's")
        return parent

    # ── following it ─────────────────────────────────────────────────────
    def reconcile(self, *, job_id: str, snapshot: dict, **_kwargs) -> ReconcileResult:
        try:
            return self._reconcile(job_id, snapshot)
        except ExecutorError:
            raise
        except Exception as exc:
            logger.exception("release reconcile failed for job %s", job_id)
            raise ExecutorError(f"release status unavailable: {type(exc).__name__}: {exc}") from exc

    def _reconcile(self, job_id: str, snapshot: dict) -> ReconcileResult:
        summary: dict[str, Any] = {"schema": view.RELEASE_OUTPUT_SCHEMA, "state": "dispatching_build",
                                   "rerun_count": 0, "events": [], "error_code": None, "error_text": None}
        # The last pass's run, for when the container that printed it is gone.
        recorded = _loads(self.ops.store.get_job(job_id).progress_json)
        summary |= {key: recorded[key] for key in _RUN_FIELDS if key in recorded}
        started = None
        try:
            container = self.docker._get_worker(container_worker_name(job_id))
            lines: list[dict] = []
            if container is not None:
                container.reload()
                lines = self._output(container)
                started = container.attrs["State"].get("StartedAt") if container.status != "created" else None
                self._read_steps(summary, lines)
            # The child job comes first: once it exists it decides, whatever became of the container.
            child = self.ops.store.get_job_by_key(f"release-deploy:{job_id}")
            if child is None:
                if container is None and job_id in self._refused:
                    raise _End(view.BUILD_FAILED_SAFE, *self._refused.pop(job_id))
                ended = self._build_ended(container, lines, snapshot)
                if not ended:
                    return ReconcileResult(JOB_RUNNING, started_at=started, progress=summary)
                child = self._deploy(job_id, snapshot, summary, ended)
            self._follow_deploy(job_id, snapshot, summary, child)
        except _Later as later:
            summary |= {"error_code": later.code, "error_text": later.text}
            return ReconcileResult(JOB_RUNNING, started_at=started, progress=summary)
        except _End as end:
            at = end.at or self._clock().isoformat()
            text = end.text
            if end.recover or end.check:
                step = (self._recovery(job_id, snapshot, summary) if end.recover else
                        f"Check what production runs; if it is not {summary['tag']} ({summary['digest']}), run "
                        f"{snapshot['spec']['deploy_operation']} with workflow_run_id={summary['github_run_id']}.")
                text = f"{(text or '').rstrip('. ')}. {step}"
            summary |= {"state": end.state, "error_code": end.code, "error_text": text}
            summary["events"].append({"at": at, "event": "finished", "state": end.state, "message": text or ""})
            state = _JOB_STATES[end.state]
            return ReconcileResult(state, {JOB_SUCCEEDED: 0, JOB_FAILED: 1}.get(state),
                                   json.dumps(summary, sort_keys=True), text, started, at)
        return ReconcileResult(JOB_RUNNING, started_at=started, progress=summary)

    @staticmethod
    def _output(container) -> list[dict]:
        """The script's JSON lines. stderr is never read: it is not written to be shown."""
        lines = []
        for raw in container.logs(stdout=True, stderr=False).decode(errors="replace").splitlines():
            line = _loads(raw) if raw.startswith("{") else {}
            if isinstance(line.get("at"), str):
                lines.append(line)
        return lines

    @staticmethod
    def _read_steps(summary: dict, lines: list[dict]) -> None:
        for line in lines:
            for key in _RUN_FIELDS:
                summary[key] = line.get(key)
            if "outcome" not in line:
                summary["state"] = line.get("state") or summary["state"]
                summary["events"].append({key: line.get(key) for key in ("at", "event", "state", "message")})

    def _build_ended(self, container, lines: list[dict], snapshot: dict) -> datetime | None:
        """When the build finished, or None while it runs; every other ending raises."""
        if container is None:
            raise _End(view.LOST, "build_container_missing",
                       "the container following the build is gone, so its outcome is unknown", recover=True)
        status, state = container.status, container.attrs["State"]
        if status == "created":
            # Unforced: Docker refuses if the start is only slow, and the next pass sees it running.
            container.remove(v=False, force=False)
            raise _End(view.BUILD_FAILED_SAFE, "build_not_started",
                       "the build script never started, so nothing was released; a new release is safe")
        outcome = lines[-1] if lines and "outcome" in lines[-1] else None
        if status not in ("exited", "dead"):
            limit = timedelta(seconds=snapshot["execution"]["timeout_seconds"])
            if self._clock() - datetime.fromisoformat(state["StartedAt"]) > limit:
                container.kill()
                raise _End(view.LOST, "build_timeout", "the build script ran past its time limit", recover=True)
            return None
        if outcome is None:
            raise _End(view.LOST, "build_script_died", f"the build script ended without a result "
                       f"(exit code {state.get('ExitCode')})", at=state["FinishedAt"], recover=True)
        if outcome["outcome"] != "built":
            ending = _OUTCOMES.get(outcome["outcome"], view.LOST)
            code = outcome.get("error_code")
            # A receipt naming another release says nothing about this one's image.
            raise _End(ending, code, outcome.get("error_text"), at=outcome["at"],
                       recover=ending == view.LOST and code != "receipt_identity")
        if not str(outcome.get("github_run_id") or "").isdigit():
            raise _End(view.LOST, "build_result_invalid", "the finished build names no GitHub run", at=outcome["at"],
                       recover=True)
        return datetime.fromisoformat(state["FinishedAt"])

    # ── deploying what it built ──────────────────────────────────────────
    def _deploy(self, job_id: str, snapshot: dict, summary: dict, ended: datetime):
        """The child deploy job, created at most once: its key is the release job's id."""
        summary["state"] = view.BUILD_COMPLETE
        source, slug = snapshot["release_source"], snapshot["spec"]["deploy_operation"]
        try:
            parent = self._authority(job_id, snapshot)
        except ValueError as exc:
            raise _End(view.DEPLOY_DECLINED, "release_authority_invalid", str(exc), recover=True) from exc
        run_id = str(summary["github_run_id"])
        try:
            ignore_call = {IGNORE_LIVE_CALL: True} if snapshot.get(IGNORE_LIVE_CALL) else {}
            prepared = self.ops.prepare_invocation(slug, {"workflow_run_id": run_id, **ignore_call})
            release = prepared["release"]
            if release["release_request_id"] != release_request_id(job_id):
                raise _End(view.LOST, "deploy_binding_mismatch", f"run {run_id} was built for another release")
            if release["trigger_sha"] != source["expected_sha"]:
                raise _End(view.LOST, "deploy_binding_mismatch", f"run {run_id} did not build the approved commit")
            operation = prepared["operation"]
            if (operation["id"], operation["version"], operation["script_hash"]) != (
                    source["deploy_operation_id"], source["deploy_operation_version"],
                    source["deploy_operation_script_hash"]):
                raise _End(view.DEPLOY_DECLINED, "deploy_operation_changed",
                           "the deploy operation changed after the approval", recover=True)
            if release["expected_current_image_id"] != source["expected_current_image_id"]:
                raise _End(view.DEPLOY_DECLINED, "production_baseline_moved",
                           "production changed after the approval", recover=True)
            self.ops.dispatch_job(
                operation_slug=slug, args=prepared["input_args"], idempotency_key=f"release-deploy:{job_id}",
                approved_snapshot=prepared, caller_actor=f"release:{job_id}", caller_bot_id=parent.caller_bot_id,
                caller_user_id=parent.caller_user_id, caller_turn_id=parent.caller_turn_id,
                caller_session_key=parent.caller_session_key, caller_backend="ops-release",
                approval_request_id=parent.approval_request_id)
        except OpsDispatchError as exc:
            if (child := self.ops.store.get_job_by_key(f"release-deploy:{job_id}")) is not None:
                return child
            if exc.code in _DEPLOY_REFUSALS or self._clock() - ended >= RETRY_WINDOW:
                raise _End(view.DEPLOY_DECLINED, f"deploy_{exc.code}"[:64], str(exc), recover=True) from exc
            raise _Later(exc.code, str(exc)) from exc
        return self.ops.store.get_job_by_key(f"release-deploy:{job_id}")

    def _follow_deploy(self, job_id: str, snapshot: dict, summary: dict, child) -> None:
        """Returns while the deploy runs; its ending raises."""
        approved, parent = _loads(child.invocation_snapshot_json), self.ops.store.get_job(job_id)
        release = approved.get("release") or {}
        if (child.operation_slug != snapshot["spec"]["deploy_operation"]
                or child.approval_request_id != parent.approval_request_id
                or release.get("release_request_id") != release_request_id(job_id)):
            raise _End(view.LOST, "deploy_job_mismatch", "the deploy job differs from the one this release approved")
        summary |= {key: release[key] for key in ("version", "tag", "digest", "image_repository", "source_sha")}
        summary |= {"github_run_id": release["workflow_run_id"], "github_run_url": release["workflow_run_url"],
                    "github_run_attempt": int(release["workflow_run_attempt"] or 1),
                    "state": view.DEPLOYING, "deploy_job_id": child.id}
        summary["events"].append({"at": _iso(child.submitted_at), "event": "deploy_started", "state": view.DEPLOYING,
                                  "message": f"deploying {release['tag']}"})
        if child.state not in JOB_TERMINAL_STATES:
            self.ops.get_job_status(child.id)
            child = self.ops.store.get_job(child.id)
        if child.state not in JOB_TERMINAL_STATES:
            if waiting := child.error_text or _loads(child.progress_json).get("detail"):
                raise _Later("live_call" if waiting == call_guard.WAITING else "deploy_waiting", waiting)
            return
        self._deploy_ended(child, approved)

    def _deploy_ended(self, child, approved: dict) -> None:
        record, at = parse_deployment(child.output_tail), _iso(child.finished_at)
        if child.state == JOB_SUCCEEDED and child.exit_code == 0:
            if problem := self._deployment_problem(record, approved):
                raise _End(view.LOST, "deploy_verification_failed", problem, at=at, check=True)
            executor = self.ops._resolve_executor(approved["execution"]["executor_kind"])
            try:
                current = executor.inspect_target_image(approved["spec"])
                health = executor.inspect_target_health(approved["spec"])
            except ExecutorError as exc:
                if self._clock() - datetime.fromisoformat(at) >= RETRY_WINDOW:
                    raise _End(view.LOST, "deploy_inspection_timeout",
                               "the deploy succeeded but production could not be inspected", check=True) from exc
                raise _Later("deploy_inspection", str(exc)) from exc
            if current != record["deployed"].get("image_id") or health != "healthy":
                raise _End(view.LOST, "deploy_verification_failed",
                           f"after the deploy, production runs {current} and is {health}", at=at, check=True)
            raise _End(view.DEPLOYED, at=at)
        text = (record or {}).get("error") or child.error_text or f"deploy job {child.state}"
        if child.state in (JOB_FAILED, JOB_CANCELLED) and child.dispatched_at is None:
            raise _End(view.DEPLOY_DECLINED, "deploy_interlocked", text, at=at, recover=True)
        if child.state != JOB_FAILED:
            raise _End(view.LOST, f"deploy_{child.state}"[:64], text, at=at, check=True)
        # The worker reports failure only for a known outcome, but "restored"
        # is true only if it verified the old container healthy.
        if not record or record.get("action") != "deploy":
            raise _End(view.LOST, "deploy_receipt_missing", "the failed deploy left no validated outcome", at=at,
                       check=True)
        if record.get("restored") is True:
            raise _End(view.DEPLOY_RESTORED, "deploy_restored", text, at=at, recover=True)
        if record.get("phase") == "persist-pin" and record.get("deployed"):
            # TASK-3292: the new image is live and verified; only the .env pin
            # failed. The worker's repair instruction stays visible.
            raise _End(view.LOST, "deploy_pin_not_persisted", text, at=at)
        if record.get("phase") not in {"init", "inspect", "verify-image", "create"}:
            raise _End(view.LOST, "deploy_outcome_unknown",
                       "the deploy failed after production may have changed, without a verified restore", at=at,
                       check=True)
        raise _End(view.DEPLOY_DECLINED, "deploy_refused_unchanged", text, at=at, recover=True)

    @staticmethod
    def _deployment_problem(record: dict | None, approved: dict) -> str | None:
        """Why the worker's own record does not prove this release is live."""
        release = approved["release"]
        if not record or record.get("phase") != "done" or record.get("action") != "deploy":
            return "the deploy job has no complete deployment record"
        deployed, health = record.get("deployed") or {}, record.get("health") or {}
        if deployed.get("image_ref") != release["image_ref"]:
            return "the deployed image differs from the verified digest"
        labels, baked = deployed.get("release") or {}, health.get("release") or {}
        want = (release["version"], release["source_sha"], release["workflow_run_id"])
        if tuple(str(labels.get(key) or "") for key in ("version", "source_sha", "workflow_run_id")) != want:
            return "the deployed image carries another release's labels"
        if health.get("status") != "healthy" or tuple(
                str(baked.get(key) or "") for key in ("version", "sourceSha", "workflowRunId")) != want:
            return "the deploy worker did not see production healthy on this release"
        return None

    def _recovery(self, job_id: str, snapshot: dict, summary: dict) -> str:
        """The one step that deploys this build without building it again."""
        slug, run_id = snapshot["spec"]["deploy_operation"], str(summary.get("github_run_id") or "")
        if not run_id.isdigit():
            return (f'Find the run titled "Release frontend {release_request_id(job_id)}" on GitHub; if it finished, '
                    f"run {slug} with its workflow_run_id. If there is none, a new release is safe.")
        step = f"run {slug} with workflow_run_id={run_id}"
        try:
            target = actions.validate_spec(self._deploy_operation(snapshot["spec"]).command_script)
            built = self.ops.release_verifier.verify(target, {"workflow_run_id": run_id})
        except (ExecutorError, ReleaseVerificationError, ValueError):
            return f"Once run {run_id} has finished successfully, {step} to deploy it."
        return f"{built['tag']} is built ({built['digest']}). To deploy it, {step}."


def build_ops_service(config, store: OpsStore | None = None, *, approvals: Callable[[], Any]) -> OpsService:
    """The ops service with every executor.

    ``approvals`` returns the approval store, so building or dispatching never
    imports the app's FastAPI wiring (TASK-1220).
    """
    service = OpsService(store or OpsStore(config))
    service.register_executor(ReleaseExecutor(service, service._resolve_executor("docker"), approvals))
    # Only an installation that runs test suites has the test-runner image.
    if TestRunExecutor.configured():
        service.register_executor(TestRunExecutor())
    # TASK-1489: the operator freeze writes gates on the ops store's database.
    service.register_executor(FreezeExecutor(service.store.engine))
    return service


__all__ = ["ReleaseExecutor", "build_ops_service"]
