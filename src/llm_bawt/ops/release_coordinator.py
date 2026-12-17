"""Durable BawtHub release state machine (TASK-1030).

One ``bawthub.release-prod`` ops job owns one ``ops_release_runs`` row. The
independent ops reconciler's per-job pass calls :meth:`ReleaseCoordinator.pump`
through the release executor; MCP ``ops_job_status``, the HTTP API and the
continuation outbox only read the job (TASK-1169 S1d). A pump is cheap when
nothing is due (``next_check_at`` throttle) and claim-fenced when something is,
so any number of passes in any number of processes advance exactly one release
safely.

Invariants (each has a regression test in tests/test_release_coordinator.py):

* Preflight resolves *remote* branch heads only. A bot's or echo's local clone
  is never consulted (the v0.1.62 incident).
* Intent is recorded before every external side effect (dispatch, re-run,
  approval request, child deploy). A crash replays reads, never mutations: a
  workflow is dispatched at most once per release, a partial run is recovered
  with "Re-run all jobs" on the SAME run (no second version bump), and the
  child deploy is keyed by a deterministic idempotency key.
* A build-and-deploy approval or authenticated operator Run delegates only a
  verified, baseline-matching child deploy. Older build-only and unauthenticated
  legacy HTTP runs still need a second card; their authority is never promoted.
* Anything ambiguous ends in ``lost_requires_inspection``; nothing is retried
  blindly past its phase deadline.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from typing import Any

from ..approval_models import KIND_MCP, REQ_APPROVED, REQ_EXPIRED, REQ_PENDING
from .executor import ExecutorError, ReconcileResult
from . import tenant_pins
from .github_workflow import GitHubWorkflowError, GitHubWorkflowGateway
from .image_deploy import parse_deployment
from .models import (JOB_CANCELLED, JOB_FAILED, JOB_LOST, JOB_QUEUED, JOB_RUNNING, JOB_SUCCEEDED,
                     JOB_TERMINAL_STATES)
from .release import DEPLOYABLE_RECEIPT_STATUSES, RECEIPT_SCHEMA
from .release_models import (RELEASE_AWAITING_DEPLOY_APPROVAL, RELEASE_BUILD_CANCELLED, RELEASE_BUILD_COMPLETE,
                             RELEASE_BUILD_FAILED_SAFE, RELEASE_BUILD_PARTIAL, RELEASE_BUILDING,
                             RELEASE_DEPLOY_DECLINED, RELEASE_DEPLOY_FAILED_RESTORED, RELEASE_DEPLOYED,
                             RELEASE_DEPLOYING, RELEASE_DISPATCHING_BUILD, RELEASE_LOST,
                             RELEASE_PREFLIGHT, RELEASE_TERMINAL_STATES, ReleaseRun)
from .release_spec import workflow_file
from .release_store import ReleaseStore
from .service import OpsDispatchError
from .validation import canonical_json

logger = logging.getLogger(__name__)

RELEASE_OUTPUT_SCHEMA = "llm-bawt.ops.release/v1"
DEPLOY_TOOL_NAME = "ops_release_deploy"

PREFLIGHT_WINDOW = timedelta(minutes=15)
CORRELATION_WINDOW = timedelta(minutes=5)
CORRELATION_SLACK = timedelta(seconds=60)
BUILD_WINDOW = timedelta(hours=8)
RECEIPT_GRACE = timedelta(minutes=2)
RERUN_REGISTRATION_WINDOW = timedelta(minutes=10)
DEPLOY_PREP_WINDOW = timedelta(minutes=30)
DEPLOY_APPROVAL_WINDOW = timedelta(hours=24)
MAX_RERUNS = 2
CLAIM_LEASE_SECONDS = 120
MAX_STEPS_PER_PUMP = 6

POLL_CORRELATE = 5
POLL_BUILD = 20
POLL_APPROVAL = 5
POLL_DEPLOY = 5
BACKOFF_TRANSIENT = 30
BACKOFF_DEPLOY_PREP = 60

_SHA = re.compile(r"^[0-9a-f]{40}$")
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_VERSION = re.compile(r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
# Definitive refusals from OpsService.dispatch_job: nothing was created.
_DEPLOY_REFUSALS = {"operation_disabled", "operation_not_found", "operation_changed", "snapshot_invalid", "args_invalid"}
_BINDING_KEYS = ("workflow_run_id", "workflow_run_attempt", "source_sha", "version", "tag", "digest",
                 "image_repository")

_STATE_MESSAGES = {
    RELEASE_PREFLIGHT: "resolving remote branch heads",
    RELEASE_DISPATCHING_BUILD: "release workflow dispatched; correlating the GitHub run",
    RELEASE_BUILDING: "GitHub release workflow running",
    RELEASE_BUILD_PARTIAL: "release run partial; re-running all jobs on the same run",
    RELEASE_BUILD_COMPLETE: "build verified; preparing the authorized deploy",
    RELEASE_AWAITING_DEPLOY_APPROVAL: "build verified; waiting for the deploy approval in BawtHub Approvals",
    RELEASE_DEPLOYING: "deploy approved; production image deploy running",
    RELEASE_DEPLOYED: "deployed and verified",
    RELEASE_BUILD_FAILED_SAFE: "release failed before anything was pushed; a new release is safe",
    RELEASE_BUILD_CANCELLED: "release run cancelled before anything was pushed; not re-run",
    RELEASE_DEPLOY_FAILED_RESTORED: "deploy failed; production remains on the previous image",
    RELEASE_DEPLOY_DECLINED: "build verified but not deployed",
    RELEASE_LOST: "outcome uncertain; inspect the run before any new release",
}


# TASK-3390: a same-SHA re-run only helps an infrastructure failure. A failed
# step whose name is none of these (typecheck, tests, contract checks,
# validation) fails the same way every time, so the release ends instead.
_INFRA_STEP = re.compile(
    r"set up job|complete job|check ?out|log ?in\b|docker config|cache|download|upload|"
    r"install|registry|push|pull|builder|qemu|buildx", re.IGNORECASE)
# The receipt job fails by design whenever the release is not complete.
_RECEIPT_JOB = re.compile(r"\breceipt\b", re.IGNORECASE)


def deterministic_failure(jobs: list[dict]) -> dict | None:
    """First failed non-infrastructure step of an attempt, or None.

    A failed job with no failed step (runner lost, shutdown signal) and a
    failed checkout/registry/upload step are infrastructure: re-runnable.
    """
    for job in jobs:
        name = str(job.get("name") or "")
        if job.get("conclusion") != "failure" or _RECEIPT_JOB.search(name):
            continue
        for step in job.get("steps") or []:
            step_name = str(step.get("name") or "")
            if step.get("conclusion") == "failure" and not _INFRA_STEP.search(step_name):
                return {"job": name, "step": step_name}
    return None


_TAG_JOB = re.compile(r"version \+ tag|atomic push", re.IGNORECASE)


def _tag_job_never_ran(jobs: list[dict]) -> bool:
    """GitHub's job listing shows the tag job never ran a single step.

    A tag job cancelled while still waiting on its needs gets conclusion
    ``cancelled`` and no steps, as in run 50078182257 attempt 1.
    """
    tag = [job for job in jobs if _TAG_JOB.search(str(job.get("name") or ""))]
    return len(tag) == 1 and tag[0].get("conclusion") in ("skipped", "cancelled") and all(
        step.get("conclusion") in (None, "skipped") for step in tag[0].get("steps") or [])


def _nothing_pushed(receipt: dict | None, jobs: list[dict] | None = None) -> bool:
    """The receipt proves the tag job never started (so never pushed).

    Only ``skipped`` proves it. A ``cancelled`` tag job may have pushed before
    the cancel stopped its version-part upload, so an empty ``repos`` proves
    nothing there (Codex, TASK-3390) unless the job listing shows it never
    ran a step.
    """
    listing = jobs
    if not isinstance(receipt, dict):
        return False
    jobs = receipt.get("jobs") if isinstance(receipt.get("jobs"), dict) else {}
    if receipt.get("repos"):
        return False
    release = jobs.get("release")
    return release == "skipped" or (release == "cancelled" and _tag_job_never_ran(listing or []))


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _aware(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _parse_time(raw: Any) -> datetime | None:
    if not raw:
        return None
    try:
        return _aware(datetime.fromisoformat(str(raw).replace("Z", "+00:00")))
    except ValueError:
        return None


def _iso(value: datetime | None) -> str | None:
    value = _aware(value)
    return value.isoformat() if value else None


def _loads(raw: str | None) -> dict:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


class _ClaimLost(Exception):
    """Another pump owns the release now; stop without touching it."""


class ReleaseCoordinator:
    """Advances release rows; every step is a claim-fenced CAS transition."""

    def __init__(
        self,
        *,
        releases: ReleaseStore,
        ops: Any,
        gateway: GitHubWorkflowGateway,
        approvals: Callable[[], Any],
        publisher: Callable[[dict], None] | None = None,
        clock: Callable[[], datetime] = _utcnow,
    ):
        self.releases = releases
        self.ops = ops
        self.gateway = gateway
        self._approvals = approvals
        self._publisher = publisher
        self._clock = clock
        self._handlers = {
            RELEASE_PREFLIGHT: self._preflight,
            RELEASE_DISPATCHING_BUILD: self._correlate,
            RELEASE_BUILDING: self._building,
            RELEASE_BUILD_PARTIAL: self._partial,
            RELEASE_BUILD_COMPLETE: self._request_deploy,
            RELEASE_AWAITING_DEPLOY_APPROVAL: self._await_approval,
            RELEASE_DEPLOYING: self._deploying,
        }

    # ── entry points ─────────────────────────────────────────────────────
    def create_for_job(self, job_id: str, snapshot: dict) -> ReleaseRun:
        """Idempotent; no remote side effect (safe to repeat on recovery)."""
        spec, args = snapshot["spec"], snapshot["resolved_args"]
        return self.releases.create(
            parent_job_id=job_id,
            release_task=args["release_task"],
            bump=args.get("bump", "patch"),
            github_repository=spec["github_repository"],
            workflow_path=spec["workflow_path"],
            canonical_branch=spec["canonical_branch"],
        )

    def pump(self, job_id: str, snapshot: dict) -> ReconcileResult:
        row = self.releases.get_by_parent_job(job_id) or self.create_for_job(job_id, snapshot)
        if row.state in RELEASE_TERMINAL_STATES:
            return self.result(row)
        now = self._clock()
        due = _aware(row.next_check_at)
        if due is not None and due > now:
            return self.result(row)
        claimed = self.releases.claim(row.id, lease_seconds=CLAIM_LEASE_SECONDS)
        if claimed is None:
            return self.result(self.releases.get(row.id) or row)
        token = claimed.claim_token
        delay: float = BACKOFF_TRANSIENT
        row = claimed
        owned = True
        try:
            for _ in range(MAX_STEPS_PER_PUMP):
                delay = self._step(row, token, snapshot)
                fresh = self.releases.get(row.id)
                if fresh is None or fresh.state in RELEASE_TERMINAL_STATES or delay > 0:
                    break
                if not self.releases.renew_claim(row.id, token, lease_seconds=CLAIM_LEASE_SECONDS):
                    owned = False
                    break
                row = fresh
        except _ClaimLost:
            owned = False
        finally:
            if owned:
                self.releases.release_claim(
                    row.id, token, next_check_at=self._clock() + timedelta(seconds=max(delay, 0))
                )
        return self.result(self.releases.get(row.id) or row)

    def _step(self, row: ReleaseRun, token: str, snapshot: dict) -> float:
        handler = self._handlers.get(row.state)
        if handler is None:
            return BACKOFF_TRANSIENT
        try:
            return handler(row, token, snapshot)
        except GitHubWorkflowError as exc:
            # Reads after dispatch: GitHub being unreachable/forbidden does not
            # change what already happened remotely. Retry until the phase
            # deadline, then declare the outcome unknown.
            # The handler may have persisted a new phase deadline before a
            # later read failed (notably rerun registration -> receipt fetch).
            row = self.releases.get(row.id) or row
            deadline = _aware(row.phase_deadline_at)
            if deadline is not None and self._clock() >= deadline:
                return self._end(row, token, RELEASE_LOST, f"github_{exc.code}"[:64], str(exc))
            self._record_error(row, token, exc.code, str(exc))
            return BACKOFF_TRANSIENT

    # ── preflight → dispatch ─────────────────────────────────────────────
    def _preflight(self, row: ReleaseRun, token: str, snapshot: dict) -> float:
        now = self._clock()
        within = now < _aware(row.created_at) + PREFLIGHT_WINDOW
        try:
            expected_sha = self.gateway.resolve_branch_head(row.github_repository, row.canonical_branch)
        except GitHubWorkflowError as exc:
            if exc.retryable and within:
                self._record_error(row, token, exc.code, str(exc))
                return BACKOFF_TRANSIENT
            return self._end(row, token, RELEASE_BUILD_FAILED_SAFE, f"preflight_{exc.code}"[:64], str(exc))
        approved = snapshot.get("release_source") or {}
        if expected_sha != approved.get("expected_sha"):
            return self._end(row, token, RELEASE_BUILD_FAILED_SAFE, "approved_source_moved",
                             "BawtHub remote branch moved after build approval; request a fresh approval")
        stale = self._tenant_pin_errors(row, token, expected_sha)
        if stale:
            return self._end(row, token, RELEASE_BUILD_FAILED_SAFE, "tenant_pins_stale",
                             "Tenant image pins are stale; release not dispatched.\n" + "\n".join(stale))
        inputs = {
            "expected_sha": expected_sha,
            "bump": row.bump,
            "release_task": row.release_task,
            "release_request_id": row.release_request_id,
        }
        spec = snapshot["spec"]
        parent = self.ops.store.get_job(row.parent_job_id) if self.ops is not None else None
        plan = {
            "expected_sha": expected_sha,
            "deploy_authorization": (approved.get("deploy_authorization")
                                     if parent is not None and parent.caller_backend != "http-operator" else None),
            "expected_current_image_id": approved.get("expected_current_image_id"),
            "inputs": inputs,
            "image_repository": spec["image_repository"],
            "deploy_operation": spec["deploy_operation"],
            "workflow_file": workflow_file(row.workflow_path),
        }
        # Intent first: from here on a crash correlates, it never redispatches.
        row = self._move(row, token, RELEASE_DISPATCHING_BUILD, "release.dispatch_intent",
                         detail={"expected_sha": expected_sha},
                         release_plan_json=plan, dispatch_started_at=now,
                         phase_deadline_at=now + CORRELATION_WINDOW, error_code=None, error_text=None)
        try:
            self.gateway.dispatch_workflow(row.github_repository, plan["workflow_file"],
                                           row.canonical_branch, inputs)
        except GitHubWorkflowError as exc:
            if not exc.retryable:
                # GitHub refused the dispatch (4xx / no credential): nothing started.
                return self._end(row, token, RELEASE_BUILD_FAILED_SAFE, f"dispatch_{exc.code}"[:64], str(exc))
            self._note(row, token, "release.dispatch_uncertain", {"code": exc.code, "error": str(exc)},
                       error_code="dispatch_uncertain", error_text=str(exc))
            return POLL_CORRELATE
        self._note(row, token, "release.dispatched", {"inputs": inputs})
        return POLL_CORRELATE

    def _tenant_pin_errors(self, row: ReleaseRun, token: str, sha: str) -> list[str]:
        """TASK-3392: the Gates job's tenant-pin step, run before dispatch. Only a
        definite stale verdict refuses; an unreadable check is left to the workflow."""
        repo = row.github_repository
        read_file = getattr(self.gateway, "read_file", None)
        changed_files = getattr(self.gateway, "changed_files", None)
        if read_file is None or changed_files is None:
            return []
        try:
            errors = tenant_pins.check(
                lambda path: read_file(repo, path, sha),
                lambda base: changed_files(repo, base, sha),
                repo,
            )
        except GitHubWorkflowError as exc:
            self._note(row, token, "release.tenant_pins_unchecked", {"code": exc.code, "error": str(exc)})
            return []
        return errors or []

    def _correlate(self, row: ReleaseRun, token: str, snapshot: dict) -> float:
        plan = _loads(row.release_plan_json)
        started = _aware(row.dispatch_started_at) or _aware(row.created_at)
        runs = self.gateway.find_correlated_runs(
            row.github_repository, plan.get("workflow_file") or workflow_file(row.workflow_path),
            row.canonical_branch, row.release_request_id, created_after=started - CORRELATION_SLACK)
        if len(runs) > 1:
            return self._end(row, token, RELEASE_LOST, "correlation_ambiguous",
                             f"{len(runs)} workflow runs carry {row.release_request_id}",
                             detail={"run_ids": [str(r.get("id")) for r in runs][:10]})
        if len(runs) == 1:
            run = runs[0]
            attempt = int(run.get("run_attempt") or 1)
            plan["confirmed_build_attempt"] = attempt
            build_started = _parse_time(run.get("run_started_at")) or _parse_time(run.get("created_at")) or started
            self._move(row, token, RELEASE_BUILDING, "release.run_correlated",
                       detail={"run_id": str(run.get("id")), "url": run.get("html_url")},
                       github_run_id=str(run["id"]), github_run_attempt=attempt,
                       github_run_url=run.get("html_url") or None, release_plan_json=plan,
                       phase_deadline_at=min(build_started, self._clock()) + BUILD_WINDOW,
                       error_code=None, error_text=None)
            return 0
        if self._clock() >= _aware(row.phase_deadline_at):
            return self._end(row, token, RELEASE_LOST, "correlation_timeout",
                             "no workflow run carrying this release id appeared after dispatch")
        return POLL_CORRELATE

    # ── building / partial ───────────────────────────────────────────────
    def _building(self, row: ReleaseRun, token: str, snapshot: dict) -> float:
        now = self._clock()
        plan = _loads(row.release_plan_json)
        expected = int(row.github_run_attempt or 1)
        deadline = _aware(row.phase_deadline_at)
        # Older initial builds cleared their deadline; restore a durable bound
        # before any read, so an outage cannot leave them polling forever.
        if deadline is None:
            started = _aware(row.dispatch_started_at) or _aware(row.created_at)
            deadline = started + (RERUN_REGISTRATION_WINDOW if row.rerun_count else BUILD_WINDOW)
            row = self._note(row, token, "release.deadline_recovered", phase_deadline_at=deadline)
        run = self.gateway.get_run(row.github_repository, row.github_run_id)
        attempt = int(run.get("run_attempt") or 1)
        if attempt < expected:
            return self._await_rerun(row, token, run)
        if plan.get("confirmed_build_attempt") != attempt:
            if row.rerun_count and plan.get("confirmed_build_attempt") is None:
                # GitHub can retain an earlier attempt's start time. A new
                # attempt's budget must not predate its durable rerun intent.
                started = deadline - RERUN_REGISTRATION_WINDOW
                remote_started = _parse_time(run.get("run_started_at"))
                if remote_started is not None:
                    started = max(started, remote_started)
            elif attempt > expected:
                started = _parse_time(run.get("run_started_at")) or now
            else:
                started = deadline - BUILD_WINDOW
            deadline = min(started, now) + BUILD_WINDOW
            plan["confirmed_build_attempt"] = attempt
            event = "release.attempt_adopted" if attempt > expected else "release.build_attempt_confirmed"
            row = self._note(row, token, event, {"from": expected, "to": attempt},
                             github_run_attempt=attempt, release_plan_json=plan,
                             phase_deadline_at=deadline)
        # Always read once even past the deadline: a completed run may have
        # succeeded while this coordinator was down. Never repeat a mutation.
        if run.get("status") != "completed":
            if now >= deadline:
                return self._end(row, token, RELEASE_LOST, "build_timeout",
                                 f"run attempt {attempt} not completed within {BUILD_WINDOW}")
            return POLL_BUILD
        completed = _parse_time(run.get("updated_at"))
        if completed is not None and completed + RECEIPT_GRACE > deadline:
            deadline = completed + RECEIPT_GRACE
            row = self._note(row, token, "release.receipt_grace", phase_deadline_at=deadline)
        conclusion = run.get("conclusion")
        try:
            receipt = self.gateway.download_release_receipt(row.github_repository, row.github_run_id, attempt)
        except GitHubWorkflowError as exc:
            if exc.retryable:
                raise
            if exc.code != "receipt_missing":
                return self._end(row, token, RELEASE_LOST, exc.code[:64], str(exc))
            completed = _parse_time(run.get("updated_at"))
            if completed is not None and now - completed < RECEIPT_GRACE:
                return POLL_BUILD  # artifact listing can lag a just-completed run
            if conclusion == "success":
                return self._end(row, token, RELEASE_LOST, "receipt_missing",
                                 "successful run published no release receipt")
            # The receipt job never ran: a same-run re-run can still finish it.
            return self._failed_or_partial(row, token, attempt, conclusion, "no receipt for this attempt")
        plan = _loads(row.release_plan_json)
        problem = self._receipt_identity_problem(row, plan, receipt, attempt)
        if problem:
            return self._end(row, token, RELEASE_LOST, "receipt_identity", problem)
        status = receipt.get("status")
        if status in DEPLOYABLE_RECEIPT_STATUSES:
            if conclusion != "success":
                return self._end(row, token, RELEASE_LOST, "receipt_conclusion_mismatch",
                                 f"receipt {status} but run concluded {conclusion}")
            problem = self._receipt_structure_problem(receipt, plan)
            if problem:
                return self._end(row, token, RELEASE_LOST, "receipt_invalid", problem)
            self._move(row, token, RELEASE_BUILD_COMPLETE, "release.build_verified",
                       detail={"status": status, "version": receipt["version"], "digest": receipt["digest"]},
                       source_sha=receipt["source_sha"], version=receipt["version"], tag=receipt["tag"],
                       digest=receipt["digest"], image_repository=receipt["image_repository"],
                       receipt_json=receipt, receipt_verified_at=now, deployable=True,
                       phase_deadline_at=now + DEPLOY_PREP_WINDOW, error_code=None, error_text=None)
            return 0
        if status == "partial":
            return self._failed_or_partial(row, token, attempt, conclusion, "receipt status partial",
                                           receipt=receipt)
        if status == "failed_safe":
            return self._failed_safe(row, token, attempt, conclusion, receipt)
        return self._end(row, token, RELEASE_LOST, "receipt_status_unknown", f"receipt status {status!r}")

    def _await_rerun(self, row: ReleaseRun, token: str, run: dict) -> float:
        """A requested re-run has not registered its new attempt yet."""
        if self._clock() >= _aware(row.phase_deadline_at):
            return self._end(row, token, RELEASE_LOST, "rerun_not_registered",
                             f"attempt {row.github_run_attempt} never appeared on run {row.github_run_id}")
        # An HTTP timeout can conceal an accepted re-run, and GitHub's run
        # attempt counter may lag the request. Never repeat the mutation merely
        # because the old attempt is still visible; time out to inspection.
        return POLL_BUILD

    def _failed_or_partial(self, row, token, attempt, conclusion, reason, *, receipt=None) -> float:
        """Re-run only what a re-run can fix (TASK-3390)."""
        values = {"receipt_json": receipt} if receipt is not None else {}
        failure = None
        jobs: list[dict] = []
        if conclusion != "success":
            jobs = self.gateway.list_run_jobs(row.github_repository, row.github_run_id, attempt)
            failure = deterministic_failure(jobs)
        # One attempt's no-push evidence is not run-wide: an earlier attempt
        # may have pushed the tag before failing (Codex, TASK-3390).
        safe = _nothing_pushed(receipt, jobs) and not row.rerun_count
        if failure is not None:
            text = (f"{failure['job']} / {failure['step']} failed on attempt {attempt}; "
                    "the same source fails the same way, so it is not re-run")
            detail = {**failure, "attempt": attempt, "conclusion": conclusion}
            if safe:
                return self._end(row, token, RELEASE_BUILD_FAILED_SAFE, "gate_failed", text,
                                 detail=detail, **values)
            return self._end(row, token, RELEASE_LOST, "deterministic_failure",
                             text + "; the receipt cannot prove no tag was pushed", detail=detail, **values)
        if conclusion == "cancelled":
            text = f"run {row.github_run_id} attempt {attempt} was cancelled; a cancel is not re-run"
            detail = {"attempt": attempt, "conclusion": conclusion}
            if safe:
                return self._end(row, token, RELEASE_BUILD_CANCELLED, "build_cancelled", text,
                                 detail=detail, **values)
            return self._end(row, token, RELEASE_LOST, "cancelled_unverified",
                             text + "; the receipt cannot prove no tag was pushed", detail=detail, **values)
        return self._to_partial(row, token, conclusion, reason, receipt=receipt)

    def _failed_safe(self, row, token, attempt, conclusion, receipt) -> float:
        """Nothing was pushed: name the failing gate, or end a cancel as cancelled."""
        if row.rerun_count:
            # This attempt pushed nothing, but an earlier one may have pushed
            # the tag before failing; one attempt's receipt is not run-wide.
            return self._end(row, token, RELEASE_LOST, "retry_unverified",
                             f"attempt {attempt} pushed nothing, but an earlier attempt of run "
                             f"{row.github_run_id} may have; inspect before a new release",
                             detail={"attempt": attempt, "conclusion": conclusion}, receipt_json=receipt)
        failure = None
        if conclusion != "success":
            failure = deterministic_failure(
                self.gateway.list_run_jobs(row.github_repository, row.github_run_id, attempt))
        if failure is not None:
            return self._end(row, token, RELEASE_BUILD_FAILED_SAFE, "gate_failed",
                             f"{failure['job']} / {failure['step']} failed on attempt {attempt}; "
                             "nothing was pushed and it is not re-run",
                             detail={**failure, "attempt": attempt, "conclusion": conclusion},
                             receipt_json=receipt)
        if conclusion == "cancelled":
            return self._end(row, token, RELEASE_BUILD_CANCELLED, "build_cancelled",
                             f"run {row.github_run_id} attempt {attempt} was cancelled before anything "
                             "was pushed; a cancel is not re-run",
                             detail={"attempt": attempt, "conclusion": conclusion}, receipt_json=receipt)
        return self._end(row, token, RELEASE_BUILD_FAILED_SAFE, "build_failed_safe",
                         "release workflow failed before anything was pushed", receipt_json=receipt)

    def _to_partial(self, row, token, conclusion, reason, *, receipt=None) -> float:
        values = {"receipt_json": receipt} if receipt is not None else {}
        self._move(row, token, RELEASE_BUILD_PARTIAL, "release.build_partial",
                   detail={"conclusion": conclusion, "reason": reason, "attempt": row.github_run_attempt},
                   error_code="build_partial", error_text=reason, **values)
        return 0

    def _partial(self, row: ReleaseRun, token: str, snapshot: dict) -> float:
        if int(row.rerun_count or 0) >= MAX_RERUNS:
            return self._end(row, token, RELEASE_LOST, "partial_rerun_exhausted",
                             f"run {row.github_run_id} still partial after {row.rerun_count} re-runs")
        now = self._clock()
        plan = _loads(row.release_plan_json)
        plan.pop("confirmed_build_attempt", None)
        row = self._move(row, token, RELEASE_BUILDING, "release.rerun_intent",
                         release_plan_json=plan,
                         detail={"attempt": int(row.github_run_attempt or 1) + 1},
                         rerun_count=int(row.rerun_count or 0) + 1,
                         github_run_attempt=int(row.github_run_attempt or 1) + 1,
                         phase_deadline_at=now + RERUN_REGISTRATION_WINDOW)
        return self._request_rerun(row, token)

    def _request_rerun(self, row: ReleaseRun, token: str) -> float:
        try:
            self.gateway.rerun_all_jobs(row.github_repository, row.github_run_id)
        except GitHubWorkflowError as exc:
            if not exc.retryable:
                return self._end(row, token, RELEASE_LOST, "rerun_refused", str(exc))
            self._note(row, token, "release.rerun_uncertain", {"code": exc.code, "error": str(exc)},
                       error_code="rerun_uncertain", error_text=str(exc))
            return BACKOFF_DEPLOY_PREP
        self._note(row, token, "release.rerun_requested", {"attempt": row.github_run_attempt},
                   error_code=None, error_text=None)
        return POLL_BUILD

    def _receipt_identity_problem(self, row, plan, receipt, attempt) -> str | None:
        expected = {
            "schema": RECEIPT_SCHEMA,
            "repository": row.github_repository,
            "workflow_run_id": str(row.github_run_id),
            "workflow_run_attempt": str(attempt),
            "release_request_id": row.release_request_id,
        }
        for key, want in expected.items():
            got = receipt.get(key)
            got = str(got) if key in ("workflow_run_id", "workflow_run_attempt") and got is not None else got
            if got != want:
                return f"receipt {key} is {got!r}, expected {want!r}"
        base = receipt.get("base_sha")
        # A preflight that failed (e.g. main moved) never published base_sha.
        if base != plan.get("expected_sha") and not (receipt.get("status") == "failed_safe" and not base):
            return f"receipt base_sha is {base!r}, expected {plan.get('expected_sha')!r}"
        return None

    @staticmethod
    def _receipt_structure_problem(receipt: dict, plan: dict) -> str | None:
        version, digest = str(receipt.get("version") or ""), str(receipt.get("digest") or "")
        if not _VERSION.fullmatch(version):
            return f"version {version!r} is not semver"
        if receipt.get("tag") != f"v{version}":
            return f"tag {receipt.get('tag')!r} does not match version"
        if not _DIGEST.fullmatch(digest):
            return "digest is not sha256:<64 hex>"
        if not _SHA.fullmatch(str(receipt.get("source_sha") or "")):
            return "source_sha is not a full SHA"
        if receipt.get("image_repository") != plan.get("image_repository"):
            return f"image_repository {receipt.get('image_repository')!r} is not the pinned repository"
        ref = receipt.get("image_ref")
        if ref and ref != f"{plan.get('image_repository')}@{digest}":
            return "image_ref does not match repository@digest"
        return None

    # ── deploy approval ──────────────────────────────────────────────────
    def _deploy_args(self, row: ReleaseRun) -> dict:
        return {"release_run_id": row.id}

    @staticmethod
    def _binding_problem(snapshot: dict, binding: dict) -> str | None:
        release = snapshot.get("release") or {}
        for key in _BINDING_KEYS:
            if str(release.get(key) or "") != str(binding.get(key) or ""):
                return f"deploy snapshot {key} {release.get(key)!r} != verified release {binding.get(key)!r}"
        return None

    def _release_authority(self, row: ReleaseRun, snapshot: dict):
        """Only an exact approved bot invocation or authenticated Run delegates."""
        from .operator_run import operator_authority_matches
        from .release_spec import is_release_spec

        parent = self.ops.store.get_job(row.parent_job_id)
        if (parent is None or not is_release_spec(snapshot.get("spec") or {})
                or parent.operation_slug != snapshot.get("operation", {}).get("slug")):
            raise ValueError("release parent job is missing or not a release")
        if canonical_json(_loads(parent.invocation_snapshot_json)) != canonical_json(snapshot):
            raise ValueError("parent release approval snapshot differs from the running job")
        request = self._approvals().get_request(parent.approval_request_id) if parent.approval_request_id else None
        if (request is None or request.status != REQ_APPROVED or request.operations_snapshot_json is None
                or canonical_json(_loads(request.operations_snapshot_json)) != canonical_json(snapshot)
                or request.user_id != parent.caller_user_id or request.turn_id != parent.caller_turn_id):
            raise ValueError("parent release has no matching approved build-and-deploy authority")
        bot_authority = (request.request_kind == KIND_MCP and request.tool_name == "ops_run"
                         and request.bot_id == parent.caller_bot_id
                         and parent.caller_backend != "http-operator")
        if not (bot_authority or operator_authority_matches(request, parent)):
            raise ValueError("parent release has no matching approved build-and-deploy authority")
        args = _loads(request.tool_arguments_json)
        if (args.get("operation") != parent.operation_slug
                or canonical_json(args.get("args") or {}) != canonical_json(snapshot.get("input_args") or {})):
            raise ValueError("release approval arguments differ from the parent job")
        return parent

    def _request_authorized_deploy(self, row: ReleaseRun, token: str, snapshot: dict) -> float:
        try:
            parent = self._release_authority(row, snapshot)
        except ValueError as exc:
            return self._end(row, token, RELEASE_DEPLOY_DECLINED, "release_authority_invalid", str(exc))
        plan = _loads(row.release_plan_json)
        slug = plan.get("deploy_operation") or snapshot["spec"]["deploy_operation"]
        try:
            binding = self.releases.verified_binding(row.id)
            prepared = self.ops.prepare_invocation(slug, self._deploy_args(row))
        except (ValueError, OpsDispatchError) as exc:
            if isinstance(exc, OpsDispatchError) and exc.code in ("operation_disabled", "operation_not_found"):
                return self._end(row, token, RELEASE_DEPLOY_DECLINED, "deploy_interlocked", str(exc))
            if self._clock() >= _aware(row.phase_deadline_at):
                return self._end(row, token, RELEASE_DEPLOY_DECLINED, "deploy_unverifiable", str(exc))
            self._record_error(row, token, "deploy_unverifiable", str(exc))
            return BACKOFF_DEPLOY_PREP
        problem = self._binding_problem(prepared, binding)
        if problem or prepared.get("operation", {}).get("slug") != slug:
            return self._end(row, token, RELEASE_LOST, "deploy_binding_mismatch",
                             problem or "prepared deploy targets another operation")
        source = snapshot["release_source"]
        operation = prepared["operation"]
        if (operation["id"] != source["deploy_operation_id"]
                or operation["version"] != source["deploy_operation_version"]
                or operation["script_hash"] != source["deploy_operation_script_hash"]):
            return self._end(row, token, RELEASE_DEPLOY_DECLINED, "deploy_operation_changed",
                             "deploy operation changed after release authorization")
        current = (prepared.get("release") or {}).get("expected_current_image_id")
        if current != source["expected_current_image_id"]:
            return self._end(row, token, RELEASE_DEPLOY_DECLINED, "production_baseline_moved",
                             "production image changed after release authorization")
        # Persist the derived, verified child snapshot before any deploy dispatch.
        plan["deploy_snapshot"] = prepared
        self._move(row, token, RELEASE_DEPLOYING, "release.deploy_authorized",
                   detail={"parent_approval_request_id": parent.approval_request_id,
                           "digest": row.digest, "expected_current_image_id": current},
                   release_plan_json=plan, phase_deadline_at=self._clock() + DEPLOY_PREP_WINDOW,
                   error_code=None, error_text=None)
        return 0

    def _request_deploy(self, row: ReleaseRun, token: str, snapshot: dict) -> float:
        parent = self.ops.store.get_job(row.parent_job_id)
        if ((snapshot.get("release_source") or {}).get("deploy_authorization") == "after_verified_build"
                and parent is not None and parent.caller_backend != "http-operator"):
            return self._request_authorized_deploy(row, token, snapshot)
        # Older build-only approvals and legacy HTTP runs keep the second card.
        plan = _loads(row.release_plan_json)
        slug = plan.get("deploy_operation") or snapshot["spec"]["deploy_operation"]
        try:
            binding = self.releases.verified_binding(row.id)
        except ValueError as exc:
            return self._end(row, token, RELEASE_LOST, "binding_invalid", str(exc))
        approvals = self._approvals()
        request_id = f"release-deploy-{row.id}"
        stored = approvals.get_request(request_id)
        if stored is not None:
            deploy_snapshot, created = _loads(stored.operations_snapshot_json), False
        else:
            args = self._deploy_args(row)
            try:
                deploy_snapshot = self.ops.prepare_invocation(slug, args)
            except OpsDispatchError as exc:
                if exc.code in ("operation_disabled", "operation_not_found"):
                    return self._end(row, token, RELEASE_DEPLOY_DECLINED, "deploy_interlocked", str(exc))
                if self._clock() >= _aware(row.phase_deadline_at):
                    return self._end(row, token, RELEASE_DEPLOY_DECLINED, "deploy_unverifiable", str(exc))
                self._record_error(row, token, exc.code, str(exc))
                return BACKOFF_DEPLOY_PREP
            problem = self._binding_problem(deploy_snapshot, binding)
            if problem:
                return self._end(row, token, RELEASE_LOST, "deploy_binding_mismatch", problem)
            parent = self.ops.store.get_job(row.parent_job_id)
            stored, created = approvals.record_orchestration_request(
                request_id=request_id,
                bot_id=(parent and parent.caller_bot_id) or "ops",
                user_id=(parent and parent.caller_user_id) or "operator",
                turn_id=(parent and parent.caller_turn_id) or f"release:{row.id}",
                backend=(parent and parent.caller_backend) or "ops-release",
                tool_name=DEPLOY_TOOL_NAME,
                tool_arguments={"operation": slug, "args": args, "release_run_id": row.id},
                subject=f"operation={slug} version={row.version} digest={row.digest}",
                grant_key=hashlib.sha256(f"release-deploy:{row.id}".encode()).hexdigest(),
                severity="high",
                prompt=self._approval_prompt(row, slug, deploy_snapshot),
                operations_snapshot=deploy_snapshot,
                caller_context={"release_run_id": row.id, "parent_job_id": row.parent_job_id,
                                "release_task": row.release_task},
                session_key=parent.caller_session_key if parent else None,
            )
            deploy_snapshot = _loads(stored.operations_snapshot_json)
        # The stored request is authoritative: it is exactly what a human approves.
        problem = self._binding_problem(deploy_snapshot, binding)
        if problem or deploy_snapshot.get("operation", {}).get("slug") != slug:
            return self._end(row, token, RELEASE_LOST, "deploy_binding_mismatch",
                             problem or "stored deploy request targets another operation")
        now = self._clock()
        self._move(row, token, RELEASE_AWAITING_DEPLOY_APPROVAL, "release.deploy_approval_requested",
                   detail={"approval_request_id": request_id, "created": created},
                   deploy_approval_request_id=request_id, phase_deadline_at=now + DEPLOY_APPROVAL_WINDOW,
                   error_code=None, error_text=None)
        parent = self.ops.store.get_job(row.parent_job_id)
        if created and parent is not None and parent.caller_bot_id and parent.caller_user_id:
            self._publish_approval(stored)
        return POLL_APPROVAL

    @staticmethod
    def _approval_prompt(row: ReleaseRun, slug: str, snapshot: dict) -> str:
        release = snapshot.get("release") or {}
        lines = [
            f"Deploy BawtHub {row.version} to production ({slug}) for {row.release_task}.",
            f"Image: {row.image_repository}@{row.digest}",
            f"Source: {row.source_sha} (tag {row.tag})",
            f"Build: {row.github_run_url or row.github_run_id} (attempt {row.github_run_attempt})",
            f"Replaces running image: {release.get('expected_current_image_id', 'unknown')}",
        ]
        lines.append("The previous container is restored automatically if health or release checks fail.")
        return "\n".join(lines)

    def _publish_approval(self, request) -> None:
        payload = {
            "_type": "tool_approval_required",
            "request_id": request.id,
            "tool_use_id": None,
            "turn_id": request.turn_id,
            "trigger_message_id": None,
            "bot_id": request.bot_id,
            "user_id": request.user_id,
            "tool_name": request.tool_name,
            "arguments": _loads(request.tool_arguments_json),
            "subject": request.subject,
            "label": "Deploy BawtHub release",
            "prompt": request.prompt,
            "severity": request.severity,
            "policy_id": None,
            "session_key": request.session_key or "",
            "provider": request.backend,
            "request_kind": request.request_kind,
            "continuation_capable": False,
        }
        try:
            if self._publisher is not None:
                self._publisher(payload)
        except Exception:  # noqa: BLE001 - the DB row is authoritative; fanout is best-effort
            logger.warning("release deploy approval committed but live publish failed id=%s",
                           request.id, exc_info=True)

    def _await_approval(self, row: ReleaseRun, token: str, snapshot: dict) -> float:
        approvals = self._approvals()
        request = approvals.get_request(row.deploy_approval_request_id)
        if request is None:
            return self._end(row, token, RELEASE_LOST, "approval_missing",
                             f"deploy approval {row.deploy_approval_request_id} no longer exists")
        if request.status == REQ_PENDING and self._clock() >= _aware(row.phase_deadline_at):
            request = approvals.resolve_request(
                request.id, status=REQ_EXPIRED, resolved_by="system:release-timeout",
                message="deploy approval window elapsed", continuation_owner="none") or request
        if request.status == REQ_PENDING:
            return POLL_APPROVAL
        if request.status == REQ_APPROVED:
            now = self._clock()
            self._move(row, token, RELEASE_DEPLOYING, "release.deploy_approved",
                       detail={"resolved_by": request.resolved_by},
                       phase_deadline_at=now + DEPLOY_PREP_WINDOW)
            return 0
        return self._end(row, token, RELEASE_DEPLOY_DECLINED, f"deploy_{request.status}"[:64],
                         request.resolution_message or f"deploy approval {request.status}",
                         detail={"resolved_by": request.resolved_by})

    # ── deploy ───────────────────────────────────────────────────────────
    def _deploying(self, row: ReleaseRun, token: str, snapshot: dict) -> float:
        plan = _loads(row.release_plan_json)
        if row.deploy_approval_request_id is None and (snapshot.get("release_source") or {}).get("deploy_authorization") == "after_verified_build":
            try:
                parent = self._release_authority(row, snapshot)
            except ValueError as exc:
                return self._end(row, token, RELEASE_LOST, "release_authority_invalid", str(exc))
            approved = plan.get("deploy_snapshot") or {}
            approval_id = parent.approval_request_id
            if (not approved or approved.get("input_args") != self._deploy_args(row)
                    or approved.get("operation", {}).get("slug") != plan.get("deploy_operation")):
                return self._end(row, token, RELEASE_LOST, "deploy_snapshot_missing",
                                 "authorized deploy snapshot missing or targets another operation")
        else:
            request = self._approvals().get_request(row.deploy_approval_request_id)
            if request is None or request.status != REQ_APPROVED:
                return self._end(row, token, RELEASE_LOST, "approval_missing", "approved deploy request vanished")
            approved = _loads(request.operations_snapshot_json)
            approval_id = request.id
        key = f"release-deploy:{row.id}"
        store = self.ops.store
        job = store.get_job(row.deploy_job_id) if row.deploy_job_id else store.get_job_by_key(key)
        if job is not None and (job.operation_slug != approved.get("operation", {}).get("slug")
                               or job.approval_request_id != approval_id
                               or canonical_json(_loads(job.invocation_snapshot_json)) != canonical_json(approved)):
            return self._end(row, token, RELEASE_LOST, "deploy_job_mismatch",
                             "existing child job differs from the authorized deployment")
        if job is None:
            parent = store.get_job(row.parent_job_id)
            try:
                self.ops.dispatch_job(
                    operation_slug=approved["operation"]["slug"], args=approved["input_args"],
                    idempotency_key=key, approved_snapshot=approved, caller_actor=f"release:{row.id}",
                    caller_bot_id=parent.caller_bot_id if parent else None,
                    caller_user_id=parent.caller_user_id if parent else None,
                    caller_turn_id=parent.caller_turn_id if parent else None,
                    caller_session_key=parent.caller_session_key if parent else None,
                    caller_backend="ops-release", approval_request_id=approval_id)
            except OpsDispatchError as exc:
                if store.get_job_by_key(key) is None:
                    if exc.code in _DEPLOY_REFUSALS:
                        return self._end(row, token, RELEASE_DEPLOY_DECLINED, f"deploy_{exc.code}"[:64], str(exc))
                    if exc.code == "idempotency_conflict":
                        return self._end(row, token, RELEASE_LOST, "deploy_key_conflict", str(exc))
                    if self._clock() >= _aware(row.phase_deadline_at):
                        return self._end(row, token, RELEASE_LOST, "deploy_dispatch_failed", str(exc))
                    self._record_error(row, token, exc.code, str(exc))
                    return BACKOFF_TRANSIENT
            job = store.get_job_by_key(key)
            if job is None:
                return BACKOFF_TRANSIENT
        if row.deploy_job_id != job.id:
            row = self._note(row, token, "release.deploy_dispatched", {"deploy_job_id": job.id},
                             deploy_job_id=job.id, error_code=None, error_text=None)
        if job.state not in JOB_TERMINAL_STATES:
            self.ops.get_job_status(job.id, reconcile_if_active=True)
            job = store.get_job(job.id)
        if job.state not in JOB_TERMINAL_STATES:
            if job.state == JOB_QUEUED and job.error_text and job.error_text != row.error_text:
                self._note(row, token, "release.deploy_queued", {"error": job.error_text},
                           error_code="deploy_queued", error_text=job.error_text)
            return POLL_DEPLOY
        return self._finish_deploy(row, token, job, approved)

    def _finish_deploy(self, row: ReleaseRun, token: str, job, approved: dict) -> float:
        record = parse_deployment(job.output_tail)
        if job.state == JOB_SUCCEEDED and job.exit_code == 0:
            problem = self._deployment_problem(row, record, approved)
            if problem == "":
                if self._clock() >= _aware(row.phase_deadline_at):
                    return self._end(row, token, RELEASE_LOST, "deploy_inspection_timeout",
                                     "deploy succeeded but the production image could not be inspected")
                return BACKOFF_TRANSIENT  # target not inspectable right now; verify again
            if problem:
                return self._end(row, token, RELEASE_LOST, "deploy_verification_failed", problem)
            return self._end(row, token, RELEASE_DEPLOYED, None, None,
                             detail={"deploy_job_id": job.id, "image_id": record["deployed"]["image_id"]})
        if job.state in (JOB_FAILED, JOB_CANCELLED) and job.dispatched_at is None:
            return self._end(row, token, RELEASE_DEPLOY_DECLINED, "deploy_interlocked",
                             job.error_text or "deploy job never dispatched")
        if job.state == JOB_FAILED:
            # The fixed worker reports failure only for a known outcome, but
            # "restored" is true ONLY if it verified the old target healthy.
            if not record or record.get("action") != "deploy":
                return self._end(row, token, RELEASE_LOST, "deploy_receipt_missing",
                                 "failed deploy has no validated worker outcome")
            restored = record.get("restored") is True
            if restored:
                return self._end(row, token, RELEASE_DEPLOY_FAILED_RESTORED, "deploy_restored",
                                 record.get("error") or job.error_text or "deploy failed",
                                 detail={"deploy_job_id": job.id, "restored": True})
            if record.get("phase") == "persist-pin" and record.get("deployed"):
                # TASK-3292: the new image is live and verified; only the .env
                # pin failed. Keep the worker's repair instruction visible.
                return self._end(row, token, RELEASE_LOST, "deploy_pin_not_persisted",
                                 record.get("error") or job.error_text or "deployed, but the .env pin was not updated",
                                 detail={"deploy_job_id": job.id, "restored": False, "deployed_live": True})
            if record.get("phase") not in {"init", "inspect", "verify-image", "create"}:
                return self._end(row, token, RELEASE_LOST, "deploy_outcome_unknown",
                                 "deploy failed after production may have changed without verified restoration")
            return self._end(row, token, RELEASE_DEPLOY_DECLINED, "deploy_refused_unchanged",
                             record.get("error") or job.error_text or "deploy refused before target mutation",
                             detail={"deploy_job_id": job.id, "restored": False})
        return self._end(row, token, RELEASE_LOST, f"deploy_{job.state}"[:64],
                         job.error_text or f"deploy job {job.state}", detail={"deploy_job_id": job.id})

    def _deployment_problem(self, row: ReleaseRun, record: dict | None, approved: dict) -> str | None:
        """None = verified; "" = retry later; text = verification failure."""
        if not record or record.get("phase") != "done" or record.get("action") != "deploy":
            return "deploy job has no complete deployment record"
        deployed = record.get("deployed") or {}
        if deployed.get("image_ref") != f"{row.image_repository}@{row.digest}":
            return "deployed image reference differs from the verified digest"
        release = deployed.get("release") or {}
        expected = {"version": row.version, "source_sha": row.source_sha,
                    "workflow_run_id": str(row.github_run_id)}
        for key, want in expected.items():
            if str(release.get(key) or "") != want:
                return f"deployed {key} {release.get(key)!r}, expected {want!r}"
        health = record.get("health") or {}
        baked = health.get("release") or {}
        if (health.get("status") != "healthy" or baked.get("version") != row.version
                or baked.get("sourceSha") != row.source_sha
                or str(baked.get("workflowRunId")) != str(row.github_run_id)):
            return "worker did not attest healthy production with the approved baked release identity"
        try:
            executor = self.ops._resolve_executor(approved["execution"]["executor_kind"])
            current = executor.inspect_target_image(approved["spec"])
            health_now = executor.inspect_target_health(approved["spec"])
        except ExecutorError:
            return ""
        if current != deployed.get("image_id"):
            return f"target runs {current}, deploy installed {deployed.get('image_id')}"
        if health_now != "healthy":
            return f"target health is {health_now!r} after the worker completed"
        return None

    # ── persistence helpers ──────────────────────────────────────────────
    def _move(self, row, token, to_state, event, *, detail=None, **values) -> ReleaseRun:
        moved = self.releases.transition(row.id, from_states=row.state, to_state=to_state, claim_token=token,
                                         event_type=event, detail=detail, **values)
        if moved is None:
            raise _ClaimLost()
        if to_state != row.state and self._publisher is not None:
            try:
                parent = self.ops.store.get_job(row.parent_job_id)
                if parent and parent.caller_bot_id and parent.caller_user_id:
                    self._publisher({"_type": "ops_release_transition", "bot_id": parent.caller_bot_id,
                                     "user_id": parent.caller_user_id, "release_id": moved.id,
                                     "parent_job_id": moved.parent_job_id, "state": moved.state,
                                     "event_seq": moved.event_seq, "at": _iso(moved.updated_at)})
            except Exception:  # noqa: BLE001 - append-only DB event is canonical
                logger.warning("release event persisted but live publish failed id=%s", moved.id,
                               exc_info=True)
        return moved

    def _note(self, row, token, event, detail=None, **values) -> ReleaseRun:
        return self._move(row, token, row.state, event, detail=detail, **values)

    def _record_error(self, row, token, code, text) -> None:
        """One event per distinct error, not one per retry."""
        if row.error_code != code or row.error_text != text:
            self._note(row, token, "release.retrying", {"code": code, "error": text},
                       error_code=str(code)[:64], error_text=text)

    def _end(self, row, token, state, code, text, *, detail=None, **values) -> float:
        info = {"code": code, "error": text, **(detail or {})}
        self._move(row, token, state, f"release.{state}", detail=info, error_code=code, error_text=text,
                   next_check_at=None, **values)
        return 0

    # ── job-facing result ────────────────────────────────────────────────
    @staticmethod
    def summary(row: ReleaseRun) -> dict:
        return {
            "schema": RELEASE_OUTPUT_SCHEMA,
            "release_id": row.id,
            "release_task": row.release_task,
            "state": row.state,
            "message": _STATE_MESSAGES.get(row.state, row.state),
            "version": row.version,
            "tag": row.tag,
            "digest": row.digest,
            "image_repository": row.image_repository,
            "source_sha": row.source_sha,
            "github_run_id": row.github_run_id,
            "github_run_attempt": row.github_run_attempt,
            "github_run_url": row.github_run_url,
            "rerun_count": int(row.rerun_count or 0),
            "deploy_approval_request_id": row.deploy_approval_request_id,
            "deploy_job_id": row.deploy_job_id,
            "error_code": row.error_code,
            "error_text": row.error_text,
        }

    def result(self, row: ReleaseRun) -> ReconcileResult:
        output = json.dumps(self.summary(row), sort_keys=True)
        started, finished = _iso(row.created_at), _iso(row.finished_at)
        if row.state == RELEASE_DEPLOYED:
            return ReconcileResult(JOB_SUCCEEDED, 0, output, None, started, finished)
        if row.state in (RELEASE_BUILD_FAILED_SAFE, RELEASE_DEPLOY_FAILED_RESTORED):
            return ReconcileResult(JOB_FAILED, 1, output, row.error_text or row.state, started, finished)
        if row.state in (RELEASE_DEPLOY_DECLINED, RELEASE_BUILD_CANCELLED):
            return ReconcileResult(JOB_CANCELLED, None, output, row.error_text or row.state, started, finished)
        if row.state == RELEASE_LOST:
            return ReconcileResult(JOB_LOST, None, output, row.error_text or row.state, started, finished)
        return ReconcileResult(JOB_RUNNING, None, output, None, started, None)


__all__ = ["ReleaseCoordinator", "RELEASE_OUTPUT_SCHEMA", "DEPLOY_TOOL_NAME"]
