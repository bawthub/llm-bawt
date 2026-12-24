"""TASK-1030: fake-remote release recovery without local clones or live deploys."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from llm_bawt.ops.executor import ReconcileResult
from llm_bawt.ops.release_coordinator import ReleaseCoordinator
from llm_bawt.ops.release_models import (
    RELEASE_BUILDING, RELEASE_DISPATCHING_BUILD,
    RELEASE_LOST,
)
from llm_bawt.ops.release_store import ReleaseStore
from tests.sqlite_support import fast_sqlite_engine
from tests.ops_tables import create_ops_tables

SOURCE = "1" * 40
BASE = "2" * 40
DIGEST = "sha256:" + "d" * 64
SPEC = {
    "action": "release_orchestrate",
    "github_repository": "bawthub/bawthub",
    "workflow_path": ".github/workflows/release-frontend.yml",
    "canonical_branch": "main",
    "image_repository": "ghcr.io/bawthub/frontend",
    "deploy_operation": "bawthub.deploy-prod-image",
}
SNAPSHOT = {"spec": SPEC, "resolved_args": {"release_task": "TASK-1030", "bump": "patch"},
            "release_source": {"expected_sha": BASE}}


class FakeGateway:
    def __init__(self):
        self.heads = []
        self.dispatches = []
        self.reruns = []
        self.runs = []
        self.receipts = {}
        self.jobs = {}

    def resolve_branch_head(self, repo, branch):
        assert repo == "bawthub/bawthub", f"release must not consult {repo}"
        self.heads.append((repo, branch))
        return BASE

    def dispatch_workflow(self, repo, path, branch, inputs):
        self.dispatches.append((repo, path, branch, inputs.copy()))

    def find_correlated_runs(self, repo, path, branch, request_id, *, created_after):
        return self.runs

    def get_run(self, repo, run_id):
        return self.runs[0]

    def rerun_all_jobs(self, repo, run_id):
        self.reruns.append(run_id)

    def download_release_receipt(self, repo, run_id, attempt):
        return self.receipts[attempt]

    def list_run_jobs(self, repo, run_id, attempt):
        return self.jobs.get(attempt, [])


@pytest.fixture
def rig(tmp_path):
    engine = create_ops_tables(fast_sqlite_engine(tmp_path / "release.sqlite"))
    store = ReleaseStore(None, engine=engine)
    gateway = FakeGateway()
    current = [datetime.now(timezone.utc)]
    coordinator = ReleaseCoordinator(releases=store, ops=None, gateway=gateway,
                                     approvals=lambda: None, clock=lambda: current[0])
    # Who may release is covered against real approvals in test_release_dry_run.
    coordinator._release_authority = lambda row, snapshot: None

    def advance(seconds=30):
        current[0] += timedelta(seconds=seconds)

    return coordinator, store, gateway, advance


def _run(attempt=1, conclusion="failure"):
    return {"id": 123456, "run_attempt": attempt, "html_url": "https://github.com/bawthub/bawthub/actions/runs/123456",
            "status": "completed", "conclusion": conclusion, "updated_at": datetime.now(timezone.utc).isoformat()}


def _receipt(row, *, attempt, status):
    return {"schema": "bawthub.release-receipt/v1", "status": status,
            "repository": "bawthub/bawthub", "workflow_run_id": "123456",
            "workflow_run_attempt": str(attempt), "release_request_id": row.release_request_id,
            "base_sha": BASE, "source_sha": SOURCE, "version": "0.1.63", "tag": "v0.1.63",
            "digest": DIGEST, "image_repository": SPEC["image_repository"],
            "image_ref": f'{SPEC["image_repository"]}@{DIGEST}'}


def _start(coordinator, store, gateway, advance):
    first = coordinator.pump("a" * 32, SNAPSHOT)
    assert isinstance(first, ReconcileResult)
    row = store.get_by_parent_job("a" * 32)
    assert row.state == RELEASE_DISPATCHING_BUILD
    assert gateway.heads == [("bawthub/bawthub", "main")]
    assert gateway.dispatches[0][1] == "release-frontend.yml"
    assert gateway.dispatches[0][3]["expected_sha"] == BASE
    return row


def test_dispatch_intent_survives_restart_and_does_not_double_bump(rig):
    coordinator, store, gateway, advance = rig
    row = _start(coordinator, store, gateway, advance)
    gateway.runs = [_run()]
    gateway.receipts[1] = _receipt(row, attempt=1, status="partial")
    advance()
    # Reinstantiate the coordinator as after a process restart; the persisted
    # intent correlates the SAME run instead of dispatching a second workflow.
    resumed = ReleaseCoordinator(releases=store, ops=None, gateway=gateway,
                                 approvals=lambda: None, clock=coordinator._clock)
    result = resumed.pump(row.parent_job_id, SNAPSHOT)
    assert result.state == "running"
    assert store.get(row.id).state == RELEASE_BUILDING
    assert len(gateway.dispatches) == 1


def test_remote_branch_moved_since_approval_never_dispatches(rig):
    coordinator, store, gateway, _advance = rig
    snapshot = {**SNAPSHOT, "release_source": {"expected_sha": "4" * 40}}
    result = coordinator.pump("a" * 32, snapshot)
    assert result.state == "failed"
    assert store.get_by_parent_job("a" * 32).error_code == "approved_source_moved"
    assert gateway.dispatches == []


def test_partial_receipt_reruns_all_jobs_on_same_run(rig):
    coordinator, store, gateway, advance = rig
    row = _start(coordinator, store, gateway, advance)
    gateway.runs = [_run()]
    gateway.receipts[1] = _receipt(row, attempt=1, status="partial")
    advance()
    coordinator.pump(row.parent_job_id, SNAPSHOT)
    current = store.get(row.id)
    assert current.state == RELEASE_BUILDING
    assert current.github_run_id == "123456" and current.github_run_attempt == 2
    assert current.rerun_count == 1 and gateway.reruns == ["123456"]
    assert len(gateway.dispatches) == 1


def test_uncertain_rerun_is_never_reissued_when_attempt_registration_lags(rig):
    from llm_bawt.ops.github_workflow import GitHubWorkflowError

    coordinator, store, gateway, advance = rig
    row = _start(coordinator, store, gateway, advance)
    gateway.runs = [_run()]
    gateway.receipts[1] = _receipt(row, attempt=1, status="partial")
    attempts = []
    def timed_out_rerun(repo, run_id):
        attempts.append(run_id)
        raise GitHubWorkflowError("github_unreachable", "timeout", retryable=True)
    gateway.rerun_all_jobs = timed_out_rerun
    advance()
    coordinator.pump(row.parent_job_id, SNAPSHOT)
    assert attempts == ["123456"]
    advance(60)
    coordinator.pump(row.parent_job_id, SNAPSHOT)
    assert attempts == ["123456"]
    advance(11 * 60)
    assert coordinator.pump(row.parent_job_id, SNAPSHOT).state == "lost"
    assert attempts == ["123456"]


def test_ambiguous_run_correlation_fails_closed(rig):
    coordinator, store, gateway, advance = rig
    row = _start(coordinator, store, gateway, advance)
    gateway.runs = [_run(), _run()]
    advance()
    result = coordinator.pump(row.parent_job_id, SNAPSHOT)
    assert result.state == "lost"
    assert store.get(row.id).state == RELEASE_LOST
    assert store.get(row.id).error_code == "correlation_ambiguous"
    assert len(gateway.dispatches) == 1


@pytest.mark.parametrize("phase, restored, expected", [
    ("inspect", False, "deploy_declined"),
    ("verify-image", False, "deploy_declined"),
    ("restore", True, "deploy_failed_restored"),
    ("stop-old", False, RELEASE_LOST),
])
def test_failed_deploy_state_is_honest_about_restoration(rig, phase, restored, expected):
    import json
    from llm_bawt.ops.image_deploy import DEPLOY_SCHEMA
    from llm_bawt.ops.release_models import RELEASE_DEPLOYING, RELEASE_PREFLIGHT

    coordinator, store, _gateway, _advance = rig
    row = coordinator.create_for_job("a" * 32, SNAPSHOT)
    token = store.claim(row.id).claim_token
    row = store.transition(row.id, from_states=RELEASE_PREFLIGHT, to_state=RELEASE_DEPLOYING,
                           claim_token=token, event_type="test.deploy")
    child = SimpleNamespace(id="c" * 32, state="failed", exit_code=1,
                            dispatched_at=datetime.now(timezone.utc),
                            error_text="worker failed", output_tail=json.dumps({
                                "schema": DEPLOY_SCHEMA, "action": "deploy", "phase": phase,
                                "restored": restored, "error": "failed in " + phase,
                            }))
    coordinator._finish_deploy(row, token, child, {})
    assert store.get(row.id).state == expected


# ── TASK-3390: re-run only infrastructure failures; a cancel is terminal ──
FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures"


def _produced(receipt, release, build="success", part=None):
    """Receipt as bawthub scripts/release_receipt.py writes it (classify_status mirrored)."""
    if release in ("", "skipped"):
        status = "failed_safe"
    elif (release == "failure" and (part or {}).get("status") in ("refused", "push-failed")
          and (part or {}).get("pushed") is not True):
        status = "failed_safe"
    elif release != "success" or build != "success":
        status = "partial"
    else:
        status = "complete"
    return {**receipt, "status": status, "jobs": {"release": release, "build": build},
            "repos": {"bawthub": part} if part else {}}


def test_replayed_gate_failure_ends_failed_safe_with_zero_reruns(rig):
    import json

    coordinator, store, gateway, advance = rig
    row = _start(coordinator, store, gateway, advance)
    # Run 50078182257 attempt 1: gates failed on a test assertion; the cancel
    # then caught the tag job still waiting (cancelled, zero steps), so the
    # real receipt said partial with release=cancelled and no version part.
    gateway.runs = [_run(conclusion="cancelled")]
    gateway.jobs[1] = json.loads((FIXTURES / "release_run_50078182257_attempt1_jobs.json").read_text())
    gateway.receipts[1] = _produced(_receipt(row, attempt=1, status=""), release="cancelled", build="cancelled")
    assert gateway.receipts[1]["status"] == "partial"
    advance()
    result = coordinator.pump(row.parent_job_id, SNAPSHOT)
    current = store.get(row.id)
    assert result.state == "failed"
    assert current.state == "build_failed_safe" and current.error_code == "gate_failed"
    assert "Gates (typecheck, tests, compose contract) / Frontend and Hono node tests" in current.error_text
    assert gateway.reruns == [] and current.rerun_count == 0
    advance(600)
    coordinator.pump(row.parent_job_id, SNAPSHOT)
    assert gateway.reruns == []


def test_deterministic_failure_without_push_proof_is_terminal_not_rerun(rig):
    coordinator, store, gateway, advance = rig
    row = _start(coordinator, store, gateway, advance)
    gateway.runs = [_run(conclusion="failure")]
    gateway.jobs[1] = [{"name": "Gates", "conclusion": "failure",
                        "steps": [{"name": "Backend unit tests", "conclusion": "failure"}]}]
    gateway.receipts[1] = _produced(_receipt(row, attempt=1, status=""), release="failure", build="success")
    assert gateway.receipts[1]["status"] == "partial"
    advance()
    assert coordinator.pump(row.parent_job_id, SNAPSHOT).state == "lost"
    assert store.get(row.id).error_code == "deterministic_failure"
    assert gateway.reruns == []


def test_cancel_with_tag_job_skipped_ends_cancelled_without_rerun(rig):
    coordinator, store, gateway, advance = rig
    row = _start(coordinator, store, gateway, advance)
    gateway.runs = [_run(conclusion="cancelled")]
    gateway.jobs[1] = [{"name": "Gates", "conclusion": "cancelled",
                        "steps": [{"name": "Backend unit tests", "conclusion": "cancelled"}]},
                       {"name": "Release receipt", "conclusion": "failure",
                        "steps": [{"name": "Assemble release receipt", "conclusion": "failure"}]}]
    gateway.receipts[1] = _produced(_receipt(row, attempt=1, status=""), release="skipped", build="cancelled")
    assert gateway.receipts[1]["status"] == "failed_safe"
    advance()
    result = coordinator.pump(row.parent_job_id, SNAPSHOT)
    current = store.get(row.id)
    assert result.state == "cancelled"
    assert current.state == "build_cancelled" and current.error_code == "build_cancelled"
    assert gateway.reruns == []


@pytest.mark.parametrize("part", [None, {"status": "pushed", "pushed": True}])
def test_cancel_after_tag_job_started_is_terminal_inspection(rig, part):
    # A cancelled tag job may have pushed before the cancel stopped its
    # version-part upload, so even an empty repos map proves nothing.
    coordinator, store, gateway, advance = rig
    row = _start(coordinator, store, gateway, advance)
    gateway.runs = [_run(conclusion="cancelled")]
    gateway.jobs[1] = [{"name": "Release commit and tag", "conclusion": "cancelled",
                        "steps": [{"name": "Release commit", "conclusion": "cancelled"}]}]
    gateway.receipts[1] = _produced(_receipt(row, attempt=1, status=""), release="cancelled",
                                    build="success", part=part)
    assert gateway.receipts[1]["status"] == "partial"
    advance()
    assert coordinator.pump(row.parent_job_id, SNAPSHOT).state == "lost"
    assert store.get(row.id).error_code == "cancelled_unverified"
    assert gateway.reruns == []


@pytest.mark.parametrize("job", [
    {"name": "Build and smoke frontend (amd64)", "conclusion": "failure", "steps": []},  # runner lost
    {"name": "Build and smoke frontend (amd64)", "conclusion": "failure",
     "steps": [{"name": "Build and push by digest (no mutable architecture tags)", "conclusion": "failure"}]},
    {"name": "Gates", "conclusion": "failure",
     "steps": [{"name": "Install frontend dependencies (public registry, frozen lockfile)",
                "conclusion": "failure"}]},
])
def test_infrastructure_failure_still_reruns_same_run(rig, job):
    coordinator, store, gateway, advance = rig
    row = _start(coordinator, store, gateway, advance)
    gateway.runs = [_run(conclusion="failure")]
    gateway.jobs[1] = [job]
    gateway.receipts[1] = _receipt(row, attempt=1, status="partial")
    advance()
    coordinator.pump(row.parent_job_id, SNAPSHOT)
    assert store.get(row.id).state == RELEASE_BUILDING
    assert gateway.reruns == ["123456"]


@pytest.mark.parametrize("release", ["skipped", "cancelled"])
def test_cancelled_retry_after_pushing_attempt_is_inspection_not_safe(rig, release):
    # Attempt 1 pushed the tag, then its version-part upload failed (infra:
    # re-run). Attempt 2 is cancelled before its tag job runs. Attempt 2's
    # no-push evidence says nothing about attempt 1 (Codex, TASK-3390).
    coordinator, store, gateway, advance = rig
    row = _start(coordinator, store, gateway, advance)
    gateway.runs = [_run(conclusion="failure")]
    gateway.jobs[1] = [{"name": "Version + tag (atomic push)", "conclusion": "failure",
                        "steps": [{"name": "Release commit, tag and atomic push", "conclusion": "success"},
                                  {"name": "Upload version receipt", "conclusion": "failure"}]}]
    gateway.receipts[1] = _produced(_receipt(row, attempt=1, status=""), release="failure", build="success")
    advance()
    coordinator.pump(row.parent_job_id, SNAPSHOT)
    assert store.get(row.id).rerun_count == 1 and gateway.reruns == ["123456"]
    gateway.runs = [_run(attempt=2, conclusion="cancelled")]
    gateway.jobs[2] = [{"name": "Version + tag (atomic push)", "conclusion": release, "steps": []}]
    gateway.receipts[2] = _produced(_receipt(row, attempt=2, status=""), release=release, build="cancelled")
    for _ in range(3):
        advance(120)
        result = coordinator.pump(row.parent_job_id, SNAPSHOT)
    current = store.get(row.id)
    assert result.state == "lost", (current.state, current.error_code)
    assert current.error_code in ("cancelled_unverified", "retry_unverified")
    assert gateway.reruns == ["123456"]


def test_stale_tenant_pins_refuse_before_dispatch(rig):
    coordinator, store, gateway, _advance = rig
    old = "a" * 40
    files = {"deploy/tenant.env.example": f"# BawtHub source {old}\nPOCKET_IMAGE_REF=x\n# BawtHub source {old}\nMOSHI_IMAGE_REF=y\n",
             ".github/workflows/publish-tenant-voice.yml": "on:\n  pull_request:\n    paths:\n      - services/voice/**\n"}
    gateway.read_file = lambda repo, path, ref: files.get(path)
    gateway.changed_files = lambda repo, base, head: ["services/voice/x.py"]
    result = coordinator.pump("a" * 32, SNAPSHOT)
    assert result.state == "failed"
    row = store.get_by_parent_job("a" * 32)
    assert row.error_code == "tenant_pins_stale"
    assert "publish-tenant-voice.yml in bawthub/bawthub" in row.error_text
    assert gateway.dispatches == []


def test_current_tenant_pins_dispatch(rig):
    coordinator, store, gateway, advance = rig
    gateway.read_file = lambda repo, path, ref: None
    gateway.changed_files = lambda repo, base, head: None
    _start(coordinator, store, gateway, advance)
