"""TASK-4174: a test-run job in its own container: its executor and its one entry point."""
from __future__ import annotations

import hashlib
import json
import os

import pytest

from llm_bawt.ops import actions, test_host, test_run, test_runner
from llm_bawt.ops.executor import ExecutorError
from llm_bawt.ops.release_executor import build_ops_service
from llm_bawt.ops.test_run_executor import TestRunExecutor
from tests.support.stores import ops_store

SHA = "a" * 40
IMAGE = "sha256:" + "d" * 64
SPEC = {"action": "test_run", "repo": "sample", "source_path": "/srv/sample", "toolchain_image": "sample:1",
        "suites": {"gate": [{"name": "unit", "targets": ["ci-unit"]}]}}


class Api:
    """The local Docker: the toolchain tag names ``image``."""

    side_effect_started = deadline_passed = False

    def __init__(self, image=IMAGE):
        self.image = image

    def request(self, method, path, **_):
        if self.image is None:
            raise RuntimeError("Docker HTTP 404: no such image")
        return {"Id": self.image}


def submit(root, job_id, *, api=None, version=2, **args):
    snapshot = {"operation": {"slug": "sample.test-run", "version": version}, "spec": SPEC,
                "resolved_args": {"commit": SHA, "suite": "gate", **args},
                "execution": {"start_delay_seconds": 0, "timeout_seconds": 60, "max_output_bytes": 65536}}
    path = root / job_id / "request.json"
    path.parent.mkdir()
    raw = json.dumps({"job_id": job_id, "snapshot": snapshot}).encode()
    path.write_bytes(raw)
    code = test_runner.run(path, hashlib.sha256(raw).hexdigest(), api_factory=lambda timeout: api or Api())
    return code, json.loads((path.parent / "receipt.json").read_text())


@pytest.fixture
def ran(monkeypatch):
    """The suites actually run, as ``(job, toolchain image)``."""
    runs = []

    def run(local, remote, snapshot, job_id, receipt, **_):
        runs.append((job_id, snapshot["spec"]["toolchain_image"]))
        if job_id.startswith("bad"):
            raise RuntimeError("sample: FAILED unit=exit 2")
        return f"output of {job_id}"

    monkeypatch.setattr(test_host, "run", run)
    return runs


def test_a_passed_run_is_reused_and_runs_the_image_id_not_the_tag(tmp_path, ran):
    code, receipt = submit(tmp_path, "first")
    assert code == 0 and receipt["state"] == "succeeded" and receipt["output_tail"] == "output of first"
    code, receipt = submit(tmp_path, "second")
    assert ran == [("first", IMAGE)]
    assert code == 0 and receipt["test_run"]["verdict"] == "PASSED"
    assert receipt["test_run"]["reused_from_job"] == "first"
    assert "reused job first" in receipt["output_tail"] and "output of first" in receipt["output_tail"]
    assert submit(tmp_path, "third")[1]["test_run"]["reused_from_job"] == "first"


@pytest.mark.parametrize("change", [
    {"version": 3}, {"commit": "b" * 40}, {"api": Api("sha256:" + "e" * 64)}, {"api": Api(None)}])
def test_a_run_that_differs_in_anything_runs(tmp_path, ran, change):
    submit(tmp_path, "first")
    submit(tmp_path, "second", **change)
    assert [job for job, _ in ran] == ["first", "second"]


def test_a_commit_prefix_and_a_failure_are_never_reused(tmp_path, ran):
    submit(tmp_path, "one", commit=SHA[:7])
    submit(tmp_path, "two", commit=SHA[:7])
    code, receipt = submit(tmp_path, "bad1")
    assert code == 1 and receipt["state"] == "failed" and "FAILED unit" in receipt["error"]
    submit(tmp_path, "bad2")
    assert [job for job, _ in ran] == ["one", "two", "bad1", "bad2"]


def test_an_unreadable_or_unwritable_record_only_costs_a_rerun(tmp_path, ran):
    submit(tmp_path, "first")
    [record] = (tmp_path / test_runner.PASSED_DIR).glob("*.json")
    record.write_text("{")
    assert submit(tmp_path, "second")[0] == 0
    assert len(ran) == 2

    other = tmp_path / "other"
    other.mkdir()
    (other / test_runner.PASSED_DIR).write_text("not a directory")
    assert submit(other, "third")[0] == 0


def test_old_records_are_dropped_when_a_new_one_is_written(tmp_path):
    runs = test_runner.PassedRuns(tmp_path)
    runs.record("old", "job1", "x")
    os.utime(tmp_path / "old.json", (0, 0))
    runs.record("new", "job2", "x")
    assert runs.find("old") is None and runs.find("new")["job_id"] == "job2"


def test_the_executor_uses_its_own_image_and_mounts_the_test_host(monkeypatch):
    monkeypatch.setenv("LLM_BAWT_OPS_WORKER_IMAGE", "sha256:" + "1" * 64)
    monkeypatch.setenv("LLM_BAWT_OPS_TEST_RUNNER_IMAGE", "sha256:" + "2" * 64)
    executor = TestRunExecutor()
    assert executor.execution_settings()["worker_image"] == "sha256:" + "2" * 64
    assert executor.worker_volumes(SPEC) == {}
    host = {"name": "spare", "socket_dir": "/srv/spare"}
    assert executor.worker_volumes({**SPEC, "test_host": host}) == {
        "/srv/spare": {"bind": test_host.MOUNT, "mode": "ro"}}
    monkeypatch.delenv("LLM_BAWT_OPS_TEST_RUNNER_IMAGE")
    with pytest.raises(ExecutorError, match="LLM_BAWT_OPS_TEST_RUNNER_IMAGE"):
        TestRunExecutor()._check_settings({"worker_image": ""})


def test_test_runs_need_a_configured_runner_and_never_the_ops_worker(monkeypatch):
    # The catalog row stays a plain Docker one, so the previous release can still run it.
    action = actions.find(test_run.ACTION)
    assert (action.executor_kind, action.runs_on) == ("docker", "test_run")
    monkeypatch.delenv("LLM_BAWT_OPS_TEST_RUNNER_IMAGE", raising=False)
    assert "test_run" not in build_ops_service(None, ops_store(), approvals=lambda: None).executors()
    monkeypatch.setenv("LLM_BAWT_OPS_TEST_RUNNER_IMAGE", "sha256:" + "2" * 64)
    executors = build_ops_service(None, ops_store(), approvals=lambda: None).executors()
    assert isinstance(executors["test_run"], TestRunExecutor)


def test_the_service_hands_a_test_run_to_its_own_executor(monkeypatch):
    monkeypatch.setenv("LLM_BAWT_OPS_TEST_RUNNER_IMAGE", "sha256:" + "2" * 64)
    ops = build_ops_service(None, ops_store(), approvals=lambda: None)
    snapshot = {"spec": SPEC, "execution": {"executor_kind": "docker"}}
    assert isinstance(ops._executor_for(snapshot), TestRunExecutor)
    assert not isinstance(ops._executor_for({"spec": {"action": "restart"}}), TestRunExecutor)
