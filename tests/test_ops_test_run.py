"""TASK-2699: the test_run ops action (spec, args, container shape, worker flow)."""
from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.parse

import pytest

from llm_bawt.ops import actions, seeds, test_run
from tests.ops_tables import create_ops_tables

SHA = "a" * 40


def _spec(**over):
    spec = {"action": "test_run", "repo": "sample", "source_path": "/srv/sample",
            "toolchain_image": "sample-toolchain:1",
            "suites": {"gate": [{"name": "unit", "targets": ["ci-unit"]},
                                {"name": "db", "targets": ["ci-db"], "postgres": True}]}}
    spec.update(over)
    return spec


def test_validate_spec_accepts_and_routes_through_executor():
    assert actions.validate_spec(json.dumps(_spec()))["repo"] == "sample"


@pytest.mark.parametrize("bad", [
    {"source_path": "relative"}, {"source_path": "/a/../b"}, {"suites": {}},
    {"suites": {"gate": [{"name": "x", "targets": []}]}},
    {"suites": {"gate": [{"name": "x", "targets": ["ok; rm -rf /"]}]}},
    {"suites": {"gate": [{"name": "x", "targets": ["a"]}, {"name": "x", "targets": ["b"]}]}},
    {"extra": 1},
])
def test_validate_spec_refuses(bad):
    with pytest.raises(ValueError):
        test_run.validate_spec(_spec(**bad))


@pytest.mark.parametrize("args", [
    {"commit": "abc", "suite": "gate"}, {"commit": SHA, "suite": "nope"},
    {"commit": SHA}, {"commit": SHA, "suite": "gate", "extra": 1}, {"commit": SHA.upper(), "suite": "gate"},
])
def test_validate_args_refuses(args):
    with pytest.raises(ValueError):
        test_run.validate_args(_spec(), args)


def test_suite_container_is_sealed():
    body = test_run.suite_body(_spec(), {"name": "unit", "targets": ["ci-unit"]}, "job1", "net", None, SHA)
    host = body["HostConfig"]
    assert body["Entrypoint"][:2] == ["/usr/bin/env", "-i"]
    assert not any(e.startswith(("MAKEFLAGS", "MFLAGS", "MAKELEVEL")) for e in body["Entrypoint"])
    assert host["Privileged"] is False and host["CapDrop"] == ["ALL"]
    assert all("docker.sock" not in str(m) for m in host["Mounts"])
    assert host["Memory"] == 6144 * 1024 * 1024 and body["Cmd"] == [SHA, "ci-unit"]


def test_export_mounts_checkout_read_only_without_network():
    body = test_run.export_body(_spec(), SHA, "job1")
    repo = [m for m in body["HostConfig"]["Mounts"] if m["Target"] == "/repo"][0]
    assert repo["ReadOnly"] is True and body["HostConfig"]["NetworkMode"] == "none"
    assert body["Cmd"] == [SHA]


def test_export_is_an_isolated_git_checkout_of_exactly_the_commit():
    script = test_run.export_body(_spec(), SHA, "job1")["Entrypoint"][2]
    assert "git init" in script and "fetch -q --depth 1" in script and "file:///repo" in script
    assert 'test "$(git rev-parse HEAD)" = "$1"' in script
    assert "archive" not in script
    suite = test_run.suite_body(_spec(), {"name": "u", "targets": ["a"]}, "j", "n", None, SHA)
    binds = [m for m in suite["HostConfig"]["Mounts"] if m["Type"] == "bind"]
    # Only the Git object store, read-only: the live working tree never enters a test container.
    assert binds == [{"Type": "bind", "Source": "/srv/sample/.git", "Target": "/repo", "ReadOnly": True}]
    assert "/work" in suite["HostConfig"]["Tmpfs"]  # the checkout lives in memory


@pytest.mark.parametrize("branch", ["main", "master", None])
def test_checkout_gets_history_and_whatever_branch_is_published(tmp_path, branch):
    def git(*args, cwd):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=cwd,
                              check=True, capture_output=True, text=True).stdout.strip()

    repo, dest = tmp_path / "repo", tmp_path / "out"
    repo.mkdir()
    git("init", "-q", cwd=repo)
    for name in ("one", "two"):
        git("commit", "-q", "--allow-empty", "-m", name, cwd=repo)
    head, base = git("rev-parse", "HEAD", cwd=repo), git("rev-parse", "HEAD~1", cwd=repo)
    if branch:
        git("update-ref", f"refs/remotes/origin/{branch}", base, cwd=repo)
        git("symbolic-ref", "refs/remotes/origin/HEAD", f"refs/remotes/origin/{branch}", cwd=repo)
    script = "set -eu; " + test_run.checkout_script(str(dest)).replace("file:///repo", f"file://{repo}")
    ran = subprocess.run(["/bin/sh", "-c", script, "t", head], capture_output=True, text=True,
                         env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
    assert ran.returncode == 0, ran.stderr
    assert git("rev-parse", "HEAD~1", cwd=dest) == base
    if branch:
        assert git("merge-base", f"origin/{branch}", "HEAD", cwd=dest) == base and "warning" not in ran.stderr
    else:
        assert "warning: no published branch" in ran.stderr


def _frames(data):
    """Docker's non-TTY attach form: one stdout frame per line, then the bytes
    split at odd offsets so headers and payloads straddle reads."""
    framed = b"".join(b"\x01\x00\x00\x00" + len(line).to_bytes(4, "big") + line
                      for line in data.splitlines(keepends=True))
    return [framed[i:i + 5] for i in range(0, len(framed), 5)]


class FakeStream:
    def __init__(self, data):
        self.chunks = _frames(data)

    def read(self, _limit):
        return self.chunks.pop(0) if self.chunks else b""

    def close(self):
        pass


DONE = test_run.DONE_MARKER.encode()


@pytest.fixture(autouse=True)
def _plenty_of_memory(monkeypatch, tmp_path):
    monkeypatch.setattr(test_run, "host_memory_available_mb", lambda: 1 << 20)
    monkeypatch.setattr(test_run, "DEFAULT_LEDGER_DIR", str(tmp_path / "ledger"))
    # run_worker without host_cpus reads os.cpu_count(); a 4-core CI runner's
    # budget (4) refuses the sample 6-CPU suite+db unit. Pin a 16-core host.
    monkeypatch.setattr("os.cpu_count", lambda: 16)


class FakeAPI:
    def __init__(self, exits, *, outputs=None, image=True, survivors=()):
        self.exits, self.outputs, self.image = exits, outputs or {}, image
        self.survivors = list(survivors)
        self.calls, self.created, self.removed, self.n = [], {}, set(), 0
        import threading
        self.lock = threading.Lock()

    def request(self, method, path, body=None):
        with self.lock:
            self.calls.append((method, path))
            if path.startswith("/images/"):
                if not self.image:
                    raise RuntimeError("Docker HTTP 404: no such image")
                return {"Id": "sha256:x"}
            if path.startswith("/containers/create"):
                self.n += 1
                cid = f"c{self.n}"
                self.created[cid] = body
                return {"Id": cid}
            if path.startswith("/containers/json"):
                return [{"Id": c, "State": "exited", "Created": 0,
                         "Labels": self.created.get(c, {}).get("Labels", {})} for c in self.survivors]
            if method == "DELETE" and path.startswith("/containers/"):
                self.removed.add(path.split("/")[2].split("?")[0])
                return None
            if path.endswith("/wait"):
                cid = path.split("/")[2]
                return {"StatusCode": self.exits.get(self._role(cid), 0)}
            if path.endswith("/exec"):
                return {"Id": "e1"}
            if path.startswith("/exec/") and path.endswith("/json"):
                return {"ExitCode": 0}
            if path.endswith("/json"):
                return {"Name": "/pg-host", "HostConfig": {}}
            return {}

    def _role(self, cid):
        return self.created[cid]["Labels"][test_run.RUN_LABEL]

    def attach_stream(self, cid, idle_timeout=...):
        assert idle_timeout is None
        role = self._role(cid)
        default = b"tree0123\n" if role == "export" else b"ok\n" + DONE + b"\n"
        return FakeStream(self.outputs.get(role, default))


def _snapshot(args=None):
    return {"spec": _spec(), "resolved_args": args or {"commit": SHA, "suite": "gate"}}


def test_prefix_runs_fresh_and_pins_full_commit():
    api = FakeAPI({}, outputs={"export": f"resolved {SHA}\ntree0123\n".encode()})
    snapshot = _snapshot({"commit": SHA[:7], "suite": "gate"})
    snapshot[test_run.REUSE_KEY] = {"job_id": "stale"}
    receipt = {}
    test_run.run_worker(api, snapshot, "job1", receipt)
    assert receipt["test_run"]["key"] == f"sample:{SHA}:gate"
    assert receipt["test_run"]["commit"] == SHA
    export = next(b for b in api.created.values() if b["Labels"][test_run.RUN_LABEL] == "export")
    script = export["Entrypoint"][2]
    assert script.index("--disambiguate=") < script.index("fetch -q")
    assert "cat-file -t" in script
    for body in api.created.values():
        if body["Labels"][test_run.RUN_LABEL].startswith("job-"):
            assert body["Cmd"][0] == SHA


@pytest.mark.parametrize("status", [64, 0])
def test_prefix_rejects_ambiguous_or_mismatched_object(status):
    api = FakeAPI({"export": status}, outputs={"export": f"resolved {SHA}\ntree0123\n".encode()})
    with pytest.raises(RuntimeError, match="deadbee"):
        test_run.run_worker(api, _snapshot({"commit": "deadbee", "suite": "gate"}), "job1", {})
    assert len(api.created) == 1


def test_run_worker_passes_and_cleans_up():
    api, receipt = FakeAPI({}), {}
    summary = test_run.run_worker(api, _snapshot(), "job1", receipt)
    result = receipt["test_run"]
    assert result["verdict"] == "PASSED" and "PASSED" in summary
    assert [j["name"] for j in result["jobs"]] == ["unit", "db"]
    assert result["key"] == f"sample:{SHA}:gate" and result["tree"] == "tree0123"
    db = [b for b in api.created.values() if b["Labels"][test_run.RUN_LABEL] == "job-db"][0]
    assert any(e.startswith("DATABASE_URL=postgresql://test:") and "@pg-host:5432/test" in e
               for e in db["Entrypoint"])
    deletes = [p for m, p in api.calls if m == "DELETE"]
    assert api.removed == set(api.created)
    assert any(p.startswith("/networks/") for p in deletes)
    assert not any(c[0] == "POST" and c[1].startswith("/volumes/create") for c in api.calls)  # nothing on disk
    assert "test_run_cleanup" not in receipt


def test_run_worker_reports_failure_and_still_cleans_up():
    api, receipt = FakeAPI({"job-unit": 2}), {}
    with pytest.raises(RuntimeError, match="FAILED"):
        test_run.run_worker(api, _snapshot(), "job1", receipt)
    assert receipt["test_run"]["verdict"] == "FAILED"
    assert receipt["test_run"]["jobs"][0]["exit"] == 2
    assert api.removed == set(api.created)


def test_failed_run_carries_the_failing_jobs_output():
    api = FakeAPI({"job-unit": 2}, outputs={"job-unit": b"src/a.ts(3,5): error TS2322: bad type\n"})
    with pytest.raises(RuntimeError) as caught:
        test_run.run_worker(api, _snapshot(), "job1", {})
    output = caught.value.output
    assert "===== unit (exit 2) =====" in output and "src/a.ts(3,5): error TS2322" in output
    assert "===== db" not in output  # passing jobs stay out of the tail


def _warned(exits, **kw):
    spec = _spec()
    spec["suites"]["gate"].append({"name": "rules", "targets": ["ci-rules"], "warn_only": True})
    api, receipt = FakeAPI(exits, outputs={"job-rules": b"x" * 9000 + b" rule broken\n"}, **kw), {}
    return api, {"spec": spec, "resolved_args": {"commit": SHA, "suite": "gate"}}, receipt


def test_a_warning_job_is_shown_and_never_fails_the_run():
    api, snapshot, receipt = _warned({"job-rules": 2})
    summary = test_run.run_worker(api, snapshot, "job1", receipt)
    head, _, warning = summary.partition("\n\n")
    assert head.endswith("gate: PASSED unit=ok, db=ok, rules=WARNING")
    assert warning.startswith("===== WARNING, does not fail this run: rules (exit 2) =====")
    assert warning.endswith("rule broken") and len(warning) < test_run.WARNING_CHARS + 100
    assert receipt["test_run"]["verdict"] == "PASSED" and api.removed == set(api.created)


def test_a_warning_job_never_hides_a_real_failure():
    api, snapshot, receipt = _warned({"job-rules": 2, "job-unit": 2})
    with pytest.raises(RuntimeError, match="FAILED unit=exit 2, db=ok, rules=WARNING") as caught:
        test_run.run_worker(api, snapshot, "job1", receipt)
    assert caught.value.output.index("rules (exit 2)") < caught.value.output.index("===== unit (exit 2)")


def test_a_warning_job_that_finds_no_memory_holds_nothing_up(monkeypatch):
    monkeypatch.setattr(test_run.FencedApi, "fenced_sleep", lambda self, _seconds: time.sleep(0.01))
    api, snapshot, receipt = _warned({})
    snapshot["spec"]["suites"]["gate"][-1]["memory_mb"] = 65536
    monkeypatch.setattr(test_run, "host_memory_available_mb", lambda: 40960)
    summary = test_run.run_worker(api, snapshot, "job1", receipt)
    assert "PASSED unit=ok, db=ok, rules=WARNING" in summary and test_run.NOT_ADMITTED in summary
    assert not any(body["Labels"][test_run.RUN_LABEL] == "job-rules" for body in api.created.values())
    assert api.removed == set(api.created)


def test_a_warning_job_starts_after_the_tests_hold_their_memory(monkeypatch):
    asked, reserve = [], test_run.AdmissionLedger.reserve
    monkeypatch.setattr(test_run.AdmissionLedger, "reserve",
                        lambda self, unit, *a, **kw: asked.append(unit) or reserve(self, unit, *a, **kw))
    api, snapshot, receipt = _warned({})
    snapshot["spec"]["suites"]["gate"].reverse()
    test_run.run_worker(api, snapshot, "job1", receipt)
    assert sorted(asked[:-1]) == ["job1:db", "job1:export", "job1:unit"] and asked[-1] == "job1:rules"


def test_a_warning_job_still_running_after_the_grace_is_stopped(monkeypatch):
    monkeypatch.setattr(test_run, "WARNING_GRACE_SECONDS", 0)
    api, snapshot, receipt = _warned({})
    hung, attach = threading.Event(), api.attach_stream

    def stream(cid, idle_timeout=...):
        attached = attach(cid, idle_timeout=idle_timeout)
        if api._role(cid) == "job-rules":  # attaching returns at once; a hung job blocks the read
            attached.read = lambda _limit: hung.wait(30) and b""
        return attached

    monkeypatch.setattr(api, "attach_stream", stream)
    try:
        summary = test_run.run_worker(api, snapshot, "job1", receipt)
    finally:
        hung.set()
    assert "PASSED unit=ok, db=ok, rules=WARNING" in summary and test_run.NOT_FINISHED in summary
    assert receipt["test_run"]["cleanup_verified"] and api.removed == set(api.created)


def test_warn_only_is_a_boolean_and_a_suite_needs_a_job_that_can_fail_it():
    job = {"name": "rules", "targets": ["ci-rules"], "warn_only": True}
    with pytest.raises(ValueError, match="boolean"):
        test_run.validate_job({**job, "warn_only": "yes"})
    with pytest.raises(ValueError, match="can fail it"):
        test_run.validate_spec(_spec(suites={"focused": [job]}))


def test_export_failure_is_an_error_not_a_pass():
    api, receipt = FakeAPI({"export": 128}), {}
    with pytest.raises(RuntimeError, match="could not export"):
        test_run.run_worker(api, _snapshot(), "job1", receipt)
    assert receipt["test_run"]["verdict"] == "ERROR" and receipt["test_run"]["jobs"] == []


def test_exit_zero_without_completion_marker_is_not_a_pass():
    """Codex D-review lesson: a skipped recipe (e.g. make -n) exits 0 but never
    prints the marker, so it must not be reported PASSED."""
    api, receipt = FakeAPI({}, outputs={"job-unit": b"make -n would run tests\n"}), {}
    with pytest.raises(RuntimeError, match="FAILED"):
        test_run.run_worker(api, _snapshot(), "job1", receipt)
    jobs = {j["name"]: j for j in receipt["test_run"]["jobs"]}
    assert jobs["unit"]["exit"] == 0 and jobs["unit"]["passed"] is False
    assert jobs["db"]["passed"] is True


def test_suite_script_clears_make_controls_and_ends_with_marker():
    body = test_run.suite_body(_spec(), {"name": "unit", "targets": ["a"]}, "j", "n", None, SHA)
    script = body["Entrypoint"][-2]
    assert "unset MAKEFLAGS MFLAGS GNUMAKEFLAGS MAKELEVEL MAKEOVERRIDES" in script
    assert script.rstrip().endswith(f"echo {test_run.DONE_MARKER}")
    assert not any(e.startswith("MAKE") for e in body["Entrypoint"][:-3])


def test_completed_requires_marker_as_last_line():
    assert test_run.completed(0, f"x\r\n{test_run.DONE_MARKER}\r\n")
    assert not test_run.completed(0, f"{test_run.DONE_MARKER}\nmore\n")
    assert not test_run.completed(1, test_run.DONE_MARKER)


def test_missing_toolchain_fails_fast_before_any_container():
    api, receipt = FakeAPI({}, image=False), {}
    with pytest.raises(test_run.ToolchainUnavailable):
        test_run.run_worker(api, _snapshot(), "job1", receipt)
    assert receipt["test_run"]["error"] == "toolchain_unavailable" and not api.created


def test_interrupt_removes_every_container_before_verdict(monkeypatch):
    """Codex D-review lesson: an interrupt must leave nothing running."""
    api, receipt = FakeAPI({}), {}

    real = test_run.AdmissionLedger.reserve

    def boom(self, unit, job_id, **kw):
        if not unit.endswith(":export"):  # the suite job hits the deadline
            raise TimeoutError("job deadline")
        return real(self, unit, job_id, **kw)

    monkeypatch.setattr(test_run.AdmissionLedger, "reserve", boom)
    with pytest.raises(RuntimeError):
        test_run.run_worker(api, _snapshot(), "job1", receipt)
    assert api.removed == set(api.created)
    assert receipt["test_run"]["cleanup_verified"] is True


def test_a_surviving_container_blocks_pass():
    api, receipt = FakeAPI({}, survivors=["zombie"]), {}
    with pytest.raises(RuntimeError, match="could not all be removed"):
        test_run.run_worker(api, _snapshot(), "job1", receipt)
    assert receipt["test_run"]["verdict"] == "ERROR"
    assert receipt["test_run"]["error"] == "cleanup_unverified"
    assert "zombie" in receipt["test_run_cleanup"]["leftover"]


def test_jobs_run_in_parallel():
    import threading
    barrier = threading.Barrier(2, timeout=5)

    class Parallel(FakeAPI):
        def attach_stream(self, cid, idle_timeout=...):
            if self._role(cid).startswith("job-"):
                barrier.wait()  # deadlocks (BrokenBarrierError) if jobs ran one at a time
            return super().attach_stream(cid, idle_timeout)

    receipt = {}
    test_run.run_worker(Parallel({}), _snapshot(), "job1", receipt)
    assert receipt["test_run"]["verdict"] == "PASSED"


def test_test_containers_have_low_cpu_weight_and_hard_limits():
    body = test_run.suite_body(_spec(), {"name": "u", "targets": ["a"], "cpus": 3, "memory_mb": 2048},
                               "j", "n", None, SHA)
    host = body["HostConfig"]
    assert host["CpuShares"] == test_run.CPU_SHARES < 1024
    assert host["NanoCpus"] == 3_000_000_000
    assert host["Memory"] == host["MemorySwap"] == 2048 * 1024 * 1024  # no swap use


def test_seeds_are_general_and_disabled_until_configured(monkeypatch):
    for seed in seeds._TEST_RUN_SEEDS:
        assert seed["slug"].endswith(".test-run")
        spec = test_run.validate_spec(json.loads(seed["command_script"]))
        assert "gate" in spec["suites"]
    monkeypatch.setenv("LLM_BAWT_OPS_TEST_RUN_BAWTHUB_SOURCE", "/srv/sample")
    monkeypatch.setenv("LLM_BAWT_OPS_TEST_RUN_BAWTHUB_TOOLCHAIN_IMAGE", "sample:1")
    assert seeds._test_run_seed("bawthub")["enabled"] is True
    monkeypatch.delenv("LLM_BAWT_OPS_TEST_RUN_BAWTHUB_SOURCE")
    assert seeds._test_run_seed("bawthub")["enabled"] is False


def test_reused_receipt_returns_without_any_container():
    api, receipt = FakeAPI({}), {}
    snap = {**_snapshot(), test_run.REUSE_KEY: {"job_id": "prior1", "finished_at": "t", "summary": "all green"}}
    summary = test_run.run_worker(api, snap, "job2", receipt)
    assert receipt["test_run"]["verdict"] == "PASSED" and receipt["test_run"]["reused_from_job"] == "prior1"
    assert "reused job prior1" in summary and "all green" in summary
    assert api.created == {} and api.calls == []


def test_reconciler_pin_reuse_is_keyed_on_version_args_and_image_id(monkeypatch):
    import json as _json
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from sqlalchemy import create_engine
    from sqlalchemy.pool import StaticPool
    from sqlmodel import Session
    from llm_bawt.ops.models import OpsJob
    from llm_bawt.ops.store import OpsStore
    from llm_bawt.ops.validation import canonical_json

    store = object.__new__(OpsStore)
    store.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    create_ops_tables(store.engine)
    img_a, img_b = "sha256:" + "a" * 64, "sha256:" + "b" * 64
    args = {"commit": SHA, "suite": "gate"}

    def job(jid, *, version=2, a=args, image=img_a, state="succeeded", minute=0):
        return OpsJob(id=jid, operation_id="op", operation_slug="sample.test-run", operation_version=version,
                      args_json=canonical_json(a), state=state, idempotency_key=jid, output_tail=jid,
                      finished_at=datetime(2026, 1, 1, 0, minute, tzinfo=timezone.utc),
                      test_run_pin_json=_json.dumps({"image_id": image, "reuse": None}))

    with Session(store.engine) as session:
        # Older than any "latest 50" window: 60 newer non-matching rows follow it.
        session.add(job("match", minute=0))
        for i in range(60):
            session.add(job(f"other{i}", a={**args, "commit": f"{i:040x}"}, minute=1))
        session.add(job("old-version", version=1, minute=2))
        session.add(job("other-image", image=img_b, minute=3))
        session.add(job("failed", state="failed", minute=4))
        session.add(OpsJob(id="new", operation_id="op", operation_slug="sample.test-run", operation_version=2,
                           args_json=canonical_json(args), state="queued", idempotency_key="new"))
        session.commit()

    images = {"img": img_a}
    action, svc = actions.find("test_run"), SimpleNamespace(store=store)
    monkeypatch.setattr(action, "docker_api", lambda: SimpleNamespace(
        request=lambda method, path, **kw: {"Id": images["img"]}))
    snap = {"spec": _spec(), "resolved_args": args, "operation": {"version": 2}}
    new = store.get_job("new")
    pin = action.pin(svc, new, snap)
    assert _json.loads(pin)["reuse"]["job_id"] == "match"
    images["img"] = "sha256:" + "c" * 64  # tag moved to a new build: no reuse, new pin
    moved = action.pin(svc, new, snap)
    assert _json.loads(moved) == {"image_id": images["img"], "reuse": None}
    assert _json.loads(action.pin(svc, new, {**snap, "operation": {"version": 3}}))["reuse"] is None
    # Written once: a later pass never replaces the pin the worker request used.
    pinned = store.pin_test_run("new", pin)
    assert store.pin_test_run("new", moved).test_run_pin_json == pin
    out = action.pinned_snapshot(pinned, snap)
    assert out[test_run.IMAGE_ID_KEY] == img_a and out[test_run.REUSE_KEY]["job_id"] == "match"
    assert action.pinned_snapshot(new, snap) == snap


def test_app_never_resolves_toolchain_images():
    import inspect
    from llm_bawt.ops.service import OpsService

    assert ".pin(" not in inspect.getsource(OpsService.dispatch_job)
    assert ".pin(" in inspect.getsource(OpsService._dispatch_queued)


def test_worker_runs_the_pinned_image_id_not_the_tag():
    api = FakeAPI({})
    pinned = "sha256:" + "d" * 64
    try:
        test_run.run_worker(api, {**_snapshot(), test_run.IMAGE_ID_KEY: pinned}, "job1", {}, host_cpus=8)
    except Exception:
        pass  # the verdict is irrelevant here; only which image was created
    images = {b.get("Image") for b in api.created.values()}
    assert _spec()["toolchain_image"] not in images and pinned in images


def test_fence_blocks_new_mutations_and_settles_in_flight_calls():
    import threading

    entered, release = threading.Event(), threading.Event()

    class Slow:
        def request(self, method, path, body=None):
            if path.startswith("/containers/create"):
                entered.set()
                release.wait(5)
                return {"Id": "late"}
            return []

    fenced = test_run.FencedApi(Slow())
    out = {}
    worker = threading.Thread(target=lambda: out.setdefault("id", fenced.request(
        "POST", "/containers/create?name=x", body={})["Id"]))
    worker.start()
    assert entered.wait(5)
    fenced.stop()
    with pytest.raises(test_run.Stopped):
        fenced.request("POST", "/containers/create?name=y", body={})
    assert fenced.settle(timeout=0.05) is False  # the parked create is still in flight
    release.set()
    assert fenced.settle(timeout=5) is True
    worker.join(5)
    assert out["id"] == "late"
    assert fenced.request("GET", "/containers/json") == []  # reads still pass


def test_cleanup_sweeps_a_labelled_container_that_was_never_recorded():
    class Api:
        def __init__(self):
            self.live = {"stray"}

        def request(self, method, path, body=None):
            if method == "GET" and path.startswith("/containers/json"):
                return [{"Id": c} for c in sorted(self.live)]
            if method == "DELETE" and path.startswith("/containers/"):
                self.live.discard(path.split("/")[2].split("?")[0])
            return None

    api = Api()
    assert test_run._cleanup(api, "job-1", [], [], None) == []
    assert api.live == set()


def _ledger(tmp_path, now=None):
    clock = now or (lambda: 1000.0)
    return test_run.AdmissionLedger(tmp_path / "ledger", clock=clock)


def test_aggregate_cpu_budget_overcommits_cores_but_leaves_some_for_the_app():
    # TASK-2905: suites use far below their limit at low CPU shares, so one
    # bawthub gate's units (18 CPUs) fit together on a 16-core host.
    assert test_run.cpu_budget(16) == 16 * test_run.CPU_OVERCOMMIT - test_run.APP_RESERVED_CPUS == 28
    assert test_run.cpu_budget(8) == 12
    assert test_run.cpu_budget(1) == 1


def test_suite_and_its_postgres_never_fitting_the_budget_fail_fast_without_any_container(tmp_path):
    """4 cores, budget 4 (2 x 4 - 4): a 4-CPU suite plus its 2-CPU database is one 6-CPU
    unit. It is refused at once; no database starts and then blocks forever."""
    spec = _spec(suites={"gate": [{"name": "db", "targets": ["ci-db"], "postgres": True}]})
    api, receipt = FakeAPI({}), {}
    with pytest.raises(RuntimeError, match="FAILED"):
        test_run.run_worker(api, {"spec": spec, "resolved_args": {"commit": SHA, "suite": "gate"}},
                            "job1", receipt, host_cpus=4, lock_root=tmp_path / "ledger")
    job = receipt["test_run"]["jobs"][0]
    assert "AdmissionRefused" in job["error"] and "6 CPUs" in job["error"]
    roles = [b["Labels"][test_run.RUN_LABEL] for b in api.created.values()]
    assert roles == ["export"]  # no postgres, no suite container was ever created
    assert _ledger(tmp_path).units() == {}
    with pytest.raises(test_run.AdmissionRefused):
        _ledger(tmp_path).reserve("u", "j", memory_mb=1024, cpus=6, host_cpus=4, available=lambda: 1 << 20)


def test_reservation_is_atomic_across_concurrent_workers(tmp_path):
    """Two units of 4 CPUs against budget 4 contend at the same instant (the
    old creation-time/ID ordering let both in): exactly one is granted."""
    import threading

    barrier, granted, results = threading.Barrier(8), [], []
    lock = threading.Lock()

    def contend(i):
        ledger = _ledger(tmp_path)
        barrier.wait()
        slept = []
        ledger.reserve(f"u{i}", f"job{i}", memory_mb=1024, cpus=4, host_cpus=4,
                       available=lambda: 1 << 20, sleep=lambda _s: (slept.append(1), (_ for _ in ()).throw(
                           StopIteration)), poll=0)
        with lock:
            granted.append(i)

    def run(i):
        try:
            contend(i)
        except StopIteration:
            with lock:
                results.append(i)

    threads = [threading.Thread(target=run, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(10)
    assert len(granted) == 1 and len(results) == 7
    held = [u for u, e in _ledger(tmp_path).units().items() if e["granted"]]
    assert held == [f"u{granted[0]}"]


def test_later_ticket_waits_for_release_regardless_of_container_ids(tmp_path):
    first, second = _ledger(tmp_path), _ledger(tmp_path)
    assert first.reserve("z-first", "job-z", memory_mb=1024, cpus=4, host_cpus=4, available=lambda: 1 << 20) == 0
    sleeps = []

    def sleep(_s):
        sleeps.append(1)
        if len(sleeps) == 2:
            first.release("z-first")

    waited = second.reserve("a-second", "job-a", memory_mb=1024, cpus=2, host_cpus=4,
                            available=lambda: 1 << 20, sleep=sleep, poll=1)
    assert waited == 2 and sleeps == [1, 1]


def test_waiters_are_served_first_come_first_served(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.reserve("big-holder", "j0", memory_mb=1024, cpus=4, host_cpus=4, available=lambda: 1 << 20)
    stop = StopIteration
    with pytest.raises(stop):  # the 4-CPU waiter takes ticket 2 and waits
        ledger.reserve("early", "j1", memory_mb=1024, cpus=4, host_cpus=4, available=lambda: 1 << 20,
                       sleep=lambda _s: (_ for _ in ()).throw(stop))
    ledger.release("big-holder")
    ledger.reserve("big-holder2", "j9", memory_mb=1024, cpus=1, host_cpus=4, available=lambda: 1 << 20,
                   sleep=lambda _s: ledger.release("early"))
    # The later 1-CPU arrival could only go once the earlier waiter left the queue.
    assert "early" not in ledger.units() and ledger.units()["big-holder2"]["granted"]


def test_memory_admission_keeps_headroom_and_never_bypasses_the_probe_alone(tmp_path):
    ledger = _ledger(tmp_path)
    need = 6144 + test_run.MEMORY_HEADROOM_MB
    free = iter([need - 1, need - 1, need])
    slept = []
    ledger.reserve("u", "j", memory_mb=6144, cpus=1, host_cpus=16, available=lambda: next(free),
                   sleep=slept.append, poll=1)
    assert slept == [1, 1]
    # The full limit of every granted unit is held back too.
    free2 = iter([need + 6144 - 1, need + 6144])
    ledger.reserve("v", "k", memory_mb=6144, cpus=1, host_cpus=16, available=lambda: next(free2),
                   sleep=slept.append, poll=1)
    assert slept == [1, 1, 1]


def test_stale_reservations_are_pruned_only_when_their_job_is_gone(tmp_path):
    now = [1000.0]
    ledger = _ledger(tmp_path, now=lambda: now[0])
    ledger.reserve("dead", "gone-job", memory_mb=1024, cpus=4, host_cpus=4, available=lambda: 1 << 20)
    now[0] += test_run.GRANT_GRACE_SECONDS + 1
    slept = []
    alive = {"gone-job": True}
    ledger.reserve("next", "j2", memory_mb=1024, cpus=4, host_cpus=4, available=lambda: 1 << 20,
                   alive=lambda job: alive.get(job, True),
                   sleep=lambda _s: (slept.append(1), alive.update({"gone-job": False})), poll=1)
    assert slept == [1] and "dead" not in ledger.units()


def _finish(root, job, *, state=None, abandoned=False):
    directory = root / job
    directory.mkdir(parents=True, exist_ok=True)
    if state:
        (directory / "receipt.json").write_text(json.dumps({"job_id": job, "state": state}))
    if abandoned:
        (directory / test_run.ABANDONED_MARKER).write_text("{}")


def test_job_finished_reads_terminal_receipts_and_the_abandoned_fence(tmp_path):
    assert test_run.ABANDONED_MARKER == __import__(
        "llm_bawt.ops.worker_launch", fromlist=["ABANDONED"]).ABANDONED
    _finish(tmp_path, "done", state="succeeded")
    _finish(tmp_path, "fenced", state="running", abandoned=True)
    _finish(tmp_path, "running", state="running")
    (tmp_path / "garbled").mkdir()
    (tmp_path / "garbled" / "receipt.json").write_text("{not json")
    assert test_run.job_finished(tmp_path, "done") and test_run.job_finished(tmp_path, "fenced")
    for job in ("running", "garbled", "missing", "../done"):
        assert not test_run.job_finished(tmp_path, job), job
    assert not test_run.job_finished(None, "done")


def test_a_lost_job_whose_sidecar_still_runs_frees_its_cpus_at_once(tmp_path):
    """TASK-2905: a lost gate's Postgres sidecar kept running, so liveness said
    alive and its granted unit held the budget for 20 hours. A finished job's
    units go at the next admission attempt, grace period or not."""
    jobs = tmp_path / "jobs"
    ledger = test_run.AdmissionLedger(jobs / ".target-locks", clock=lambda: 1000.0, jobs_root=jobs)
    ledger.reserve("lost:test-offline", "lost", memory_mb=1024, cpus=4, host_cpus=4, available=lambda: 1 << 20)
    _finish(jobs, "lost", state="running", abandoned=True)
    slept = []
    ledger.reserve("next", "j2", memory_mb=1024, cpus=4, host_cpus=4, available=lambda: 1 << 20,
                   alive=lambda _job: True, sleep=lambda _s: slept.append(1), poll=0)
    assert slept == [] and set(ledger.units()) == {"next"}


def test_reaper_removes_a_finished_jobs_running_sidecar_at_once(tmp_path):
    now = 10_000.0
    lab = lambda job: {test_run.JOB_LABEL: job, test_run.RUN_LABEL: "postgres"}  # noqa: E731

    class Api:
        def __init__(self):
            self.deleted = []

        def request(self, method, path, body=None):
            if method == "DELETE":
                self.deleted.append(path.split("?")[0])
                return None
            if path.startswith("/containers/json"):
                rows = [{"Id": "lost-pg", "State": "running", "Created": now - 60, "Labels": lab("lost")},
                        {"Id": "live-pg", "State": "running", "Created": now - 60, "Labels": lab("live")}]
                if test_run.JOB_LABEL + "%3D" in path:  # _cleanup's per-job query
                    job = path.split(test_run.JOB_LABEL + "%3D")[1].split("%22")[0]
                    rows = [r for r in rows if r["Labels"][test_run.JOB_LABEL] == job]
                return [r for r in rows if f"/containers/{r['Id']}" not in self.deleted]
            if path.startswith("/volumes"):
                return {"Volumes": []}
            return []

    _finish(tmp_path, "lost", state="lost")
    _finish(tmp_path, "live", state="running")
    api = Api()
    assert test_run.reap_abandoned(api, "me", now=now, jobs_root=tmp_path) == ["lost"]
    assert api.deleted == ["/containers/lost-pg"]
    assert test_run.reap_abandoned(Api(), "me", now=now) == []  # without receipts: unchanged


def test_units_are_released_after_their_containers_are_removed(tmp_path):
    api, receipt = FakeAPI({}), {}
    test_run.run_worker(api, _snapshot(), "job-1", receipt, host_cpus=16, lock_root=tmp_path / "ledger")
    assert _ledger(tmp_path).units() == {}
    assert receipt["test_run"]["verdict"] == "PASSED"


def test_suite_and_database_reserve_as_one_unit(tmp_path, monkeypatch):
    seen = []
    real = test_run.AdmissionLedger.reserve

    def spy(self, unit, job_id, **kw):
        seen.append((unit, kw["memory_mb"], kw["cpus"]))
        return real(self, unit, job_id, **kw)

    monkeypatch.setattr(test_run.AdmissionLedger, "reserve", spy)
    test_run.run_worker(FakeAPI({}), _snapshot(), "job-1", {}, host_cpus=16, lock_root=tmp_path / "ledger")
    assert sorted(seen) == sorted([
        ("job-1:export", test_run.EXPORT_MEMORY_MB, test_run.EXPORT_CPUS),
        ("job-1:unit", 6144, 4),
        ("job-1:db", 6144 + test_run.PG_MEMORY_MB, 4 + test_run.PG_CPUS)])


def test_private_socket_postgres_matches_binding_contract():
    from llm_bawt.ops import test_run as tr
    body = tr.private_postgres_body("j1", "vol-sock")
    assert body["Image"] == tr.PRIVATE_PG_IMAGE and "@sha256:" in body["Image"]
    assert body["HostConfig"]["NetworkMode"] == "none"
    assert "listen_addresses=" in body["Cmd"] and f"port={tr.PRIVATE_PG_PORT}" in body["Cmd"]
    binding = tr.private_pg_binding("j1", "a" * 40)
    assert set(binding) == {"schema", "job_id", "repo", "sha", "mode", "jobs"}
    assert len(binding["job_id"]) == 32 and binding["sha"] == "a" * 40 and binding["mode"] == "unix"
    assert binding["jobs"]["private-pg"]["socket_dir"] == tr.PRIVATE_PG_SOCKET
    tr.validate_job({**_valid_job_for_mode(), "postgres": tr.PRIVATE_PG_MODE})


def _valid_job_for_mode():
    from llm_bawt.ops.seeds import _TEST_RUN_SUITES
    return dict(_TEST_RUN_SUITES["llm-bawt"]["gate"][0])


def test_postgres_sidecars_add_back_only_the_bootstrap_caps():
    for body in (test_run.postgres_body("job1", "net", "pw"), test_run.private_postgres_body("job1", "sock")):
        host = body["HostConfig"]
        assert host["CapDrop"] == ["ALL"] and sorted(host["CapAdd"]) == ["CHOWN", "SETGID", "SETUID"]
        assert host["SecurityOpt"] == ["no-new-privileges:true"] and host["Privileged"] is False
    suite = test_run.suite_body(_spec(), _spec()["suites"]["gate"][0], "job1", "net", None, SHA)
    assert "CapAdd" not in suite["HostConfig"]


def test_two_pre_start_grants_cannot_both_admit_on_16_gib(tmp_path):
    """16 GiB free, two 6 GiB units not yet started, 5 GiB headroom: the
    first fits (6 + 5 <= 16); the second must wait (6 + 6 + 5 > 16)."""
    ledger = _ledger(tmp_path)
    free = lambda: 16 * 1024  # noqa: E731 - nothing has started, so MemAvailable is unchanged
    assert ledger.reserve("a", "ja", memory_mb=6144, cpus=1, host_cpus=16, available=free) == 0
    with pytest.raises(StopIteration):
        ledger.reserve("b", "jb", memory_mb=6144, cpus=1, host_cpus=16, available=free,
                       sleep=lambda _s: (_ for _ in ()).throw(StopIteration))
    assert not ledger.units()["b"]["granted"]


def test_postgres_probe_waits_for_exec_to_finish_before_reading_exit_code():
    # Docker returns from an unattached exec start before the probe exits:
    # the first inspect still says Running with no exit code.
    inspects = iter([{"Running": True, "ExitCode": None}, {"Running": False, "ExitCode": 0}])

    execs = []

    class Api:
        def request(self, method, path, body=None):
            if path.endswith("/exec"):
                execs.append(path)
                return {"Id": "e1"}
            if path.endswith("/json"):
                return next(inspects)
            return None

    test_run._wait_postgres(Api(), "pg", deadline=10.0, sleep=lambda _s: None, clock=lambda: 0.0)
    assert len(execs) == 1  # the first probe's success was read, not raced past


def test_reaps_only_abandoned_jobs_of_other_runs():
    """A worker SIGKILLed at its deadline or by a reboot never runs its own
    cleanup; the next run removes those leftovers, and nothing recent or live."""
    now = 100_000.0
    old, recent = now - test_run.STALE_SECONDS - 60, now - 60

    def lab(job):
        return {test_run.JOB_LABEL: job, test_run.RUN_LABEL: "volume"}

    class Api:
        def __init__(self):
            self.containers = [
                {"Id": "dead-pg", "State": "exited", "Created": old, "Labels": lab("dead")},
                {"Id": "busy-suite", "State": "running", "Created": old, "Labels": lab("busy")},
                {"Id": "new-pg", "State": "exited", "Created": recent, "Labels": lab("new")},
                {"Id": "mine", "State": "exited", "Created": old, "Labels": lab("me")}]
            self.volumes = [
                {"Name": "dead-vol", "CreatedAt": "1970-01-01T00:00:01.123456789Z", "Labels": lab("dead")},
                {"Name": "busy-vol", "CreatedAt": "1970-01-01T00:00:01Z", "Labels": lab("busy")},
                {"Name": "orphan-vol", "CreatedAt": "1970-01-01T00:00:01Z", "Labels": lab("gone")}]
            self.deleted = []

        def request(self, method, path, body=None):
            if method == "DELETE":
                self.deleted.append(path.split("?")[0])
                return None
            if path.startswith("/containers/json"):
                job = None
                if "filters" in path and test_run.JOB_LABEL + "%3D" in path:
                    job = path.split(test_run.JOB_LABEL + "%3D")[1].split("%22")[0]
                rows = self.containers
                if job:
                    rows = [r for r in rows if r["Labels"][test_run.JOB_LABEL] == job
                            and f"/containers/{r['Id']}" not in self.deleted]
                return rows
            if path.startswith("/volumes"):
                return {"Volumes": self.volumes}
            if path.startswith("/networks"):
                return []
            return None

    api = Api()
    assert test_run.reap_abandoned(api, "me", now=now) == ["dead", "gone"]
    assert sorted(api.deleted) == ["/containers/dead-pg", "/volumes/dead-vol", "/volumes/orphan-vol"]


def test_reaper_leaves_everything_when_docker_is_unreadable():
    class Api:
        def request(self, method, path, body=None):
            if method == "DELETE":
                raise AssertionError("nothing may be removed on a guess")
            raise RuntimeError("Docker HTTP 500")

    assert test_run.reap_abandoned(Api(), "me") == []


_DEPS = {"lockfiles": ["uv.lock"], "build": "make deps", "setup": "link-deps",
         "make_vars": ["DEV_ENV=env PATH=/work/venv/bin"]}


def test_deps_spec_is_validated():
    test_run.validate_spec(_spec(deps=_DEPS))
    for bad in ({"build": "x"}, {**_DEPS, "lockfiles": ["../x"]}, {**_DEPS, "make_vars": ["lower=x"]},
                {**_DEPS, "extra": 1}, {**_DEPS, "build": ""}):
        with pytest.raises(ValueError):
            test_run.validate_spec(_spec(deps=bad))


def test_deps_are_built_once_into_a_shared_read_only_volume():
    """A run installs nothing itself: the deps volume is keyed by lockfile
    content, mounted read-only, and survives the run's own cleanup."""
    out = {"export": b"lock uv.lock blob1\ntree0123\n", "deps": b"deps-built\n"}
    api, receipt = FakeAPI({}, outputs=out), {}
    test_run.run_worker(api, {"spec": _spec(deps=_DEPS), "resolved_args": {"commit": SHA, "suite": "gate"}},
                        "job1", receipt)
    result = receipt["test_run"]
    vol = test_run.deps_volume(_spec(deps=_DEPS), "sample-toolchain:1", {"uv.lock": "blob1"})  # fake has no image ID
    assert result["verdict"] == "PASSED" and result["deps"] == "built" and result["deps_volume"] == vol
    assert result["tree"] == "tree0123"
    deps = [b for b in api.created.values() if b["Labels"][test_run.RUN_LABEL] == "deps"][0]
    assert "flock" in deps["Entrypoint"][2] and "/deps/.ready" in deps["Entrypoint"][2]
    suites = [b for b in api.created.values() if b["Labels"][test_run.RUN_LABEL].startswith("job-")]
    for body in suites:
        mount = [m for m in body["HostConfig"]["Mounts"] if m["Target"] == "/deps"][0]
        assert mount == {"Type": "volume", "Source": vol, "Target": "/deps", "ReadOnly": True}
        script = body["Entrypoint"][-2]
        assert "(link-deps); " in script and "'DEV_ENV=env PATH=/work/venv/bin'" in script
    assert not any(m == "DELETE" and p == f"/volumes/{vol}" for m, p in api.calls)
    assert api.removed == set(api.created)


class VolumeDocker:
    """Docker's volume rules: removing a volume any container references is
    refused, and a container naming a missing volume auto-creates it empty
    and unlabeled. ``.ready`` stands for a finished deps build."""

    def __init__(self):
        self.volumes, self.containers, self.n = {}, {}, 0

    def request(self, method, path, body=None):
        if path.startswith("/volumes/create"):
            self.volumes.setdefault(body["Name"], {"labels": body.get("Labels") or {}, "ready": False})
            return {}
        if method == "GET" and path.startswith("/volumes"):
            return {"Volumes": [{"Name": n, "Labels": v["labels"]} for n, v in self.volumes.items()]}
        if method == "DELETE" and path.startswith("/volumes/"):
            name = urllib.parse.unquote(path.split("/")[2])
            if any(m.get("Source") == name for c in self.containers.values()
                   for m in c["HostConfig"].get("Mounts", [])):
                raise RuntimeError("Docker HTTP 409: volume is in use")
            self.volumes.pop(name, None)
            return None
        if path.startswith("/containers/create"):
            for m in body["HostConfig"].get("Mounts", []):
                if m.get("Type") == "volume":
                    self.volumes.setdefault(m["Source"], {"labels": {}, "ready": False})
            self.n += 1
            cid = f"c{self.n}"
            self.containers[cid] = body
            return {"Id": cid}
        if path.startswith("/containers/json"):
            return []
        if method == "DELETE" and path.startswith("/containers/"):
            self.containers.pop(path.split("/")[2].split("?")[0], None)
            return None
        if path.endswith("/wait"):
            return {"StatusCode": 0}
        return {}

    def attach_stream(self, cid, idle_timeout=...):
        body = self.containers[cid]
        vol = [m["Source"] for m in body["HostConfig"]["Mounts"] if m["Target"] == "/deps"][0]
        built = not self.volumes[vol]["ready"]
        self.volumes[vol]["ready"] = True
        return FakeStream(b"deps-built\n" if built else b"deps-ready\n")


def test_overlapping_runs_with_different_lockfiles_keep_each_others_deps(tmp_path):
    """TASK-3206: run B (a new lockfile) prunes while run A sits between its
    deps build and its test containers. A's volume must survive, ready."""
    docker, spec = VolumeDocker(), _spec(deps=_DEPS)
    ledger = test_run.AdmissionLedger(tmp_path / "ledger")
    vol_a = test_run.deps_volume(spec, "sha256:a", {"uv.lock": "a"})
    vol_b = test_run.deps_volume(spec, "sha256:a", {"uv.lock": "b"})
    stale = test_run.deps_volume(spec, "sha256:a", {"uv.lock": "old"})
    docker.volumes[stale] = {"labels": {}, "ready": False}  # auto-created, unlabeled
    docker.volumes["llm-bawt-ops-deps-sample-extra-0123456789abcdef0123"] = {"labels": {}, "ready": False}
    made_a, made_b = [], []
    assert test_run._ensure_deps(docker, spec, SHA, vol_a, "jobA", made_a, 16, ledger, docker) == "built"
    assert test_run._ensure_deps(docker, spec, SHA, vol_b, "jobB", made_b, 16, ledger, docker) == "built"
    assert docker.volumes[vol_a] == {"labels": {test_run.DEPS_LABEL: "sample"}, "ready": True}
    assert stale not in docker.volumes  # unlabeled leftovers are pruned by name
    assert "llm-bawt-ops-deps-sample-extra-0123456789abcdef0123" in docker.volumes  # another repo's
    holds = [c for c in docker.containers.values() if c["Labels"][test_run.RUN_LABEL] == "deps-hold"]
    assert len(holds) == 2 and all(c["Labels"][test_run.JOB_LABEL] in ("jobA", "jobB") for c in holds)
    # A's cleanup drops its hold; B's next run may then prune A's volume.
    assert test_run._cleanup(docker, "jobA", made_a, [], None) == []
    test_run._ensure_deps(docker, spec, SHA, vol_b, "jobC", [], 16, ledger, docker)
    assert vol_a not in docker.volumes and docker.volumes[vol_b]["ready"]


def test_suite_stops_clearly_when_its_deps_volume_is_not_ready():
    body = test_run.suite_body(_spec(deps=_DEPS), {"name": "u", "targets": ["a"]}, "j", "n", None, SHA,
                               deps_volume="vol")
    script = body["Entrypoint"][-2]
    assert script.index("/deps/.ready") < script.index("link-deps") and "exit 97" in script
    plain = test_run.suite_body(_spec(), {"name": "u", "targets": ["a"]}, "j", "n", None, SHA)
    assert "/deps/.ready" not in plain["Entrypoint"][-2]


def test_deps_hold_does_not_keep_a_job_alive():
    class Api:
        def request(self, method, path, body=None):
            return [{"State": "created", "Labels": {test_run.RUN_LABEL: "deps-hold"}}]

    assert test_run.job_alive(Api(), "j") is False


def test_deps_key_changes_with_lockfile_image_or_recipe():
    spec = _spec(deps=_DEPS)
    base = test_run.deps_volume(spec, "sha256:a", {"uv.lock": "b1"})
    assert base == test_run.deps_volume(spec, "sha256:a", {"uv.lock": "b1"})
    assert base != test_run.deps_volume(spec, "sha256:a", {"uv.lock": "b2"})
    assert base != test_run.deps_volume(spec, "sha256:b", {"uv.lock": "b1"})
    assert base != test_run.deps_volume(_spec(deps={**_DEPS, "build": "other"}), "sha256:a", {"uv.lock": "b1"})


def test_seed_deps_recipes_are_valid():
    for seed in seeds._TEST_RUN_SEEDS:
        spec = json.loads(seed["command_script"])
        test_run.validate_spec(spec)
        assert spec["deps"]["lockfiles"]


def test_suite_containers_have_no_tty():
    # With a TTY, scripts that open /dev/tty (the installer menu) block forever.
    body = test_run.suite_body(_spec(), {"name": "u", "targets": ["a"]}, "job1", "none", None, SHA)
    assert body["Tty"] is False
    assert test_run.export_body(_spec(), SHA, "job1")["Tty"] is False


def test_run_attached_demuxes_stdout_and_stderr_in_order():
    raw = (b"\x01\x00\x00\x00\x00\x00\x00\x03ok\n" + b"\x02\x00\x00\x00\x00\x00\x00\x05warn\n"
           + b"\x01\x00\x00\x00" + len(DONE + b"\n").to_bytes(4, "big") + DONE + b"\n")

    class API:
        def attach_stream(self, cid, idle_timeout=...):
            s = FakeStream(b"")
            s.chunks = [raw[i:i + 3] for i in range(0, len(raw), 3)]
            return s

        def request(self, method, path, body=None):
            return {"StatusCode": 0}

    status, out = test_run.run_attached(API(), "c1")
    assert out == "ok\nwarn\n" + test_run.DONE_MARKER + "\n"
    assert test_run.completed(status, out)


def test_disk_scratch_is_a_named_env_on_a_job_volume():
    job = {"name": "unit", "targets": ["a"], "disk_scratch_env": "RELEASE_CACHE_TEST_DIR"}
    assert test_run.validate_job(job) is job
    body = test_run.suite_body(_spec(), job, "j", "n", None, SHA, scratch_volume="vol-scratch-unit")
    assert "RELEASE_CACHE_TEST_DIR=/scratch" in body["Entrypoint"]
    assert {"Type": "volume", "Source": "vol-scratch-unit", "Target": "/scratch"} in body["HostConfig"]["Mounts"]
    for bad in ("lower", "PATH", "1X", 3):
        with pytest.raises(ValueError):
            test_run.validate_job({**job, "disk_scratch_env": bad})


FOCUSED = [{"name": "focused", "targets": ["ci-focused"], "tests_var": "TESTS"}]


@pytest.mark.parametrize("tests", [
    None, [], ["a b"], ["../x.py"], ["x/../../y"], ["-k"], ["x;exit"], ["$(rm)"], ["t.py"] * 101,
])
def test_focused_suite_requires_safe_tests(tests):
    args = {"commit": SHA, "suite": "focused"} | ({} if tests is None else {"tests": tests})
    with pytest.raises(ValueError):
        test_run.validate_args(_spec(suites={"focused": FOCUSED}), args)


def test_full_suite_refuses_tests():
    with pytest.raises(ValueError):
        test_run.validate_args(_spec(), {"commit": SHA, "suite": "gate", "tests": ["t.py"]})


def test_focused_tests_reach_make_as_one_variable_and_key_the_receipt():
    tests = ["tests/test_x.py::test_y", "frontend/src/a.test.ts"]
    spec = _spec(suites={"focused": FOCUSED})
    assert test_run.validate_args(spec, {"commit": SHA, "suite": "focused", "tests": tests})
    body = test_run.suite_body(spec, FOCUSED[0], "j", "n", None, SHA, tests=tests)
    script = body["Entrypoint"][-2]
    assert "'TESTS=tests/test_x.py::test_y frontend/src/a.test.ts'" in script
    assert body["Cmd"] == [SHA, "ci-focused"]
    full = test_run.receipt_key("sample", SHA, "focused")
    assert test_run.receipt_key("sample", SHA, "focused", tests) not in {full, test_run.receipt_key(
        "sample", SHA, "focused", tests[:1])}


@pytest.mark.parametrize("alias", ["ref", "sha"])
def test_wrong_commit_key_names_the_correct_field(alias):
    with pytest.raises(ValueError, match="use commit"):
        test_run.validate_args(_spec(), {alias: SHA, "suite": "gate"})


def test_focused_string_paths_normalize_and_survive_make():
    from llm_bawt.ops.validation import validate_args

    paths = ["frontend/(app)/[id]/a.test.ts", "tests/test_x.py::test_y[1]"]
    original = {"commit": SHA[:7], "suite": "focused", "tests": "  ".join(paths)}
    for seed in seeds._TEST_RUN_SEEDS:
        inputs = test_run.normalize_test_args(original)
        args = validate_args(inputs, seed["args_schema_json"], seed["args_defaults_json"])
        assert args["tests"] == paths and isinstance(original["tests"], str)
    spec = _spec(suites={"focused": FOCUSED})
    assert test_run.validate_args(spec, original)["tests"] == paths
    body = test_run.suite_body(spec, FOCUSED[0], "j", "n", None, SHA, tests=paths)
    assert r"'TESTS=frontend/\(app\)/\[id\]/a.test.ts tests/test_x.py::test_y\[1\]'" in body["Entrypoint"][-2]


def test_seeded_focused_suites_validate():
    for seed in seeds._TEST_RUN_SEEDS:
        spec = test_run.validate_spec(json.loads(seed["command_script"]) | {"source_path": "/srv/x"})
        assert test_run.focused(spec["suites"]["focused"])
        assert [job["name"] for job in spec["suites"]["focused"] if job.get("warn_only")] == ["rules"]
        assert "tests" in json.loads(seed["args_schema_json"])["properties"]


def test_ensure_pinned_image_pulls_only_when_missing():
    class Api:
        def __init__(self, present):
            self.present, self.calls = present, []

        def request(self, method, path, body=None):
            self.calls.append((method, path))
            if method == "GET" and not self.present:
                raise RuntimeError("Docker HTTP 404: no such image")

    ref = test_run.PRIVATE_PG_IMAGE
    present = Api(True)
    test_run.ensure_pinned_image(present, ref)
    assert [m for m, _ in present.calls] == ["GET"]
    missing = Api(False)
    test_run.ensure_pinned_image(missing, ref)
    method, path = missing.calls[-1]
    repo, digest = ref.split("@")
    assert method == "POST" and path == "/images/create?" + test_run.urlencode(
        {"fromImage": repo, "tag": digest})


# --- TASK-2905: the submitter cancels its own test run ----------------------

def _cancel(jobs, job_id, reason="superseded"):
    (jobs / job_id).mkdir(parents=True, exist_ok=True)
    (jobs / job_id / test_run.CANCEL_MARKER).write_text(json.dumps({"by": "integrator", "reason": reason}))


def test_a_cancelled_run_stops_before_creating_anything(tmp_path):
    jobs = tmp_path / "jobs"
    _cancel(jobs, "job-1")
    api, receipt = FakeAPI({}), {}
    with pytest.raises(test_run.Cancelled, match="cancelled by integrator: superseded") as exc:
        test_run.run_worker(api, _snapshot(), "job-1", receipt, host_cpus=16, lock_root=jobs / ".target-locks")
    assert exc.value.outcome_known  # the worker records failed, never lost
    assert receipt["test_run"]["verdict"] == "CANCELLED"
    assert receipt["test_run"]["cancelled_by"] == "integrator"
    assert api.created == {} and _ledger_units(jobs) == {}


def _ledger_units(jobs):
    return test_run.AdmissionLedger(jobs / ".target-locks", jobs_root=jobs).units()


def test_a_cancel_ends_an_admission_wait_and_gives_up_its_place(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    full = test_run.AdmissionLedger(jobs / ".target-locks", jobs_root=jobs)
    full.reserve("other:unit", "other", memory_mb=1024, cpus=4, host_cpus=4, available=lambda: 1 << 20)
    # The cancel lands while the export waits for the busy budget.
    monkeypatch.setattr(test_run, "reap_abandoned", lambda *_a, **_k: _cancel(jobs, "job-1") or [])
    monkeypatch.setattr(test_run, "job_alive", lambda *_a: True)
    monkeypatch.setattr(test_run.time, "sleep", lambda _s: None)
    api, receipt = FakeAPI({}), {}
    with pytest.raises(test_run.Cancelled):
        test_run.run_worker(api, _snapshot(), "job-1", receipt, host_cpus=4, lock_root=jobs / ".target-locks")
    assert api.created == {}
    assert set(_ledger_units(jobs)) == {"other:unit"}  # its waiting ticket is gone


def test_a_cancel_mid_run_removes_every_container(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    real = test_run.run_attached

    def attached(api, cid):  # the cancel arrives while containers run
        _cancel(jobs, "job-1")
        return real(api, cid)

    api, receipt = FakeAPI({}), {}
    monkeypatch.setattr(test_run, "run_attached", attached)
    with pytest.raises(test_run.Cancelled):
        test_run.run_worker(api, _snapshot(), "job-1", receipt, host_cpus=16, lock_root=jobs / ".target-locks")
    assert receipt["test_run"]["verdict"] == "CANCELLED" and receipt["test_run"]["cleanup_verified"]
    assert set(api.created) <= api.removed
    assert _ledger_units(jobs) == {}


class _CancelStore:
    def __init__(self, job, *, undispatched=False):
        self.job, self.undispatched, self.cas = job, undispatched, []

    def get_job(self, job_id):
        return self.job if self.job and job_id == self.job.id else None

    def cancel_undispatched(self, job_id, *, error_text):
        self.cas.append(error_text)
        if self.undispatched:
            self.job.state = "cancelled"
        return self.undispatched


def _cancel_job(tmp_path, *, state="running", caller="integrator", action="test_run"):
    from types import SimpleNamespace

    snapshot = {"spec": {"action": action}, "execution": {"receipt_root": str(tmp_path)}}
    job = SimpleNamespace(id="job-9", state=state, caller_bot_id=caller,
                          invocation_snapshot_json=json.dumps(snapshot))
    job.to_api = lambda include_output=False: {"id": job.id, "state": job.state}
    return job


def _service(store):
    from llm_bawt.ops.service import OpsService

    service = OpsService.__new__(OpsService)
    service.store, service.admission_only = store, False
    return service


def test_service_cancel_routes_by_state_and_submitter(tmp_path):
    running = _service(_CancelStore(_cancel_job(tmp_path)))
    outcome, job = running.cancel_own_job("job-9", bot_id="integrator", reason="superseded")
    assert (outcome, job["state"]) == ("stopping", "running")
    marker = json.loads((tmp_path / "job-9" / test_run.CANCEL_MARKER).read_text())
    assert marker["by"] == "integrator" and marker["reason"] == "superseded"

    queued = _CancelStore(_cancel_job(tmp_path / "q", state="queued"), undispatched=True)
    assert _service(queued).cancel_own_job("job-9", bot_id="integrator")[0] == "cancelled"
    assert queued.cas == ["cancelled by integrator; never dispatched"]
    assert not (tmp_path / "q" / "job-9").exists()

    for job, bot, expected in ((_cancel_job(tmp_path, caller="someone-else"), "integrator", "not_yours"),
                               (_cancel_job(tmp_path), None, "not_yours"),
                               (_cancel_job(tmp_path, action="image_deploy"), "integrator", "not_cancellable"),
                               (_cancel_job(tmp_path, state="failed"), "integrator", "already"),
                               (None, "integrator", "missing")):
        assert _service(_CancelStore(job)).cancel_own_job("job-9", bot_id=bot)[0] == expected


def _park(ledger, unit, job, mb, *, free, now=None):
    """Queue ``unit`` without granting it: the first refused attempt stops the wait."""
    seen = []
    with pytest.raises(StopIteration):
        ledger.reserve(unit, job, memory_mb=mb, cpus=1, host_cpus=16, available=lambda: free,
                       on_wait=seen.append, sleep=lambda _s: (_ for _ in ()).throw(StopIteration))
    return seen[-1]


def _stats(usage_mb, *, inactive=0, active=0, slab=0):
    mb = 1024 * 1024
    return {"memory_stats": {"usage": usage_mb * mb, "stats": {
        "inactive_file": inactive * mb, "active_file": active * mb, "slab_reclaimable": slab * mb,
        "file": usage_mb * mb, "shmem": 1}}}


class UsageAPI:
    def __init__(self, rows, stats):
        self.rows, self.stats = rows, stats

    def request(self, method, path, **_kw):
        assert method == "GET"
        if path.startswith("/containers/json"):
            if isinstance(self.rows, Exception):
                raise self.rows
            return [{"Id": c, "State": state, "Labels": {test_run.UNIT_LABEL: unit}}
                    for c, unit, state in self.rows]
        value = self.stats[path.split("/")[2]]
        if isinstance(value, Exception):
            raise value
        return value


def test_unit_usage_sums_its_containers_without_reclaimable_cache():
    api = UsageAPI([("s", "j:a", "running"), ("p", "j:a", "running"), ("x", "j:b", "created")],
                   {"s": _stats(2400, inactive=1000, active=60, slab=40), "p": _stats(70)})
    assert test_run.unit_usage_mb(api) == {"j:a": 1370}


@pytest.mark.parametrize("bad", [RuntimeError("Docker HTTP 404"), {}, {"memory_stats": {}}, None])
def test_a_unit_with_an_unreadable_container_has_no_usage(bad):
    api = UsageAPI([("s", "j:a", "running"), ("p", "j:a", "running"), ("o", "k:b", "running")],
                   {"s": _stats(2400), "p": bad, "o": _stats(500)})
    assert test_run.unit_usage_mb(api) == {"k:b": 500}
    assert test_run.unit_usage_mb(UsageAPI(OSError("no docker"), {})) == {}


def test_unit_usage_never_swallows_the_job_deadline():
    with pytest.raises(TimeoutError):
        test_run.unit_usage_mb(UsageAPI(TimeoutError("deadline"), {}))
    with pytest.raises(TimeoutError):
        test_run.unit_usage_mb(UsageAPI([("s", "j:a", "running")], {"s": TimeoutError("deadline")}))


@pytest.mark.parametrize(("usage", "held"), [
    ({"run": 2100}, 7116),   # started: only what it has not used yet
    ({}, 9216),              # not started, or unreadable: its full limit
    ({"run": 99999}, 0),     # never negative
])
def test_a_granted_unit_holds_back_only_its_unused_limit(tmp_path, usage, held):
    """TASK-3825: MemAvailable already dropped by what a running unit uses."""
    ledger = _ledger(tmp_path)
    ledger.reserve("run", "j0", memory_mb=9216, cpus=6, host_cpus=16, available=lambda: 1 << 20)
    need = 9216 + test_run.MEMORY_HEADROOM_MB
    seen = []

    def attempt(free):
        return ledger.reserve("next", "j1", memory_mb=9216, cpus=6, host_cpus=16, available=lambda: free,
                              usage=lambda: usage, on_wait=seen.append,
                              sleep=lambda _s: (_ for _ in ()).throw(StopIteration))
    with pytest.raises(StopIteration):
        attempt(need + held - 1)
    assert seen[-1]["reason"] == "memory" and seen[-1]["held_mb"] == held
    assert f"{held} MB held for running tests" in test_run.describe_wait(seen[-1])
    assert attempt(need + held) == 0


def test_backfill_uses_the_same_unused_memory(tmp_path):
    """A waiter that fits once use is counted properly is not passed as short of memory."""
    ledger = _ledger(tmp_path)
    ledger.reserve("run", "j0", memory_mb=9216, cpus=1, host_cpus=16, available=lambda: 1 << 20)
    free = 9216 + test_run.MEMORY_HEADROOM_MB + 1000
    _park(ledger, "big", "j-big", 9216, free=free)
    seen = []
    with pytest.raises(StopIteration):
        ledger.reserve("small", "j-s", memory_mb=1024, cpus=1, host_cpus=16, available=lambda: free,
                       usage=lambda: {"run": 9000}, on_wait=seen.append,
                       sleep=lambda _s: (_ for _ in ()).throw(StopIteration))
    assert seen[-1]["reason"] == "queue"


def test_every_container_of_a_unit_carries_its_label(tmp_path):
    api = FakeAPI({})
    test_run.run_worker(api, _snapshot(), "job-1", {}, host_cpus=16, lock_root=tmp_path / "ledger")
    units = sorted((b["Labels"][test_run.RUN_LABEL], b["Labels"][test_run.UNIT_LABEL]) for b in api.created.values())
    assert units == [("export", "job-1:export"), ("job-db", "job-1:db"), ("job-unit", "job-1:unit"),
                     ("postgres", "job-1:db")]


def test_a_wait_reports_its_reason_and_numbers(tmp_path):
    """TASK-3262: a refused unit says it waits for memory, with the numbers."""
    info = _park(_ledger(tmp_path), "big", "j-big", 9216, free=9600)
    assert info["reason"] == "memory" and info["need_mb"] == 9216 and info["available_mb"] == 9600
    assert info["headroom_mb"] == test_run.MEMORY_HEADROOM_MB
    assert test_run.describe_wait(info).startswith("waiting for memory: needs 9216 MB + 5120 MB headroom")


@pytest.mark.parametrize(("content", "headroom"), [
    ("100000", 100000), (" 0\n", 0), ("junk", 5120), ("-5", 5120), ("999999", 5120), (None, 5120),
])
def test_headroom_override_file(tmp_path, content, headroom):
    """TASK-3262: a waiting job can be forced without squeezing host memory."""
    ledger = _ledger(tmp_path)
    if content is not None:
        (ledger.dir).mkdir(parents=True, exist_ok=True)
        (ledger.dir / test_run.HEADROOM_OVERRIDE_FILE).write_text(content)
    assert ledger.headroom_mb() == headroom


def test_headroom_override_makes_a_fitting_unit_wait_and_removal_admits_it(tmp_path):
    ledger = _ledger(tmp_path)
    ledger.dir.mkdir(parents=True, exist_ok=True)
    override = ledger.dir / test_run.HEADROOM_OVERRIDE_FILE
    override.write_text("200000")
    info = _park(ledger, "u", "j", 1024, free=32000)
    assert info["reason"] == "memory" and info["headroom_mb"] == 200000
    override.unlink()
    assert ledger.reserve("u", "j", memory_mb=1024, cpus=1, host_cpus=16, available=lambda: 32000) == 0


def test_a_small_unit_passes_a_waiter_short_of_memory(tmp_path):
    """TASK-3262: a 9 GB waiter that can't fit no longer holds a 4 GB unit that does."""
    ledger = _ledger(tmp_path)
    free = 4096 + test_run.MEMORY_HEADROOM_MB + 100
    _park(ledger, "big", "j-big", 9216, free=free)
    assert ledger.reserve("small", "j-small", memory_mb=4096, cpus=1, host_cpus=16,
                          available=lambda: free) == 0
    assert ledger.units()["small"]["granted"] and not ledger.units()["big"]["granted"]


@pytest.mark.parametrize("repo", ["llm-bawt", "bawthub"])
def test_a_focused_run_starts_with_13_gb_available(tmp_path, repo):
    """TASK-3839: a small run must not wait for a nearly idle host."""
    from llm_bawt.ops.seeds import _TEST_RUN_SUITES

    (job,) = (job for job in _TEST_RUN_SUITES[repo]["focused"] if not job.get("warn_only"))
    need = job["memory_mb"] + test_run.PG_MEMORY_MB
    assert _ledger(tmp_path).reserve("u", "j", memory_mb=need, cpus=6, host_cpus=16, available=lambda: 13 * 1024) == 0


def test_backfill_stops_once_the_waiter_has_queued_long_enough(tmp_path):
    now = [1000.0]
    ledger = _ledger(tmp_path, now=lambda: now[0])
    free = 4096 + test_run.MEMORY_HEADROOM_MB + 100
    _park(ledger, "big", "j-big", 9216, free=free)
    now[0] += test_run.BACKFILL_SECONDS + 1
    # Keep the waiter fresh (it still polls), then a small arrival must queue behind it.
    ledger._locked(lambda s: s["units"]["big"].update(seen=now[0]))
    info = _park(ledger, "small", "j-small", 4096, free=free)
    assert info["reason"] == "queue" and info["behind_job"] == "j-big"
    assert not ledger.units()["small"]["granted"]


def test_no_backfill_past_a_waiter_short_of_cpu(tmp_path):
    """Only memory waits may be passed; a CPU-bound earlier waiter keeps strict order."""
    ledger = _ledger(tmp_path)
    ledger.reserve("hold", "j0", memory_mb=1024, cpus=4, host_cpus=4, available=lambda: 1 << 20)
    with pytest.raises(StopIteration):
        ledger.reserve("cpu-waiter", "j1", memory_mb=1024, cpus=4, host_cpus=4, available=lambda: 1 << 20,
                       sleep=lambda _s: (_ for _ in ()).throw(StopIteration))
    ledger.release("hold")
    seen = []
    with pytest.raises(StopIteration):
        ledger.reserve("small", "j2", memory_mb=1024, cpus=1, host_cpus=4, available=lambda: 1 << 20,
                       on_wait=seen.append, sleep=lambda _s: (_ for _ in ()).throw(StopIteration))
    assert seen[-1]["reason"] == "queue"


def test_run_worker_publishes_the_wait_then_clears_it(tmp_path, monkeypatch):
    """The worker's receipt carries the wait while it lasts and nothing once admitted."""
    api, receipt, writes = FakeAPI({}), {}, []
    # run_worker wraps the API in FencedApi, whose admission poll sleeps 5 s.
    monkeypatch.setattr(test_run.FencedApi, "fenced_sleep", lambda self, _seconds: None)
    ledger_dir = tmp_path / "ledger"
    # A foreign waiter holding the head would make every unit queue; instead,
    # starve memory for the first two probes.
    probes = iter([0, 0])
    real = test_run.host_memory_available_mb
    test_run.host_memory_available_mb = lambda: next(probes, 1 << 20)
    try:
        test_run.run_worker(api, _snapshot(), "job-w", receipt, host_cpus=16, lock_root=ledger_dir,
                            checkpoint=lambda: writes.append(json.loads(json.dumps(receipt.get("progress")))))
    finally:
        test_run.host_memory_available_mb = real
    waiting = [w for w in writes if w]
    assert waiting and waiting[0]["state"] == "waiting" and "waiting for memory" in waiting[0]["message"]
    assert receipt.get("progress") is None


def test_wait_notice_text_names_holders_and_tmpfs():
    from llm_bawt.ops.wait_notice import notice_text

    text = notice_text({"reason": "memory", "need_mb": 9216, "headroom_mb": 8192, "available_mb": 9600,
                        "held_mb": 4096, "waited_s": 360, "shmem_mb": 5200,
                        "holders": [{"job": "gavel-gate", "mb": 4096}]})
    assert "6 min" in text and "gavel-gate 4096 MB" in text and "5200 MB" in text


def test_wait_notice_retries_a_failed_recipient_and_skips_cpu_waits():
    from types import SimpleNamespace

    from llm_bawt.ops import wait_notice

    waits = {"waits": [{"reason": "memory", "waited_s": 400, "need_mb": 1, "headroom_mb": 1,
                        "available_mb": 1, "held_mb": 0}]}
    rows = [("job-m", "caller", json.dumps(waits)),
            ("job-c", "caller", json.dumps({"waits": [{"reason": "cpu", "waited_s": 900}]}))]

    class Conn:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *_a, **_k):
            return SimpleNamespace(all=lambda: rows)

    calls, fail = [], {"caller"}

    class Deliveries:
        def enqueue(self, **kw):
            calls.append((kw["target_bot_id"], kw["metadata"]["ops_job_id"]))
            if kw["target_bot_id"] in fail:
                fail.discard(kw["target_bot_id"])
                raise RuntimeError("store down")
            return SimpleNamespace(id=kw["idempotency_key"]), False

    sender = wait_notice.WaitNoticeSender(SimpleNamespace(connect=Conn), Deliveries(),
                                          coordinators=lambda: ["coord"])
    sender.deliver_due()
    sender.deliver_due()
    assert calls == [("caller", "job-m"), ("coord", "job-m"), ("caller", "job-m"), ("coord", "job-m")]
    sender.deliver_due()
    assert len(calls) == 4  # complete: no more passes; the CPU wait never notified
