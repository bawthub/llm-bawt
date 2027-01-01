"""TASK-4163: test runs on a second machine's Docker, and back on this one."""
from __future__ import annotations

import http.server
import json
import os
import re
import shutil
import socketserver
import subprocess
import threading

import pytest

from llm_bawt.ops import test_host, test_run
from llm_bawt.ops.job_protocol import DockerAPI
from tests.test_ops_test_run import SHA, FakeAPI, _spec

SPARE = {"slug": "spare", "name": "Spare PC", "enabled": True, "suites": ["focused", "full"]}


def test_a_spec_no_longer_names_a_machine():
    with pytest.raises(ValueError):
        test_run.validate_spec(_spec(test_host={"name": "spare", "socket_dir": "/srv/test-host"}))


@pytest.mark.parametrize("text", [None, "{", "[]", '{"helpers": [{"slug": "../x", "name": "x"}]}'])
def test_unreadable_settings_or_an_unsafe_folder_name_mean_no_helpers(tmp_path, text):
    if text is not None:
        (tmp_path / test_host.HELPERS_DIR).mkdir()
        (tmp_path / test_host.HELPERS_DIR / test_host.SETTINGS).write_text(text)
    assert test_host.helpers(tmp_path) == []


@pytest.fixture
def hosts(monkeypatch, tmp_path):
    """run() with the wire replaced: what the remote reports and what is shipped."""
    monkeypatch.setattr(test_run, "host_memory_available_mb", lambda: 1 << 20)
    monkeypatch.setattr("os.cpu_count", lambda: 16)
    state = {"info": {"NCPU": 16, "MemTotal": 20 << 30}, "shipped": []}
    monkeypatch.setattr(test_host, "_get", lambda api, path: state["info"])
    monkeypatch.setattr(test_host, "ship_image", lambda local, remote, ref: state["shipped"].append(ref))
    monkeypatch.setattr(test_host, "ship_source", lambda *a: state["shipped"].append("source") or "vol-repo")
    lock_root = tmp_path / ".target-locks"
    lock_root.mkdir()
    state["lock_root"] = lock_root

    def have(*rows):
        folder = tmp_path / test_host.HELPERS_DIR
        folder.mkdir(exist_ok=True)
        (folder / test_host.SETTINGS).write_text(json.dumps({"helpers": rows}))
    state["have"] = have
    have(SPARE)

    def go(local, remote, **over):
        receipt = {}
        snapshot = {"spec": _spec(), "resolved_args": {"commit": SHA, "suite": "gate"}, **over}
        try:
            connect = remote if callable(remote) else lambda _path: remote
            return test_host.run(local, connect, snapshot, "job1", receipt, lock_root=lock_root), receipt
        except RuntimeError as exc:
            return exc, receipt
    state["go"] = go
    return state


def _ok():
    return FakeAPI({})


def test_a_run_goes_to_the_test_host_from_the_shipped_repository(hosts):
    local, remote = _ok(), _ok()
    summary, receipt = hosts["go"](local, remote)
    assert "PASSED" in summary and summary.endswith("ran on Spare PC")
    assert not local.created and "test_host_skipped" not in receipt
    assert hosts["shipped"] == ["sample-toolchain:1", test_run.PG_IMAGE, "source"]
    mounts = [m for body in remote.created.values() for m in body.get("HostConfig", {}).get("Mounts", [])]
    assert mounts and all(m["Type"] == "volume" for m in mounts)  # Nothing of this host's disk is bound there.


@pytest.mark.parametrize("why", ["off", "queued"])
def test_a_host_that_is_off_or_full_is_skipped(hosts, why):
    if why == "off":
        hosts["info"] = None
    else:
        ledger = test_run.AdmissionLedger(hosts["lock_root"] / "host-spare", jobs_root=hosts["lock_root"].parent)

        def queue(job):
            ledger._locked(lambda s: s["units"].update({f"{job}:x": {
                "job": job, "mb": 1, "cpus": 1, "ticket": 1, "granted": False, "seen": ledger.clock()}}))
        queue("o")
        assert test_host.TestHost(SPARE, None, hosts["lock_root"]).refusal() is None  # One waiting run is normal.
        queue("q")
    local, remote = _ok(), _ok()
    summary, receipt = hosts["go"](local, remote)
    assert "PASSED" in summary and local.created and not remote.created
    assert receipt["test_host_skipped"][0]["reason"] == {"off": "not answering", "queued": "full"}[why]


@pytest.fixture
def short_here(hosts, monkeypatch):
    """The spare host is full, and this one's memory is what ``state["free"]()`` says."""
    ledger = test_run.AdmissionLedger(hosts["lock_root"] / "host-spare", jobs_root=hosts["lock_root"].parent)
    for job in ("o", "q"):
        ledger._locked(lambda s, job=job: s["units"].update({f"{job}:x": {
            "job": job, "mb": 1, "cpus": 1, "ticket": 1, "granted": False, "seen": ledger.clock()}}))
    # From another thread: memory is read while the ledger is locked. Both leave: one
    # that stayed would hold its place ahead of the moved run until it went stale.
    hosts["free_spare"] = lambda: threading.Thread(
        target=lambda: [ledger.release_job(job) for job in ("q", "o")]).start()
    hosts["here"] = test_run.AdmissionLedger(hosts["lock_root"], jobs_root=hosts["lock_root"].parent)
    monkeypatch.setattr(test_run, "host_memory_available_mb", lambda: hosts["free"]())
    monkeypatch.setattr(test_run, "MOVE_ASK_SECONDS", 0)
    real = test_run.FencedApi.fenced_sleep
    monkeypatch.setattr(test_run.FencedApi, "fenced_sleep", lambda self, _s: real(self, 0.01))
    return hosts


@pytest.mark.parametrize("stage", ["export", "tests"])
def test_a_run_waiting_here_moves_once_the_host_has_room(short_here, stage):
    local, remote, asked = _ok(), _ok(), []

    def free():
        if stage == "tests" and not local.created:
            return 1 << 20  # Room for the export, then none for its tests.
        asked.append(1)
        if len(asked) == 5:
            short_here["free_spare"]()
        return 0
    short_here["free"] = free
    summary, receipt = short_here["go"](local, remote)
    assert summary.endswith("ran on Spare PC") and receipt["test_run"]["verdict"] == "PASSED"
    assert receipt["test_host_moved"] == {"name": "Spare PC"} and "test_host_skipped" not in receipt
    assert set(local.created) <= local.removed and len(local.created) == (stage == "tests")
    assert short_here["here"].units() == {}  # It no longer holds a place in the queue here.


@pytest.mark.parametrize("exits", [{}, {"job-unit": 2}])
def test_a_run_with_a_finished_test_stays_here(short_here, exits):
    local, remote = FakeAPI(exits, outputs={"job-unit": b"assert 1 == 2\n"} if exits else None), _ok()
    done = []

    def free():
        roles = [b["Labels"][test_run.RUN_LABEL] for b in local.created.values()]
        if "job-unit" not in roles:
            return 6144 + test_run.MEMORY_HEADROOM_MB  # Only the job without a database fits.
        done.append(1)
        if len(done) == 20:
            short_here["free_spare"]()
        return 1 << 20 if len(done) > 60 else 0
    short_here["free"] = free
    result, receipt = short_here["go"](local, remote)
    assert not remote.created and "test_host_moved" not in receipt
    assert receipt["test_run"]["verdict"] == ("FAILED" if exits else "PASSED")


@pytest.fixture
def full_there(hosts, monkeypatch):
    """The spare host has ``left`` MB of its test budget; this one's memory is ``state["free"]()``."""
    def fill(left):
        ledger = test_host.TestHost(SPARE, None, hosts["lock_root"]).ledger
        ledger.reserve("busy", "busy", memory_mb=20480 - test_host.HEADROOM_MB - left, cpus=1, host_cpus=16)
        hosts["there"] = ledger
    hosts["fill"] = fill
    hosts["here"] = test_run.AdmissionLedger(hosts["lock_root"], jobs_root=hosts["lock_root"].parent)
    monkeypatch.setattr(test_run, "host_memory_available_mb", lambda: hosts["free"]())
    monkeypatch.setattr(test_run, "MOVE_ASK_SECONDS", 0)
    real = test_run.FencedApi.fenced_sleep
    monkeypatch.setattr(test_run.FencedApi, "fenced_sleep", lambda self, _s: real(self, 0.01))
    return hosts


def _roles(api):
    return {b["Labels"][test_run.RUN_LABEL] for b in api.created.values()}


@pytest.mark.parametrize("left", [0, 2000])  # No room for its export, or only for that.
def test_a_run_waiting_there_comes_back_once_this_host_has_room_for_it(full_there, left):
    local, remote, asked = _ok(), _ok(), []
    begin = 1024 + 7168 + test_run.MEMORY_HEADROOM_MB  # The export and the largest test.

    def free():
        asked.append(1)
        return begin - 1 if len(asked) < 6 else begin
    full_there["free"] = free
    full_there["fill"](left)
    summary, receipt = full_there["go"](local, remote)
    assert receipt["test_run"]["verdict"] == "PASSED" and len(asked) >= 6
    assert summary.endswith("ran on this host: Spare PC was full while this host had room")
    assert receipt["test_host_skipped"][0]["reason"] == "full while this host had room"
    assert not any(role.startswith("job-") for role in _roles(remote)) and set(remote.created) <= remote.removed
    assert ("DELETE", "/volumes/llm-bawt-ops-test-" + test_run.names("job1")["tag"] + "-repo") in remote.calls
    assert set(full_there["there"].units()) == {"busy"} and full_there["here"].units() == {}


def test_a_run_that_came_back_never_leaves_again(full_there, monkeypatch):
    local, remote, moves = _ok(), _ok(), []
    worker = test_run.run_worker

    def spy(api, *a, **kw):
        moves.append((api is remote, kw.get("room_elsewhere") is not None))
        return worker(api, *a, **kw)
    monkeypatch.setattr(test_run, "run_worker", spy)
    full_there["free"] = lambda: 1 << 20
    full_there["fill"](0)
    full_there["go"](local, remote)
    assert moves == [(True, True), (False, False)]


def test_a_run_that_moved_there_never_comes_back(short_here, monkeypatch):
    local, remote, moves = _ok(), _ok(), []
    worker = test_run.run_worker

    def spy(api, *a, **kw):
        moves.append((api is remote, kw.get("room_elsewhere") is not None))
        return worker(api, *a, **kw)
    monkeypatch.setattr(test_run, "run_worker", spy)
    short_here["free"] = lambda: short_here["free_spare"]() or 0
    monkeypatch.setattr(test_host, "claim", lambda *_a: pytest.fail("asked for room here again"))
    short_here["go"](local, remote)
    assert [there for there, _ in moves] == [False, True]


ATTIC = {**SPARE, "slug": "attic", "name": "Attic PC"}


def test_a_run_goes_to_the_least_busy_helper(hosts):
    hosts["have"](SPARE, ATTIC)
    test_host.TestHost(SPARE, None, hosts["lock_root"]).ledger.reserve("x", "x", memory_mb=1, cpus=1, host_cpus=16)
    used = []
    remote = _ok()
    summary, _ = hosts["go"](_ok(), lambda path: used.append(path.split("/")[-2:]) or remote)
    assert summary.endswith("ran on Attic PC") and used == [["spare", "docker.sock"], ["attic", "docker.sock"]]


@pytest.mark.parametrize("change", [{"enabled": False}, {"suites": ["focused"]}, {"suites": []}])
def test_a_helper_that_is_off_or_not_for_this_test_is_left_alone(hosts, change):
    hosts["have"]({**SPARE, **change})
    local = _ok()
    summary, receipt = hosts["go"](local, lambda _path: pytest.fail("contacted a PC that takes no such work"))
    assert "PASSED" in summary and "ran on" not in summary and local.created and "test_host_skipped" not in receipt


@pytest.mark.parametrize("limit, fits", [(4096, False), (7168, True)])  # Its largest test needs 7168 MB.
def test_a_memory_limit_below_the_largest_test_skips_the_helper(hosts, limit, fits):
    hosts["have"]({**SPARE, "memory_mb": limit})
    local, remote = _ok(), _ok()
    summary, receipt = hosts["go"](local, remote)
    assert "PASSED" in summary and bool(remote.created) is fits and bool(local.created) is not fits
    assert fits or receipt["test_host_skipped"] == [{"name": "Spare PC", "reason": "too small for these tests"}]


def test_turning_a_helper_off_brings_back_a_run_that_waits_there(full_there):
    local, remote, asked = _ok(), _ok(), []

    def free():  # No room here either, until after the switch.
        asked.append(1)
        if len(asked) == 3:
            full_there["have"]({**SPARE, "enabled": False})
        return 0 if len(asked) < 6 else 1 << 20
    full_there["free"] = free
    full_there["fill"](0)
    summary, _ = full_there["go"](local, remote)
    assert summary.endswith("ran on this host: Spare PC was turned off or in use")
    assert not any(role.startswith("job-") for role in _roles(remote))


@pytest.mark.parametrize("when", ["before", "while asking"])
def test_a_run_with_a_test_started_there_stays_there(full_there, monkeypatch, when):
    local, remote, claimed = _ok(), _ok(), []
    full_there["free"] = lambda: 1 << 20
    full_there["fill"](7168)  # One test at a time.
    real = test_host.claim

    def claim(ledger, *a):
        claimed.append(real(ledger, *a))
        full_there["there"].release_job("busy")
        for _ in range(500):  # Its tests start there before the answer is used.
            if any(role.startswith("job-") for role in _roles(remote)):
                break
            threading.Event().wait(0.01)
        return claimed[-1]
    if when == "while asking":
        full_there["there"].release_job("busy")
        full_there["fill"](2000)
        monkeypatch.setattr(test_host, "claim", claim)
    summary, receipt = full_there["go"](local, remote)
    assert summary.endswith("ran on Spare PC") and not local.created and "test_host_skipped" not in receipt
    assert receipt["test_run"]["verdict"] == "PASSED" and full_there["here"].units() == {}
    assert claimed == ([True] if when == "while asking" else [])


def test_two_runs_never_come_back_for_the_same_room(hosts, monkeypatch):
    begin = 1024 + 7168 + test_run.MEMORY_HEADROOM_MB
    monkeypatch.setattr(test_run, "host_memory_available_mb", lambda: begin)
    ledger = test_run.AdmissionLedger(hosts["lock_root"])
    assert test_host.claim(ledger, _ok(), _spec(), "gate", "one")
    held = ledger.units()
    assert not test_host.claim(ledger, _ok(), _spec(), "gate", "two") and ledger.units() == held


def test_a_real_test_failure_there_is_the_answer(hosts):
    local = _ok()
    error, receipt = hosts["go"](local, FakeAPI({"job-unit": 2}, outputs={"job-unit": b"assert 1 == 2\n"}))
    assert isinstance(error, RuntimeError) and not local.created
    assert receipt["test_run"]["verdict"] == "FAILED"


@pytest.mark.parametrize("sibling", [None, 0, 137])
def test_a_failed_job_outranks_every_sign_of_a_lost_host(hosts, monkeypatch, sibling):
    host = test_host.TestHost(SPARE, None, hosts["lock_root"])
    monkeypatch.setattr(test_host, "_get", lambda api, path: None)
    jobs = [{"exit": sibling}, {"exit": 1}]
    assert not host.lost({"verdict": "FAILED", "jobs": jobs})
    assert not host.lost({"verdict": "FAILED", "jobs": jobs[::-1]})
    assert host.lost({"verdict": "FAILED", "jobs": jobs[:1]})
    # A warning settles nothing: the tests themselves still have to run.
    assert host.lost({"verdict": "FAILED", "jobs": [jobs[0], {"exit": 2, "warn_only": True}]})


@pytest.mark.parametrize("fault", ["ship", "killed", "gone"])
def test_a_host_lost_partway_reruns_here(hosts, monkeypatch, fault):
    remote = FakeAPI({"job-unit": 137 if fault == "killed" else 0}, outputs={"job-unit": b""})
    if fault == "ship":
        monkeypatch.setattr(test_host, "ship_source", lambda *a: (_ for _ in ()).throw(ConnectionResetError("gone")))
    if fault == "gone":
        answers = [hosts["info"]]
        monkeypatch.setattr(test_host, "_get", lambda api, path: answers.pop() if answers else None)
    local = _ok()
    summary, receipt = hosts["go"](local, remote)
    assert "PASSED" in summary and local.created
    assert receipt["test_run"]["verdict"] == "PASSED"
    assert receipt["test_host_skipped"][0]["reason"].startswith("lost during the run")


def test_a_run_past_its_deadline_is_not_started_again(hosts, monkeypatch):
    local = _ok()

    def late(*_a):
        local.deadline_passed = True
        raise TimeoutError("deadline")
    monkeypatch.setattr(test_host, "ship_source", late)
    with pytest.raises(TimeoutError):
        hosts["go"](local, _ok())
    assert not local.created


def test_the_host_ledger_counts_limits_against_its_whole_memory(tmp_path):
    ledger = test_run.AdmissionLedger(tmp_path / "l", capacity_mb=20000, headroom_mb=1000)
    kw = {"cpus": 1, "host_cpus": 16}
    assert ledger.reserve("a", "a", memory_mb=9000, **kw) == 0
    assert ledger.reserve("b", "b", memory_mb=9000, **kw) == 0

    class Waited(Exception):
        pass

    def sleep(_s):
        assert ledger.waiting_jobs() == {"c"}
        raise Waited
    with pytest.raises(Waited):
        ledger.reserve("c", "c", memory_mb=9000, sleep=sleep, **kw)
    with pytest.raises(test_run.AdmissionRefused):
        ledger.reserve("d", "d", memory_mb=19500, **kw)


def test_the_limits_granted_there_fit_in_its_memory(hosts):
    ledger = test_host.TestHost(SPARE, None, hosts["lock_root"]).ledger  # 20 GB

    def full(_s):
        raise test_run.Stopped("full")
    for job in ("a", "b"):
        ledger.reserve(job, job, memory_mb=7168, cpus=6, host_cpus=16, sleep=full)
    with pytest.raises(test_run.Stopped):
        ledger.reserve("c", "c", memory_mb=7168, cpus=6, host_cpus=16, sleep=full)
    ledger.reserve("small", "small", memory_mb=4096, cpus=1, host_cpus=16, sleep=full)


def test_a_wait_there_names_that_host_and_asks_for_nothing(hosts):
    from llm_bawt.ops.wait_notice import notice_text

    ledger, seen = test_host.TestHost(SPARE, None, hosts["lock_root"]).ledger, []
    ledger.reserve("a", "gate-1", memory_mb=16000, cpus=1, host_cpus=16)
    with pytest.raises(StopIteration):
        ledger.reserve("b", "b", memory_mb=12000, cpus=1, host_cpus=16, on_wait=seen.append,
                       sleep=lambda _s: (_ for _ in ()).throw(StopIteration))
    wait = {**seen[-1], "waited_s": 360}
    assert wait["reason"] == "memory" and wait["host"] == "Spare PC" and "shmem_mb" not in wait
    text = notice_text(wait)
    assert "waited 6 min for room on the test host Spare PC" in text
    assert "gate-1 16000 MB" in text and "Nothing to do" in text
    assert "Spare PC has 20480 MB for tests" in text
    assert "tmpfs" not in text and "free it" not in text and "{" not in text


class _UnixServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True


def _serve(path, handler):
    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        address_string = log_message = lambda *a: ""

        def _any(self):
            body = b""
            if self.headers.get("Transfer-Encoding") == "chunked":
                while size := int(self.rfile.readline(), 16):
                    body += self.rfile.read(size)
                    self.rfile.readline()
                self.rfile.readline()
            status, reply = handler(self.command, self.path, body)
            self.send_response(status)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)
        do_GET = do_PUT = do_POST = _any
    server = _UnixServer(str(path), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return DockerAPI(10, socket_path=str(path))


def test_a_missing_image_is_streamed_between_the_daemons_and_a_load_error_is_raised(tmp_path):
    tar, loaded, reply = os.urandom(700_000), [], [b'{"stream":"Loaded"}']

    def remote_handler(method, path, body):
        if method == "GET":
            return (200, b"{}") if loaded else (404, b"{}")
        loaded.append(body)
        return 200, reply[0]
    local = _serve(tmp_path / "a", lambda *_: (200, tar))
    remote = _serve(tmp_path / "b", remote_handler)
    test_host.ship_image(local, remote, "sample:1")
    assert loaded == [tar]
    test_host.ship_image(local, remote, "sample:1")
    assert len(loaded) == 1  # Already there.
    loaded.clear()
    reply[0] = b'{"errorDetail":{},"error":"no space left"}'
    with pytest.raises(RuntimeError, match="no space left"):
        test_host.ship_image(local, remote, "sample:1")


def test_a_host_that_does_not_answer_is_refused(tmp_path):
    host = test_host.TestHost(SPARE, DockerAPI(1, socket_path=str(tmp_path / "none")), tmp_path / "locks")
    assert host.refusal() == "not answering"
    up = _serve(tmp_path / "up", lambda *_: (200, json.dumps({"NCPU": 8, "MemTotal": 8 << 30}).encode()))
    assert test_host.TestHost(SPARE, up, tmp_path / "locks").refusal() is None


@pytest.mark.parametrize("prefix", [False, True])
def test_the_packed_repository_serves_the_normal_checkout(tmp_path, prefix):
    def git(*args, cwd):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=cwd,
                              check=True, capture_output=True, text=True).stdout.strip()
    repo, packed, dest = tmp_path / "repo", tmp_path / "out/repo", tmp_path / "src"
    repo.mkdir()
    git("init", "-q", cwd=repo)
    for name in ("one", "two"):
        git("commit", "-q", "--allow-empty", "-m", name, cwd=repo)
    head, base = git("rev-parse", "HEAD", cwd=repo), git("rev-parse", "HEAD~1", cwd=repo)
    git("update-ref", "refs/remotes/origin/main", base, cwd=repo)
    git("symbolic-ref", "refs/remotes/origin/HEAD", "refs/remotes/origin/main", cwd=repo)
    commit = head[:12] if prefix else head

    def run(script, source, arg):
        places = {"file:///repo": f"file://{source}", "=/repo": f"={source}", "/work": str(tmp_path / "w"),
                  "/out/repo": str(packed)}
        script = re.sub("|".join(places), lambda m: places[m[0]], script)
        ran = subprocess.run([shutil.which("sh"), "-c", script, "t", arg], capture_output=True, text=True,
                             env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path)})
        assert ran.returncode == 0 and "warning" not in ran.stderr, ran.stderr
    source = repo / ".git"
    run(test_host.ship_body(_spec(), commit, "job1")["Entrypoint"][2], source, commit)
    run("set -eu; " + test_run.resolve_script(commit) + test_run.checkout_script(str(dest)), packed, commit)
    assert git("rev-parse", "HEAD", cwd=dest) == head
    assert git("merge-base", "origin/main", "HEAD", cwd=dest) == base
