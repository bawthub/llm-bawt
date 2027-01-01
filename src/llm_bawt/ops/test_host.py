"""Run test jobs on helper PCs' Docker (TASK-4163, TASK-4948). STANDARD LIBRARY ONLY.

The service keeps a folder of helper PCs beside the job receipts, which every
worker already mounts: ``helpers.json`` holds what the person allows on each,
and ``<slug>/docker.sock`` is that PC's Docker, kept connected by the service.
Workers have no network, so that socket is the only way there. Settings are
read when they are needed, so turning a PC off also reaches a run that waits.

A run goes to the least busy PC that is on, answers, allows that kind of test
and has room for it, and runs on this host otherwise, or again on this host
when the PC is lost partway. A run that has to wait for room here goes to a PC
as soon as one can take it, and one that waits there with no test started comes
back once this host has room or the PC is turned off; a run moves once at most,
so it never goes back and forth. The commit and the images travel over the same
socket, so a helper needs Docker and nothing else: no checkout, no registry
login, no credentials.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from urllib.parse import quote, urlencode

if __package__:
    from . import test_run
else:  # pragma: no cover - standalone worker image
    import test_run

#: The helper PCs' folder, beside the job receipt directories.
HELPERS_DIR = ".helper-pcs"
SETTINGS = "helpers.json"
FOCUSED, FULL = "focused", "full"
_SLUG = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
PING_SECONDS = 5
#: One silent request to it, such as an image load. A dead tunnel closes sooner.
REQUEST_SECONDS = 600
#: Kept for the machine's own system. It runs nothing but tests, and the limits
#: of the jobs there never add up to more than the rest: jobs reach 5.5 of 7 GB,
#: and what they leave is the file cache. Granting 1.5 times its memory left no
#: cache, and every run read from disk instead of working (TASK-4950).
HEADROOM_MB = 1024
#: Runs that may wait for room there before the next one stays on this host. One
#: gate alone has jobs waiting, so a single waiter does not mean full.
MAX_WAITING_RUNS = 2
SHIP_MEMORY_MB, SHIP_CPUS = 1024, 2
_CHUNK = 256 * 1024
#: Exit codes of a container that was killed instead of finishing.
_KILLED = (137, 143)


def helpers(jobs_root) -> list[dict]:
    """The helper PCs as the person has them set now. An unreadable file means
    none: the run then happens on this host."""
    try:
        rows = json.loads((Path(jobs_root) / HELPERS_DIR / SETTINGS).read_text())["helpers"]
        return [row for row in rows if _SLUG.fullmatch(row["slug"]) and isinstance(row["name"], str)]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def allowed(helper: dict, spec: dict, suite: str) -> bool:
    """Whether this PC takes new work of this kind."""
    kind = FOCUSED if test_run.focused(spec["suites"][suite]) else FULL
    return helper.get("enabled") is True and not helper.get("in_use") and kind in (helper.get("suites") or ())


def largest_need_mb(spec: dict, suite: str) -> int:
    """The most memory any one part of this run asks for at once."""
    needs = [test_run.job_need(job)["memory_mb"] for job in spec["suites"][suite] if not job.get("warn_only")]
    return max([test_run.EXPORT_MEMORY_MB, *needs, *([test_run.DEPS_MEMORY_MB] if spec.get("deps") else [])])


def _get(api, path: str):
    """A GET bounded by PING_SECONDS, or None when nothing useful answers."""
    conn = api.connect(PING_SECONDS)  # Connects on the first request.
    try:
        conn.request("GET", path)
        response = conn.getresponse()
        body = response.read(1024 * 1024)
        return json.loads(body) if response.status == 200 else None
    except test_run.UNREADABLE:
        return None
    finally:
        conn.close()


def pipe(source, source_path: str, dest, method: str, dest_path: str) -> None:
    """Stream one Docker tar response straight into another daemon's request."""
    out, into = source.connect(source.timeout), dest.connect(dest.timeout)
    try:
        out.request("GET", source_path)
        tar = out.getresponse()
        if tar.status != 200:
            raise RuntimeError(f"Docker HTTP {tar.status}: {tar.read(2048).decode(errors='replace')}")
        into.request(method, dest_path, body=iter(lambda: tar.read(_CHUNK), b""), encode_chunked=True,
                     headers={"Content-Type": "application/x-tar", "Transfer-Encoding": "chunked"})
        done = into.getresponse()
        reply = done.read(1024 * 1024).decode(errors="replace")
        # An image load reports its errors inside a 200 response.
        if done.status != 200 or '"error"' in reply:
            raise RuntimeError(f"Docker HTTP {done.status}: {reply[-2048:]}")
    finally:
        out.close()
        into.close()


def ship_image(local, remote, reference: str) -> None:
    path = f"/images/{quote(reference, safe='')}"
    try:
        remote.request("GET", path + "/json")
    except RuntimeError as exc:
        if "404" not in str(exc):
            raise
        pipe(local, path + "/get", remote, "POST", "/images/load?quiet=1")
        remote.request("GET", path + "/json")


def ship_body(spec: dict, commit: str, job_id: str) -> dict:
    """Copy the commit's recent history and the published branch into a bare
    repository at /out/repo that serves :func:`test_run.checkout_script` just
    like the checkout's own Git directory."""
    script = ("set -eu; mkdir -p /work/home; " + test_run.resolve_script(commit) +
              "git config --global --add safe.directory '*'; "
              "git init -q --bare /out/repo; cd /out/repo; "
              "git -c protocol.version=2 fetch -q --depth 200 --no-tags file:///repo \"$1:refs/heads/tested\"; "
              + test_run.PUBLISHED_BRANCH +
              "if [ -n \"$published\" ]; then "
              "git -c protocol.version=2 fetch -q --depth 200 --no-tags file:///repo \"+$published:$published\"; "
              "git symbolic-ref refs/remotes/origin/HEAD \"$published\"; fi")
    return {"Image": spec["toolchain_image"], "Entrypoint": ["/bin/sh", "-c", script, "ship"],
            "Cmd": [commit], "Env": list(test_run.ENV), "WorkingDir": "/",
            "AttachStdout": True, "AttachStderr": True, "Tty": False,
            "Labels": test_run.labels(job_id, "ship"),
            "HostConfig": test_run.host_config(memory_mb=SHIP_MEMORY_MB, cpus=SHIP_CPUS,
                                               mounts=[test_run.repo_mount(spec)], network="none", work=True)}


def ship_source(local, remote, spec: dict, commit: str, job_id: str) -> str:
    """Put the commit in a per-job volume on the test host; returns its name."""
    n = test_run.names(job_id)
    made: list = []
    try:
        cid = test_run.create(local, f"{n['volume']}-ship", ship_body(spec, commit, job_id), made)
        status, output = test_run.run_attached(local, cid)
        if status != 0:
            raise RuntimeError(f"could not pack {commit}: exit {status}\n{output[-2000:]}")
        volume = f"{n['volume']}-repo"
        remote.request("POST", "/volumes/create", body={"Name": volume, "Labels": test_run.labels(job_id, "volume")})
        # Never started: Docker unpacks into its mounted volume.
        holder = test_run.create(remote, f"{n['volume']}-repo", {
            "Image": spec["toolchain_image"], "Entrypoint": ["/bin/true"], "Cmd": [],
            "Labels": test_run.labels(job_id, "repo"),
            "HostConfig": {"NetworkMode": "none", "Mounts": [
                {"Type": "volume", "Source": volume, "Target": "/repo"}]}}, [])
        pipe(local, f"/containers/{cid}/archive?" + urlencode({"path": "/out/repo"}),
             remote, "PUT", f"/containers/{holder}/archive?" + urlencode({"path": "/"}))
        return volume
    finally:
        for cid in made:
            local.request("DELETE", f"/containers/{quote(cid, safe='')}?force=1&v=1")


class TestHost:
    """One helper PC, with its own memory budget and queue."""

    __test__ = False  # Not a pytest class.

    def __init__(self, helper: dict, api, lock_root):
        self.slug, self.name, self.api = helper["slug"], helper["name"], api
        info = _get(api, "/info") or {}
        self.cpus, self.memory_mb = info.get("NCPU"), (info.get("MemTotal") or 0) // (1024 * 1024)
        if helper.get("memory_mb"):  # The person's limit is for the tests alone.
            self.memory_mb = min(self.memory_mb, helper["memory_mb"] + HEADROOM_MB)
        self.ledger = test_run.AdmissionLedger(
            Path(lock_root) / f"host-{self.slug}", jobs_root=Path(lock_root).parent, host=self.name,
            capacity_mb=self.memory_mb, headroom_mb=HEADROOM_MB)

    def refusal(self, need_mb: int = 0) -> str | None:
        """Why a new run can't go there now, or None."""
        if not self.cpus or not self.memory_mb:
            return "not answering"
        if need_mb > self.memory_mb - HEADROOM_MB:
            return "too small for these tests"
        return "full" if len(self.ledger.waiting_jobs()) >= MAX_WAITING_RUNS else None

    def lost(self, result: dict) -> bool:
        """Whether a failed run says nothing about the tests: the machine went
        away, or something other than a test ended it. A job that ran and failed
        settles it, whatever happened to the rest: a rerun must not hide it."""
        exits = [job.get("exit") for job in result.get("jobs") or [] if not job.get("warn_only")]
        if any(code not in (0, None, *_KILLED) for code in exits):
            return False
        return result.get("verdict") != "FAILED" or any(exits) or None in exits or _get(self.api, "/info") is None


def claim(ledger, api, spec: dict, suite: str, job_id: str) -> bool:
    """Reserve what this run needs to begin on ``ledger``'s host, if all of it
    fits there now: its export, its dependencies and its largest test. The run
    finds them granted when it gets there, so two runs never move for the same
    room. Holds nothing when it says no."""
    import os

    def full(_seconds):
        raise test_run.Stopped("no room now")
    tests = [job for job in spec["suites"][suite] if not job.get("warn_only")]
    if not tests:
        return False
    largest = max(tests, key=lambda job: test_run.job_need(job)["memory_mb"])
    needs = {"export": {"memory_mb": test_run.EXPORT_MEMORY_MB, "cpus": test_run.EXPORT_CPUS},
             largest["name"]: test_run.job_need(largest)}
    if spec.get("deps"):
        needs["deps"] = {"memory_mb": test_run.DEPS_MEMORY_MB, "cpus": test_run.DEPS_CPUS}
    try:
        for name, need in needs.items():
            ledger.reserve(f"{job_id}:{name}", job_id, **need, host_cpus=os.cpu_count() or 4, sleep=full,
                           alive=lambda other: test_run.job_alive(api, other),
                           usage=lambda: test_run.unit_usage_mb(api))
    except (test_run.Stopped, test_run.AdmissionRefused):
        ledger.release_job(job_id)
        return False
    return True


def run(local, connect, snapshot: dict, job_id: str, receipt: dict, *, lock_root, checkpoint=None) -> str:
    """Run on a helper PC when one can take the job, else on this host. A run
    that waits on either moves to the other when that has room, once.
    ``connect(socket_path)`` returns a client for the Docker behind it."""
    spec = test_run.validate_spec(snapshot["spec"])
    suite = snapshot["resolved_args"]["suite"]
    jobs_root = Path(lock_root).parent

    def here(room_elsewhere=None):
        return test_run.run_worker(local, snapshot, job_id, receipt, lock_root=lock_root, checkpoint=checkpoint,
                                   room_elsewhere=room_elsewhere)

    if not helpers(jobs_root):
        return here()
    need_mb = largest_need_mb(spec, suite)

    def check_deadline():
        if getattr(local, "deadline_passed", False):  # A broad except may have eaten the signal.
            raise TimeoutError("operation execution deadline exceeded")

    def probe():
        """The least busy PC that can take this run now, or None, and why the others can't."""
        ready, skipped = [], []
        for helper in helpers(jobs_root):
            if not allowed(helper, spec, suite):
                continue
            api = connect(str(jobs_root / HELPERS_DIR / helper["slug"] / "docker.sock"))
            host = TestHost(helper, api, lock_root)
            reason = host.refusal(need_mb)
            check_deadline()
            if reason is None:
                ready.append(host)
            else:
                skipped.append({"name": host.name, "reason": reason})
        return min(ready, key=lambda host: len(host.ledger.units()), default=None), skipped

    def turned_off(host):
        return not any(row["slug"] == host.slug and allowed(row, spec, suite) for row in helpers(jobs_root))

    def note(skipped):
        return "".join(f"\nran on this host: {row['name']} was {row['reason']}" for row in skipped)

    host, skipped = probe()
    moved = host is None
    if moved:
        if skipped:
            receipt["test_host_skipped"] = skipped
        try:
            return here(lambda _begun: probe()[0] is not None) + note(skipped)
        except test_run.Moved:
            for stale in ("test_host_skipped", "test_run_cleanup"):  # The next run here reaps what is left.
                receipt.pop(stale, None)
            host, skipped = probe()
            if host is None:  # Taken or turned off in the meantime.
                if skipped:
                    receipt["test_host_skipped"] = skipped
                return here() + note(skipped)
            receipt["test_host_moved"] = {"name": host.name}

    def prepare(pinned_spec, commit, volumes):
        volumes.append(f"{test_run.names(job_id)['volume']}-repo")
        ship_image(local, host.api, pinned_spec["toolchain_image"])
        if any(job.get("postgres") is True for job in pinned_spec["suites"][suite]):
            ship_image(local, host.api, test_run.PG_IMAGE)
        return {**pinned_spec, "repo_volume": ship_source(local, host.api, pinned_spec, commit, job_id)}

    def come_back(begun):
        if begun:
            return False
        if turned_off(host):
            return True
        if moved:
            return False
        ledger = test_run.AdmissionLedger(lock_root, jobs_root=jobs_root)
        ready = claim(ledger, local, spec, suite, job_id)
        check_deadline()
        if ready and begun:  # A test started there meanwhile, so it stays there.
            ledger.release_job(job_id)
            return False
        return ready

    try:
        return test_run.run_worker(host.api, snapshot, job_id, receipt, lock_root=lock_root, checkpoint=checkpoint,
                                   host_cpus=host.cpus, ledger=host.ledger, prepare=prepare,
                                   room_elsewhere=come_back) + f"\nran on {host.name}"
    except test_run.Cancelled:
        raise
    except test_run.Moved:
        reason = "turned off or in use" if turned_off(host) else "full while this host had room"
    except Exception as exc:
        if getattr(local, "deadline_passed", False) or not host.lost(receipt.get("test_run") or {}):
            raise
        reason = f"lost during the run ({str(exc).strip().splitlines()[0][:200] if str(exc).strip() else type(exc).__name__})"
    receipt.pop("test_run_cleanup", None)  # Its next run reaps what is left there.
    check_deadline()
    skipped = [{"name": host.name, "reason": reason}]
    receipt["test_host_skipped"] = skipped
    return here() + note(skipped)
