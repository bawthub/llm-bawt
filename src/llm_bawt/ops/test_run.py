"""Test runs as an ops job (TASK-2699). STANDARD LIBRARY ONLY.

A catalog operation names one repository and its suites. The caller supplies
only an exact commit and a suite name. The worker exports that commit from the
read-only checkout into a per-job volume, then runs each suite job in its own
disposable container from the repository's toolchain image, with a throwaway
PostgreSQL sidecar when the job declares one. Nothing touches a live database,
the Docker socket never enters a test container and no host secrets or
environment are passed. The terminal receipt wakes the requester through the
direct-job receipt callback like any other direct ops job.
"""
from __future__ import annotations

import hashlib
import json
import re
import secrets
import time
from urllib.parse import quote, urlencode

ACTION = "test_run"
WORKER_CAPABILITY_LABEL = "llm-bawt.ops.test-run"
JOB_LABEL = "llm-bawt.ops.job"
RUN_LABEL = "llm-bawt.ops.test-run"
PG_IMAGE = "pgvector/pgvector:pg16"
PG_PORT = 5432
PG_READY_SECONDS = 120
OUTPUT_TAIL = 16384
POLL_SECONDS = 2
_SHA = re.compile(r"[0-9a-f]{40}")
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_TARGET = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}")
_IMAGE = re.compile(r"[a-z0-9][a-z0-9._/:-]{0,254}(@sha256:[0-9a-f]{64})?")
_SPEC_KEYS = frozenset({"action", "repo", "source_path", "toolchain_image", "suites"})
_JOB_KEYS = frozenset({"name", "targets", "postgres", "memory_mb", "cpus"})
_ARG_KEYS = frozenset({"commit", "suite"})
# Inside every test container: a fixed, minimal environment. Make control
# variables are never inherited, so a recipe cannot be skipped (`-n`) silently.
_ENV = ["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME=/work/home", "TMPDIR=/tmp", "LC_ALL=C.UTF-8", "CI=true",
        "XDG_CACHE_HOME=/work/cache"]


def validate_job(job: object) -> dict:
    if not isinstance(job, dict) or set(job) - _JOB_KEYS or not {"name", "targets"} <= set(job):
        raise ValueError("test_run job needs name and targets (optional postgres, memory_mb, cpus)")
    if not isinstance(job["name"], str) or not _NAME.fullmatch(job["name"]):
        raise ValueError("test_run job name must be a short lowercase slug")
    targets = job["targets"]
    if (not isinstance(targets, list) or not targets
            or not all(isinstance(t, str) and _TARGET.fullmatch(t) for t in targets)):
        raise ValueError("test_run job targets must be a nonempty list of Make target names")
    if type(job.get("postgres", False)) is not bool:
        raise ValueError("test_run job postgres must be a boolean")
    memory = job.get("memory_mb", 6144)
    if type(memory) is not int or not 512 <= memory <= 65536:
        raise ValueError("test_run job memory_mb must be an integer in 512..65536")
    cpus = job.get("cpus", 4)
    if type(cpus) is not int or not 1 <= cpus <= 64:
        raise ValueError("test_run job cpus must be an integer in 1..64")
    return job


def validate_spec(spec: object) -> dict:
    if not isinstance(spec, dict) or set(spec) != _SPEC_KEYS or spec.get("action") != ACTION:
        raise ValueError("test_run requires exactly repo, source_path, toolchain_image and suites")
    if not isinstance(spec["repo"], str) or not _NAME.fullmatch(spec["repo"]):
        raise ValueError("test_run repo must be a short lowercase slug")
    path = spec["source_path"]
    if not isinstance(path, str) or not path.startswith("/") or ".." in path.split("/") or "\x00" in path:
        raise ValueError("test_run source_path must be an absolute host path")
    if not isinstance(spec["toolchain_image"], str) or not _IMAGE.fullmatch(spec["toolchain_image"]):
        raise ValueError("test_run toolchain_image must be an image reference")
    suites = spec["suites"]
    if not isinstance(suites, dict) or not suites:
        raise ValueError("test_run suites must map suite names to job lists")
    for name, jobs in suites.items():
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError("test_run suite names must be short lowercase slugs")
        if not isinstance(jobs, list) or not jobs:
            raise ValueError(f"test_run suite {name} needs at least one job")
        seen = set()
        for job in jobs:
            validate_job(job)
            if job["name"] in seen:
                raise ValueError(f"test_run suite {name} repeats job {job['name']}")
            seen.add(job["name"])
    return spec


def validate_args(spec: dict, args: object) -> dict:
    if not isinstance(args, dict) or set(args) != _ARG_KEYS:
        raise ValueError("test_run takes exactly commit and suite")
    if not isinstance(args["commit"], str) or not _SHA.fullmatch(args["commit"]):
        raise ValueError("test_run commit must be a full 40-character lowercase SHA")
    if args["suite"] not in spec["suites"]:
        raise ValueError(f"test_run suite must be one of {sorted(spec['suites'])}")
    return args


def receipt_key(repo: str, commit: str, suite: str) -> str:
    """Reuse identity: a PASSED run for this key never needs to run again."""
    return f"{repo}:{commit}:{suite}"


def names(job_id: str) -> dict:
    tag = hashlib.sha256(job_id.encode()).hexdigest()[:20]
    return {"tag": tag, "volume": f"llm-bawt-ops-test-{tag}", "network": f"llm-bawt-ops-test-{tag}"}


def _labels(job_id: str, role: str) -> dict:
    return {JOB_LABEL: job_id, RUN_LABEL: role,
            "com.docker.compose.project": "llm-bawt-ops-worker",
            "com.docker.compose.service": f"test-{role}"}


def _host(*, memory_mb: int, cpus: int, mounts: list, network: str) -> dict:
    return {"NetworkMode": network, "Mounts": mounts, "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges:true"], "Privileged": False,
            "RestartPolicy": {"Name": "no"}, "AutoRemove": False,
            "Memory": memory_mb * 1024 * 1024, "MemorySwap": memory_mb * 1024 * 1024,
            "NanoCpus": cpus * 1_000_000_000, "PidsLimit": 4096,
            "Tmpfs": {"/tmp": "rw,exec,nosuid,nodev,size=2147483648,mode=1777"}}


def export_body(spec: dict, commit: str, job_id: str, volume: str) -> dict:
    """git archive of exactly ``commit`` from the read-only checkout into the job volume."""
    script = ("set -eu; mkdir -p /work/src /work/home /work/cache; "
              "git -c safe.directory='*' -C /repo cat-file -e \"$1^{commit}\"; "
              "git -c safe.directory='*' -C /repo archive --format=tar \"$1\" | tar -x -C /work/src; "
              "git -c safe.directory='*' -C /repo rev-parse \"$1^{tree}\"")
    mounts = [{"Type": "bind", "Source": spec["source_path"], "Target": "/repo", "ReadOnly": True},
              {"Type": "volume", "Source": volume, "Target": "/work"}]
    return {"Image": spec["toolchain_image"], "Entrypoint": ["/bin/sh", "-c", script, "export"],
            "Cmd": [commit], "Env": list(_ENV), "WorkingDir": "/",
            "AttachStdout": True, "AttachStderr": True, "Tty": False,
            "Labels": _labels(job_id, "export"),
            "HostConfig": _host(memory_mb=1024, cpus=2, mounts=mounts, network="none")}


def postgres_body(job_id: str, network: str, password: str) -> dict:
    return {"Image": PG_IMAGE, "Env": ["POSTGRES_USER=test", f"POSTGRES_PASSWORD={password}",
                                       "POSTGRES_DB=test"],
            "Labels": _labels(job_id, "postgres"),
            "HostConfig": {**_host(memory_mb=1024, cpus=2, mounts=[], network=network),
                           "Tmpfs": {"/var/lib/postgresql/data": "rw,size=2147483648"}}}


def suite_body(spec: dict, job: dict, job_id: str, volume: str, network: str,
               database_url: str | None) -> dict:
    env = list(_ENV)
    if database_url:
        env.append(f"DATABASE_URL={database_url}")
    script = "set -eu; cd /work/src; exec make --no-print-directory \"$@\""
    mounts = [{"Type": "volume", "Source": volume, "Target": "/work"}]
    return {"Image": spec["toolchain_image"],
            "Entrypoint": ["/usr/bin/env", "-i", *env, "/bin/sh", "-c", script, "suite"],
            "Cmd": list(job["targets"]), "Env": [], "WorkingDir": "/work",
            "AttachStdout": True, "AttachStderr": True, "Tty": False,
            "Labels": _labels(job_id, f"job-{job['name']}"),
            "HostConfig": _host(memory_mb=job.get("memory_mb", 6144), cpus=job.get("cpus", 4),
                                mounts=mounts, network=network)}


def _create(api, name: str, body: dict, created: list) -> str:
    cid = api.request("POST", "/containers/create?" + urlencode({"name": name}), body=body)["Id"]
    created.append(cid)
    return cid


def _run_attached(api, cid: str) -> tuple[int, str]:
    stream = api.attach_stream(cid)
    try:
        api.request("POST", f"/containers/{quote(cid, safe='')}/start")
        raw = stream.read()
    finally:
        stream.close()
    status = api.request("POST", f"/containers/{quote(cid, safe='')}/wait").get("StatusCode")
    text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
    return (status if isinstance(status, int) else -1), text[-OUTPUT_TAIL:]


def _wait_postgres(api, cid: str, *, deadline: float, sleep=time.sleep, clock=time.monotonic) -> None:
    while clock() < deadline:
        exec_id = api.request("POST", f"/containers/{quote(cid, safe='')}/exec", body={
            "Cmd": ["pg_isready", "-U", "test", "-d", "test"], "AttachStdout": False,
            "AttachStderr": False})["Id"]
        api.request("POST", f"/exec/{quote(exec_id, safe='')}/start", body={"Detach": False})
        if api.request("GET", f"/exec/{quote(exec_id, safe='')}/json").get("ExitCode") == 0:
            return
        sleep(POLL_SECONDS)
    raise RuntimeError("throwaway postgres was not ready in time")


def _cleanup(api, created: list, volume: str | None, network: str | None, receipt: dict) -> None:
    leftover = []
    for cid in reversed(created):
        try:
            api.request("DELETE", f"/containers/{quote(cid, safe='')}?force=1&v=1")
        except (OSError, RuntimeError):
            leftover.append(cid)
    for kind, name in (("networks", network), ("volumes", volume)):
        if name:
            try:
                api.request("DELETE", f"/{kind}/{quote(name, safe='')}")
            except (OSError, RuntimeError):
                leftover.append(name)
    if leftover:
        receipt["test_run_cleanup"] = {"removed": False, "leftover": leftover}


def run_worker(api, snapshot: dict, job_id: str, receipt: dict) -> str:
    """Export, then run each suite job in order. Phase 3 adds parallelism and admission."""
    spec = validate_spec(snapshot["spec"])
    args = validate_args(spec, snapshot.get("resolved_args") or {})
    commit, suite = args["commit"], args["suite"]
    n = names(job_id)
    created: list = []
    network_made = None
    result = {"repo": spec["repo"], "commit": commit, "suite": suite,
              "key": receipt_key(spec["repo"], commit, suite), "jobs": []}
    receipt["test_run"] = result
    try:
        api.request("POST", "/volumes/create", body={"Name": n["volume"], "Labels": _labels(job_id, "volume")})
        cid = _create(api, f"{n['volume']}-export", export_body(spec, commit, job_id, n["volume"]), created)
        status, output = _run_attached(api, cid)
        if status != 0:
            result.update(verdict="ERROR", error="source_export_failed", output_tail=output)
            raise RuntimeError(f"test_run could not export {commit}: exit {status}")
        result["tree"] = output.strip().splitlines()[-1] if output.strip() else None
        api.request("POST", "/networks/create", body={"Name": n["network"], "Driver": "bridge",
                                                      "Labels": _labels(job_id, "network")})
        network_made = n["network"]
        failed = False
        for job in spec["suites"][suite]:
            started = time.monotonic()
            url = None
            if job.get("postgres"):
                password = secrets.token_hex(16)
                pg = _create(api, f"{n['volume']}-pg-{job['name']}",
                             postgres_body(job_id, n["network"], password), created)
                api.request("POST", f"/containers/{quote(pg, safe='')}/start")
                _wait_postgres(api, pg, deadline=time.monotonic() + PG_READY_SECONDS)
                host = api.request("GET", f"/containers/{quote(pg, safe='')}/json")["Name"].lstrip("/")
                url = f"postgresql://test:{password}@{host}:{PG_PORT}/test"
            cid = _create(api, f"{n['volume']}-job-{job['name']}",
                          suite_body(spec, job, job_id, n["volume"], n["network"], url), created)
            status, output = _run_attached(api, cid)
            entry = {"name": job["name"], "targets": job["targets"], "exit": status,
                     "seconds": round(time.monotonic() - started, 1), "output_tail": output}
            result["jobs"].append(entry)
            if status != 0:
                failed = True
        result["verdict"] = "FAILED" if failed else "PASSED"
        summary = f"{spec['repo']} {commit[:12]} {suite}: {result['verdict']} " + ", ".join(
            f"{j['name']}={'ok' if j['exit'] == 0 else 'exit ' + str(j['exit'])}" for j in result["jobs"])
        if failed:
            raise RuntimeError(summary)
        return summary
    except BaseException:
        result.setdefault("verdict", "INTERRUPTED")
        raise
    finally:
        _cleanup(api, created, n["volume"], network_made, receipt)


def dumps(value) -> str:
    return json.dumps(value, sort_keys=True)
