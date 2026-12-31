"""Test runs as an ops job (TASK-2699). STANDARD LIBRARY ONLY.

A catalog operation names one repository and its suites. The caller supplies
only an exact commit and a suite name. The worker exports that commit from the
read-only checkout into a per-job volume as an isolated shallow Git checkout, then runs each suite job in its own
disposable container from the repository's toolchain image, with a throwaway
PostgreSQL sidecar when the job declares one. Nothing touches a live database,
the Docker socket never enters a test container and no host secrets or
environment are passed. The terminal receipt wakes the requester through the
direct-job receipt callback like any other direct ops job.
"""
from __future__ import annotations

import hashlib
import http.client
import json
import re
import secrets
import time
from urllib.parse import quote, urlencode

ACTION = "test_run"
JOB_LABEL = "llm-bawt.ops.job"
RUN_LABEL = "llm-bawt.ops.test-run"
#: The admission unit a container belongs to, so its memory use can be read
#: back per reservation (:func:`unit_usage_mb`).
UNIT_LABEL = "llm-bawt.ops.test-unit"
PG_IMAGE = "pgvector/pgvector:pg16"
PG_PORT = 5432
PG_READY_SECONDS = 120
#: ``postgres: "private-socket"`` binds the isolated private-PG contract the
#: llm-bawt suite checks (tests/private_postgres.py): a Unix-socket-only
#: pgvector of the pinned image, shared with the suite through a job volume
#: and described by a read-only binding file for exactly this commit. These
#: values must match that file at the tested commit.
PRIVATE_PG_MODE = "private-socket"
PRIVATE_PG_IMAGE = ("pgvector/pgvector@sha256:"
                    "ccc6e83d6e35e931dc7c5def2022729d5a6c370318d099181995567ff1fb4d6b")
PRIVATE_PG_PORT = "55439"
PRIVATE_PG_USER = "test_user"
PRIVATE_PG_DATABASE = "llm_bawt_test"
PRIVATE_PG_SOCKET = "/run/test-pg"
PRIVATE_PG_BINDING_PATH = "/work/pg-binding.json"
#: Limits of the side containers; admission counts them like suite jobs.
EXPORT_MEMORY_MB, EXPORT_CPUS = 1024, 2
PG_MEMORY_MB, PG_CPUS = 1024, 2
OUTPUT_TAIL = 16384
POLL_SECONDS = 2
_SHA = re.compile(r"[0-9a-f]{40}")
_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
_TARGET = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:/-]{0,127}")
_IMAGE = re.compile(r"[a-z0-9][a-z0-9._/:-]{0,254}(@sha256:[0-9a-f]{64})?")
_SPEC_KEYS = frozenset({"action", "repo", "source_path", "toolchain_image", "suites"})
_JOB_KEYS = frozenset({"name", "targets", "postgres", "memory_mb", "cpus", "disk_scratch_env", "tests_var",
                       "warn_only"})
#: A focused run's test selectors: repo-relative paths or pytest node IDs.
#: No spaces, quotes, globs or brackets (Make passes them through a shell).
_TEST_PATH = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.:/()\[\]-]{0,255}")
MAX_TESTS = 100
#: How much of a failed ``warn_only`` job's output a receipt shows; its job entry keeps the rest.
WARNING_CHARS = 3000
#: How long a finished result waits, in all, for a ``warn_only`` job. One still queued counts too:
#: the tests' own memory frees only as they end, so on a full host that is when it can first start.
WARNING_GRACE_SECONDS = 60
NOT_ADMITTED = f"not run: no free memory within {WARNING_GRACE_SECONDS} s of the tests finishing"
NOT_FINISHED = f"not finished: stopped {WARNING_GRACE_SECONDS} s after the tests did"
#: Disk-backed per-job scratch (a Docker volume on the host filesystem), for
#: tests that need real filesystem features such as reflinks.
DISK_SCRATCH = "/scratch"
_ENV_NAME = re.compile(r"[A-Z][A-Z0-9_]{0,63}")
_ARG_KEYS = frozenset({"commit", "suite"})
_OPTIONAL_ARG_KEYS = frozenset({"tests"})
_DEPS_KEYS = frozenset({"lockfiles", "build", "setup", "make_vars"})
_MAKE_VAR = re.compile(r"[A-Z][A-Z0-9_]{0,63}=[^\x00\n]{0,512}")
#: Shared dependency volumes carry this label, never the per-job one, so a
#: job's cleanup and the abandoned-run reaper never touch them.
DEPS_LABEL = "llm-bawt.ops.test-deps"
DEPS_MEMORY_MB, DEPS_CPUS = 4096, 4
#: Every per-run byte lives in memory: checkout, HOME, caches, coverage.
WORK_TMPFS = "rw,exec,nosuid,nodev,size=8589934592,mode=1777"
# Inside every test container: a fixed, minimal environment. Make control
# variables are never inherited, so a recipe cannot be skipped (`-n`) silently.
ENV = ["PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
       "HOME=/work/home", "TMPDIR=/tmp", "LC_ALL=C.UTF-8", "CI=true",
       "XDG_CACHE_HOME=/work/cache",
       # Prisma and Capacitor otherwise report each command to their makers.
       "CHECKPOINT_DISABLE=1", "CAP_TELEMETRY_DISABLED=1"]


def validate_job(job: object) -> dict:
    if not isinstance(job, dict) or set(job) - _JOB_KEYS or not {"name", "targets"} <= set(job):
        raise ValueError("test_run job needs name and targets (optional postgres, memory_mb, cpus, "
                         "disk_scratch_env, tests_var, warn_only)")
    if not isinstance(job["name"], str) or not _NAME.fullmatch(job["name"]):
        raise ValueError("test_run job name must be a short lowercase slug")
    targets = job["targets"]
    if (not isinstance(targets, list) or not targets
            or not all(isinstance(t, str) and _TARGET.fullmatch(t) for t in targets)):
        raise ValueError("test_run job targets must be a nonempty list of Make target names")
    if job.get("postgres", False) not in (False, True, PRIVATE_PG_MODE):
        raise ValueError(f"test_run job postgres must be a boolean or {PRIVATE_PG_MODE!r}")
    memory = job.get("memory_mb", 6144)
    if type(memory) is not int or not 512 <= memory <= 65536:
        raise ValueError("test_run job memory_mb must be an integer in 512..65536")
    cpus = job.get("cpus", 4)
    if type(cpus) is not int or not 1 <= cpus <= 64:
        raise ValueError("test_run job cpus must be an integer in 1..64")
    scratch_env = job.get("disk_scratch_env")
    if scratch_env is not None and not (isinstance(scratch_env, str) and _ENV_NAME.fullmatch(scratch_env)
                                        and scratch_env not in {e.split("=", 1)[0] for e in ENV}):
        raise ValueError("test_run job disk_scratch_env must be an uppercase environment variable name")
    tests_var = job.get("tests_var")
    if tests_var is not None and not (isinstance(tests_var, str) and _ENV_NAME.fullmatch(tests_var)):
        raise ValueError("test_run job tests_var must be an uppercase Make variable name")
    if type(job.get("warn_only", False)) is not bool:
        raise ValueError("test_run job warn_only must be a boolean")
    return job


def focused(jobs: list) -> bool:
    """A focused suite's jobs take the caller's test selectors in a Make variable."""
    return any(job.get("tests_var") for job in jobs)


def validate_deps(deps: object) -> dict:
    """``deps`` prepares a repo's dependencies once per lockfile content into a
    shared read-only volume, so a run installs nothing. ``build`` runs in a
    checkout at ``$SRC`` and writes only under ``/deps``; ``setup`` runs in
    each suite container's in-memory checkout; ``make_vars`` are Make
    command-line overrides (``NAME=value``) that point recipes at them."""
    if not isinstance(deps, dict) or set(deps) - _DEPS_KEYS or not {"lockfiles", "build"} <= set(deps):
        raise ValueError("test_run deps needs lockfiles and build (optional setup, make_vars)")
    files = deps["lockfiles"]
    if (not isinstance(files, list) or not files
            or not all(isinstance(f, str) and _TARGET.fullmatch(f) and ".." not in f.split("/") for f in files)):
        raise ValueError("test_run deps lockfiles must be a nonempty list of repo-relative paths")
    for key in ("build", "setup"):
        if key in deps and (not isinstance(deps[key], str) or not deps[key].strip() or "\x00" in deps[key]):
            raise ValueError(f"test_run deps {key} must be a nonempty shell script")
    make_vars = deps.get("make_vars", [])
    if not isinstance(make_vars, list) or not all(
            isinstance(v, str) and _MAKE_VAR.fullmatch(v) for v in make_vars):
        raise ValueError("test_run deps make_vars must be NAME=value strings")
    return deps


def validate_test_host(host: object) -> dict:
    """Another machine that runs these tests when it can (:mod:`test_host`)."""
    if not isinstance(host, dict) or set(host) != {"name", "socket_dir"}:
        raise ValueError("test_run test_host needs exactly name and socket_dir")
    if not isinstance(host["name"], str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,31}", host["name"]):
        raise ValueError("test_run test_host name must be a short lowercase slug")
    path = host["socket_dir"]
    if not isinstance(path, str) or not re.fullmatch(r"/[A-Za-z0-9._/-]+", path) or ".." in path.split("/"):
        raise ValueError("test_run test_host socket_dir must be an absolute host path")
    return host


def validate_spec(spec: object) -> dict:
    if (not isinstance(spec, dict) or not _SPEC_KEYS <= set(spec) <= _SPEC_KEYS | {"deps", "test_host"}
            or spec.get("action") != ACTION):
        raise ValueError("test_run requires exactly repo, source_path, toolchain_image and suites "
                         "(optional deps, test_host)")
    if "test_host" in spec:
        validate_test_host(spec["test_host"])
    if "deps" in spec:
        validate_deps(spec["deps"])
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
        if all(isinstance(job, dict) and job.get("warn_only") for job in jobs):
            raise ValueError(f"test_run suite {name} needs a job that can fail it")
        seen = set()
        for job in jobs:
            validate_job(job)
            if job["name"] in seen:
                raise ValueError(f"test_run suite {name} repeats job {job['name']}")
            seen.add(job["name"])
    return spec


def normalize_test_args(args):
    if isinstance(args, dict):
        if "ref" in args or "sha" in args:
            raise ValueError("test_run: use commit instead of ref or sha")
        if isinstance(args.get("tests"), str):
            return {**args, "tests": args["tests"].split()}
    return args


def validate_args(spec: dict, args: object) -> dict:
    args = normalize_test_args(args)
    if not isinstance(args, dict) or not _ARG_KEYS <= set(args) <= _ARG_KEYS | _OPTIONAL_ARG_KEYS:
        raise ValueError("test_run takes commit and suite (optional tests)")
    if not isinstance(args["commit"], str) or not re.fullmatch(r"[0-9a-f]{7,40}", args["commit"]):
        raise ValueError("test_run commit must be a 7-40 character lowercase hex SHA")
    if args["suite"] not in spec["suites"]:
        raise ValueError(f"test_run suite must be one of {sorted(spec['suites'])}")
    tests = args.get("tests")
    if focused(spec["suites"][args["suite"]]):
        if (not isinstance(tests, list) or not 1 <= len(tests) <= MAX_TESTS
                or not all(isinstance(t, str) and _TEST_PATH.fullmatch(t) and ".." not in t.split("/")
                           for t in tests)):
            raise ValueError(f"test_run suite {args['suite']} needs tests: 1..{MAX_TESTS} repo-relative "
                             "test paths or node IDs")
    elif tests is not None:
        raise ValueError(f"test_run suite {args['suite']} runs whole; tests applies only to a focused suite")
    return args


def receipt_key(repo: str, commit: str, suite: str, tests: list | None = None) -> str:
    """Reuse identity: a PASSED run for this key never needs to run again. A
    focused run's key names its selectors, so it never stands in for a full one."""
    key = f"{repo}:{commit}:{suite}"
    if tests:
        key += ":" + hashlib.sha256("\n".join(tests).encode()).hexdigest()[:16]
    return key


def names(job_id: str) -> dict:
    tag = hashlib.sha256(job_id.encode()).hexdigest()[:20]
    return {"tag": tag, "volume": f"llm-bawt-ops-test-{tag}", "network": f"llm-bawt-ops-test-{tag}"}


def labels(job_id: str, role: str) -> dict:
    return {JOB_LABEL: job_id, RUN_LABEL: role,
            "com.docker.compose.project": "llm-bawt-ops-worker",
            "com.docker.compose.service": f"test-{role}"}


def host_config(*, memory_mb: int, cpus: int, mounts: list, network: str, work: bool = False) -> dict:
    # A size cap, not a reservation: pages count against the container's memory
    # limit only when used. Installer tests need at least 5 GB free under /tmp.
    tmpfs = {"/tmp": "rw,exec,nosuid,nodev,size=8589934592,mode=1777"}
    if work:
        tmpfs["/work"] = WORK_TMPFS
    return {"NetworkMode": network, "Mounts": mounts, "CapDrop": ["ALL"],
            "SecurityOpt": ["no-new-privileges:true"], "Privileged": False,
            "RestartPolicy": {"Name": "no"}, "AutoRemove": False,
            "Memory": memory_mb * 1024 * 1024, "MemorySwap": memory_mb * 1024 * 1024,
            "NanoCpus": cpus * 1_000_000_000, "CpuShares": CPU_SHARES, "PidsLimit": 4096,
            "Tmpfs": tmpfs}


#: Sets ``$published`` to the branch /repo's origin/HEAD names, or empty.
PUBLISHED_BRANCH = ("published=$(git -c protocol.version=2 ls-remote --symref file:///repo refs/remotes/origin/HEAD "
                    "| sed -n 's|^ref: \\([^[:space:]]*\\).*|\\1|p'); ")


def checkout_script(dest: str) -> str:
    """A shallow, isolated Git checkout of exactly ``$1`` at ``dest``, fetched
    over the local file transport from the read-only ``/repo`` bind, so the
    tree has its own ``.git`` (tools like pre-commit need tracked files and
    ``HEAD == commit``) while the live checkout never enters a test container."""
    return (f"mkdir -p {dest}; cd {dest}; git init -q; "
            # The checkout belongs to the host user, not root. upload-pack
            # ignores a -c override, so trust it in the job's own global config.
            "git config --global --add safe.directory '*'; "
            "git -c protocol.version=2 fetch -q --depth 1 --no-tags file:///repo \"$1\"; "
            "git -c advice.detachedHead=false checkout -q FETCH_HEAD; "
            "test \"$(git rev-parse HEAD)\" = \"$1\"; "
            # TASK-3389: recent history plus the published branch, so a focused
            # run can diff the change against its merge base. Without them the
            # diff falls back to the commit itself, so say when either failed.
            # The branch is whatever the checkout's origin/HEAD names.
            "git -c protocol.version=2 fetch -q --depth 200 --no-tags file:///repo \"$1\" "
            "|| echo 'warning: no recent history; diffs cover only the commit itself' >&2; "
            + PUBLISHED_BRANCH +
            "{ [ -n \"$published\" ] && git -c protocol.version=2 fetch -q --depth 200 --no-tags file:///repo "
            "\"+$published:$published\"; } "
            "|| echo 'warning: no published branch; diffs cover only the commit itself' >&2; ")


def repo_mount(spec: dict) -> dict:
    """Only the checkout's Git directory, read-only: commits are fetched from
    its object store, and the live working tree (untracked or host-private
    files included) never enters a test container. On another test host the
    commit arrives in a volume instead (``repo_volume``, :mod:`test_host`)."""
    if spec.get("repo_volume"):
        return {"Type": "volume", "Source": spec["repo_volume"], "Target": "/repo", "ReadOnly": True}
    return {"Type": "bind", "Source": spec["source_path"].rstrip("/") + "/.git", "Target": "/repo",
            "ReadOnly": True}


def resolve_script(commit: str) -> str:
    """Turn a commit prefix in ``$1`` into its full ID and print it. Resolves
    object IDs only, never a ref with the same name."""
    if _SHA.fullmatch(commit):
        return ""
    return (
        'oid=$(git -c safe.directory=/repo --git-dir=/repo rev-parse --disambiguate="$1"); '
        'if [ "${#oid}" != 40 ] || '
        '[ "$(git -c safe.directory=/repo --git-dir=/repo cat-file -t "$oid")" != commit ]; '
        'then echo "unknown or ambiguous commit: $1" >&2; exit 64; fi; '
        'set -- "$oid"; echo "resolved $oid"; '
    )


def export_body(spec: dict, commit: str, job_id: str) -> dict:
    """Verify ``commit`` exists, in memory only. Prints one ``lock <path>
    <blob>`` line per deps lockfile (``-`` when absent), then the commit's tree
    ID last."""
    locks = "".join(
        f"printf 'lock %s %s\\n' {quote_sh(f)} \"$(git rev-parse -q --verify {quote_sh('HEAD:' + f)} || echo -)\"; "
        for f in (spec.get("deps") or {}).get("lockfiles", []))
    script = ("set -eu; mkdir -p /work/home; " + resolve_script(commit) + checkout_script("/work/src")
              + locks + "git rev-parse 'HEAD^{tree}'")
    return {"Image": spec["toolchain_image"], "Entrypoint": ["/bin/sh", "-c", script, "export"],
            "Cmd": [commit], "Env": list(ENV), "WorkingDir": "/",
            "AttachStdout": True, "AttachStderr": True, "Tty": False,
            "Labels": labels(job_id, "export"),
            "HostConfig": host_config(memory_mb=EXPORT_MEMORY_MB, cpus=EXPORT_CPUS, mounts=[repo_mount(spec)],
                                          network="none", work=True)}


def quote_sh(text: str) -> str:
    return "'" + text.replace("'", "'\\''") + "'"


def deps_volume(spec: dict, image_id: str, locks: dict) -> str:
    """The shared dependency volume for this repo, recipe, toolchain image and
    lockfile content. Changing any of them names a new volume."""
    deps = spec["deps"]
    digest = hashlib.sha256(json.dumps({"build": deps["build"], "image": image_id, "locks": locks},
                                       sort_keys=True).encode()).hexdigest()[:20]
    return f"llm-bawt-ops-deps-{spec['repo']}-{digest}"


def deps_body(spec: dict, commit: str, volume: str, job_id: str) -> dict:
    """Build the shared dependencies once, under a lock in the volume itself.
    A finished build leaves ``/deps/.ready``; a crashed one is redone from
    scratch. Work files go under ``/deps/.build`` and are removed after."""
    build = spec["deps"]["build"]
    script = ("set -eu; exec 9>/deps/.lock; flock 9; "
              "if [ -e /deps/.ready ]; then echo deps-ready; exit 0; fi; "
              "find /deps -mindepth 1 -maxdepth 1 ! -name .lock -exec rm -rf {} +; "
              "mkdir -p /deps/.build/home; export HOME=/deps/.build/home XDG_CACHE_HOME=/deps/.build/cache "
              "UV_CACHE_DIR=/deps/.build/cache/uv SRC=/deps/.build/src; "
              + checkout_script("/deps/.build/src") + "(" + build + "); "
              "rm -rf /deps/.build; touch /deps/.ready; echo deps-built")
    mounts = [repo_mount(spec), {"Type": "volume", "Source": volume, "Target": "/deps"}]
    host = host_config(memory_mb=DEPS_MEMORY_MB, cpus=DEPS_CPUS, mounts=mounts, network="bridge")
    return {"Image": spec["toolchain_image"], "Entrypoint": ["/bin/sh", "-c", script, "deps"],
            "Cmd": [commit], "Env": list(ENV), "WorkingDir": "/",
            "AttachStdout": True, "AttachStderr": True, "Tty": False,
            "Labels": {**labels(job_id, "deps"), DEPS_LABEL: spec["repo"]},
            "HostConfig": host}


def deps_hold_body(spec: dict, volume: str, job_id: str) -> dict:
    """A container that is never started and only references the deps volume.
    It exists from just after the volume is created until the run's cleanup,
    so Docker refuses another run's prune of the volume for the whole run,
    including admission waits when no test container references it yet."""
    return {"Image": spec["toolchain_image"], "Entrypoint": ["/bin/true"], "Cmd": [],
            "Labels": labels(job_id, "deps-hold"),
            "HostConfig": {"NetworkMode": "none", "RestartPolicy": {"Name": "no"},
                           "Mounts": [{"Type": "volume", "Source": volume, "Target": "/deps", "ReadOnly": True}]}}


def deps_volume_prefix(repo: str) -> str:
    return f"llm-bawt-ops-deps-{repo}-"


_DEPS_DIGEST = re.compile(r"[0-9a-f]{20}")


#: A suite whose deps volume lacks the ready marker stops with this message
#: instead of running on an empty volume (Docker auto-creates a missing one).
DEPS_NOT_READY = "test_run: the shared deps volume is not ready (/deps/.ready missing)"


#: The stock postgres entrypoint starts as root, chowns the data and socket
#: directories, then drops to the postgres user (gosu). Exactly these three
#: capabilities make that work (proven on the Docker host with the pinned
#: image: none of them fails at chown; CHOWN+SETUID+SETGID reaches
#: pg_isready). Everything else stays dropped; no-new-privileges still holds.
PG_CAPS = ["CHOWN", "SETUID", "SETGID"]


def _pg_host(*, mounts: list, network: str) -> dict:
    return {**host_config(memory_mb=PG_MEMORY_MB, cpus=PG_CPUS, mounts=mounts, network=network),
            "CapAdd": list(PG_CAPS), "Tmpfs": {"/var/lib/postgresql/data": "rw,size=2147483648"}}


def postgres_body(job_id: str, network: str, password: str) -> dict:
    return {"Image": PG_IMAGE, "Env": ["POSTGRES_USER=test", f"POSTGRES_PASSWORD={password}",
                                       "POSTGRES_DB=test"],
            "Labels": labels(job_id, "postgres"),
            "HostConfig": _pg_host(mounts=[], network=network)}


def ensure_pinned_image(api, reference: str) -> None:
    """Pull a digest-pinned image when the host lacks it. Digest pulls carry no
    tag, so any ``docker image prune`` counts them as dangling and deletes them
    between runs. The digest makes the re-pull content-identical."""
    try:
        api.request("GET", f"/images/{quote(reference, safe='')}/json")
        return
    except (OSError, RuntimeError) as exc:
        if "404" not in str(exc):
            raise
    repo, digest = reference.split("@", 1)
    try:
        api.request("POST", "/images/create?" + urlencode({"fromImage": repo, "tag": digest}))
    except (OSError, RuntimeError) as exc:
        raise RuntimeError(f"pinned image {reference} is missing and could not be pulled: {exc}") from exc


def private_postgres_body(job_id: str, socket_volume: str) -> dict:
    """No network at all: the cluster listens only on its Unix socket, in a
    volume the suite container shares. Trust auth is confined to that socket."""
    mounts = [{"Type": "volume", "Source": socket_volume, "Target": "/var/run/postgresql"}]
    return {"Image": PRIVATE_PG_IMAGE,
            "Env": ["POSTGRES_HOST_AUTH_METHOD=trust", f"POSTGRES_USER={PRIVATE_PG_USER}",
                    f"POSTGRES_DB={PRIVATE_PG_DATABASE}"],
            "Cmd": ["postgres", "-c", "listen_addresses=", "-c", f"port={PRIVATE_PG_PORT}"],
            "Labels": labels(job_id, "postgres"),
            "HostConfig": _pg_host(mounts=mounts, network="none")}


def private_pg_binding(job_id: str, commit: str) -> dict:
    """The binding document tests/private_postgres.py accepts (ops.gate.pg/v1)."""
    return {"schema": "ops.gate.pg/v1", "job_id": hashlib.sha256(job_id.encode()).hexdigest()[:32],
            "repo": "llm-bawt", "sha": commit, "mode": "unix",
            "jobs": {"private-pg": {"image": PRIVATE_PG_IMAGE, "socket_dir": PRIVATE_PG_SOCKET,
                                    "port": PRIVATE_PG_PORT, "user": PRIVATE_PG_USER,
                                    "database": PRIVATE_PG_DATABASE}}}


#: Printed only after every target exited 0. A PASSED job needs exit 0 AND this
#: marker as its last output line, so a run whose recipes never executed cannot
#: pass on an exit code alone.
DONE_MARKER = "@@llm-bawt-test-run-complete@@"


def suite_body(spec: dict, job: dict, job_id: str, network: str, database_url: str | None, commit: str = "",
               *, tests: list | None = None, pg_binding: dict | None = None, socket_volume: str | None = None,
               deps_volume: str | None = None, scratch_volume: str | None = None) -> dict:
    """One CI job in its own in-memory checkout, so parallel jobs never share
    files and a run writes nothing to the Docker host's disk. Dependencies
    come read-only from the shared deps volume; make runs with an empty Make
    environment (env -i) apart from the spec's own make_vars."""
    # The container sees every host CPU, so size parallel workers to its CPU
    # cap: in-memory scratch shares the memory limit with them.
    env = [*ENV, f"LLM_BAWT_TEST_WORKERS={job.get('cpus', 4)}"]
    if database_url:
        # Both names CI uses for its throwaway cluster.
        env += [f"DATABASE_URL={database_url}", f"TENANT_PG_TEST_URL={database_url}"]
    if scratch_volume:
        env.append(f"{job['disk_scratch_env']}={DISK_SCRATCH}")
    write_binding = ""
    if pg_binding is not None:
        env += ["OPS_GATE_SANDBOX=1", f"OPS_GATE_PG_BINDING={PRIVATE_PG_BINDING_PATH}",
                "OPS_GATE_PG_BINDING_JSON=" + json.dumps(pg_binding, sort_keys=True)]
        write_binding = (f"printf '%s' \"$OPS_GATE_PG_BINDING_JSON\" > {PRIVATE_PG_BINDING_PATH}; "
                         f"chmod 0444 {PRIVATE_PG_BINDING_PATH}; unset OPS_GATE_PG_BINDING_JSON; ")
    deps = spec.get("deps") or {}
    setup = f"({deps['setup']}); " if deps_volume and deps.get("setup") else ""
    make_vars = " ".join(quote_sh(v) for v in deps.get("make_vars", [])) if deps_volume else ""
    if job.get("tests_var") and tests:
        # The outer quote protects Make's argv. The inner escaping survives
        # Make expansion into shell recipes, including globs and subshells.
        nodes = " ".join(re.sub(r"[()\[\]]", r"\\\g<0>", t) for t in tests)
        make_vars = (make_vars + " " + quote_sh(f"{job['tests_var']}={nodes}")).strip()
    ready = (f"if [ ! -e /deps/.ready ]; then echo {quote_sh(DEPS_NOT_READY)} >&2; exit 97; fi; "
             if deps_volume else "")
    script = ("set -eu; commit=$1; shift; " + ready + "mkdir -p /work/home /work/cache; "
              + checkout_script("/work/src").replace('"$1"', '"$commit"') +
              "cd /work/src; " + write_binding + setup +
              "unset MAKEFLAGS MFLAGS GNUMAKEFLAGS MAKELEVEL MAKEOVERRIDES MAKEFILES; "
              f"for target in \"$@\"; do make --no-print-directory {make_vars} \"$target\"; done; "
              f"echo {DONE_MARKER}")
    mounts = [repo_mount(spec)]
    if deps_volume:
        mounts.append({"Type": "volume", "Source": deps_volume, "Target": "/deps", "ReadOnly": True})
    if socket_volume:
        mounts.append({"Type": "volume", "Source": socket_volume, "Target": PRIVATE_PG_SOCKET})
    if scratch_volume:
        mounts.append({"Type": "volume", "Source": scratch_volume, "Target": DISK_SCRATCH})
    return {"Image": spec["toolchain_image"],
            "Entrypoint": ["/usr/bin/env", "-i", *env, "/bin/sh", "-c", script, "suite"],
            "Cmd": [commit, *job["targets"]], "Env": [], "WorkingDir": "/",
            "AttachStdout": True, "AttachStderr": True, "Tty": False,
            "Labels": labels(job_id, f"job-{job['name']}"),
            "HostConfig": host_config(memory_mb=job.get("memory_mb", 6144), cpus=job.get("cpus", 4),
                                          mounts=mounts, network=network, work=True)}


def create(api, name: str, body: dict, created: list, unit: str | None = None) -> str:
    if unit is not None:
        body = {**body, "Labels": {**body["Labels"], UNIT_LABEL: unit}}
    cid = api.request("POST", "/containers/create?" + urlencode({"name": name}), body=body)["Id"]
    created.append(cid)
    return cid


def run_attached(api, cid: str) -> tuple[int, str]:
    """Start and follow one container to exit, keeping only the output tail.

    The stream has no idle timeout: test steps can be silent for minutes, and
    the worker's own job deadline bounds the whole run.

    Containers run without a TTY, as in CI: with one, scripts that open
    ``/dev/tty`` (an installer menu) wait forever for an answer. So the stream
    is Docker's multiplexed form, 8-byte frame headers ahead of each payload,
    and stdout and stderr frames are kept in arrival order."""
    stream = api.attach_stream(cid, idle_timeout=None)
    tail, pending = b"", b""
    try:
        api.request("POST", f"/containers/{quote(cid, safe='')}/start")
        while chunk := stream.read(65536):
            pending += chunk
            while len(pending) >= 8:
                size = int.from_bytes(pending[4:8], "big")
                if len(pending) < 8 + size:
                    break
                tail = (tail + pending[8:8 + size])[-OUTPUT_TAIL:]
                pending = pending[8 + size:]
    finally:
        stream.close()
    status = api.request("POST", f"/containers/{quote(cid, safe='')}/wait").get("StatusCode")
    return (status if isinstance(status, int) else -1), tail.decode("utf-8", "replace")


def completed(status: int, output: str) -> bool:
    """A job passed only if it exited 0 and printed the completion marker last."""
    lines = [line.strip() for line in output.replace("\r", "\n").splitlines() if line.strip()]
    return status == 0 and bool(lines) and lines[-1] == DONE_MARKER


# --- Admission: whole units reserved in one shared, locked ledger -----------

#: Free memory left for the live services after a test job's hard limit. Stays
#: well clear of the ~3.2 GB (5% of a 64 GB host) at which earlyoom starts
#: killing, yet lets a focused run start with 13 GB available (TASK-3839).
MEMORY_HEADROOM_MB = 5120
#: Optional operator override of the headroom, read on every admission attempt
#: from this file in the ledger directory (one integer, MB). It lets a test or
#: an operator make admission wait without squeezing the host's real memory;
#: delete the file to return to MEMORY_HEADROOM_MB (TASK-3262).
HEADROOM_OVERRIDE_FILE = "headroom-mb"
#: Cores never handed to test jobs, so the live app's event loop keeps running.
APP_RESERVED_CPUS = 4
#: Docker's default weight is 1024; tests yield to every live service under load.
CPU_SHARES = 128
#: Admission counts each unit's hard CPU limit, but suites use far less: on a
#: 16-core host with two gates running, measured load stayed near 6 (TASK-2905).
#: Since tests run at CPU_SHARES and always yield to live services, admission
#: may grant up to this multiple of the host's cores; memory stays the real limit.
CPU_OVERCOMMIT = 2


def cpu_budget(host_cpus: int) -> int:
    """Total CPU limit all running test jobs may share."""
    return max(1, host_cpus * CPU_OVERCOMMIT - APP_RESERVED_CPUS)


#: Receipt states after which an ops job's worker never touches Docker again.
TERMINAL_RECEIPT_STATES = ("succeeded", "failed", "timed_out", "lost")
#: The reconciler's fence for a worker that went missing (worker_launch.ABANDONED).
ABANDONED_MARKER = "abandoned.json"
#: Written into a dispatched job's receipt directory by the submitter's cancel
#: (OpsService.cancel_own_job); the worker stops at its next check.
CANCEL_MARKER = "cancel.json"


class Cancelled(RuntimeError):
    """The submitter cancelled this test run. A known outcome: everything the
    run created is removed before the receipt is written."""

    outcome_known = True


class Moved(RuntimeError):
    """The other host has room now, so the run stops waiting on this one and
    starts over there (:mod:`test_host`). A run moves at most once."""


def job_finished(jobs_root, job_id: str) -> bool:
    """Whether the ops job is over for good: its worker wrote a terminal
    receipt, or the reconciler fenced it as abandoned. Its test containers are
    then leftovers, even a still-running database sidecar. Anything unreadable
    counts as not finished: nothing is dropped on a guess."""
    from pathlib import Path

    if jobs_root is None or not re.fullmatch(r"[A-Za-z0-9_-]+", job_id or ""):
        return False
    directory = Path(jobs_root) / job_id
    try:
        if (directory / ABANDONED_MARKER).exists():
            return True
        receipt = json.loads((directory / "receipt.json").read_text())
    except (OSError, ValueError):
        return False
    return isinstance(receipt, dict) and receipt.get("state") in TERMINAL_RECEIPT_STATES


def host_memory_available_mb(path: str = "/proc/meminfo") -> int:
    with open(path) as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    raise RuntimeError("host MemAvailable is unavailable")


def host_shmem_mb(path: str = "/proc/meminfo") -> int | None:
    """RAM held by tmpfs and shared memory (``Shmem``): on a host whose /tmp
    is tmpfs, forgotten scratch files show up here (TASK-3262)."""
    try:
        with open(path) as handle:
            for line in handle:
                if line.startswith("Shmem:"):
                    return int(line.split()[1]) // 1024
    except OSError:
        pass
    return None


class AdmissionRefused(RuntimeError):
    """The container can never fit this host's test budget."""

    outcome_known = True


#: A waiting ticket whose worker stopped polling this long is abandoned.
WAITING_STALE_SECONDS = 120.0
#: A granted unit is never pruned this soon after its grant (its containers
#: are created right after); later only once none of its job's are live.
GRANT_GRACE_SECONDS = 120.0
#: Where the ledger lives when the worker passes no lock directory (tests).
DEFAULT_LEDGER_DIR = "/tmp/llm-bawt-test-run-admission"


#: How long a unit short of memory may be passed by smaller units that fit.
BACKFILL_SECONDS = 600.0

#: How often a run whose test jobs wait here asks whether the other test host has room.
MOVE_ASK_SECONDS = 5.0


def _may_backfill(ahead: list, free_mb: int, now: float, headroom_mb: int = MEMORY_HEADROOM_MB) -> bool:
    """Whether a unit that fits may pass every earlier waiter: each of them
    is short of memory right now and none has queued BACKFILL_SECONDS yet."""
    return all(free_mb < e["mb"] + headroom_mb
               and now - e.get("queued_at", e["seen"]) < BACKFILL_SECONDS for e in ahead)


def describe_wait(info: dict) -> str:
    """One line saying why a test-run unit is not running yet."""
    minutes = int(info.get("waited_s") or 0) // 60
    since = f" for {minutes} min" if minutes else ""
    # Another machine's number is its fixed test budget, not free memory.
    host = info.get("host")
    on = f" on {host}" if host else ""
    budget = f"{host} has {info.get('available_mb')} MB for tests, {info.get('held_mb')} MB of it held by running tests"
    if info.get("reason") == "queue":
        memory = budget if host else (f"host has {info.get('available_mb')} MB available,"
                                      f" {info.get('held_mb')} MB held for running tests to grow into")
        return (f"queued{on}{since}: behind ticket {info.get('behind_ticket')} (job {info.get('behind_job')},"
                f" needs {info.get('behind_need_mb')} MB + {info.get('headroom_mb')} MB headroom); {memory}")
    if info.get("reason") == "cpu":
        return (f"waiting for CPU{on}{since}: needs {info.get('cpus')} of {info.get('cpu_budget')},"
                f" {info.get('held_cpus')} held")
    memory = budget if host else (f"host has {info.get('available_mb')} MB available with"
                                  f" {info.get('held_mb')} MB held for running tests to grow into")
    return (f"waiting for memory{on}{since}: needs {info.get('need_mb')} MB + {info.get('headroom_mb')} MB"
            f" headroom, {memory}")


class AdmissionLedger:
    """The one reservation ledger every test-run worker on this host shares.

    A unit (the export, or one suite job together with its Postgres sidecar)
    reserves its whole memory and CPU limit atomically before any of its
    containers exists, and holds it until those containers are removed. All
    reads and writes happen under one lock (a process lock plus an exclusive
    flock on a shared file), so two workers can never both admit against the
    same budget. Waiters are served in strict ticket order, so arrival in the
    ledger, not container creation time or ID, decides who goes first."""

    _thread_lock = None

    def __init__(self, directory, *, clock=time.time, jobs_root=None, capacity_mb=None,
                 headroom_mb=MEMORY_HEADROOM_MB, host=None):
        import threading
        from pathlib import Path

        if AdmissionLedger._thread_lock is None:
            AdmissionLedger._thread_lock = threading.Lock()
        self.dir = Path(directory)
        self.clock = clock
        #: Ops job receipt directories; a unit of a finished job is dropped
        #: at once, whatever of it still runs (TASK-2905).
        self.jobs_root = jobs_root
        #: Total memory of a machine that runs nothing but tests. Its granted
        #: limits are then the whole account; None measures this host instead.
        self.capacity_mb = capacity_mb
        self.default_headroom_mb = headroom_mb
        #: The other machine's name; None is this host.
        self.host = host

    def _locked(self, mutate):
        import fcntl
        import os

        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        path = self.dir / "test-run-admission.json"
        with AdmissionLedger._thread_lock, open(self.dir / "test-run-admission.lock", "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                state = json.loads(path.read_text()) if path.exists() else {}
            except ValueError:
                state = {}
            state.setdefault("seq", 0)
            state.setdefault("units", {})
            result = mutate(state)
            temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            temp.write_text(json.dumps(state, sort_keys=True))
            os.replace(temp, path)
            return result

    def headroom_mb(self) -> int:
        """The default headroom, or the ledger directory's override file when it
        holds one integer in 0..262144. Anything else is ignored."""
        try:
            value = int((self.dir / HEADROOM_OVERRIDE_FILE).read_text().strip())
        except (OSError, ValueError):
            return self.default_headroom_mb
        return value if 0 <= value <= 262144 else self.default_headroom_mb

    def _prune(self, state, alive, now):
        for unit, entry in list(state["units"].items()):
            if job_finished(self.jobs_root, entry["job"]):
                del state["units"][unit]
            elif not entry["granted"]:
                if now - entry["seen"] > WAITING_STALE_SECONDS:
                    del state["units"][unit]
            elif now - entry["granted_at"] > GRANT_GRACE_SECONDS and not alive(entry["job"]):
                del state["units"][unit]

    def reserve(self, unit: str, job_id: str, *, memory_mb: int, cpus: int, host_cpus: int,
                alive=lambda _job: True, available=None, usage=dict, sleep=time.sleep, poll: float = 5.0,
                on_wait=None) -> float:
        """Block until the whole unit fits, then hold it. A unit larger than
        the host's test CPU budget can never fit and is refused at once.
        Returns seconds waited; the job deadline bounds the wait.

        ``usage()`` maps granted units to the memory (MB) their containers use
        now; a unit it leaves out is charged its full limit.

        ``on_wait(info)`` is called after every refused attempt with why the
        unit waits (``reason`` memory, cpu or queue) and the numbers behind it,
        so the job can say so instead of looking like it runs (TASK-3262).

        Ordering (TASK-3262): tickets are served in arrival order, except that
        a unit may pass earlier waiters that are all short of *memory* when it
        fits itself, so one large waiter on a tight host does not hold every
        small job behind it. That backfill stops once any earlier waiter has
        queued for :data:`BACKFILL_SECONDS`; from then on order is strict, so
        the large waiter gets the memory as it frees and is never starved."""
        if self.capacity_mb is not None:
            available, usage = (lambda: self.capacity_mb), dict
            if memory_mb + self.headroom_mb() > self.capacity_mb:
                raise AdmissionRefused(f"test_run unit {unit} needs {memory_mb} MB; "
                                       f"this test host has {self.capacity_mb} MB")
        available = available or host_memory_available_mb
        budget = cpu_budget(host_cpus)
        if cpus > budget:
            raise AdmissionRefused(f"test_run unit {unit} needs {cpus} CPUs (suite plus its database); "
                                   f"this host's test budget is {budget}")
        waited = 0.0
        info: dict = {}

        used: dict = {}

        def attempt(state):
            now = self.clock()
            self._prune(state, alive, now)
            units = state["units"]
            mine = units.get(unit)
            if mine is None:
                state["seq"] += 1
                mine = units[unit] = {"job": job_id, "mb": memory_mb, "cpus": cpus,
                                      "ticket": state["seq"], "granted": False, "seen": now,
                                      "queued_at": now}
            mine["seen"] = now
            if mine["granted"]:
                return True
            held = [e for e in units.values() if e["granted"]]
            # MemAvailable already dropped by what running units use, so hold
            # back only what each may still take: all of it until it starts.
            held_mb = sum(max(0, e["mb"] - used.get(u, 0)) for u, e in units.items() if e["granted"])
            free = available()
            headroom = self.headroom_mb()
            info.clear()
            info.update(unit=unit, ticket=mine["ticket"], need_mb=memory_mb,
                        headroom_mb=headroom, available_mb=free, held_mb=held_mb,
                        cpus=cpus, held_cpus=sum(e["cpus"] for e in held), cpu_budget=budget,
                        queued_at=mine.get("queued_at", now),
                        holders=sorted(({"job": e["job"], "mb": e["mb"]} for e in held),
                                       key=lambda h: -h["mb"])[:5])
            ahead = sorted((e for e in units.values()
                            if not e["granted"] and e["ticket"] < mine["ticket"]),
                           key=lambda e: e["ticket"])
            fits_cpu = sum(e["cpus"] for e in held) + cpus <= budget
            fits_memory = free - held_mb >= memory_mb + headroom
            if ahead:
                head = ahead[0]
                info.update(behind_job=head["job"], behind_ticket=head["ticket"],
                            behind_need_mb=head["mb"])
                if not (fits_cpu and fits_memory and _may_backfill(ahead, free - held_mb, now, headroom)):
                    info["reason"] = "queue"
                    return False
            if fits_cpu and fits_memory:
                mine.update(granted=True, granted_at=now)
                return True
            info["reason"] = "memory" if not fits_memory else "cpu"
            return False

        def try_once():
            # Read before the lock, so slow Docker calls never hold it, and
            # before MemAvailable: growth in between is then counted twice,
            # never missed. A unit granted meanwhile has no reading: full limit.
            used.clear()
            used.update(usage())
            return self._locked(attempt)

        while not try_once():
            if on_wait is not None:
                try:
                    # Only this host's tmpfs can be read, and it says nothing about another machine.
                    where = {"host": self.host} if self.host else {"shmem_mb": host_shmem_mb()}
                    on_wait({**info, **where,
                             "waited_s": round(self.clock() - info.get("queued_at", self.clock()))})
                except Exception:  # reporting a wait never breaks admission
                    pass
            try:
                sleep(poll)
            except (Stopped, Cancelled, Moved):  # it no longer waits, so it gives up its place
                self.release(unit)
                raise
            waited += poll
        return waited

    def release(self, unit: str) -> None:
        self._locked(lambda state: state["units"].pop(unit, None))

    def release_job(self, job_id: str) -> None:
        def drop(state):
            for unit in [u for u, e in state["units"].items() if e["job"] == job_id]:
                del state["units"][unit]
        self._locked(drop)

    def waiting_jobs(self) -> set:
        """Live runs with a unit still waiting for room."""
        now = self.clock()
        return {e["job"] for e in self.units().values()
                if not e["granted"] and now - e["seen"] <= WAITING_STALE_SECONDS
                and not job_finished(self.jobs_root, e["job"])}

    def units(self) -> dict:
        return self._locked(lambda state: dict(state["units"]))


def job_alive(api, job_id: str) -> bool:
    """Whether any of this ops job's test containers is still not exited.
    Unknown (Docker unreachable) counts as alive: a reservation is never
    dropped on a guess."""
    try:
        rows = api.request("GET", "/containers/json?" + urlencode({"all": "1", "filters": json.dumps(
            {"label": [f"{JOB_LABEL}={job_id}", RUN_LABEL]})})) or []
    except (OSError, RuntimeError, ValueError):
        return True
    # The deps hold is never started and uses nothing, so it doesn't count.
    return any(row.get("State") not in ("exited", "dead")
               and (row.get("Labels") or {}).get(RUN_LABEL) != "deps-hold" for row in rows)


UNREADABLE = (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException)


def unit_usage_mb(api) -> dict:
    """Memory (MB) each admission unit's containers use now, by unit.

    Only memory the host can't reclaim counts: MemAvailable already treats page
    cache and reclaimable slab as available. tmpfs pages are not in the
    ``*_file`` counters, so they stay counted. A unit with any unreadable
    container is left out, and the ledger then charges its full limit."""
    try:
        rows = api.request("GET", "/containers/json?" + urlencode({"filters": json.dumps({"label": [UNIT_LABEL]})}))
        found = [(row["Id"], row["Labels"][UNIT_LABEL]) for row in rows or [] if row.get("State") == "running"]
    except TimeoutError:  # the worker's one-shot job deadline: never swallow it
        raise
    except UNREADABLE:
        return {}
    used: dict = {}
    unreadable = set()
    for cid, unit in found:
        try:
            memory = api.request("GET", f"/containers/{quote(cid, safe='')}/stats?stream=false&one-shot=true")["memory_stats"]
            stats = memory["stats"]
            size = memory["usage"] - stats["active_file"] - stats["inactive_file"] - stats.get("slab_reclaimable", 0)
            used[unit] = used.get(unit, 0) + max(0, size)
        except TimeoutError:
            raise
        except UNREADABLE:
            unreadable.add(unit)
    return {unit: size // (1024 * 1024) for unit, size in used.items() if unit not in unreadable}


def _wait_postgres(api, cid: str, *, deadline: float, sleep=time.sleep, clock=time.monotonic,
                   probe: tuple = ("pg_isready", "-U", "test", "-d", "test")) -> None:
    while clock() < deadline:
        exec_id = api.request("POST", f"/containers/{quote(cid, safe='')}/exec", body={
            "Cmd": list(probe), "AttachStdout": False,
            "AttachStderr": False})["Id"]
        api.request("POST", f"/exec/{quote(exec_id, safe='')}/start", body={"Detach": False})
        # With nothing attached, Docker returns from start before the probe
        # exits, so read the exit code only once the exec stops running.
        while True:
            state = api.request("GET", f"/exec/{quote(exec_id, safe='')}/json") or {}
            if not state.get("Running") or clock() >= deadline:
                break
            sleep(0.2)
        if state.get("ExitCode") == 0:
            return
        sleep(POLL_SECONDS)
    raise RuntimeError("throwaway postgres was not ready in time")


class Stopped(RuntimeError):
    """The job is being torn down: no new Docker object may be created or started."""


#: Bound on waiting for in-flight Docker calls to settle before the final sweep.
SETTLE_SECONDS = 30.0


class FencedApi:
    """Docker API wrapper shared by the job threads. After ``stop()`` every new
    mutating call raises ``Stopped`` before reaching the daemon, and ``settle()``
    waits (bounded) for calls already in flight, so the final sweep runs after
    the last create/start any thread could make."""

    def __init__(self, api):
        import threading

        self._api = api
        self._cond = threading.Condition()
        self._stopped = False
        self._inflight = 0

    def __getattr__(self, name):
        return getattr(self._api, name)

    def _enter(self):
        with self._cond:
            if self._stopped:
                raise Stopped("test_run is stopping")
            self._inflight += 1

    def _leave(self):
        with self._cond:
            self._inflight -= 1
            self._cond.notify_all()

    def request(self, method, path, *args, **kwargs):
        if method == "GET":
            return self._api.request(method, path, *args, **kwargs)
        self._enter()
        try:
            return self._api.request(method, path, *args, **kwargs)
        finally:
            self._leave()

    def attach_stream(self, *args, **kwargs):
        self._enter()
        try:
            return self._api.attach_stream(*args, **kwargs)
        finally:
            self._leave()

    def stop(self):
        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    def fenced_sleep(self, seconds: float) -> None:
        """An admission wait that ends once the job is stopping, so a torn-down
        run never keeps its place in the ledger queue."""
        with self._cond:
            if self._cond.wait_for(lambda: self._stopped, timeout=seconds):
                raise Stopped("test_run is stopping")

    def settle(self, timeout: float = SETTLE_SECONDS) -> bool:
        with self._cond:
            return self._cond.wait_for(lambda: self._inflight == 0, timeout=timeout)


def _cleanup(api, job_id: str, created: list, volumes: list, network: str | None) -> list:
    """Force-remove (SIGKILL) every container this job made, by recorded ID and
    by job label (a create that landed but wasn't recorded is still swept), then
    confirm by label that none is left, so no test process outlives the receipt.
    Returns what could not be removed; empty means verified clean."""
    leftover = []
    label_filter = urlencode({"all": "1", "filters": json.dumps(
        {"label": [f"{JOB_LABEL}={job_id}", RUN_LABEL]})})
    try:
        labelled = [row["Id"] for row in api.request("GET", "/containers/json?" + label_filter) or []]
    except (OSError, RuntimeError):
        labelled = []
    for cid in [*reversed(created), *(c for c in labelled if c not in created)]:
        try:
            api.request("DELETE", f"/containers/{quote(cid, safe='')}?force=1&v=1")
        except (OSError, RuntimeError) as exc:
            if "404" not in str(exc):
                leftover.append(cid)
    try:
        live = api.request("GET", "/containers/json?" + label_filter) or []
        leftover += [row["Id"] for row in live if row["Id"] not in leftover]
    except (OSError, RuntimeError):
        leftover.append("container-list-unavailable")
    for kind, name in [("networks", network), *(("volumes", v) for v in volumes)]:
        if name:
            try:
                api.request("DELETE", f"/{kind}/{quote(name, safe='')}")
            except (OSError, RuntimeError) as exc:
                if "404" not in str(exc):
                    leftover.append(name)
    return leftover


#: A job's leftovers count as abandoned once nothing of it runs and its newest
#: resource is older than this, well past any worker deadline. A worker killed
#: at its deadline (SIGKILL) or by a host reboot never reaches its own cleanup.
STALE_SECONDS = 3 * 3600


def _docker_time(value) -> float | None:
    """Docker reports Unix seconds for containers, RFC 3339 for the rest."""
    if isinstance(value, (int, float)):
        return float(value)
    if not isinstance(value, str):
        return None
    from datetime import datetime
    text = re.sub(r"(\.\d{1,6})\d*", r"\1", value.strip()).replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def reap_abandoned(api, own_job_id: str, *, now=None, jobs_root=None) -> list:
    """Remove other test-run jobs' leftover containers, networks and volumes
    once they are abandoned (see STALE_SECONDS), or at once when their ops job
    is finished (:func:`job_finished`), even if a sidecar still runs. Returns
    the reaped job IDs. Anything unreadable is left alone: nothing is removed
    on a guess."""
    now = time.time() if now is None else now
    query = "?" + urlencode({"filters": json.dumps({"label": [RUN_LABEL]})})
    jobs: dict = {}
    try:
        containers = api.request("GET", "/containers/json?" + urlencode({"all": "1", "filters": json.dumps(
            {"label": [RUN_LABEL]})})) or []
        volumes = (api.request("GET", "/volumes" + query) or {}).get("Volumes") or []
        networks = api.request("GET", "/networks" + query) or []
    except (OSError, RuntimeError, ValueError, AttributeError):
        return []
    for kind, rows, stamp in (("containers", containers, "Created"), ("volumes", volumes, "CreatedAt"),
                              ("networks", networks, "Created")):
        for row in rows:
            job = (row.get("Labels") or {}).get(JOB_LABEL)
            if not job or job == own_job_id:
                continue
            entry = jobs.setdefault(job, {"containers": [], "volumes": [], "networks": [], "fresh": False})
            entry[kind].append(row.get("Id") if kind == "containers" else row.get("Name"))
            created = _docker_time(row.get(stamp))
            if created is None or now - created < STALE_SECONDS or (
                    kind == "containers" and row.get("State") not in ("exited", "dead", "created")):
                entry["fresh"] = True
    reaped = []
    for job, entry in sorted(jobs.items()):
        if entry["fresh"] and not job_finished(jobs_root, job):
            continue
        network = entry["networks"][0] if entry["networks"] else None
        if not _cleanup(api, job, entry["containers"], entry["volumes"], network):
            reaped.append(job)
    return reaped


def toolchain_ready(api, image: str) -> None:
    """Fail fast and clearly when the toolchain image is missing."""
    try:
        api.request("GET", f"/images/{quote(image, safe='')}/json")
    except (OSError, RuntimeError) as exc:
        raise ToolchainUnavailable(f"toolchain image {image} is not available on the Docker host") from exc


_IMAGE_ID = re.compile(r"sha256:[0-9a-f]{64}")


def toolchain_image_id(api, image: str) -> str | None:
    """The image's immutable content ID (``sha256:…``), or None when unknown.
    The runner keys reuse and the run itself on this, never on the mutable tag."""
    try:
        found = api.request("GET", f"/images/{quote(image, safe='')}/json")
    except (OSError, RuntimeError, ValueError):
        return None
    ident = found.get("Id") if isinstance(found, dict) else None
    return ident if isinstance(ident, str) and _IMAGE_ID.fullmatch(ident) else None


class ToolchainUnavailable(RuntimeError):
    outcome_known = True


def _release_unit(api, ledger, unit: str, cids: list) -> None:
    """Remove the unit's containers, then free its reservation. If any removal
    fails the reservation stays; the final sweep and the ledger's liveness
    pruning settle it, so nothing is admitted against a host still busy."""
    for cid in cids:
        try:
            api.request("DELETE", f"/containers/{quote(cid, safe='')}?force=1&v=1")
        except (OSError, RuntimeError) as exc:
            if "404" not in str(exc):
                return
    ledger.release(unit)


def job_need(job: dict) -> dict:
    """What a suite job reserves: its own limits plus its database's."""
    pg = bool(job.get("postgres"))
    return {"memory_mb": job.get("memory_mb", 6144) + pg * PG_MEMORY_MB, "cpus": job.get("cpus", 4) + pg * PG_CPUS}


def _run_job(api, spec, job, job_id, n, created, volumes, host_cpus, commit, ledger, deps_vol=None,
             tests=None, report=None, begun=None) -> dict:
    started = time.monotonic()
    url = None
    # The suite and its database are one unit: reserved together, before
    # either container exists, and freed together after both are removed.
    unit = f"{job_id}:{job['name']}"
    queued = _reserve(ledger, unit, job_id, report, **job_need(job), host_cpus=host_cpus,
                      alive=lambda other: job_alive(api, other), usage=lambda: unit_usage_mb(api),
                      sleep=api.fenced_sleep)
    if begun is not None:
        begun.append(unit)
    mine: list = []
    try:
        binding = socket_volume = scratch_volume = None
        if job.get("disk_scratch_env"):
            scratch_volume = f"{n['volume']}-scratch-{job['name']}"
            volumes.append(scratch_volume)
            api.request("POST", "/volumes/create", body={"Name": scratch_volume, "Labels": labels(job_id, "volume")})
        if job.get("postgres") == PRIVATE_PG_MODE:
            socket_volume = f"{n['volume']}-pgsock-{job['name']}"
            volumes.append(socket_volume)
            api.request("POST", "/volumes/create", body={"Name": socket_volume, "Labels": labels(job_id, "volume")})
            ensure_pinned_image(api, PRIVATE_PG_IMAGE)
            pg = create(api, f"{n['volume']}-pg-{job['name']}", private_postgres_body(job_id, socket_volume), created,
                        unit)
            mine.append(pg)
            api.request("POST", f"/containers/{quote(pg, safe='')}/start")
            _wait_postgres(api, pg, deadline=time.monotonic() + PG_READY_SECONDS, probe=(
                "pg_isready", "-q", "-h", "/var/run/postgresql", "-p", PRIVATE_PG_PORT,
                "-U", PRIVATE_PG_USER, "-d", PRIVATE_PG_DATABASE))
            binding = private_pg_binding(job_id, commit)
        elif job.get("postgres"):
            password = secrets.token_hex(16)
            pg = create(api, f"{n['volume']}-pg-{job['name']}", postgres_body(job_id, n["network"], password), created,
                        unit)
            mine.append(pg)
            api.request("POST", f"/containers/{quote(pg, safe='')}/start")
            _wait_postgres(api, pg, deadline=time.monotonic() + PG_READY_SECONDS)
            host = api.request("GET", f"/containers/{quote(pg, safe='')}/json")["Name"].lstrip("/")
            url = f"postgresql://test:{password}@{host}:{PG_PORT}/test"
        cid = create(api, f"{n['volume']}-job-{job['name']}",
                     suite_body(spec, job, job_id, n["network"], url, commit, tests=tests,
                                pg_binding=binding, socket_volume=socket_volume, deps_volume=deps_vol,
                                scratch_volume=scratch_volume),
                     created, unit)
        mine.append(cid)
        status, output = run_attached(api, cid)
    finally:
        _release_unit(api, ledger, unit, mine)
    return {"name": job["name"], "targets": job["targets"], "exit": status,
            "passed": completed(status, output), "queued_seconds": queued,
            "seconds": round(time.monotonic() - started, 1), "output_tail": output}


def _reserve(ledger, unit, job_id, report, **kwargs) -> float:
    """Reserve ``unit``, telling ``report`` (if any) while it waits and once it is admitted."""
    if report is None:
        return ledger.reserve(unit, job_id, **kwargs)
    try:
        return ledger.reserve(unit, job_id, on_wait=lambda info: report(unit, info), **kwargs)
    finally:
        report(unit, None)


def _ensure_deps(api, spec, commit, volume, job_id, created, host_cpus, ledger, raw_api, sleep=time.sleep,
                 report=None) -> str:
    """Build the shared deps volume unless it is ready; prune this repo's other
    deps volumes. Every run holds its own volume with a never-started container
    (:func:`deps_hold_body`) until its cleanup, so a volume another run still
    needs refuses removal and stays (TASK-3206)."""
    api.request("POST", "/volumes/create", body={"Name": volume, "Labels": {DEPS_LABEL: spec["repo"]}})
    # If another run's prune lands between these two calls, the hold makes
    # Docker create the volume empty; the build below then fills it.
    create(api, f"llm-bawt-ops-deps-hold-{names(job_id)['tag']}", deps_hold_body(spec, volume, job_id), created)
    unit = f"{job_id}:deps"
    _reserve(ledger, unit, job_id, report, memory_mb=DEPS_MEMORY_MB, cpus=DEPS_CPUS, host_cpus=host_cpus,
             alive=lambda other: job_alive(raw_api, other), usage=lambda: unit_usage_mb(raw_api), sleep=sleep)
    mine: list = []
    try:
        mine.append(create(api, f"llm-bawt-ops-deps-{names(job_id)['tag']}", deps_body(spec, commit, volume, job_id),
                           created, unit))
        status, output = run_attached(api, mine[0])
    finally:
        _release_unit(api, ledger, unit, mine)
    if status != 0:
        raise RuntimeError(f"test_run could not prepare dependencies: exit {status}\n{output[-4000:]}")
    state = "built" if "deps-built" in output else "reused"
    # By name, not label: a volume Docker auto-created for a mount has no label.
    prefix = deps_volume_prefix(spec["repo"])
    try:
        rows = (api.request("GET", "/volumes?" + urlencode({"filters": json.dumps(
            {"name": [prefix]})})) or {}).get("Volumes") or []
    except (OSError, RuntimeError, ValueError, AttributeError):
        rows = []
    for row in rows:
        name = row.get("Name") or ""
        if name != volume and name.startswith(prefix) and _DEPS_DIGEST.fullmatch(name[len(prefix):]):
            try:
                api.request("DELETE", f"/volumes/{quote(name, safe='')}")
            except (OSError, RuntimeError):
                pass  # in use by a run still going; the next build prunes it
    return state


def failure_output(jobs: list) -> str:
    """Each failed job's own output tail (or error), headed by its name.
    Warnings come first and short, so the failure that counts ends the text."""
    parts = []
    for entry in sorted(jobs, key=lambda e: not e.get("warn_only")):
        if entry.get("passed"):
            continue
        body = (entry.get("output_tail") or entry.get("error") or "(no output captured)").rstrip()
        note = ""
        if entry.get("warn_only"):
            body, note = body[-WARNING_CHARS:], "WARNING, does not fail this run: "
        parts.append(f"===== {note}{entry['name']} (exit {entry.get('exit')}) =====\n{body}")
    return "\n\n".join(parts)


def _outcome(entry: dict) -> str:
    if entry.get("passed"):
        return "ok"
    if entry.get("warn_only"):
        return "WARNING"
    return "error" if entry.get("error") else f"exit {entry['exit']}"


def run_worker(api, snapshot: dict, job_id: str, receipt: dict, *, host_cpus: int | None = None,
               lock_root=None, checkpoint=None, ledger=None, prepare=None, room_elsewhere=None) -> str:
    """Export the commit once, then run the suite's jobs in parallel, each
    admitted by free memory/CPU. PASSED needs every job to have run to its
    completion marker, and verified cleanup; a ``warn_only`` job is reported
    but never decides the verdict. On a deadline or any interrupt
    the main thread removes every container before the verdict is final.

    Another test host passes its own ``ledger`` and ``prepare(spec, commit,
    volumes)``, which puts the images and the commit there and returns the
    spec to run (:mod:`test_host`).

    ``room_elsewhere(begun)`` says whether the other host could take this run
    now; ``begun`` grows as test jobs are admitted here, also while it decides.
    It is asked while the run waits for room here and no test job has ended;
    a yes removes what the run made here and raises :class:`Moved`. A job that
    is still running starts over there, along with the ones that wait."""
    import os
    import threading

    raw_api = api
    api = FencedApi(raw_api)
    spec = validate_spec(snapshot["spec"])
    args = validate_args(spec, snapshot.get("resolved_args") or {})
    commit, suite = args["commit"], args["suite"]
    from pathlib import Path

    host_cpus = host_cpus or os.cpu_count() or 4
    # Job receipt directories sit beside the lock directory (job_protocol).
    jobs_root = Path(lock_root).parent if lock_root else None
    ledger = ledger or AdmissionLedger(lock_root or DEFAULT_LEDGER_DIR, jobs_root=jobs_root)
    cancel_path = jobs_root / job_id / CANCEL_MARKER if jobs_root else None

    def check_cancel():
        if cancel_path is not None and cancel_path.exists():
            try:
                request = json.loads(cancel_path.read_text())
            except (OSError, ValueError):
                request = {}
            by = request.get("by") if isinstance(request, dict) else None
            note = request.get("reason") if isinstance(request, dict) else None
            result.update(verdict="CANCELLED", cancelled_by=by)
            raise Cancelled(f"test_run cancelled by {by or 'its submitter'}" + (f": {note}" if note else ""))

    waits: dict = {}
    entries: dict = {}
    begun: list = []
    report_lock = threading.Lock()

    def report(unit, info):
        """Keep ``receipt["progress"]`` saying which units wait and why
        (TASK-3262); ``checkpoint`` writes the receipt so status shows it."""
        with report_lock:
            if info is None:
                if waits.pop(unit, None) is None:
                    return
            else:
                waits[unit] = {**info, "message": describe_wait(info)}
            receipt["progress"] = ({"state": "waiting", "updated_at": time.time(),
                                    "message": "; ".join(w["message"] for w in waits.values()),
                                    "waits": list(waits.values())} if waits else None)
            if checkpoint is not None:
                try:
                    checkpoint()
                except Exception:
                    pass

    def check_move():
        # Asking takes a while: a test that ended meanwhile settles it.
        if room_elsewhere is not None and room_elsewhere(begun) and not entries:
            raise Moved("the other test host has room")

    def admission_wait(seconds):  # main-thread admission waits end on a cancel
        check_cancel()
        check_move()
        api.fenced_sleep(seconds)
    n = names(job_id)
    created: list = []
    volumes: list = []
    network_made = None
    result = {"repo": spec["repo"], "commit": commit, "suite": suite, **({"tests": args["tests"]} if args.get("tests") else {}),
              "key": receipt_key(spec["repo"], commit, suite, args.get("tests")), "jobs": []}
    receipt["test_run"] = result
    try:
        check_cancel()
        reaped = reap_abandoned(raw_api, job_id, jobs_root=jobs_root)
        if reaped:
            receipt["test_run_reaped"] = reaped
        if prepare is not None:
            spec = prepare(spec, commit, volumes)
        try:
            toolchain_ready(api, spec["toolchain_image"])
        except ToolchainUnavailable as exc:
            result.update(verdict="ERROR", error="toolchain_unavailable", detail=str(exc))
            raise
        unit = f"{job_id}:export"
        _reserve(ledger, unit, job_id, report, memory_mb=EXPORT_MEMORY_MB, cpus=EXPORT_CPUS,
                 host_cpus=host_cpus, alive=lambda other: job_alive(raw_api, other),
                 usage=lambda: unit_usage_mb(raw_api), sleep=admission_wait)
        mine: list = []
        try:
            mine.append(create(api, f"{n['volume']}-export",
                               export_body(spec, commit, job_id), created, unit))
            status, output = run_attached(api, mine[0])
        finally:
            _release_unit(api, ledger, unit, mine)
        lines = output.strip().splitlines()
        if not _SHA.fullmatch(commit) and status in (0, 64):
            ids = [line.removeprefix("resolved ") for line in lines if line.startswith("resolved ")]
            if status or len(ids) != 1 or not _SHA.fullmatch(ids[0]) or not ids[0].startswith(commit):
                result.update(verdict="ERROR", error="commit_unresolved", output_tail=output)
                raise RuntimeError(f"test_run unknown or ambiguous commit: {commit}")
            commit = ids[0]
            result.update(commit=commit, key=receipt_key(spec["repo"], commit, suite, args.get("tests")))
        if status != 0:
            result.update(verdict="ERROR", error="source_export_failed", output_tail=output)
            raise RuntimeError(f"test_run could not export {commit}: exit {status}")
        result["tree"] = lines[-1].strip() if lines else None
        deps_vol = None
        if spec.get("deps"):
            locks = dict(line.split()[1:3] for line in lines if line.startswith("lock ") and len(line.split()) == 3)
            image_id = spec["toolchain_image"]
            if not _IMAGE_ID.fullmatch(image_id):
                image_id = toolchain_image_id(api, image_id) or image_id
            deps_vol = deps_volume(spec, image_id, locks)
            result["deps_volume"] = deps_vol
            result["deps"] = _ensure_deps(api, spec, commit, deps_vol, job_id, created, host_cpus, ledger, raw_api,
                                          sleep=admission_wait, report=report)
        check_cancel()
        api.request("POST", "/networks/create", body={"Name": n["network"], "Driver": "bridge",
                                                      "Labels": labels(job_id, "network")})
        network_made = n["network"]
        jobs = spec["suites"][suite]

        def one(job):
            try:
                entries[job["name"]] = _run_job(api, spec, job, job_id, n, created, volumes, host_cpus, commit,
                                                ledger, deps_vol, args.get("tests"), report=report, begun=begun)
            except Exception as exc:  # recorded; the job counts as not passed
                entries[job["name"]] = {"name": job["name"], "targets": job["targets"], "exit": None,
                                        "passed": False, "error": f"{type(exc).__name__}: {exc}"[:2000]}

        def admitted(job):
            return job["name"] in entries or ledger.units().get(f"{job_id}:{job['name']}", {}).get("granted")

        def waiting(job):
            return job.get("warn_only") and f"{job_id}:{job['name']}" in waits

        threads = {job["name"]: threading.Thread(target=one, args=(job,), daemon=True) for job in jobs}
        # A warn_only job starts once the others hold their memory, so it never takes theirs. When
        # they end, one still queued or running gets a short grace, then the cleanup below removes it.
        later = [job for job in jobs if job.get("warn_only")]
        for job in jobs:
            if job not in later:
                threads[job["name"]].start()
        tests_ended = None
        # A warning alone never moves a run: its tests are already running.
        needed = {f"{job_id}:{job['name']}" for job in jobs if not job.get("warn_only")}
        next_ask = 0.0
        while True:
            check_cancel()  # the finally below stops every thread and container
            if not entries and needed.intersection(list(waits)) and time.monotonic() >= next_ask:
                next_ask = time.monotonic() + MOVE_ASK_SECONDS
                check_move()
            if later and all(admitted(job) for job in jobs if job not in later):
                for job in later:
                    threads[job["name"]].start()
                later = []
            alive = [job for job in jobs if threads[job["name"]].is_alive()]
            if not later and not alive:
                break
            if not later and all(job.get("warn_only") for job in alive):
                tests_ended = tests_ended or time.monotonic()
                if time.monotonic() - tests_ended >= WARNING_GRACE_SECONDS:
                    break
            for job in alive[:1]:
                threads[job["name"]].join(1.0)  # short joins keep the worker's SIGALRM deadline deliverable
        result["jobs"] = [{**(entries.get(job["name"]) or {"name": job["name"], "targets": job["targets"],
                                                           "exit": None, "passed": False,
                                                           "error": NOT_ADMITTED if waiting(job) else NOT_FINISHED}),
                           **({"warn_only": True} if job.get("warn_only") else {})} for job in jobs]
        failed = not all(entry.get("passed") or entry.get("warn_only") for entry in result["jobs"])
        result["verdict"] = "FAILED" if failed else "PASSED"
        summary = f"{spec['repo']} {commit[:12]} {suite}: {result['verdict']} " + ", ".join(
            f"{j['name']}={_outcome(j)}" for j in result["jobs"])
        if failed:
            error = RuntimeError(summary)
            # The worker copies ``output`` into the receipt's output_tail, so a
            # failed gate names its failing file/line instead of only an exit.
            error.output = failure_output(result["jobs"])
            raise error
        return "\n\n".join(filter(None, (summary, failure_output(result["jobs"]))))
    except BaseException:
        result.setdefault("verdict", "INTERRUPTED")
        raise
    finally:
        # Fence first: no job thread may create or start anything after this,
        # and calls already in flight settle before the sweep.
        api.stop()
        settled = api.settle()
        leftover = _cleanup(raw_api, job_id, created, volumes, network_made or n["network"])
        if not settled:
            leftover.append("docker-calls-unsettled")
        result["cleanup_verified"] = not leftover
        if not leftover:
            ledger.release_job(job_id)  # anything a failed unit removal kept
        if leftover:
            receipt["test_run_cleanup"] = {"removed": False, "leftover": leftover}
            if result.get("verdict") == "PASSED":
                result["verdict"] = "ERROR"
                result["error"] = "cleanup_unverified"
                raise RuntimeError("test_run passed but its containers could not all be removed")


def dumps(value) -> str:
    return json.dumps(value, sort_keys=True)
