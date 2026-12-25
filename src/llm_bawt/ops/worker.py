"""Standalone Docker-owned operation worker. STANDARD LIBRARY ONLY.

Executed as a file in a small immutable image, never importing llm_bawt or its
DB/config. Request + durable receipt live on a dedicated Docker volume. A
started marker and flock prevent replay even if somebody restarts the worker.
"""
from __future__ import annotations

import fcntl
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
from urllib.parse import quote, urlencode

# Image deploy/rollback (TASK-997) lives in the sibling stdlib-only module. The
# app/tests import it as a package; the worker image runs this file directly
# (see __main__). Single source of truth for IMAGE_ACTIONS is image_deploy.
if __package__:
    from .app_config_reconcile import ACTION as APP_CONFIG_ACTION, AppConfigReconciler
    from .config_reconcile import ACTION as CONFIG_ACTION, ConfigReconciler
    from .container_remove import ACTION as REMOVE_ACTION, ContainerRemover
    from .dev_config_reconcile import ACTION as DEV_CONFIG_ACTION, DevConfigReconciler
    from .image_deploy import IMAGE_ACTIONS, ImageDeployer
    from .restart_health import has_health, wait_healthy
    from .runtime_source import selected_runtime_spec, verify_runtime_source
    from . import sequence
    from . import wake_on_lan
    from . import test_host
    from . import test_run
    from . import host_key
    from . import compose_secrets
    from . import import_preflight
    from .tagged_config_reconcile import ACTION as TAGGED_CONFIG_ACTION, TaggedConfigReconciler
else:  # pragma: no cover - standalone worker image
    # `python3 -I` drops the script directory from sys.path; re-add ONLY this
    # file's own image-owned, read-only directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from app_config_reconcile import ACTION as APP_CONFIG_ACTION, AppConfigReconciler
    from config_reconcile import ACTION as CONFIG_ACTION, ConfigReconciler
    from container_remove import ACTION as REMOVE_ACTION, ContainerRemover
    from dev_config_reconcile import ACTION as DEV_CONFIG_ACTION, DevConfigReconciler
    from image_deploy import IMAGE_ACTIONS, ImageDeployer
    from restart_health import has_health, wait_healthy
    from runtime_source import selected_runtime_spec, verify_runtime_source
    import sequence
    import wake_on_lan
    import test_host
    import test_run
    import host_key
    import compose_secrets
    import import_preflight
    from tagged_config_reconcile import ACTION as TAGGED_CONFIG_ACTION, TaggedConfigReconciler


OPS_JOB_LABEL = "llm-bawt.ops.job"


def target_selector(spec: dict, args: dict) -> tuple[str | None, dict | None]:
    """The container a restart/start/stop/pull spec targets.

    Returns ``(name, None)`` or ``(None, compose label filters)``. Single source
    of truth shared by the worker (execution) and the app's approval-time
    target check (TASK-1002), so both resolve exactly the same container.
    """
    if "container_name" in spec or "container_name_from_arg" in spec:
        return str(spec.get("container_name") or args[spec["container_name_from_arg"]]), None
    service = spec.get("compose_service") or args[spec["compose_service_from_arg"]]
    return None, {"label": [f"com.docker.compose.project={spec['compose_project']}",
                            f"com.docker.compose.service={service}"]}


def is_ops_worker(labels: dict | None) -> bool:
    """Images can carry inherited Compose labels. An operation worker built from
    such an image must never qualify as its own target, even if a future
    dispatcher forgets to neutralize those labels."""
    return OPS_JOB_LABEL in (labels or {})


class UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, *args, socket_path: str = "/var/run/docker.sock", **kwargs):
        super().__init__(*args, **kwargs)
        self.socket_path = socket_path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.socket_path)


class _AttachStream:
    def __init__(self, conn, response):
        self._conn, self._response = conn, response

    def read(self, limit: int) -> bytes:
        data = bytearray()
        while len(data) < limit:
            chunk = self._response.read(min(65536, limit - len(data)))
            if not chunk:
                break
            data += chunk
        return bytes(data)

    def close(self) -> None:
        self._conn.close()


class DockerAPI:
    def __init__(self, timeout: float, *, clock=time.monotonic, sleep=time.sleep,
                 socket_path: str = "/var/run/docker.sock"):
        self.timeout = timeout
        self.socket_path = socket_path
        self.side_effect_started = False
        #: The job's one deadline signal went off; a broad ``except`` may have eaten the error.
        self.deadline_passed = False
        self.clock, self.sleep = clock, sleep

    def connect(self, timeout: float | None) -> UnixHTTPConnection:
        return UnixHTTPConnection("localhost", timeout=timeout, socket_path=self.socket_path)

    def request(self, method: str, path: str, *, body: dict | None = None,
                headers: dict | None = None, raw: bool = False):
        conn = self.connect(self.timeout)
        try:
            send_headers = dict(headers or {})
            payload = None
            if body is not None:
                payload = json.dumps(body).encode()
                send_headers["Content-Type"] = "application/json"
            conn.request(method, path, body=payload, headers=send_headers)
            response = conn.getresponse()
            if raw:
                # Exec attach stream: bounded, returned verbatim for demuxing.
                data = response.read(1024 * 1024 + 1)
                if response.status >= 300 or len(data) > 1024 * 1024:
                    raise RuntimeError(f"Docker HTTP {response.status} (raw stream)")
                return data
            # Pull emits an unbounded progress stream. Drain in bounded chunks;
            # retain only the tail to catch Docker's in-stream error response.
            tail = b""
            if path.startswith("/images/create"):
                line = b""
                while chunk := response.read(65536):
                    line += chunk
                    lines = line.split(b"\n")
                    line = lines.pop()
                    if len(line) > 1024 * 1024:
                        raise RuntimeError("oversized Docker progress record")
                    for record in lines:
                        if record.strip() and json.loads(record).get("error"):
                            raise RuntimeError("Docker image pull failed")
                tail = line
                if tail.strip() and json.loads(tail).get("error"):
                    raise RuntimeError("Docker image pull failed")
            else:
                tail = response.read(4 * 1024 * 1024 + 1)
                if len(tail) > 4 * 1024 * 1024:
                    raise RuntimeError("Docker response too large")
            if response.status >= 300:
                raise RuntimeError(f"Docker HTTP {response.status}: {tail[-2048:].decode(errors='replace')}")
            return json.loads(tail) if tail.strip() else None
        finally:
            conn.close()

    def attach_stream(self, container_id: str, *, idle_timeout: float | None | object = ...):
        """Attach to a created container's stdout/stderr BEFORE it starts.

        Returns an object with ``read(limit)``/``close()`` over Docker's raw
        multiplexed stream, which ends when the container exits (TASK-1518
        Compose renderer: its log driver is ``none``, so this is the only copy).

        ``idle_timeout`` defaults to the client timeout. Pass ``None`` only when
        the caller holds its own hard OS deadline (the gate runner), because a
        long-running container may legitimately stay silent past it.
        """
        timeout = self.timeout if idle_timeout is ... else idle_timeout
        conn = self.connect(timeout)
        try:
            conn.request("POST", f"/containers/{quote(container_id, safe='')}/attach?"
                         + urlencode({"stream": 1, "stdout": 1, "stderr": 1}))
            response = conn.getresponse()
            if response.status >= 300:
                raise RuntimeError(f"Docker HTTP {response.status} (attach)")
        except BaseException:
            conn.close()
            raise
        return _AttachStream(conn, response)

    def resolve_target(self, spec: dict, args: dict) -> dict:
        name, filters = target_selector(spec, args)
        if name is not None:
            container = self.request("GET", f"/containers/{quote(name, safe='')}/json")
        else:
            matches = self.request("GET", "/containers/json?" + urlencode({"all": "1", "filters": json.dumps(filters)}))
            matches = [row for row in matches if not is_ops_worker(row.get("Labels"))]
            if len(matches) != 1:
                raise RuntimeError(f"selector matched {len(matches)} containers, expected one")
            container = self.request("GET", f"/containers/{matches[0]['Id']}/json")
        return container

    def execute(self, spec: dict, args: dict, *, runtime_snapshot=None, receipt=None, tag=None,
                before_submit=None, expected_target=None) -> str:
        container = self.resolve_target(spec, args)
        if expected_target is not None and (
                container["Id"] != expected_target["id"]
                or container["Name"].lstrip("/") != expected_target["name"]):
            raise RuntimeError("sequence target changed since approval")
        action = spec["action"]
        container_id = quote(container["Id"], safe="")
        grace = spec.get("stop_grace_seconds", 10)
        guarded = selected_runtime_spec(spec, args) is not None
        if guarded:
            verified = verify_runtime_source(self, runtime_snapshot, container, tag=tag)
            receipt["runtime_source"] = verified
            if verified.get("allow_dirty"):
                receipt["runtime_source_warning"] = "BREAK-GLASS / UNTESTED runtime source"
        if action == "pull":
            image = container["Config"]["Image"]
            path = "/images/create?" + urlencode({"fromImage": image})
        else:
            path = f"/containers/{container_id}/{action}"
            if action in ("stop", "restart"):
                path += f"?t={grace}"
        preflight = spec.get("import_preflight") if action == "restart" else None
        if preflight is not None:
            # TASK-2403: a restart reloads the bind-mounted source; refuse
            # before the running process is touched if it cannot import.
            preflight_tag = "ip" + hashlib.sha256((tag or container["Id"]).encode()).hexdigest()[:20]
            summary = import_preflight.run(
                self, preflight, image=container["Image"], tag=preflight_tag,
                source_dir=import_preflight.mount_source(container, preflight["source_mount"]))
        if before_submit is not None:
            before_submit()
        # Once handed to Docker, timeout/transport failure means the side effect
        # MAY still finish in the daemon. Never interpret that as safe to retry.
        self.side_effect_started = True
        self.request("POST", path)
        done = f"Docker {action} completed for {container['Id']}"
        if preflight is not None:
            done += "; " + summary
        if has_health(spec):
            # TASK-1697: Docker accepting the restart is not the service being up.
            done += "; " + wait_healthy(self, container_id, spec, clock=self.clock, sleep=self.sleep)
        if guarded:
            after = self.request("GET", f"/containers/{container_id}/json")
            receipt["runtime_source_after"] = verify_runtime_source(self, runtime_snapshot, after, tag=tag)
            done += (f"; expected_runtime_sha={verified['expected_runtime_sha']}"
                     f"; observed_head={verified['observed_head']}"
                     f"; runtime_tree_hash={verified['runtime_tree_hash']}")
            if verified.get("allow_dirty"):
                done += "; BREAK-GLASS / UNTESTED runtime source"
        return done


def atomic_json(path: Path, value: dict) -> None:
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    with tmp.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def fence_expired(request: dict, now: datetime) -> bool:
    """Has a quiesced job's protected interval closed before it started?

    ``request["fence"]["start_not_after"]`` (TASK-1233) is the last instant the
    action may begin and still finish inside the hold the quiesce driver
    extended for it. Absent for every other job.
    """
    fence = request.get("fence")
    if not fence:
        return False
    limit = datetime.fromisoformat(fence["start_not_after"].replace("Z", "+00:00"))
    return now > limit


@contextmanager
def target_lock(root: Path, name: str):
    """Same lock namespace as config reconciliation, also held by plain restarts."""
    root.mkdir(mode=0o700, exist_ok=True)
    with (root / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _run_host_key(api, snapshot, job_id, *, receipt, lock_root, checkpoint):
    # TASK-2430: serialize writes per host record across jobs.
    target = host_key.validate_target(snapshot.get("host_key"))
    # A fresh receipt volume has no lock directory yet (TASK-2520).
    Path(lock_root).mkdir(mode=0o700, parents=True, exist_ok=True)
    with open(Path(lock_root) / f"host-key-{target['host_id']}.lock", "a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise host_key.HostKeyFailed("another host-key job holds this host") from None
        return host_key.run_worker(api, snapshot, job_id, receipt)


#: How this image runs each kind in actions.py: one container command
#: (:meth:`DockerAPI.execute`), a recreating handler class, or its own helper.
CONTAINER_ACTIONS = frozenset({"restart", "start", "stop", "pull"})
HANDLERS = {
    CONFIG_ACTION: ConfigReconciler, APP_CONFIG_ACTION: AppConfigReconciler,
    TAGGED_CONFIG_ACTION: TaggedConfigReconciler, DEV_CONFIG_ACTION: DevConfigReconciler,
    REMOVE_ACTION: ContainerRemover, **{action: ImageDeployer for action in IMAGE_ACTIONS},
}
HELPERS = {
    wake_on_lan.ACTION: lambda api, snapshot, job_id, *, receipt, **_: wake_on_lan.run_worker(
        api, snapshot, job_id, receipt),
    compose_secrets.ACTION: lambda api, snapshot, job_id, *, receipt, **_: compose_secrets.run_worker(
        api, snapshot, job_id, receipt),
    test_run.ACTION: lambda api, snapshot, job_id, *, receipt, lock_root, checkpoint: test_host.run(
        api, DockerAPI(test_host.REQUEST_SECONDS, socket_path=test_host.SOCKET), snapshot, job_id, receipt,
        lock_root=lock_root, checkpoint=checkpoint),
    host_key.ACTION: _run_host_key,
}


def execute_action(api, snapshot, job_id, *, lock_root, receipt, before_submit=None,
                   expected_target=None, prelocked=False, checkpoint=None):
    """The single source of execution semantics for singles and sequence steps."""
    action = snapshot["spec"]["action"]
    if action in HELPERS:
        return HELPERS[action](api, snapshot, job_id, receipt=receipt, lock_root=lock_root, checkpoint=checkpoint)
    if action in HANDLERS:
        handler = HANDLERS[action](api, snapshot, job_id, lock_root=lock_root)
        handler.prelocked = prelocked
        return handler.run()
    kwargs = {}
    if "runtime_source" in snapshot["spec"]:
        kwargs.update(runtime_snapshot=snapshot, receipt=receipt,
                      tag="rt" + hashlib.sha256(job_id.encode()).hexdigest()[:20],
                      before_submit=before_submit)
    if expected_target is not None:
        kwargs["expected_target"] = expected_target
    if action in ("restart", "start") and not prelocked:
        container = api.resolve_target(snapshot["spec"], snapshot["resolved_args"])
        name = container["Name"].lstrip("/")
        kwargs["expected_target"] = {"id": container["Id"], "name": name}
        with target_lock(lock_root, name):
            return api.execute(snapshot["spec"], snapshot["resolved_args"], **kwargs)
    return api.execute(snapshot["spec"], snapshot["resolved_args"], **kwargs)


def execute_sequence(api, snapshot, job_id, *, lock_root, receipt, checkpoint, sleep):
    def preflight(item):
        child, target = item["snapshot"], item["target"]
        action = child["spec"]["action"]
        if action in ("restart", "start"):
            container = api.resolve_target(child["spec"], child["resolved_args"])
            if container["Id"] != target["id"] or container["Name"].lstrip("/") != target["name"]:
                raise RuntimeError("sequence target changed since approval")
            # An explicit null classification exempts the selected target (TASK-1800).
            if selected_runtime_spec(child["spec"], child["resolved_args"]) is not None:
                verify_runtime_source(api, child, container,
                                      tag="sq" + hashlib.sha256((job_id + target["id"]).encode()).hexdigest()[:20])
        else:
            handler = HANDLERS[action](api, child, job_id, lock_root=lock_root)
            old, _image = handler._prepare()
            if old["Id"] != target["id"]:
                raise RuntimeError("sequence target changed since approval")
            handler._before_swap()

    def execute(item):
        child = item["snapshot"]
        # Preserve a standalone child's hard execution deadline as well as the
        # parent's aggregate deadline. Restore the parent's remaining budget,
        # never a fresh full budget, after each child.
        remaining, interval = signal.getitimer(signal.ITIMER_REAL)
        started = time.monotonic()
        previous_timeout = api.timeout
        api.timeout = child["execution"]["timeout_seconds"]
        if remaining > 0:
            signal.setitimer(signal.ITIMER_REAL, min(remaining, api.timeout))
        try:
            return execute_action(api, child, job_id, lock_root=lock_root,
                                  receipt=receipt, expected_target=item["target"], prelocked=True)
        finally:
            api.timeout = previous_timeout
            if remaining > 0:
                signal.setitimer(signal.ITIMER_REAL, max(0.000001, remaining - (time.monotonic() - started)), interval)

    with ExitStack() as locks:
        for name in sorted(item["target"]["name"] for item in snapshot["sequence"]["steps"]):
            locks.enter_context(target_lock(lock_root, name))
        return sequence.run(snapshot, api=api, preflight=preflight, execute=execute,
                            checkpoint=checkpoint, sleep=sleep)


def run(request_path: Path, expected_hash: str, *, api_factory=DockerAPI, sleep=time.sleep,
        clock=lambda: datetime.now(timezone.utc)) -> int:
    raw = request_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_hash:
        raise ValueError("immutable request hash mismatch")
    request = json.loads(raw)
    job_id = request["job_id"]
    status_path = request_path.parent / "receipt.json"
    lock = (request_path.parent / "worker.lock").open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return 0
    try:
        if status_path.exists():
            previous = json.loads(status_path.read_text())
            if previous.get("state") in ("succeeded", "failed", "timed_out", "lost"):
                return 0
            if previous.get("started_at"):
                if previous.get("sequence"):
                    previous["sequence"] = sequence.interrupted(
                        sequence.read_ledger(previous["sequence"]), "worker interrupted; no step replayed")
                atomic_json(status_path, {**previous, "state": "lost", "finished_at": utcnow(),
                                          "error": "worker interrupted after execution began; side effect unknown"})
                return 1
        snapshot = request["snapshot"]
        execution = snapshot["execution"]
        receipt = {"job_id": job_id, "request_hash": expected_hash, "state": "accepted",
                   "accepted_at": utcnow(), "started_at": None, "finished_at": None}
        if snapshot["spec"]["action"] == sequence.ACTION:
            receipt["sequence"] = sequence.initial_ledger(snapshot)
        atomic_json(status_path, receipt)
        # Delay is owned by this container, not by an app daemon thread.
        sleep(execution["start_delay_seconds"])
        if fence_expired(request, clock()):
            # Nothing was handed to Docker: a known, visible refusal.
            receipt.update(state="failed", exit_code=None, side_effect_unknown=False,
                           error="protected interval expired before start; no action submitted",
                           finished_at=utcnow())
            if receipt.get("sequence"):
                receipt["sequence"] = sequence.interrupted(receipt["sequence"], receipt["error"], unknown=False)
            atomic_json(status_path, receipt)
            return 1
        receipt.update(state="running", started_at=utcnow())
        atomic_json(status_path, receipt)
        api = api_factory(execution["timeout_seconds"])
        def deadline(_signum, _frame):
            api.deadline_passed = True
            raise TimeoutError("operation execution deadline exceeded; Docker may still complete a submitted action")
        old_handler = signal.signal(signal.SIGALRM, deadline)
        signal.setitimer(signal.ITIMER_REAL, execution["timeout_seconds"])
        try:
            lock_root = request_path.parent.parent / ".target-locks"
            if snapshot["spec"]["action"] == sequence.ACTION:
                def checkpoint(ledger):
                    receipt["sequence"] = sequence.read_ledger(ledger)
                    atomic_json(status_path, receipt)

                ledger = execute_sequence(api, snapshot, job_id, lock_root=lock_root,
                                          receipt=receipt, checkpoint=checkpoint, sleep=sleep)
                receipt.update(state="lost" if ledger["state"] == "lost_requires_inspection" else ledger["state"],
                               exit_code=(None if ledger["state"] == "lost_requires_inspection"
                                          else 0 if ledger["state"] == "succeeded" else 1),
                               side_effect_unknown=ledger["state"] == "lost_requires_inspection",
                               error=None if ledger["state"] == "succeeded" else ledger["state"])
            else:
                def before_runtime_submit():
                    if fence_expired(request, clock()):
                        raise RuntimeError("protected interval expired during runtime check; no action submitted")
                    atomic_json(status_path, receipt)

                write_lock = threading.Lock()
                open_for_progress = [True]

                def progress_checkpoint():  # TASK-3262: mid-run progress (admission waits)
                    with write_lock:
                        if open_for_progress[0]:
                            atomic_json(status_path, receipt)

                try:
                    output = execute_action(api, snapshot, job_id, lock_root=lock_root,
                                            receipt=receipt, before_submit=before_runtime_submit,
                                            checkpoint=progress_checkpoint)
                finally:
                    # Close progress writes before any terminal write: an
                    # admission thread left running after a cancel or deadline
                    # must never race the final receipt (same temp path).
                    with write_lock:
                        open_for_progress[0] = False
                        receipt.pop("progress", None)
                receipt.update(state="succeeded", exit_code=0, output_tail=output)
        except TimeoutError as exc:
            receipt.update(state="timed_out", exit_code=None, error=str(exc),
                           side_effect_unknown=api.side_effect_started)
        except Exception as exc:
            # A deploy that verifiably restored the previous container is a
            # KNOWN outcome even though production was touched.
            uncertain = api.side_effect_started and not getattr(exc, "outcome_known", False)
            receipt.update(state="lost" if uncertain else "failed", exit_code=None,
                           error=str(exc), side_effect_unknown=uncertain)
            if getattr(exc, "output", None):
                receipt["output_tail"] = exc.output
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
        if receipt.get("sequence") and receipt["sequence"]["state"] not in (
                "succeeded", "failed", "lost_requires_inspection"):
            receipt["sequence"] = sequence.interrupted(
                receipt["sequence"], "worker stopped; no step replayed", unknown=api.side_effect_started)
        receipt["finished_at"] = utcnow()
        limit = execution["max_output_bytes"]
        for field in ("output_tail", "error"):
            if receipt.get(field):
                receipt[field] = receipt[field].encode()[-limit:].decode(errors="replace")
        atomic_json(status_path, receipt)
        return 0 if receipt["state"] == "succeeded" else 1
    finally:
        lock.close()


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), sys.argv[2]))
