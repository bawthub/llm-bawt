"""What every job container shares: the Docker API over its socket and the life
of one job, from its immutable request to its durable receipt. STANDARD LIBRARY
ONLY, and no sibling imports.

Two images carry it: the ops worker (:mod:`.worker`), which acts on this
installation's containers, and the test runner (:mod:`.test_runner`), which
runs test suites. A started marker and flock prevent replay even if somebody
restarts the container.
"""
from __future__ import annotations

import fcntl
import hashlib
import http.client
import json
import os
import signal
import socket
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote, urlencode

OPS_JOB_LABEL = "llm-bawt.ops.job"
#: Beside the job receipts: what keeps two jobs off one target.
LOCKS_DIR = ".target-locks"
TERMINAL_STATES = ("succeeded", "failed", "timed_out", "lost")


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


class JobContainer:
    """Runs the one job of a container. A subclass says what a job does."""

    def __init__(self, *, api_factory=DockerAPI, sleep=time.sleep, clock=lambda: datetime.now(timezone.utc)):
        self.api_factory, self.sleep, self.clock = api_factory, sleep, clock

    def begin(self, receipt: dict, snapshot: dict) -> None:
        """Add to a new receipt what the job kind tracks."""

    def execute(self, api, snapshot: dict, job_id: str, *, lock_root: Path, receipt: dict, checkpoint,
                before_submit) -> dict:
        """Do the job; returns the receipt fields of its outcome. ``checkpoint``
        saves the receipt mid-run; ``before_submit`` also refuses once the
        protected interval has closed."""
        raise NotImplementedError

    def stopped(self, receipt: dict, reason: str, *, unknown: bool) -> None:
        """The job stopped short: settle what :meth:`begin` added."""

    def run(self, request_path: Path, expected_hash: str) -> int:
        raw = request_path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected_hash:
            raise ValueError("immutable request hash mismatch")
        request = json.loads(raw)
        status_path = request_path.parent / "receipt.json"
        with (request_path.parent / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 0
            if status_path.exists():
                previous = json.loads(status_path.read_text())
                if previous.get("state") in TERMINAL_STATES:
                    return 0
                if previous.get("started_at"):
                    self.stopped(previous, "worker interrupted; no step replayed", unknown=True)
                    atomic_json(status_path, {**previous, "state": "lost", "finished_at": utcnow(),
                                              "error": "worker interrupted after execution began; side effect unknown"})
                    return 1
            return self._run_once(request, expected_hash, request_path.parent.parent / LOCKS_DIR, status_path)

    def _run_once(self, request: dict, request_hash: str, lock_root: Path, status_path: Path) -> int:
        job_id, snapshot = request["job_id"], request["snapshot"]
        execution = snapshot["execution"]
        receipt = {"job_id": job_id, "request_hash": request_hash, "state": "accepted",
                   "accepted_at": utcnow(), "started_at": None, "finished_at": None}
        self.begin(receipt, snapshot)
        atomic_json(status_path, receipt)
        # Delay is owned by this container, not by an app daemon thread.
        self.sleep(execution["start_delay_seconds"])
        if fence_expired(request, self.clock()):
            # Nothing was handed to Docker: a known, visible refusal.
            receipt.update(state="failed", exit_code=None, side_effect_unknown=False,
                           error="protected interval expired before start; no action submitted",
                           finished_at=utcnow())
            self.stopped(receipt, receipt["error"], unknown=False)
            atomic_json(status_path, receipt)
            return 1
        receipt.update(state="running", started_at=utcnow())
        atomic_json(status_path, receipt)
        api = self.api_factory(execution["timeout_seconds"])

        def deadline(_signum, _frame):
            api.deadline_passed = True
            raise TimeoutError("operation execution deadline exceeded; Docker may still complete a submitted action")

        write_lock = threading.Lock()
        running = [True]

        def checkpoint():
            with write_lock:
                if running[0]:
                    atomic_json(status_path, receipt)

        def before_submit():
            if fence_expired(request, self.clock()):
                raise RuntimeError("protected interval expired during runtime check; no action submitted")
            checkpoint()

        old_handler = signal.signal(signal.SIGALRM, deadline)
        signal.setitimer(signal.ITIMER_REAL, execution["timeout_seconds"])
        try:
            try:
                outcome = self.execute(api, snapshot, job_id, lock_root=lock_root, receipt=receipt,
                                       checkpoint=checkpoint, before_submit=before_submit)
            finally:
                # Close mid-run writes before any terminal write: a thread left
                # running after a cancel or deadline must never race the final
                # receipt (same temp path).
                with write_lock:
                    running[0] = False
                    receipt.pop("progress", None)
            receipt.update(outcome)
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
        self.stopped(receipt, "worker stopped; no step replayed", unknown=api.side_effect_started)
        receipt["finished_at"] = utcnow()
        limit = execution["max_output_bytes"]
        for field in ("output_tail", "error"):
            if receipt.get(field):
                receipt[field] = receipt[field].encode()[-limit:].decode(errors="replace")
        atomic_json(status_path, receipt)
        return 0 if receipt["state"] == "succeeded" else 1
