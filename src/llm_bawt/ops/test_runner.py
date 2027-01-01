"""Runs one ``test_run`` job in its own container. STANDARD LIBRARY ONLY.

Its image (docker/Dockerfile.test-runner) carries this file, the shared job
protocol and the two test-run modules, and none of the code that restarts or
recreates this installation's containers.

It also remembers passed runs in ``.passed-test-runs`` on the receipt volume:
the same operation, catalog version, arguments and toolchain image are not run
twice.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from . import job_protocol, test_host, test_run
else:  # pragma: no cover - standalone runner image
    # `python3 -I` drops the script directory from sys.path; re-add ONLY this
    # file's own image-owned, read-only directory.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import job_protocol
    import test_host
    import test_run

PASSED_DIR = ".passed-test-runs"
PASSED_KEEP_SECONDS = 30 * 86400
SUMMARY_CHARS = 4096


class PassedRuns:
    """One small file per passed run, named by the hash of what it proves."""

    def __init__(self, directory: Path, *, clock=time.time):
        self.dir, self.clock = directory, clock

    @staticmethod
    def key(snapshot: dict, image_id: str | None) -> str | None:
        """None when a run can't stand in for another: the image is unknown, or
        the commit is a prefix, which can become ambiguous between requests."""
        args = snapshot["resolved_args"]
        if image_id is None or not re.fullmatch(r"[0-9a-f]{40}", args["commit"]):
            return None
        operation = snapshot["operation"]
        return hashlib.sha256(json.dumps([operation["slug"], operation["version"], args, image_id],
                                         sort_keys=True).encode()).hexdigest()

    def find(self, key: str) -> dict | None:
        try:
            found = json.loads((self.dir / f"{key}.json").read_text())
        except (OSError, ValueError):
            return None
        return found if isinstance(found, dict) and isinstance(found.get("job_id"), str) else None

    def record(self, key: str, job_id: str, output: str) -> None:
        """Best effort: a pass that can't be remembered is still a pass."""
        try:
            self.dir.mkdir(mode=0o700, exist_ok=True)
            # Every runner is PID 1 of its own container, so only this lock
            # keeps two of them off the same temporary file.
            with (self.dir / ".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                job_protocol.atomic_json(self.dir / f"{key}.json", {
                    "job_id": job_id, "finished_at": job_protocol.utcnow(), "summary": output[-SUMMARY_CHARS:]})
                for path in self.dir.glob("*.json"):
                    if self.clock() - path.stat().st_mtime > PASSED_KEEP_SECONDS:
                        path.unlink()
        except TimeoutError:  # the job's one deadline signal: never swallow it
            raise
        except OSError as exc:
            print(f"passed run not recorded: {exc}", file=sys.stderr)


def _helper_docker(socket_path: str):
    return job_protocol.DockerAPI(test_host.REQUEST_SECONDS, socket_path=socket_path)


class TestJob(job_protocol.JobContainer):
    __test__ = False  # Not a pytest class.

    def execute(self, api, snapshot, job_id, *, lock_root, receipt, checkpoint, before_submit):
        spec = test_run.validate_spec(snapshot["spec"])
        args = test_run.validate_args(spec, snapshot["resolved_args"])
        image_id = test_run.toolchain_image_id(api, spec["toolchain_image"])
        passed = PassedRuns(Path(lock_root).parent / PASSED_DIR)
        key = passed.key(snapshot, image_id)
        prior = passed.find(key) if key else None
        if prior is not None:
            repo, commit, suite = spec["repo"], args["commit"], args["suite"]
            receipt["test_run"] = {
                "repo": repo, "commit": commit, "suite": suite, "verdict": "PASSED", "jobs": [],
                "key": test_run.receipt_key(repo, commit, suite, args.get("tests")),
                "reused_from_job": prior["job_id"]}
            output = (f"{repo} {commit[:12]} {suite}: PASSED (reused job {prior['job_id']}, "
                      f"finished {prior.get('finished_at')})\n{prior.get('summary', '')}").rstrip()
        else:
            if image_id is not None:
                # Run exactly the image the key names, even if the tag moves meanwhile.
                snapshot = {**snapshot, "spec": {**spec, "toolchain_image": image_id}}
            before_submit()
            output = test_host.run(api, _helper_docker, snapshot, job_id, receipt, lock_root=lock_root,
                                   checkpoint=checkpoint)
            if key:
                passed.record(key, job_id, output)
        return {"state": "succeeded", "exit_code": 0, "output_tail": output}


def run(request_path: Path, expected_hash: str, *, api_factory=job_protocol.DockerAPI, sleep=time.sleep,
        clock=lambda: datetime.now(timezone.utc)) -> int:
    return TestJob(api_factory=api_factory, sleep=sleep, clock=clock).run(request_path, expected_hash)


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), sys.argv[2]))
