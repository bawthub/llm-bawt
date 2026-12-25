"""Standalone Docker-owned operation worker. STANDARD LIBRARY ONLY.

Executed as a file in a small immutable image, never importing llm_bawt or its
DB/config. Request + durable receipt live on a dedicated Docker volume; the
life of a job is :mod:`.job_protocol`'s. Test suites have their own image
(:mod:`.test_runner`).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
from pathlib import Path
import signal
import sys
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
    from . import job_protocol
    from .job_protocol import OPS_JOB_LABEL
    from .restart_health import has_health, wait_healthy
    from .runtime_source import selected_runtime_spec, verify_runtime_source
    from . import sequence
    from . import wake_on_lan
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
    import job_protocol
    from job_protocol import OPS_JOB_LABEL
    from restart_health import has_health, wait_healthy
    from runtime_source import selected_runtime_spec, verify_runtime_source
    import sequence
    import wake_on_lan
    import host_key
    import compose_secrets
    import import_preflight
    from tagged_config_reconcile import ACTION as TAGGED_CONFIG_ACTION, TaggedConfigReconciler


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


class DockerAPI(job_protocol.DockerAPI):
    """The shared client, plus acting on one container of this installation."""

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


@contextmanager
def target_lock(root: Path, name: str):
    """Same lock namespace as config reconciliation, also held by plain restarts."""
    root.mkdir(mode=0o700, exist_ok=True)
    with (root / f"{name}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _run_host_key(api, snapshot, job_id, *, receipt, lock_root):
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
    host_key.ACTION: _run_host_key,
}


def execute_action(api, snapshot, job_id, *, lock_root, receipt, before_submit=None,
                   expected_target=None, prelocked=False):
    """The single source of execution semantics for singles and sequence steps."""
    action = snapshot["spec"]["action"]
    if action in HELPERS:
        return HELPERS[action](api, snapshot, job_id, receipt=receipt, lock_root=lock_root)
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


class OpsJob(job_protocol.JobContainer):
    """One approved action, or a sequence of them with a ledger in its receipt."""

    def begin(self, receipt, snapshot):
        if snapshot["spec"]["action"] == sequence.ACTION:
            receipt["sequence"] = sequence.initial_ledger(snapshot)

    def execute(self, api, snapshot, job_id, *, lock_root, receipt, checkpoint, before_submit):
        if snapshot["spec"]["action"] != sequence.ACTION:
            output = execute_action(api, snapshot, job_id, lock_root=lock_root, receipt=receipt,
                                    before_submit=before_submit)
            return {"state": "succeeded", "exit_code": 0, "output_tail": output}

        def save(ledger):
            receipt["sequence"] = sequence.read_ledger(ledger)
            checkpoint()

        state = execute_sequence(api, snapshot, job_id, lock_root=lock_root, receipt=receipt,
                                 checkpoint=save, sleep=self.sleep)["state"]
        if state == "lost_requires_inspection":
            return {"state": "lost", "exit_code": None, "side_effect_unknown": True, "error": state}
        done = state == "succeeded"
        return {"state": state, "exit_code": 0 if done else 1, "side_effect_unknown": False,
                "error": None if done else state}

    def stopped(self, receipt, reason, *, unknown):
        ledger = receipt.get("sequence")
        if ledger and ledger["state"] not in ("succeeded", "failed", "lost_requires_inspection"):
            receipt["sequence"] = sequence.interrupted(sequence.read_ledger(ledger), reason, unknown=unknown)


def run(request_path: Path, expected_hash: str, *, api_factory=DockerAPI, sleep=time.sleep,
        clock=lambda: datetime.now(timezone.utc)) -> int:
    return OpsJob(api_factory=api_factory, sleep=sleep, clock=clock).run(request_path, expected_hash)


if __name__ == "__main__":
    sys.exit(run(Path(sys.argv[1]), sys.argv[2]))
