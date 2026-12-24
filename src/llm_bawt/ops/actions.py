"""Every kind of operation the ops service can run, one object each (TASK-3994).

The kind is the ``action`` of a catalog row's spec. Its :class:`Action` holds
all the service knows about it: which specs and arguments are valid, what an
approval binds, how that binding is re-checked at dispatch, what the approval
card says, and what it does to containers. Adding a kind means adding one class
here, plus its worker entry in :mod:`.worker` when the worker runs it (the
worker image carries standard-library modules only, so it can't import this).

``ops`` in the hooks is the :class:`~.service.OpsService` calling them. This
module imports no executor and no guard: they import it.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path

from . import (app_config_reconcile, compose_secrets, config_reconcile, container_remove, dev_config_reconcile,
               host_key, import_preflight, release, sequence, tagged_config_reconcile, test_run, wake_on_lan)
from .executor_types import ExecutorError, OpsDispatchError
from .freeze_spec import FREEZE_ACTION, FREEZE_EXECUTOR_KIND, validate_freeze_spec
from .image_deploy import DEPLOY_ACTION, ROLLBACK_ACTION
from .image_spec import validate_image_spec
from .models import EXECUTOR_DOCKER, JOB_SUCCEEDED
from .release_spec import RELEASE_ACTION, RELEASE_EXECUTOR_KIND, validate_release_spec
from .restart_health import HEALTH_KEYS, validate_health
from .runtime_source import valid_runtime_binding, validate_runtime_args, validate_runtime_source
from .validation import canonical_json, display_args
from .worker import DockerAPI, atomic_json


class Action:
    """One kind of operation. The defaults are the cautious answer, and are what
    a kind nobody registered gets, so every guard stays closed for it."""

    kind = ""
    #: The only executor that may run it.
    executor_kind = EXECUTOR_DOCKER
    takes_args = True
    #: Runs only from an approved ops_run request (TASK-1474 C): its card shows
    #: exactly what the snapshot trusts. The Run button, a policy that allows
    #: ops_run outright and internal callers are refused.
    approval_only = False
    #: Could start or recreate a container, so the GPU voice guard checks it.
    starts_container = True
    #: Acts on an existing container, which could be the ops service's own.
    touches_container = True
    #: Its target ends up stopped or removed.
    leaves_stopped = False
    #: The bot that submitted a direct job is woken by its receipt.
    wakes_caller = False
    #: The bot that submitted a job may cancel it.
    cancellable = False
    #: Snapshot keys only this kind (and others naming them) may carry.
    bindings: frozenset[str] = frozenset()

    def __init__(self, kind: str | None = None):
        self.kind = kind or self.kind

    # ── the catalog row ─────────────────────────────────────────────────
    def validate(self, spec: dict) -> dict:
        raise ValueError("unsupported Docker action")

    def validate_catalog(self, spec: dict, schema: dict, defaults: dict, timeout_seconds: int) -> None:
        """What a catalog row of this kind must satisfy beyond its spec."""
        if not self.takes_args and (schema.get("properties") or defaults):
            raise ValueError(f"{self.kind} accepts no caller arguments")

    # ── arguments ───────────────────────────────────────────────────────
    def normalize_args(self, args):
        return args

    def check_args(self, spec: dict, args: dict) -> None:
        if not self.takes_args and args:
            raise ValueError(f"{self.kind} accepts no caller arguments")

    # ── the approval snapshot ───────────────────────────────────────────
    def bind(self, ops, executor, snapshot: dict) -> None:
        """Add to ``snapshot`` what an approver sees and the worker must still
        find. By default only prove that the target exists (TASK-1002: never
        ask a human to approve a container this executor doesn't have)."""
        executor.check_target(snapshot["spec"], snapshot["resolved_args"])

    def check_prepared(self, snapshot: dict) -> None:
        """Last check of a new snapshot, once its quiesce binding is known."""

    def check_binding(self, ops, snapshot: dict) -> None:
        """ValueError unless a stored snapshot's binding is still valid."""

    def approval_text(self, snapshot: dict, prefix: str | None) -> str | None:
        return prefix

    def shown_args(self, snapshot: dict) -> dict:
        """The resolved arguments with every secret masked."""
        return display_args(snapshot["resolved_args"], json.dumps(snapshot["schema"]))

    def step_targets(self, snapshot: dict) -> list[dict] | None:
        """The bound target specs of an operation that runs other operations."""
        return None

    # ── dispatch ────────────────────────────────────────────────────────
    def preflight(self, executor, snapshot: dict) -> None:
        """Cheap refusals, before anything is pulled or started."""

    def fetch_images(self, executor, snapshot: dict) -> None:
        """Have the images its worker needs on the daemon: a worker never pulls.
        No rendering here: a queued job is preflighted on every tick."""

    def pin(self, ops, job, snapshot: dict) -> str | None:
        """What the ops process resolves once, just before the first dispatch."""
        return None

    def pinned_snapshot(self, job, snapshot: dict) -> dict:
        """The snapshot the worker runs: the stored one plus :meth:`pin`."""
        return snapshot

    def on_finished(self, engine, job, snapshot: dict) -> None:
        """Runs once the job is terminal; a failure here is only logged."""

    def stop(self, job, snapshot: dict, *, bot_id: str, reason: str | None) -> None:
        """Ask the worker of a cancellable job to stop at its next check."""
        raise NotImplementedError(self.kind)


class ContainerAction(Action):
    """``restart``, ``start``, ``stop`` and ``pull`` of one container."""

    bindings = frozenset({"runtime_source"})
    _KEYS = frozenset({"action", "container_name", "container_name_from_arg", "compose_project", "compose_service",
                       "compose_service_from_arg", "stop_grace_seconds", "runtime_source", "import_preflight",
                       *HEALTH_KEYS})

    def validate(self, spec):
        if set(spec) - self._KEYS:
            raise ValueError("Docker spec must be an object with supported fields only")
        validate_health(spec)  # TASK-1697: optional post-action health probe
        validate_runtime_source(spec)
        if "import_preflight" in spec:
            if self.kind != "restart":
                raise ValueError("import_preflight applies to restart only")
            import_preflight.validate(spec["import_preflight"])
        for k, v in spec.items():
            if k in HEALTH_KEYS or k in ("runtime_source", "import_preflight"):
                continue
            if k != "stop_grace_seconds" and (not isinstance(v, str) or not v.strip()):
                raise ValueError(f"Docker spec {k} must be a nonempty string")
        names = sum(k in spec for k in ("container_name", "container_name_from_arg"))
        services = sum(k in spec for k in ("compose_service", "compose_service_from_arg"))
        if not ((names == 1 and not services and "compose_project" not in spec) or
                (names == 0 and services == 1 and "compose_project" in spec)):
            raise ValueError("Docker spec requires exactly one name or project+service selector")
        grace = spec.get("stop_grace_seconds", 10)
        if type(grace) is not int or not 0 <= grace <= 3600:
            raise ValueError("stop_grace_seconds must be an integer in 0..3600")
        return spec

    def validate_catalog(self, spec, schema, defaults, timeout_seconds):
        validate_runtime_args(spec, schema)

    def bind(self, ops, executor, snapshot):
        spec, args = snapshot["spec"], snapshot["resolved_args"]
        executor.check_target(spec, args)
        if "runtime_source" not in spec:
            return
        snapshot["runtime_source"] = runtime = executor.runtime_source_approval(spec, args)
        if runtime and "source_commit" in runtime:
            published = ops.check_source_published(
                runtime["source_commit"], contains=True, allow_unpublished=runtime["allow_dirty"])
            runtime["publication"] = "published" if published else "unpublished"

    def check_binding(self, ops, snapshot):
        if not valid_runtime_binding(snapshot):
            raise ValueError("snapshot runtime source binding mismatch")


class StopAction(ContainerAction):
    """Frees GPU memory rather than using it; its own handoff guard is
    :func:`~.gpu_guard.gpu_voice_stop_target`."""

    kind = "stop"
    starts_container = False
    leaves_stopped = True


class PullAction(ContainerAction):
    """Fetches an image and touches no container."""

    kind = "pull"
    starts_container = touches_container = False


class _ReconcileAction(Action):
    """Recreate one container from its Compose service. TASK-1518: the approver
    sees drift names, mounts and closed-enum values; the worker renders and
    compares again under the target lock."""

    bindings = frozenset({"config"})
    module = None  # The kind's own module.

    def bound_config(self, spec, container, image, renderer, *, checker, tag_moved) -> dict:
        """The binding of the running container. ``checker`` builds the sealed
        source checker; ``tag_moved`` says whether a tag names another image."""
        raise NotImplementedError(self.kind)

    def valid_config(self, snapshot) -> bool:
        raise NotImplementedError(self.kind)

    def check_args(self, spec, args):
        if args:
            raise ValueError("config reconciliation accepts no arguments")

    def bind(self, ops, executor, snapshot):
        try:
            self.check_args(snapshot["spec"], snapshot["resolved_args"])
        except ValueError as exc:
            raise OpsDispatchError("args_invalid", str(exc)) from exc
        snapshot["config"] = executor.config_approval(snapshot["spec"])
        if snapshot["config"].get("source_commit") is not None:
            # TASK-1474 app source; TASK-1831 a guarded tagged row's Compose source.
            ops.check_source_published(snapshot["config"]["source_commit"])

    def check_binding(self, ops, snapshot):
        if not self.valid_config(snapshot):
            raise ValueError("snapshot config binding mismatch")

    def approval_text(self, snapshot, prefix):
        return self.module.approval_text(snapshot["spec"], snapshot["config"], prefix)

    def fetch_images(self, executor, snapshot):
        executor.ensure_renderer_image(snapshot["spec"])


class ConfigReconcileAction(_ReconcileAction):
    kind = config_reconcile.ACTION
    module = config_reconcile

    def validate(self, spec):
        return config_reconcile.validate_config_spec(spec)

    def bound_config(self, spec, container, image, renderer, *, checker, tag_moved):
        return config_reconcile.config_binding(spec, container, image, renderer)[0]

    def valid_config(self, snapshot):
        return config_reconcile.valid_config_binding(snapshot)


class TaggedConfigReconcileAction(_ReconcileAction):
    kind = tagged_config_reconcile.ACTION
    module = tagged_config_reconcile

    def validate(self, spec):
        return tagged_config_reconcile.validate_tagged_spec(spec)

    def bound_config(self, spec, container, image, renderer, *, checker, tag_moved):
        return tagged_config_reconcile.tagged_config_binding(
            spec, container, image, renderer, tag_moved=tag_moved,
            source_checker=checker() if tagged_config_reconcile.source_guarded(spec) else None)[0]

    def valid_config(self, snapshot):
        return tagged_config_reconcile.valid_tagged_binding(snapshot)


class DevConfigReconcileAction(_ReconcileAction):
    kind = dev_config_reconcile.ACTION
    module = dev_config_reconcile
    approval_only = True  # TASK-1649: it runs no source check, so never uncarded.

    def validate(self, spec):
        return dev_config_reconcile.validate_dev_spec(spec)

    def bound_config(self, spec, container, image, renderer, *, checker, tag_moved):
        return dev_config_reconcile.dev_config_binding(spec, container, image, renderer, tag_moved=tag_moved)[0]

    def valid_config(self, snapshot):
        return dev_config_reconcile.valid_dev_binding(snapshot)


class AppConfigReconcileAction(_ReconcileAction):
    """Recreates the process serving every chat turn from bind-mounted source.
    With ``image_swap`` (TASK-2299) it recreates a GPU service onto another
    local image, or back onto the one a deploy replaced."""

    kind = app_config_reconcile.ACTION
    module = app_config_reconcile
    approval_only = True
    bindings = frozenset({"config", "newly_trusted", "image_swap"})

    def validate(self, spec):
        return app_config_reconcile.validate_app_spec(spec)

    def bound_config(self, spec, container, image, renderer, *, checker, tag_moved):
        return app_config_reconcile.app_config_binding(spec, container, image, renderer,
                                                       source_checker=checker(), tag_moved=tag_moved)[0]

    def valid_config(self, snapshot):
        return app_config_reconcile.valid_app_binding(snapshot)

    def approval_text(self, snapshot, prefix):
        return app_config_reconcile.snapshot_approval_text(snapshot, prefix)

    def check_args(self, spec, args):
        mode = app_config_reconcile.image_swap_mode(spec)
        if mode is None:
            return super().check_args(spec, args)
        if set(args) != {app_config_reconcile.IMAGE_SWAP_ARGS[mode]}:
            raise ValueError(f"this operation takes exactly {app_config_reconcile.IMAGE_SWAP_ARGS[mode]}")

    def bind(self, ops, executor, snapshot):
        super().bind(ops, executor, snapshot)
        spec = snapshot["spec"]
        if app_config_reconcile.image_swap_mode(spec) is not None:
            snapshot["image_swap"] = self.bind_image_swap(
                ops.store, spec, snapshot["resolved_args"], snapshot["config"], executor)
        snapshot["newly_trusted"] = app_config_reconcile.newly_trusted(
            snapshot["config"]["classification"],
            self._last_classification(ops.store, snapshot["operation"]["slug"]))

    def bind_image_swap(self, store, spec: dict, args: dict, config: dict, executor) -> dict:
        """TASK-2299: the local image a GPU image swap recreates onto. Deploy
        names it by ID and it must carry the service's Compose image name;
        rollback restores the previous image a succeeded deploy recorded, and
        only while the target still runs the image that deploy installed."""
        mode, current = spec["image_swap"], config["image_id"]
        if mode == app_config_reconcile.IMAGE_SWAP_DEPLOY:
            target = args["image_id"]
            if not isinstance(target, str) or not app_config_reconcile.IMAGE_ID_RE.fullmatch(target):
                raise ValueError("image_id must be a full sha256:<64 hex> local image ID")
            attrs = executor.local_image(target)
            repo = config["image_tag"].rsplit(":", 1)[0]
            if not any(tag.rsplit(":", 1)[0] == repo for tag in attrs.get("RepoTags") or []):
                raise ValueError(f"image_not_this_service: the image carries no {repo} tag")
            job_id = None
        else:
            job_id = args["deploy_job_id"]
            if not isinstance(job_id, str) or not app_config_reconcile.JOB_ID_RE.fullmatch(job_id):
                raise ValueError("deploy_job_id must be a 32-hex ops job ID")
            target = self._recorded_previous_image(store, spec, job_id, current)
            executor.local_image(target)
        if target == current:
            raise ValueError("image_unchanged: the target already runs this image; use the config reconcile")
        return {"mode": mode, "target_image_id": target, "from_image_id": current, "deploy_job_id": job_id}

    def _recorded_previous_image(self, store, spec: dict, job_id: str, current: str) -> str:
        job = store.get_job(job_id)
        if job is None or job.state != JOB_SUCCEEDED or not job.invocation_snapshot_json:
            raise ValueError("rollback requires a SUCCEEDED image deploy job")
        deployed = json.loads(job.invocation_snapshot_json).get("spec") or {}
        if (deployed.get("action") != self.kind
                or deployed.get("image_swap") != app_config_reconcile.IMAGE_SWAP_DEPLOY
                or deployed.get("container_name") != spec["container_name"]):
            raise ValueError("job is not an image deploy of this target")
        try:
            record = json.loads(job.output_tail or "")
        except ValueError:
            record = None
        if not isinstance(record, dict) or record.get("phase") != "done":
            raise ValueError("deploy job has no complete deployment record")
        previous = (record.get("previous") or {}).get("image_id")
        installed = (record.get("deployed") or {}).get("image_id")
        if not all(isinstance(v, str) and app_config_reconcile.IMAGE_ID_RE.fullmatch(v)
                   for v in (previous, installed)):
            raise ValueError("deployment record lacks image identities")
        if installed != current:
            raise ValueError("target no longer runs the image that deploy installed; refusing rollback")
        return previous

    @staticmethod
    def _last_classification(store, operation_slug: str):
        """The trust classification the last successful run executed, or
        ``None`` (first run, or a run from before classification existed)."""
        for job in store.list_jobs(operation_slug=operation_slug, state=JOB_SUCCEEDED, limit=1):
            try:
                previous = json.loads(job.invocation_snapshot_json or "null")["config"]["classification"]
            except (ValueError, TypeError, KeyError):
                return None
            return previous if isinstance(previous, dict) else None
        return None


class ImageAction(Action):
    """TASK-997: the approver sees and the worker runs ONE verified release (or
    recorded last-known-good), only while the target still runs the image it
    ran at approval."""

    bindings = frozenset({"release", "rollback"})

    def validate(self, spec):
        return validate_image_spec(spec)

    def bind(self, ops, executor, snapshot):
        try:
            snapshot.update(release.bind_image_invocation(
                spec=snapshot["spec"], args=snapshot["resolved_args"], store=ops.store, releases=ops.releases,
                executor=executor, verifier=ops.release_verifier))
        except (release.ReleaseVerificationError, ExecutorError) as exc:
            raise OpsDispatchError("release_unverified", str(exc)) from exc

    def check_binding(self, ops, snapshot):
        if not release.binding_matches_args(snapshot):
            raise ValueError("snapshot release/rollback binding mismatch")


class DeployImageAction(ImageAction):
    kind = DEPLOY_ACTION

    def bind(self, ops, executor, snapshot):
        super().bind(ops, executor, snapshot)
        # TASK-1518: never ask a human to approve a deploy that would clone a
        # stale configuration; the worker re-checks under the lock.
        executor.config_check(snapshot["spec"], snapshot["release"]["image_ref"])

    def check_binding(self, ops, snapshot):
        super().check_binding(ops, snapshot)
        # TASK-1801: a ci_publish deploy has no release row; its release is
        # bound to the args above, and the worker re-verifies the image.
        if snapshot["spec"].get("binding") == release.BINDING_CI_PUBLISH:
            return
        binding = ops.releases.verified_binding(snapshot["resolved_args"]["release_run_id"])
        for key in ("workflow_run_id", "workflow_run_attempt", "source_sha", "version",
                    "tag", "digest", "image_repository", "trigger_sha"):
            if str(snapshot["release"].get(key)) != str(binding.get(key)):
                raise ValueError(f"snapshot release binding changed: {key}")

    def fetch_images(self, executor, snapshot):
        executor.ensure_renderer_image(snapshot["spec"])
        executor.ensure_release_image(snapshot["release"]["image_ref"])


class RemoveAction(Action):
    """TASK-1439 T2c: the approver sees the one stopped container and the project
    render proving no service claims it; the worker re-checks."""

    kind = container_remove.ACTION
    bindings = frozenset({"remove"})
    starts_container = False
    leaves_stopped = True

    def validate(self, spec):
        return container_remove.validate_remove_spec(spec)

    def validate_catalog(self, spec, schema, defaults, timeout_seconds):
        container_remove.validate_remove_schema(spec, schema)  # The args enum is the removal allowlist.

    def bind(self, ops, executor, snapshot):
        snapshot["remove"] = executor.remove_approval(snapshot["spec"], snapshot["resolved_args"])

    def check_binding(self, ops, snapshot):
        if not container_remove.valid_remove_binding(snapshot):
            raise ValueError("snapshot removal binding mismatch")

    def approval_text(self, snapshot, prefix):
        return container_remove.approval_text(snapshot["remove"], prefix)

    def fetch_images(self, executor, snapshot):
        executor.require_renderer_image(snapshot["spec"])  # A removal never causes a pull.


class WakeOnLanAction(Action):
    kind = wake_on_lan.ACTION
    takes_args = False
    starts_container = touches_container = False

    def validate(self, spec):
        return wake_on_lan.validate_spec(spec)

    def validate_catalog(self, spec, schema, defaults, timeout_seconds):
        super().validate_catalog(spec, schema, defaults, timeout_seconds)
        wake_on_lan.validate_budget(spec, timeout_seconds)

    def preflight(self, executor, snapshot):
        wake_on_lan.validate_budget(snapshot["spec"], snapshot["execution"]["timeout_seconds"])


class ComposeSecretsAction(Action):
    """TASK-2386: writes two volumes and touches no container."""

    kind = compose_secrets.ACTION
    takes_args = False
    starts_container = touches_container = False
    bindings = frozenset({"master_key_check"})

    def validate(self, spec):
        return compose_secrets.validate_spec(spec)

    def bind(self, ops, executor, snapshot):
        super().bind(ops, executor, snapshot)
        if not compose_secrets.needs_master_key_check(snapshot["spec"]):
            return
        # TASK-2890: bind one stored ciphertext; the sealed helper refuses to
        # publish a master key that doesn't open it.
        from ..service.providers.crypto import sample_record
        try:
            snapshot["master_key_check"] = sample_record(ops.store.engine)
        except Exception as exc:  # noqa: BLE001 - can't tell which key opens the store
            raise OpsDispatchError("target_unavailable",
                                   f"could not read a stored record to check the master key: {exc}") from exc

    def check_binding(self, ops, snapshot):
        if not compose_secrets.needs_master_key_check(snapshot["spec"]):
            if "master_key_check" in snapshot:
                raise ValueError("master_key_check binding on another operation")
        elif ("master_key_check" not in snapshot
                or not compose_secrets.valid_master_key_check(snapshot["master_key_check"])):
            raise ValueError("snapshot master key check missing")


class HostKeyAction(Action):
    """TASK-2430: SSH to a user's host with a bot key. The caller names a host
    record by id; host, user and key are resolved and pinned at approval, and
    checked again at dispatch and by the worker."""

    kind = host_key.ACTION
    starts_container = touches_container = False
    bindings = frozenset({"host_key"})

    def validate(self, spec):
        return host_key.validate_spec(spec)

    def validate_catalog(self, spec, schema, defaults, timeout_seconds):
        props = schema.get("properties") or {}
        if (set(props) != {"host_id"} or props["host_id"].get("type") != "integer"
                or schema.get("required") != ["host_id"] or defaults):
            raise ValueError("host_key takes exactly one required integer host_id and no defaults")
        host_key.validate_budget(timeout_seconds)

    def check_args(self, spec, args):
        if set(args) != {"host_id"}:
            raise ValueError("host_key takes exactly host_id")

    def bind(self, ops, executor, snapshot):
        from . import host_access

        spec, args = snapshot["spec"], snapshot["resolved_args"]
        super().bind(ops, executor, snapshot)
        snapshot["host_key"] = host_access.pin(ops.store.engine, args.get("host_id"),
                                               executor.host_key_fingerprint(spec), spec["op"])

    def check_binding(self, ops, snapshot):
        from . import host_access

        host_access.check_pin(ops.store.engine, snapshot.get("host_key"))

    def approval_text(self, snapshot, prefix):
        return host_key.approval_text(snapshot["spec"], snapshot["host_key"], prefix)

    def preflight(self, executor, snapshot):
        host_key.validate_budget(snapshot["execution"]["timeout_seconds"])
        host_key.validate_target(snapshot.get("host_key"))

    def on_finished(self, engine, job, snapshot):
        from .host_access import settle

        settle(engine, job, snapshot)  # The host record shows the result; it can be verified again.


class TestRunAction(Action):
    """TASK-2699: creates and removes only its own disposable containers. The
    requester submits it and ends its turn, so the receipt is what wakes it."""

    __test__ = False  # Not a pytest class.
    kind = test_run.ACTION
    starts_container = touches_container = False
    wakes_caller = True
    cancellable = True

    def validate(self, spec):
        return test_run.validate_spec(spec)

    def normalize_args(self, args):
        return test_run.normalize_test_args(args)

    def check_args(self, spec, args):
        test_run.validate_args(spec, args)

    def pin(self, ops, job, snapshot):
        """The toolchain image's immutable ID on the Docker host, and a PASSED
        run to reuse: same operation, catalog version, arguments and image (a
        keyed query, not a history scan). Only succeeded jobs count."""
        image_id = test_run.toolchain_image_id(self.docker_api(), snapshot["spec"]["toolchain_image"])
        reuse = None
        # A prefix can become ambiguous between requests. Only the export
        # container sees the Git object store, so prefixes always run fresh.
        if image_id is not None and len(snapshot["resolved_args"]["commit"]) == 40:
            prior = ops.store.find_succeeded_job(
                operation_slug=job.operation_slug, args_json=canonical_json(snapshot["resolved_args"]),
                operation_version=snapshot["operation"].get("version"), image_id=image_id)
            if prior is not None:
                reuse = {"job_id": prior.id, "finished_at": str(prior.finished_at),
                         "summary": (prior.output_tail or "")[-4096:]}
        return canonical_json({"image_id": image_id, "reuse": reuse})

    @staticmethod
    def docker_api():
        return DockerAPI(10)

    def pinned_snapshot(self, job, snapshot):
        pin = json.loads(job.test_run_pin_json) if job.test_run_pin_json else {}
        extra = {key: pin[name] for key, name in ((test_run.IMAGE_ID_KEY, "image_id"), (test_run.REUSE_KEY, "reuse"))
                 if pin.get(name)}
        return {**snapshot, **extra}

    def stop(self, job, snapshot, *, bot_id, reason):
        # Claimed or running: the worker owns its containers and ledger units.
        directory = Path(snapshot["execution"]["receipt_root"]) / job.id
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        atomic_json(directory / test_run.CANCEL_MARKER, {"by": bot_id, "reason": reason,
                                                         "at": datetime.now(timezone.utc).isoformat()})


class SequenceAction(Action):
    """An ordered list of other operations under one approval."""

    kind = sequence.ACTION
    approval_only = True
    bindings = frozenset({"sequence"})

    def validate(self, spec):
        return sequence.validate_spec(spec)

    def bind(self, ops, executor, snapshot):
        from .sequence_approval import bind

        try:
            snapshot["sequence"] = bind(ops, snapshot)
        except (ValueError, ExecutorError) as exc:
            raise OpsDispatchError("sequence_invalid", str(exc)) from exc

    def check_prepared(self, snapshot):
        try:
            sequence.validate_binding(snapshot)
            sequence.read_ledger(sequence.initial_ledger(snapshot))
        except ValueError as exc:
            raise OpsDispatchError("sequence_invalid", str(exc)) from exc

    def check_binding(self, ops, snapshot):
        sequence.validate_binding(snapshot)
        for item in snapshot["sequence"]["steps"]:
            child = item["snapshot"]
            ops.verify_snapshot(child, child["operation"]["slug"], child["input_args"])
            if item["display_args"] != for_snapshot(child).shown_args(child):
                raise ValueError("sequence display arguments do not match redacted child arguments")

    def approval_text(self, snapshot, prefix):
        from .sequence_approval import approval_text

        return approval_text(snapshot, prefix)

    def shown_args(self, snapshot):
        return {"steps": [{"operation": item["snapshot"]["operation"]["slug"], "args": item["display_args"]}
                          for item in snapshot["sequence"]["steps"]]}

    def step_targets(self, snapshot):
        # Resolve selector args once in this projection; never discard the step's
        # real args when the shared guard walks the targets.
        targets = []
        for item in snapshot["sequence"]["steps"]:
            spec = {k: v for k, v in item["snapshot"]["spec"].items()
                    if k not in ("container_name_from_arg", "compose_service_from_arg")}
            targets.append({**spec, "container_name": item["target"]["name"]})
        return targets

    def preflight(self, executor, snapshot):
        sequence.validate_binding(snapshot)
        for child in sequence.snapshots(snapshot):
            executor.preflight(child)


class ReleaseAction(Action):
    """TASK-1030: starts a build workflow; its image deploy is a separate
    ``deploy_image`` job, checked on its own."""

    kind = RELEASE_ACTION
    executor_kind = RELEASE_EXECUTOR_KIND
    starts_container = touches_container = False
    bindings = frozenset({"release_source"})

    def validate(self, spec):
        return validate_release_spec(spec)

    def bind(self, ops, executor, snapshot):
        super().bind(ops, executor, snapshot)
        snapshot["release_source"] = executor.approval_source(snapshot["spec"], snapshot["resolved_args"])

    def check_binding(self, ops, snapshot):
        source = snapshot.get("release_source") or {}
        legacy = set(source) == {"expected_sha"}
        end_to_end = set(source) == {"expected_sha", "deploy_authorization", "expected_current_image_id",
                                     "deploy_operation_id", "deploy_operation_version", "deploy_operation_script_hash"}
        if not (legacy or end_to_end) or not _matches(r"[0-9a-f]{40}", source["expected_sha"]):
            raise ValueError("snapshot approved release source is invalid")
        if end_to_end and (source["deploy_authorization"] != "after_verified_build"
                           or not _matches(r"sha256:[0-9a-f]{64}", source["expected_current_image_id"])
                           or not _matches(r"(?s).+", source["deploy_operation_id"])
                           or not isinstance(source["deploy_operation_version"], int)
                           or source["deploy_operation_version"] < 1
                           or not _matches(r"[0-9a-f]{64}", source["deploy_operation_script_hash"])):
            raise ValueError("snapshot production baseline is invalid")

    def approval_text(self, snapshot, prefix):
        source, spec = snapshot["release_source"], snapshot["spec"]
        if source.get("deploy_authorization") != "after_verified_build":
            return (f"{prefix}\nBawtHub {spec['github_repository']}@{source['expected_sha']}\n"
                    "Production deployment requires a separate approval.")
        return (f"{prefix}\n"
                f"Source: {spec['github_repository']}@{source['expected_sha']}\n"
                f"Target: {spec['deploy_operation']} (currently {source.get('expected_current_image_id', 'unknown')})\n"
                "Deploys only if the build, release identity and production baseline verify. "
                "Unknown or changed outcomes stop for inspection; rollback remains separate.")


class FreezeAction(Action):
    """TASK-1489: writes an admission gate row and touches no container."""

    kind = FREEZE_ACTION
    executor_kind = FREEZE_EXECUTOR_KIND
    starts_container = touches_container = False

    def validate(self, spec):
        return validate_freeze_spec(spec)


def _matches(pattern: str, value: object) -> bool:
    return isinstance(value, str) and re.fullmatch(pattern, value) is not None


ACTIONS: dict[str, Action] = {action.kind: action for action in (
    ContainerAction("restart"), ContainerAction("start"), StopAction(), PullAction(),
    ConfigReconcileAction(), AppConfigReconcileAction(), TaggedConfigReconcileAction(), DevConfigReconcileAction(),
    DeployImageAction(), ImageAction(ROLLBACK_ACTION), RemoveAction(), WakeOnLanAction(), ComposeSecretsAction(),
    HostKeyAction(), TestRunAction(), SequenceAction(), ReleaseAction(), FreezeAction(),
)}
_UNKNOWN = Action()
_BINDING_KEYS = sorted(frozenset().union(*(action.bindings for action in ACTIONS.values())))


def find(kind: object) -> Action:
    """The kind's Action; for an unregistered kind, one that permits nothing."""
    return ACTIONS.get(kind, _UNKNOWN) if isinstance(kind, str) else _UNKNOWN


def for_snapshot(snapshot: dict) -> Action:
    return find((snapshot.get("spec") or {}).get("action"))


def for_operation(operation) -> Action:
    """The Action of a catalog row, which may be missing or unreadable."""
    try:
        spec = json.loads(operation.command_script) if operation is not None else None
    except (TypeError, ValueError):
        return _UNKNOWN
    return find(spec.get("action") if isinstance(spec, dict) else None)


def validate_spec(command_script: str) -> dict:
    """The parsed spec of a catalog row, or ValueError."""
    try:
        spec = json.loads(command_script)
    except (ValueError, TypeError) as exc:
        raise ValueError("command_script must be a Docker JSON spec") from exc
    if not isinstance(spec, dict):
        raise ValueError("Docker spec must be an object with supported fields only")
    return find(spec.get("action")).validate(spec)


def check_binding(ops, snapshot: dict) -> None:
    """ValueError unless a stored snapshot carries exactly its own kind's binding."""
    action = for_snapshot(snapshot)
    for key in _BINDING_KEYS:
        if key in snapshot and key not in action.bindings:
            raise ValueError(f"{key} binding on another operation")
    action.check_binding(ops, snapshot)


__all__ = ["ACTIONS", "Action", "check_binding", "find", "for_operation", "for_snapshot",
           "validate_spec"]
