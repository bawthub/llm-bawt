"""Catalog validation, immutable approval snapshots and durable job orchestration."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from .app_config_reconcile import (ACTION as APP_CONFIG_ACTION, IMAGE_ID_RE, IMAGE_SWAP_ARGS, IMAGE_SWAP_DEPLOY,
                                   JOB_ID_RE, image_swap_mode, newly_trusted, valid_app_binding)
from .config_reconcile import ACTION as CONFIG_ACTION, valid_config_binding
from .dev_config_reconcile import ACTION as DEV_CONFIG_ACTION, valid_dev_binding
from .tagged_config_reconcile import ACTION as TAGGED_CONFIG_ACTION, valid_tagged_binding
from .plan_reconcile import ACTION as PLAN_ACTION, valid_plan_snapshot
from .restart_announce import is_restart, redis_announcer
from .container_remove import ACTION as REMOVE_ACTION, valid_remove_binding  # TASK-1439 T2c
from .runtime_source import valid_runtime_binding
from . import compose_secrets, host_key, sequence
from .executor import (ConfigCheckError, DockerExecutor, Executor, ExecutorError, QuiesceFenceUnsupported,
                       ReleaseImagePulling,
                       validate_spec)
from .execution_mode import snapshot_execution_mode
from .operation_revision import OperationChanged, changed_reason
from .gpu_guard import (GPU_VOICE_SERVICES, STOP_ACTION, GpuGuardUnverifiable, gpu_voice_stop_target,
                        gpu_voice_target, handoff_only_service)
from .gpu_reconcile import is_gpu_reconcile, nested_gpu_reconcile
from .house_guard import (HouseOccupancyUnverifiable, hold_id, house_targets, occupancy_reader, override_requested,
                          recreate_houses, release_houses, reservations, reserve_houses)
from .self_target import SelfTargetError
from .image_deploy import DEPLOY_ACTION, IMAGE_ACTIONS
from .release_spec import is_release_spec
from .release_store import ReleaseStore
from .release import (BINDING_CI_PUBLISH, GitHubReleaseVerifier, ReleaseVerificationError, ReleaseVerifier,
                      bind_image_invocation, binding_matches_args)
from .models import (JOB_ACCEPTED, JOB_DISPATCHING, JOB_FAILED, JOB_LOST, JOB_QUEUED,
                     JOB_QUIESCING, JOB_RUNNING, JOB_SUCCEEDED, JOB_TERMINAL_STATES, OpsOperation)
from .quiesce import cancel_quiesce_job
from .quiesce_settings import quiesce_binding
from .quiesce_status import attach_members
from .store import IdempotencyConflict, OpsStore
from .test_run import ACTION as TEST_RUN_ACTION, REUSE_KEY as TEST_RUN_REUSE_KEY, normalize_test_args
from ..utils.error_text import is_bad_input
from .validation import ArgValidationError, canonical_json, validate_args

logger = logging.getLogger(__name__)

# TASK-1474 C: the app reconcile recreates the process serving every chat turn
# from bind-mounted source, so it runs only from an approved ops_run request:
# the card shows exactly what the snapshot trusts. A policy that allows
# ops_run outright, the operator Run button and other internal callers are
# refused.
APPROVAL_REQUIRED = ("this operation runs only through an approval card: ask an agent to run it with ops_run "
                     "and approve the card. The Run button and direct dispatch cannot start it")
# TASK-1476: a service plan recreates the app too, so the same rule holds.
# TASK-1649: the dev kind runs no source check, so it never runs uncarded.
APPROVAL_ONLY_ACTIONS = frozenset({APP_CONFIG_ACTION, PLAN_ACTION, DEV_CONFIG_ACTION, sequence.ACTION})



def _spec_action(operation) -> str | None:
    try:
        spec = json.loads(operation.command_script) if operation is not None else None
    except (TypeError, ValueError):
        return None
    return spec.get("action") if isinstance(spec, dict) else None


def _handoff_only(operation) -> bool:
    try:
        spec = json.loads(operation.command_script)
        defaults = json.loads(operation.args_defaults_json or "{}")
    except (TypeError, ValueError):
        return False
    if not isinstance(spec, dict) or not isinstance(defaults, dict):
        return False
    return handoff_only_service(spec, defaults) is not None


def _valid_config_snapshot(snapshot: dict) -> bool:
    """The config binding of a detached snapshot, by the kind that executes it."""
    action = snapshot["spec"].get("action")
    if action == PLAN_ACTION:
        return "config" not in snapshot and valid_plan_snapshot(snapshot)
    if "plan" in snapshot:  # only a plan executes a plan block
        return False
    if action == APP_CONFIG_ACTION:
        return valid_app_binding(snapshot)
    if action == TAGGED_CONFIG_ACTION:
        return valid_tagged_binding(snapshot)
    if action == DEV_CONFIG_ACTION:
        return valid_dev_binding(snapshot)
    return valid_config_binding(snapshot)


class OpsDispatchError(RuntimeError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


PREFLIGHT_DEADLINE_ENV = "LLM_BAWT_OPS_PREFLIGHT_DEADLINE_SECONDS"
DEFAULT_PREFLIGHT_DEADLINE_SECONDS = 300


def preflight_deadline_seconds() -> int:
    """How long a queued job may keep failing preflight before it fails
    (TASK-1169 S1e). A missing, non-integer or non-positive value is the default."""
    try:
        value = int(os.environ.get(PREFLIGHT_DEADLINE_ENV, ""))
    except ValueError:
        return DEFAULT_PREFLIGHT_DEADLINE_SECONDS
    return value if value > 0 else DEFAULT_PREFLIGHT_DEADLINE_SECONDS


def display_args(args, schema_json):
    """``args`` with every ``x-sensitive`` value (per ``schema_json``) masked."""
    def redact(value, schema):
        if schema.get("x-sensitive"):
            return "***"
        if isinstance(value, dict):
            return {k: redact(v, schema.get("properties", {}).get(k, {})) for k, v in value.items()}
        if isinstance(value, list):
            # prefixItems carries per-position schemas (sequence steps' child schemas).
            prefix = schema.get("prefixItems", [])
            return [redact(v, prefix[i] if i < len(prefix) else schema.get("items", {}))
                    for i, v in enumerate(value)]
        return value
    return redact(args, json.loads(schema_json))


def _timestamp(raw):
    return datetime.fromisoformat(raw.replace("Z", "+00:00")) if raw else None


def _plan_target_specs(snapshot) -> list[dict] | None:
    """A bound service plan's target specs, for the GPU voice guard (TASK-1476)."""
    if snapshot.get("spec", {}).get("action") == sequence.ACTION:
        # Resolve selector args once in this projection; never discard the step's
        # real args when the shared guard walks the targets.
        targets = []
        for item in snapshot["sequence"]["steps"]:
            child = item["snapshot"]
            spec = dict(child["spec"])
            spec.pop("container_name_from_arg", None)
            spec.pop("compose_service_from_arg", None)
            spec["container_name"] = item["target"]["name"]
            targets.append(spec)
        return targets
    plan = snapshot.get("plan")
    if not isinstance(plan, dict):
        return None
    return [target["spec"] for target in plan.get("targets", [])]


class _NoTargetReads:
    """Stands in for an executor where no Docker read may happen: the GPU guard
    then resolves a target only from the spec itself (TASK-1169 S3b)."""

    @staticmethod
    def target_compose_identity(spec, args):
        raise ExecutorError("no Docker read is available here")


class OpsService:
    def __init__(self, store: OpsStore, *, executor: Executor | None = None,
                 release_verifier: ReleaseVerifier | None = None,
                 release_store: ReleaseStore | None = None, quiesce_driver=None,
                 admission_only: bool = False, preparer=None, house_occupancy=None,
                 restart_announcer=None):
        """``admission_only`` (the app, TASK-1169 S3): this service admits and
        reads jobs and never reaches an executor. ``preparer.prepare(slug,
        args)`` builds snapshots in the ops process, and the ops reconciler
        dispatches and reconciles every job this service creates."""
        self.store = store
        self.approval_store = None
        self._reconcile_failing: dict[str, float] = {}  # job id -> monotonic time of its first failed read
        # Only the reconciler process drives quiesce jobs (TASK-1233); every
        # other OpsService just reports them.
        self.quiesce_driver = quiesce_driver
        self.releases = release_store or ReleaseStore(None, engine=store.engine)
        self._release_verifier = release_verifier or GitHubReleaseVerifier()
        self.admission_only = admission_only
        # TASK-2100: ``house -> occupancy reasons``; tests inject one.
        self._house_occupancy = house_occupancy
        # TASK-3250: ``() -> published``, awaited before restart work dispatches.
        self._restart_announcer = restart_announcer
        if admission_only:
            if executor is not None or preparer is None:
                raise ValueError("an admission-only OpsService takes a preparer and no executor")
            self.preparer = preparer
            self._executors = {}
            return
        self.preparer = None
        default = executor or DockerExecutor()
        self._executors = {default.kind(): default}

    def register_executor(self, executor):
        if self.admission_only:
            raise ValueError("an admission-only OpsService runs no executor")
        self._executors[executor.kind()] = executor

    def executors(self):
        """Registered executors by kind (read-only copy, for health reporting)."""
        return dict(self._executors)

    def bot_public_key(self) -> dict:
        """TASK-2430: the bot public key host_key jobs install, read through
        the catalog's host_key spec; from the ops service when admission-only."""
        if self.admission_only:
            return self.preparer.bot_public_key()
        for op in self.store.list_operations(include_disabled=True):
            try:
                spec = json.loads(op.command_script or "{}")
            except ValueError:
                continue
            if isinstance(spec, dict) and spec.get("action") == host_key.ACTION:
                executor = self._resolve_executor(op.executor_kind)
                try:
                    line = executor.host_key_public_key(spec)
                except ExecutorError as exc:
                    raise OpsDispatchError("bot_key_unavailable", str(exc)) from exc
                return {"public_key": line, "fingerprint": host_key.fingerprint(line.split()[1])}
        raise OpsDispatchError("bot_key_unavailable", "no host access operation is in the catalog")

    def executor_readiness(self) -> dict[str, str | None]:
        """Each executor kind's readiness reason (``None`` when ready), from
        the process that runs them: the ops service's for an admission-only
        one. Raises OpsDispatchError when that process can't be asked."""
        if self.admission_only:
            return self.preparer.executor_readiness()
        readiness = {}
        for kind, executor in sorted(self._executors.items()):
            try:
                readiness[kind] = executor.readiness()
            except Exception as exc:  # noqa: BLE001 - reported, never raised
                readiness[kind] = f"{type(exc).__name__}: {exc}"
        return readiness

    def _resolve_executor(self, kind):
        if self.admission_only:
            raise OpsDispatchError("ops_admission_only",
                                   "this process admits ops jobs; the ops service prepares and runs them")
        executor = self._executors.get(kind)
        if executor is None:
            raise OpsDispatchError("executor_kind_unknown", f"no executor registered for {kind!r}")
        return executor

    @staticmethod
    def _require_quiesce_fence(executor, execution):
        """A quiesce job runs only on a worker that proves it enforces the start
        fence (TASK-1233); an older worker would start after its hold lapsed."""
        try:
            executor.check_quiesce_fence(execution)
        except ExecutorError as exc:
            raise OpsDispatchError("quiesce_unavailable", str(exc)) from exc

    def list_operations_for_agent(self, *, include_disabled=False):
        # TASK-1707: never offer what only a GPU handoff can run.
        return [row.to_agent_summary() for row in self.store.list_operations(include_disabled=include_disabled)
                if not _handoff_only(row)]

    def list_operation_summaries(self, *, include_disabled=False):
        """Every operation's summary, handoff-only ones included, for operator
        checks such as the GPU handoff preflight."""
        return [row.to_agent_summary() for row in self.store.list_operations(include_disabled=include_disabled)]

    def get_operation(self, slug):
        return self.store.get_operation_by_slug(slug)

    def _check_source_published(self, commit: dict, *, contains=False, allow_unpublished=False) -> bool:
        """TASK-1474: the app's checkout is clean at HEAD (the executor's sealed
        check); that HEAD must also be the published branch head, so a
        reconcile never runs code that exists only on this host."""
        try:
            if contains:
                published = self._release_verifier.branch_contains(
                    commit["repository"], commit["branch"], commit["head"])
                matches = published
            else:
                published = self._release_verifier.branch_head(commit["repository"], commit["branch"])
                matches = published == commit["head"]
        except ReleaseVerificationError as exc:
            raise OpsDispatchError("source_unverifiable", f"source_unverifiable: {exc}") from exc
        if not matches and not allow_unpublished:
            raise OpsDispatchError("source_not_published", (
                f"source_not_published: commit {commit['head'][:12]} is not "
                f"{'on' if contains else 'the tip of'} {commit['repository']} {commit['branch']}; "
                "publish that commit first"))
        return bool(matches)

    def _bind_image_swap(self, spec: dict, args: dict, config: dict, executor) -> dict:
        """TASK-2299: the local image a GPU image swap recreates onto. Deploy
        names it by ID and it must carry the service's Compose image name;
        rollback restores the previous image a succeeded deploy recorded, and
        only while the target still runs the image that deploy installed."""
        mode, current = spec["image_swap"], config["image_id"]
        if mode == IMAGE_SWAP_DEPLOY:
            target = args["image_id"]
            if not isinstance(target, str) or not IMAGE_ID_RE.fullmatch(target):
                raise ValueError("image_id must be a full sha256:<64 hex> local image ID")
            attrs = executor.local_image(target)
            repo = config["image_tag"].rsplit(":", 1)[0]
            if not any(tag.rsplit(":", 1)[0] == repo for tag in attrs.get("RepoTags") or []):
                raise ValueError(f"image_not_this_service: the image carries no {repo} tag")
            job_id = None
        else:
            job_id = args["deploy_job_id"]
            if not isinstance(job_id, str) or not JOB_ID_RE.fullmatch(job_id):
                raise ValueError("deploy_job_id must be a 32-hex ops job ID")
            target = self._recorded_previous_image(spec, job_id, current)
            executor.local_image(target)
        if target == current:
            raise ValueError("image_unchanged: the target already runs this image; use the config reconcile")
        return {"mode": mode, "target_image_id": target, "from_image_id": current, "deploy_job_id": job_id}

    def _recorded_previous_image(self, spec: dict, job_id: str, current: str) -> str:
        job = self.store.get_job(job_id)
        if job is None or job.state != JOB_SUCCEEDED or not job.invocation_snapshot_json:
            raise ValueError("rollback requires a SUCCEEDED image deploy job")
        snapshot = json.loads(job.invocation_snapshot_json)
        deployed = snapshot.get("spec") or {}
        if (deployed.get("action") != APP_CONFIG_ACTION or deployed.get("image_swap") != IMAGE_SWAP_DEPLOY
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
        if not all(isinstance(v, str) and IMAGE_ID_RE.fullmatch(v) for v in (previous, installed)):
            raise ValueError("deployment record lacks image identities")
        if installed != current:
            raise ValueError("target no longer runs the image that deploy installed; refusing rollback")
        return previous

    def _last_classification(self, operation_slug: str):
        """The trust classification the last successful run executed, or
        ``None`` (first run, or a run from before classification existed)."""
        for job in self.store.list_jobs(operation_slug=operation_slug, state=JOB_SUCCEEDED, limit=1):
            try:
                previous = json.loads(job.invocation_snapshot_json or "null")["config"]["classification"]
            except (ValueError, TypeError, KeyError):
                return None
            return previous if isinstance(previous, dict) else None
        return None

    def request_invocation(self, envelope: dict) -> dict:
        """The ops process creates cards; admission-only callers never fall back."""
        if self.admission_only:
            return self.preparer.request_invocation(envelope)
        from ..approval_policies import ApprovalDuplicatePending, ApprovalPersistError
        from .approval_request import request_invocation
        from .invocation_attestation import AttestationError

        if self.approval_store is None:
            raise OpsDispatchError("approval_unavailable", "ops approval persistence is unavailable")
        try:
            return request_invocation(self, self.approval_store, envelope)
        except AttestationError as exc:
            raise OpsDispatchError("approval_context_invalid", str(exc)) from exc
        except ApprovalDuplicatePending as exc:
            return {"status": "approval_pending", "approval_request_id": exc.existing_request_id,
                    "tool": "ops_run", "is_error": True,
                    "message": "An identical request awaits approval; wait for its result, do not resend."}
        except ApprovalPersistError as exc:
            raise OpsDispatchError("approval_persist_failed",
                                   "Could not persist the ops approval; do not retry automatically") from exc

    def prepare_invocation(self, operation_slug: str, args: dict | None) -> dict:
        """Trusted approval integration: persist this JSON BEFORE asking approval.

        Detached JSON snapshot; callers must never accept it from tool arguments.
        dispatch_job verifies the snapshot, original input and current catalog
        revision. Catalog edits require a fresh approval, never substituted settings.
        Current enabled/deleted state remains an emergency execution interlock.
        An admission-only service asks the ops service to build it (TASK-1169 S3a).
        """
        if self.admission_only:
            return self.preparer.prepare(operation_slug, args)
        op = self.store.get_operation_by_slug(operation_slug)
        if op is None:
            raise OpsDispatchError("operation_not_found", f"unknown operation slug: {operation_slug!r}")
        if not op.enabled or op.soft_deleted_at is not None:
            raise OpsDispatchError("operation_disabled", f"operation {operation_slug!r} is disabled")
        try:
            spec = validate_spec(op.command_script)
            inputs = {} if args is None else args
            if spec.get("action") == TEST_RUN_ACTION:
                inputs = normalize_test_args(inputs)
            merged = validate_args(inputs, op.args_schema_json, op.args_defaults_json)
            for field in ("container_name_from_arg", "compose_service_from_arg"):
                if field in spec and not merged.get(spec[field]):
                    raise ValueError(f"{field} references an absent/empty argument")
        except (ValueError, ArgValidationError) as exc:
            raise OpsDispatchError("args_invalid", str(exc)) from exc
        executor = self._resolve_executor(op.executor_kind)
        execution = {key: getattr(op, key) for key in ("executor_kind", "target_host", "run_as_user",
            "working_directory", "timeout_seconds", "start_delay_seconds", "max_output_bytes", "max_concurrent")}
        try:
            # TASK-1169 S4: the row's mode, pinned with the approval like the
            # rest, together with whatever that runtime needs pinned.
            execution.update(executor.execution_settings(spec, op.execution_mode))
        except ExecutorError as exc:
            raise OpsDispatchError("target_unavailable", str(exc)) from exc
        execution["execution_mode"] = op.execution_mode
        snapshot = {"snapshot_version": 1, "operation": op.to_api(), "spec": spec,
                    "schema": json.loads(op.args_schema_json), "defaults": json.loads(op.args_defaults_json),
                    "input_args": {} if args is None else args, "resolved_args": merged, "execution": execution}
        if spec["action"] == sequence.ACTION:
            from .sequence_approval import bind

            try:
                executor.check_spec_capabilities(spec)
                snapshot["sequence"] = bind(self, snapshot, display_args)
            except (ValueError, ExecutorError) as exc:
                raise OpsDispatchError("sequence_invalid", str(exc)) from exc
        elif spec["action"] in (CONFIG_ACTION, APP_CONFIG_ACTION, TAGGED_CONFIG_ACTION, DEV_CONFIG_ACTION):
            # TASK-1518: the approver sees drift NAMES, mounts and closed-enum
            # values; the worker re-renders and compares under the target lock.
            # TASK-1474: the same for the Compose-built app; TASK-1476: and for
            # a tagged public image; TASK-1649: and for a Compose-built dev service.
            swap_mode = image_swap_mode(spec) if spec["action"] == APP_CONFIG_ACTION else None
            if swap_mode is None and merged:
                raise OpsDispatchError("args_invalid", "config reconciliation accepts no arguments")
            if swap_mode is not None and set(merged) != {IMAGE_SWAP_ARGS[swap_mode]}:
                raise OpsDispatchError("args_invalid", f"this operation takes exactly {IMAGE_SWAP_ARGS[swap_mode]}")
            try:
                snapshot["config"] = executor.config_approval(spec)
                if swap_mode is not None:
                    snapshot["image_swap"] = self._bind_image_swap(spec, merged, snapshot["config"], executor)
            except ConfigCheckError as exc:
                raise OpsDispatchError(exc.code, str(exc)) from exc
            except (ValueError, ExecutorError) as exc:
                raise OpsDispatchError("target_unavailable", str(exc)) from exc
            if snapshot["config"].get("source_commit") is not None:
                # TASK-1474 app source; TASK-1831 a guarded tagged row's Compose source.
                self._check_source_published(snapshot["config"]["source_commit"])
            if spec["action"] == APP_CONFIG_ACTION:
                snapshot["newly_trusted"] = newly_trusted(snapshot["config"]["classification"],
                                                          self._last_classification(operation_slug))
        elif spec["action"] == PLAN_ACTION:
            # TASK-1476: every target bound as for its own approval, plus the
            # credential classes from the running app's records and env names.
            from .plan_approval import PlanError, bind_plan  # env_import: app-only, kept off the import path
            try:
                snapshot["plan"] = bind_plan(spec, merged.get("accept_loss"), executor=executor,
                                             get_operation=self.store.get_operation_by_slug,
                                             executor_kind=op.executor_kind,
                                             check_source=self._check_source_published,
                                             last_classification=self._last_classification)
            except PlanError as exc:
                raise OpsDispatchError(exc.code, str(exc)) from exc
            if not valid_plan_snapshot(snapshot):
                raise OpsDispatchError("plan_invalid", (
                    "the service plan does not validate: targets must share one Compose project, distinct "
                    "containers, depend only on earlier targets, and the records target must be the app"))
        elif spec["action"] == compose_secrets.ACTION and compose_secrets.needs_master_key_check(spec):
            # TASK-2890: bind one stored ciphertext; the sealed helper refuses
            # to publish a master key that doesn't open it.
            from ..service.providers.crypto import sample_record
            try:
                snapshot["master_key_check"] = sample_record(self.store.engine)
            except Exception as exc:  # noqa: BLE001 - can't tell which key opens the store
                raise OpsDispatchError("target_unavailable",
                                       f"could not read a stored record to check the master key: {exc}") from exc
        elif spec["action"] == host_key.ACTION:
            # TASK-2430: pin the host record and the bot key fingerprint now;
            # dispatch re-resolves the record and the worker rechecks the key.
            from . import host_access
            try:
                executor.check_target(spec, merged)
                snapshot["host_key"] = host_access.pin(self.store.engine, merged.get("host_id"),
                                                       executor.host_key_fingerprint(spec), spec["op"])
            except (ValueError, ExecutorError) as exc:
                raise OpsDispatchError("target_unavailable", str(exc)) from exc
        elif spec["action"] == REMOVE_ACTION:
            # TASK-1439 T2c: the approver sees the one stopped container and the
            # project render proving no service claims it; the worker re-checks.
            try:
                snapshot["remove"] = executor.remove_approval(spec, merged)
            except ConfigCheckError as exc:
                raise OpsDispatchError(exc.code, str(exc)) from exc
            except (ValueError, ExecutorError) as exc:
                raise OpsDispatchError("target_unavailable", str(exc)) from exc
        elif spec["action"] in IMAGE_ACTIONS:
            # TASK-997: the approver sees and the worker executes ONE verified
            # release (or recorded last-known-good) plus an image CAS.
            try:
                # TASK-1801: never put a probe/hardened spec before an approver
                # when the worker could not run it.
                executor.check_spec_capabilities(spec)
                snapshot.update(bind_image_invocation(spec=spec, args=merged, store=self.store,
                                                      releases=self.releases, executor=executor,
                                                      verifier=self._release_verifier))
            except (ReleaseVerificationError, ExecutorError) as exc:
                raise OpsDispatchError("release_unverified", str(exc)) from exc
            if spec["action"] == DEPLOY_ACTION:
                # TASK-1518: never ask a human to approve a deploy that would
                # clone a stale configuration; the worker re-checks under lock.
                try:
                    executor.config_check(spec, snapshot["release"]["image_ref"])
                except ConfigCheckError as exc:
                    raise OpsDispatchError(exc.code, str(exc)) from exc
                except ExecutorError as exc:
                    raise OpsDispatchError("target_unavailable", str(exc)) from exc
        else:
            # TASK-1002: never ask a human to approve a container this
            # executor's Docker daemon does not have.
            try:
                executor.check_target(spec, merged)
                if "runtime_source" in spec:
                    snapshot["runtime_source"] = executor.runtime_source_approval(spec, merged)
                    runtime = snapshot["runtime_source"]
                    if runtime and "source_commit" in runtime:
                        published = self._check_source_published(
                            runtime["source_commit"], contains=True, allow_unpublished=runtime["allow_dirty"])
                        runtime["publication"] = "published" if published else "unpublished"
                if is_release_spec(spec):
                    snapshot["release_source"] = executor.approval_source(spec, merged)
            except ConfigCheckError as exc:  # TASK-1518: the release's deploy would refuse
                raise OpsDispatchError(exc.code, str(exc)) from exc
            except ExecutorError as exc:
                raise OpsDispatchError("target_unavailable", str(exc)) from exc
        try:
            binding = quiesce_binding(snapshot["operation"], merged)
        except ValueError as exc:
            raise OpsDispatchError("args_invalid", str(exc)) from exc
        if binding is not None:
            snapshot["quiesce"] = binding
            # Never put a quiesce action before an approver that cannot run fenced.
            self._require_quiesce_fence(executor, execution)
        if spec["action"] == sequence.ACTION:
            try:
                sequence.validate_binding(snapshot)
                sequence.read_ledger(sequence.initial_ledger(snapshot))
            except ValueError as exc:
                raise OpsDispatchError("sequence_invalid", str(exc)) from exc
        # TASK-1169 S3b: the GPU voice guard's creation check reads this, so the
        # process that creates the job needs no Docker read of its own.
        try:
            if spec.get("action") == STOP_ACTION:
                # TASK-1707: likewise for a stop, so a named stop is admitted Docker-free.
                snapshot["gpu_stop_target"] = gpu_voice_stop_target(spec, merged, executor)
            snapshot["gpu_target"] = gpu_voice_target(spec, merged, executor, live=False,
                                                      plan_targets=_plan_target_specs(snapshot))
        except GpuGuardUnverifiable as exc:
            raise OpsDispatchError("gpu_guard_unverifiable", str(exc)) from exc
        # TASK-2100: never put an occupied house before an approver unless the
        # card itself asks to override; re-checked right before dispatch.
        houses = house_targets(spec, merged)
        if houses and not override_requested(merged):
            occupied = self._occupied_houses(houses, OpsDispatchError)
            if occupied:
                raise OpsDispatchError("house_occupied", occupied)
        # TASK-1169 S4c: inspected here and again by every dispatch preflight.
        try:
            target = executor.self_target(snapshot)
        except SelfTargetError as exc:
            raise OpsDispatchError(exc.code, str(exc)) from exc
        if target is not None:
            snapshot["self_target"] = target  # The approval card names it.
        snapshot["snapshot_hash"] = hashlib.sha256(canonical_json(snapshot).encode()).hexdigest()
        return json.loads(canonical_json(snapshot))

    def _verify_snapshot(self, snapshot, operation_slug, args):
        try:
            detached = json.loads(canonical_json(snapshot))
            digest = detached.pop("snapshot_hash")
            if hashlib.sha256(canonical_json(detached).encode()).hexdigest() != digest:
                raise ValueError("snapshot content hash mismatch")
            detached["snapshot_hash"] = digest
            op = detached["operation"]
            if detached["snapshot_version"] != 1 or op["slug"] != operation_slug or canonical_json(detached["input_args"]) != canonical_json(args):
                raise ValueError("snapshot does not match requested operation/args")
            if detached["schema"] != json.loads(op["args_schema_json"]) or detached["defaults"] != json.loads(op["args_defaults_json"]):
                raise ValueError("snapshot schema/defaults mismatch")
            if detached["spec"] != validate_spec(op["command_script"]):
                raise ValueError("snapshot spec mismatch")
            inputs = normalize_test_args(args) if detached["spec"].get("action") == TEST_RUN_ACTION else args
            if detached["resolved_args"] != validate_args(inputs, op["args_schema_json"], op["args_defaults_json"]):
                raise ValueError("snapshot resolved args mismatch")
            for key in ("executor_kind", "target_host", "run_as_user", "working_directory", "timeout_seconds",
                        "start_delay_seconds", "max_output_bytes", "max_concurrent"):
                if detached["execution"][key] != op[key]:
                    raise ValueError(f"snapshot execution {key} mismatch")
            snapshot_execution_mode(detached)  # legacy, or coherent in both copies
            if detached.get("quiesce") != quiesce_binding(op, detached["resolved_args"]):
                raise ValueError("snapshot quiesce binding mismatch")
            if detached["spec"]["action"] == sequence.ACTION:
                sequence.validate_binding(detached)
                for item in detached["sequence"]["steps"]:
                    child = item["snapshot"]
                    self._verify_snapshot(child, child["operation"]["slug"], child["input_args"])
                    if item["display_args"] != display_args(child["resolved_args"], child["operation"]["args_schema_json"]):
                        raise ValueError("sequence display arguments do not match redacted child arguments")
            elif "sequence" in detached:
                raise ValueError("sequence binding on a non-sequence operation")
            if detached["spec"].get("action") == host_key.ACTION:
                from . import host_access
                host_access.check_pin(self.store.engine, detached.get("host_key"))
            elif "host_key" in detached:
                raise ValueError("host_key binding on another operation")
            if (detached["spec"].get("action") == compose_secrets.ACTION
                    and compose_secrets.needs_master_key_check(detached["spec"])):
                if ("master_key_check" not in detached
                        or not compose_secrets.valid_master_key_check(detached["master_key_check"])):
                    raise ValueError("snapshot master key check missing")
            elif "master_key_check" in detached:
                raise ValueError("master_key_check binding on another operation")
            if not valid_remove_binding(detached):
                raise ValueError("snapshot removal binding mismatch")
            if not valid_runtime_binding(detached):
                raise ValueError("snapshot runtime source binding mismatch")
            if not _valid_config_snapshot(detached):
                raise ValueError("snapshot config binding mismatch")
            if detached["spec"].get("action") == PLAN_ACTION:
                from .plan_approval import credential_names
                if detached["plan"]["credential_names"] != credential_names():
                    raise ValueError("snapshot credential names mismatch")
                for target in detached["plan"]["targets"]:
                    if target["spec"] != validate_spec(target["operation"]["command_script"]):
                        raise ValueError("snapshot plan target spec mismatch")
            if not binding_matches_args(detached):
                raise ValueError("snapshot release/rollback binding mismatch")
            if is_release_spec(detached["spec"]):
                source = detached.get("release_source") or {}
                legacy = set(source) == {"expected_sha"}
                end_to_end = set(source) == {"expected_sha", "deploy_authorization", "expected_current_image_id",
                                             "deploy_operation_id", "deploy_operation_version", "deploy_operation_script_hash"}
                if (not (legacy or end_to_end)
                        or not isinstance(source["expected_sha"], str)
                        or len(source["expected_sha"]) != 40
                        or any(char not in "0123456789abcdef" for char in source["expected_sha"])):
                    raise ValueError("snapshot approved release source is invalid")
                if end_to_end and (source["deploy_authorization"] != "after_verified_build"
                                   or not isinstance(source["expected_current_image_id"], str)
                                   or len(source["expected_current_image_id"]) != 71
                                   or not source["expected_current_image_id"].startswith("sha256:")
                                   or any(char not in "0123456789abcdef" for char in source["expected_current_image_id"][7:])
                                   or not isinstance(source["deploy_operation_id"], str)
                                   or not source["deploy_operation_id"]
                                   or not isinstance(source["deploy_operation_version"], int)
                                   or source["deploy_operation_version"] < 1
                                   or not isinstance(source["deploy_operation_script_hash"], str)
                                   or len(source["deploy_operation_script_hash"]) != 64
                                   or any(char not in "0123456789abcdef" for char in source["deploy_operation_script_hash"])):
                    raise ValueError("snapshot production baseline is invalid")
            # TASK-1801: a ci_publish deploy has no release row; binding_matches_args
            # above already bound its release to the args, and the worker
            # re-verifies RepoDigest and image labels.
            if (detached["spec"].get("action") == DEPLOY_ACTION
                    and detached["spec"].get("binding") != BINDING_CI_PUBLISH):
                binding = self.releases.verified_binding(detached["resolved_args"]["release_run_id"])
                release = detached.get("release") or {}
                for key in ("workflow_run_id", "workflow_run_attempt", "source_sha", "version",
                            "tag", "digest", "image_repository", "trigger_sha"):
                    if str(release.get(key)) != str(binding.get(key)):
                        raise ValueError(f"snapshot release binding changed: {key}")
            return detached
        except (ValueError, TypeError, KeyError) as exc:
            raise OpsDispatchError("snapshot_invalid", str(exc)) from exc

    def dispatch_job(self, *, operation_slug: str, args: dict[str, Any] | None,
                     idempotency_key: str | None = None, approved_snapshot: dict | None = None,
                     caller_actor=None, caller_bot_id=None, caller_user_id=None, caller_turn_id=None,
                     caller_session_key=None, caller_backend=None, approval_request_id=None,
                     create_fence=None, caller_session_id=None, require_catalog_free=False) -> dict:
        """Create (or, for a known key, read) a job. ``create_fence`` guards only
        creation; see ``OpsStore.create_job``. A key replay stays a plain read.
        ``caller_session_id`` (from the caller's signed turn capability) lets a
        direct quiesce job push its terminal receipt to the caller it holds."""
        supplied = {} if args is None else args
        try:
            payload = canonical_json({"operation": operation_slug, "args": supplied})
        except (ValueError, TypeError) as exc:
            raise OpsDispatchError("args_invalid", str(exc)) from exc
        key = idempotency_key.strip() if idempotency_key else uuid.uuid4().hex
        if not 1 <= len(key) <= 128:
            raise OpsDispatchError("args_invalid", "idempotency_key must be 1..128 characters")
        snapshot = self._verify_snapshot(approved_snapshot, operation_slug, supplied) if approved_snapshot is not None else None
        existing = self.store.get_job_by_key(key)
        if existing is not None:
            try:
                self.store.verify_payload(existing, payload, canonical_json(snapshot) if snapshot is not None else None)
            except IdempotencyConflict as exc:
                raise OpsDispatchError("idempotency_conflict", str(exc)) from exc
            # Including queued: a replay is a read, not another submission.
            result = existing.to_api()
            if existing.operation_slug == "bawthub.release-prod":
                release = self.releases.get_by_parent_job(existing.id)
                result["release_id"] = release.id if release else None
            return result
        if snapshot is None and _spec_action(self.store.get_operation_by_slug(operation_slug)) in APPROVAL_ONLY_ACTIONS:
            # Refused before prepare_invocation, which would start the sealed
            # source check for a caller that can never run it.
            raise OpsDispatchError("approval_required", APPROVAL_REQUIRED)
        snapshot = snapshot or self.prepare_invocation(operation_slug, supplied)
        if require_catalog_free and snapshot["operation"].get("approval_required", True) is not False:
            raise OpsDispatchError("approval_required", "This catalog operation requires an approval card")
        # TASK-2100: a house container action is card-only too, so its
        # occupancy override is always an approver's explicit choice.
        house_only = bool(house_targets(snapshot["spec"], snapshot["resolved_args"]))
        if (snapshot["spec"].get("action") in APPROVAL_ONLY_ACTIONS or house_only) and (
                approved_snapshot is None or create_fence is None or not approval_request_id):
            # Keyed on what would EXECUTE, so a catalog edit between the check
            # above and the snapshot cannot slip past it (TASK-1474 C-b).
            raise OpsDispatchError("approval_required", APPROVAL_REQUIRED)
        current = self.store.get_operation_by_slug(operation_slug)
        if current is None or not current.enabled or current.soft_deleted_at is not None:
            raise OpsDispatchError("operation_disabled", "operation is currently disabled or deleted")
        if reason := changed_reason(snapshot["operation"], current.to_api()):
            raise OpsDispatchError("operation_changed", reason)
        if current.execution_mode != snapshot_execution_mode(snapshot):
            # An approval runs where it was approved (a pre-S4 Docker one
            # isolated), but only while the row still says so: an admin move
            # to another mode needs a new approval.
            raise OpsDispatchError("snapshot_invalid", "snapshot execution execution_mode mismatch")
        op = OpsOperation(**{k: v for k, v in snapshot["operation"].items()
                             if k not in {"created_at", "updated_at", "soft_deleted_at"}})
        self._require_gpu_handoff(snapshot, create_fence)
        create_fence = self._gpu_reconcile_fence(snapshot, create_fence, key, operation_slug)
        from ..media.gpu_handoff_store import HandoffConflict

        quiesce = bool(snapshot.get("quiesce"))
        if quiesce and getattr(getattr(self.store.engine, "dialect", None), "name", None) != "postgresql":
            raise OpsDispatchError("quiesce_unavailable", "quiesce operations require the PostgreSQL ops store")
        if quiesce and not self.admission_only:
            # Re-checked for an approved snapshot: the worker it pins is what runs.
            # Admission-only, the ops driver checks it before opening any hold.
            self._require_quiesce_fence(self._resolve_executor(snapshot["execution"]["executor_kind"]),
                                        snapshot["execution"])
        callback = (self._receipt_callback(snapshot, bot_id=caller_bot_id, user_id=caller_user_id,
                                           session_id=caller_session_id)
                    if quiesce and not approval_request_id else None)
        if snapshot["spec"].get("action") == TEST_RUN_ACTION:
            # TASK-2699: the requester submits and ends its turn; the terminal
            # receipt is what wakes it, so every direct test run carries one.
            if caller_bot_id and not approval_request_id:
                callback = canonical_json({"bot_id": caller_bot_id, "user_id": caller_user_id,
                                           "session_id": caller_session_id})
            # Image pinning and reuse happen on the reconciler (it has Docker);
            # the app records the request only.
        shown_args = display_args(snapshot["resolved_args"], op.args_schema_json)
        if snapshot["spec"]["action"] == sequence.ACTION:
            shown_args = {"steps": [{"operation": item["snapshot"]["operation"]["slug"],
                                     "args": item["display_args"]}
                                    for item in snapshot["sequence"]["steps"]]}
        try:
            job = self.store.create_job(operation=op, args_json=canonical_json(snapshot["resolved_args"]),
                display_args_json=canonical_json(shown_args),
                idempotency_key=key, invocation_snapshot_json=canonical_json(snapshot), request_payload_json=payload,
                caller_actor=caller_actor, caller_bot_id=caller_bot_id, caller_user_id=caller_user_id,
                caller_turn_id=caller_turn_id, caller_session_key=caller_session_key, caller_backend=caller_backend,
                approval_request_id=approval_request_id, fence=create_fence,
                state=JOB_QUIESCING if quiesce else JOB_QUEUED, receipt_callback_json=callback)
        except OperationChanged as exc:
            raise OpsDispatchError("operation_changed", str(exc)) from exc
        except IdempotencyConflict as exc:
            raise OpsDispatchError("idempotency_conflict", str(exc)) from exc
        except HandoffConflict as exc:  # TASK-1844: nothing inserted, nothing reserved
            if not is_gpu_reconcile(snapshot.get("spec")):
                raise  # The handoff controller's own fences keep their contract.
            raise OpsDispatchError(exc.code, str(exc)) from exc
        # A quiescing job returns at once; the reconciler's driver holds,
        # drains and dispatches it. Admission-only, every job does: the
        # reconciler, woken by the create notify, dispatches it (TASK-1169 S3b).
        if not self.admission_only:
            self._dispatch_queued(job)
        result = self.store.get_job(job.id).to_api()
        if op.executor_kind == "release":
            release = self.releases.get_by_parent_job(job.id)
            result["release_id"] = release.id if release else None
        return result

    def _gpu_voice_target(self, snapshot, *, live):
        executor = self._resolve_executor(snapshot["execution"]["executor_kind"])
        return gpu_voice_target(snapshot["spec"], snapshot["resolved_args"], executor, live=live,
                                plan_targets=_plan_target_specs(snapshot))

    def _creation_gpu_target(self, snapshot):
        """The GPU voice service a job would start or recreate, for the creation
        guard. Prepare records it as ``gpu_target`` (TASK-1169 S3b), which must
        agree with whatever the spec alone proves. A snapshot from before that
        field is resolved from the spec; one whose target needs a Docker read
        refuses in a process without Docker, and reads it in the ops service."""
        try:
            from_spec = gpu_voice_target(snapshot["spec"], snapshot["resolved_args"], _NoTargetReads(),
                                         live=False, plan_targets=_plan_target_specs(snapshot))
            proven = True
        except GpuGuardUnverifiable:
            from_spec, proven = None, False
        if "gpu_target" in snapshot:
            recorded = snapshot["gpu_target"]
            if recorded is not None and recorded not in GPU_VOICE_SERVICES:
                raise GpuGuardUnverifiable(f"the snapshot records an unknown gpu_target {recorded!r}")
            if proven and recorded != from_spec:
                raise GpuGuardUnverifiable("the snapshot's gpu_target contradicts its spec")
            return recorded
        if proven:
            return from_spec
        if self.admission_only:
            raise GpuGuardUnverifiable("the snapshot records no gpu_target and its target needs a Docker read; "
                                       "prepare the operation again")
        return self._gpu_voice_target(snapshot, live=False)

    def _require_gpu_handoff(self, snapshot, create_fence):
        """Creation point of the GPU voice guard (TASK-1171): a job that would
        start or recreate a GPU voice service is created only under a fence the
        handoff controller built, in the job-insert transaction."""
        from ..media.gpu_handoff_store import GpuHandoffFence

        try:
            service = self._creation_gpu_target(snapshot)
            stopped = self._gpu_stop_target(snapshot, live=False)
        except GpuGuardUnverifiable as exc:
            raise OpsDispatchError("gpu_guard_unverifiable", str(exc)) from exc
        if service is not None and not isinstance(create_fence, GpuHandoffFence):
            raise OpsDispatchError("gpu_handoff_required", (
                f"this operation starts or recreates the GPU voice service {service!r}; "
                "only a GPU handoff can run it"))
        if stopped is not None and not (isinstance(create_fence, GpuHandoffFence)
                                        and create_fence.kind in ("voice_stop", "tts_sleep")):
            # TASK-1707: only a handoff can start it again, so only a handoff stops it.
            # TASK-1678: a TTS sleep is such a stop; its wake is the handoff's start.
            raise OpsDispatchError("gpu_handoff_required", (
                f"this operation stops the GPU voice service {stopped!r}; only a GPU handoff "
                "can run it, because only a handoff can start it again"))

    @staticmethod
    def _gpu_reconcile_fence(snapshot, create_fence, key, operation_slug):
        """TASK-1844: a GPU-service reconcile reserves the GPU handoff row in
        its job-insert transaction, after any approval fence. It runs only as
        its own job: a plan or sequence carrying one refuses."""
        from ..media.gpu_handoff_store import GpuHandoffFence

        if nested_gpu_reconcile(snapshot):
            raise OpsDispatchError("gpu_reconcile_nested", "a GPU service reconcile runs only as its own job")
        if not is_gpu_reconcile(snapshot.get("spec")):
            return create_fence
        if snapshot.get("quiesce"):
            # Quiesce terminal writes bypass mark_terminal's settlement, so a
            # never-dispatched job would strand the reservation.
            raise OpsDispatchError("gpu_reconcile_quiesce_unsupported",
                                   "a GPU service reconcile cannot run behind a quiesce hold")
        reserve = GpuHandoffFence.gpu_reconcile(key, operation_slug)
        if create_fence is None:
            return reserve

        def fence(session):
            create_fence(session)
            reserve(session)
        return fence

    def _gpu_stop_target(self, snapshot, *, live):
        """The GPU voice service a job would stop (TASK-1707), mirroring
        :meth:`_creation_gpu_target`: at creation, prepare's recorded
        ``gpu_stop_target`` must agree with whatever the spec alone proves; a
        named target without that record is read only where Docker is. ``live``
        (the dispatch re-check) always reads the container itself."""
        spec, args = snapshot["spec"], snapshot["resolved_args"]
        if spec.get("action") != STOP_ACTION:
            return None
        try:
            from_spec, proven = gpu_voice_stop_target(spec, args, _NoTargetReads()), True
        except GpuGuardUnverifiable:
            from_spec, proven = None, False
        if not live and "gpu_stop_target" in snapshot:
            recorded = snapshot["gpu_stop_target"]
            if recorded is not None and recorded not in GPU_VOICE_SERVICES:
                raise GpuGuardUnverifiable(f"the snapshot records an unknown gpu_stop_target {recorded!r}")
            if proven and recorded != from_spec:
                raise GpuGuardUnverifiable("the snapshot's gpu_stop_target contradicts its spec")
            return recorded
        if proven:
            return from_spec
        if self.admission_only and not live:
            raise GpuGuardUnverifiable("the snapshot records no gpu_stop_target and its target needs a "
                                       "Docker read; prepare the operation again")
        executor = self._resolve_executor(snapshot["execution"]["executor_kind"])
        return gpu_voice_stop_target(spec, args, executor)

    def _check_gpu_handoff(self, job, snapshot):
        """Dispatch point: re-run the guard against the live container and
        require the handoff row to still admit this job. Raises ExecutorError,
        so a refusal keeps the job queued with no worker, as any preflight."""
        from ..media.gpu_handoff_store import GpuHandoffStore

        if is_gpu_reconcile(snapshot.get("spec")) and not GpuHandoffStore(self.store.engine).admits(
                job.idempotency_key, job.operation_slug):
            raise ExecutorError("gpu_reconcile_unreserved: the GPU handoff no longer holds this reconcile")
        try:
            service = (self._gpu_voice_target(snapshot, live=True)
                       or self._gpu_stop_target(snapshot, live=True))
        except GpuGuardUnverifiable as exc:
            raise ExecutorError(f"gpu_guard_unverifiable: {exc}") from exc
        if service is not None and not GpuHandoffStore(self.store.engine).admits(
                job.idempotency_key, job.operation_slug):
            raise ExecutorError(f"gpu_handoff_required: no GPU handoff admits this {service!r} job")

    def _test_run_pin(self, job, snapshot: dict) -> str:
        """TASK-2699, reconciler only: resolve the toolchain image's immutable
        ID on the Docker host and look up a PASSED run to reuse, keyed on
        operation + catalog version + resolved args + that image ID (a keyed
        query, not a history scan). Written once to the job before dispatch;
        a retry reuses the stored pin. Only succeeded jobs count."""
        from .test_run import toolchain_image_id

        image_id = toolchain_image_id(self._test_run_docker_api(), snapshot["spec"]["toolchain_image"])
        reuse = None
        # A prefix can become ambiguous between requests. Only the export
        # container sees the Git object store, so prefixes always run fresh.
        if image_id is not None and len(snapshot["resolved_args"]["commit"]) == 40:
            prior = self.store.find_succeeded_job(
                operation_slug=job.operation_slug, args_json=canonical_json(snapshot["resolved_args"]),
                operation_version=snapshot["operation"].get("version"), image_id=image_id)
            if prior is not None:
                reuse = {"job_id": prior.id, "finished_at": str(prior.finished_at),
                         "summary": (prior.output_tail or "")[-4096:]}
        return canonical_json({"image_id": image_id, "reuse": reuse})

    @staticmethod
    def _pinned_snapshot(job, snapshot: dict) -> dict:
        """The snapshot the worker runs: the stored one plus the test_run pin."""
        from .test_run import IMAGE_ID_KEY

        pin = json.loads(job.test_run_pin_json) if getattr(job, "test_run_pin_json", None) else None
        if not pin:
            return snapshot
        if pin.get("image_id"):
            snapshot = {**snapshot, IMAGE_ID_KEY: pin["image_id"]}
        if pin.get("reuse"):
            snapshot = {**snapshot, TEST_RUN_REUSE_KEY: pin["reuse"]}
        return snapshot

    def _test_run_docker_api(self):
        from .executor import DockerAPI
        return DockerAPI(10)

    def _receipt_callback(self, snapshot, *, bot_id, user_id, session_id) -> str | None:
        """The receipt callback of a direct quiesce job whose scope covers its
        caller (TASK-1233 e). That caller is told to end its turn, so nothing
        else would ever start the turn that reads the result. An approved job
        needs none: its approval continuation delivers the receipt."""
        if not bot_id or not session_id:
            return None
        from .quiesce import scope_covers_bot

        with self.store.engine.connect() as conn:
            if not scope_covers_bot(conn, snapshot, bot_id):
                return None
        return canonical_json({"bot_id": bot_id, "user_id": user_id, "session_id": session_id})

    def _dispatch_queued(self, job):
        if job.state != JOB_QUEUED:
            return
        if not job.invocation_snapshot_json:
            self.store.mark_terminal(job.id, state=JOB_LOST, error_text="legacy job has no immutable execution snapshot; not replayed")
            return
        snapshot = json.loads(job.invocation_snapshot_json)
        if (snapshot.get("spec") or {}).get("action") in APPROVAL_ONLY_ACTIONS and not job.approval_request_id:
            # Defense in depth (TASK-1474 C-c): only an approved request creates one.
            self.store.mark_terminal(job.id, state=JOB_FAILED,
                error_text=f"approval_required: {APPROVAL_REQUIRED}; no action submitted")
            return
        if snapshot.get("quiesce"):
            # create_job never queues one; refuse visibly rather than run it unheld.
            self.store.mark_terminal(job.id, state=JOB_FAILED,
                error_text="quiesce job found queued; no action submitted")
            return
        current = self.store.get_operation_by_slug(job.operation_slug)
        if current is None or not current.enabled or current.soft_deleted_at is not None:
            self.store.mark_terminal(job.id, state=JOB_FAILED, error_text="operation disabled before claim; no action submitted")
            return
        if reason := changed_reason(snapshot["operation"], current.to_api()):
            self.store.mark_terminal(job.id, state=JOB_FAILED, error_text=reason)
            return
        executor = self._resolve_executor(snapshot["execution"]["executor_kind"])
        # One preflight outcome at a time per job: the latest pass's result is
        # the one noted, expired or claimed on (TASK-1169 S1e r1).
        with self.store.preflight_lock(job.id) as owned:
            current = self.store.get_job(job.id) if owned else None
            if current is None or current.state != JOB_QUEUED:
                return  # Another pass is preflighting it, or one already claimed it.
            try:
                executor.preflight(snapshot)
                self._check_gpu_handoff(job, snapshot)
                occupied = self._house_occupied_now(snapshot)
                if (snapshot.get("spec") or {}).get("action") == TEST_RUN_ACTION:
                    if current.test_run_pin_json is None:
                        current = self.store.pin_test_run(job.id, self._test_run_pin(current, snapshot))
                    snapshot = self._pinned_snapshot(current, snapshot)
            except ReleaseImagePulling as exc:
                # Progress, not a failure: shown, and never expires the job.
                self.store.note_queued_error(job.id, str(exc))
                return
            except ExecutorError as exc:
                # No target action can have been submitted before the claim. Keep
                # QUEUED for an operator fixing prerequisites, with a visible reason,
                # until the preflight deadline fails it (TASK-1169 S1e).
                self.store.note_queued_error(job.id, str(exc))
                delay = int(snapshot["execution"].get("start_delay_seconds") or 0)
                self.store.fail_stale_queued(job.id, deadline_seconds=preflight_deadline_seconds() + delay)
                return
            if occupied:
                # A tenant moved in after approval: fail now rather than wait
                # for a turn boundary the approver never saw.
                self.store.mark_terminal(job.id, state=JOB_FAILED,
                    error_text=f"house_occupied: {occupied}; no action submitted")
                return
            recreated = recreate_houses(snapshot.get("spec") or {}, snapshot.get("resolved_args") or {})
            if recreated:
                # TASK-2406: a recreate holds the house against new assignments
                # from here through its terminal receipt (released there).
                try:
                    refused = reserve_houses(self.store.engine, lambda h: self._house_reasons(h, ExecutorError),
                                             recreated, hold_id(job.id))
                except ExecutorError as exc:
                    self.store.note_queued_error(job.id, str(exc))
                    return
                if refused:
                    self.store.mark_terminal(job.id, state=JOB_FAILED,
                        error_text=f"house_occupied: {refused}; no action submitted")
                    return
            if not self.store.claim_job(job.id, max_concurrent=snapshot["execution"].get("max_concurrent")):
                if recreated:
                    release_houses(self.store.engine, recreated, hold_id(job.id))
                return
        self._submit(job, snapshot, executor)

    def _settle_house_holds(self) -> None:
        """TASK-2406: retry the release of any ops-owned house hold whose job
        already reached a known outcome (the release after the terminal
        commit is a second transaction and may have failed). Holds of active,
        lost or unreadable jobs stay."""
        try:
            with self.store.engine.connect() as conn:
                held = reservations(conn)
            for owner in sorted(set(held.values())):
                if not owner.startswith("ops-"):
                    continue
                job = self.store.get_job(owner[len("ops-"):])
                if job is None or job.state not in (JOB_SUCCEEDED, JOB_FAILED) or not job.invocation_snapshot_json:
                    continue
                self._release_recreated(job.id, json.loads(job.invocation_snapshot_json), job.state)
        except Exception:  # noqa: BLE001 - retried next cycle; holds fail closed
            logger.exception("house hold settlement pass failed; holds stay")

    def _settle_gpu_hold(self) -> None:
        """Retry the release of a GPU reservation whose job already ended: it is
        a second transaction, so a crash after the outcome was saved skips it."""
        from ..media.gpu_handoff_store import GpuHandoffStore

        try:
            key = GpuHandoffStore(self.store.engine).status().reconcile_key
            if key:
                self.store.settle_gpu_reconcile(self.store.get_job_by_key(key))
        except Exception:  # noqa: BLE001 - retried next cycle; the hold fails closed
            logger.exception("GPU hold settlement pass failed; the hold stays")

    def release_job_holds(self, job_id: str, *, actor: str, reason: str | None = None):
        """Drop the GPU and house reservations a finished job still holds, once
        the operator has checked its target. Returns ``(outcome, job_api,
        released)``: outcome is released | nothing_held | not_finished | missing."""
        from ..media.gpu_handoff_store import GpuHandoffStore

        job = self.store.get_job(job_id)
        if job is None:
            return "missing", None, []
        if job.state not in JOB_TERMINAL_STATES:
            return "not_finished", job.to_api(include_output=False), []
        released = []
        if GpuHandoffStore(self.store.engine).release_gpu_reconcile(job.idempotency_key):
            released.append("gpu")
        with self.store.engine.connect() as conn:
            houses = sorted(h for h, owner in reservations(conn).items() if owner == hold_id(job.id))
        if houses:
            release_houses(self.store.engine, houses, hold_id(job.id))
            released.extend(f"house {house}" for house in houses)
        if released:
            note = f"holds released by {actor} ({', '.join(released)})" + (f": {reason}" if reason else "")
            logger.info("ops job %s: %s", job.id, note)
            job = self.store.note_finished(job.id, "; ".join(filter(None, (job.error_text, note))))
        return "released" if released else "nothing_held", job.to_api(include_output=False), released

    def _release_recreated(self, job_id: str, snapshot: dict, state: str) -> None:
        """TASK-2406: a known outcome (succeeded, or failed with nothing
        changed / the previous container restored healthy) frees the house.
        LOST or any other state keeps the reservation: the house may be down
        or half-swapped, and the hold is the visible, actionable marker."""
        houses = recreate_houses(snapshot.get("spec") or {}, snapshot.get("resolved_args") or {})
        if not houses or state not in (JOB_SUCCEEDED, JOB_FAILED):
            return
        try:
            release_houses(self.store.engine, houses, hold_id(job_id))
        except Exception as exc:  # noqa: BLE001 - the receipt stands; the hold stays visible
            logger.warning("ops job %s: house reservation not released: %s", job_id, type(exc).__name__)

    def _occupied_houses(self, houses, error) -> str | None:
        """Occupancy text over every house the target may denote, else None."""
        parts = [f"house {house!r} is occupied ({'; '.join(reasons)})"
                 for house in houses if (reasons := self._house_reasons(house, error))]
        if not parts:
            return None
        return "; ".join(parts) + "; wait until it is vacated, or set override_occupied on the approval card"

    def _house_reasons(self, house: str, error) -> list[str]:
        """Occupancy reasons; unreadable occupancy raises ``error`` (fail closed)."""
        reader = self._house_occupancy or occupancy_reader(getattr(self.store, "config", None),
                                                           self.store.engine)
        try:
            return reader(house)
        except HouseOccupancyUnverifiable as exc:
            if error is OpsDispatchError:
                raise OpsDispatchError("house_occupancy_unverifiable", str(exc)) from exc
            raise error(f"house_occupancy_unverifiable: {exc}") from exc

    def _house_occupied_now(self, snapshot) -> str | None:
        """Dispatch point of the house guard: the occupancy text, else None.
        Unreadable occupancy raises ExecutorError and keeps the job queued."""
        houses = house_targets(snapshot.get("spec") or {}, snapshot.get("resolved_args") or {})
        if not houses or override_requested(snapshot.get("resolved_args") or {}):
            return None
        return self._occupied_houses(houses, ExecutorError)

    def _submit(self, job, snapshot, executor, fence=None):
        """Submit a job already moved to DISPATCHING (claim or quiesce CAS)."""
        if is_restart(snapshot):
            # TASK-3250: browsers learn of the restart before it can cut their stream.
            (self._restart_announcer or redis_announcer(getattr(self.store, "config", None), self.store))()
        try:
            # No available() against *current* executor config here: execution
            # settings come exclusively from the persisted snapshot.
            result = executor.dispatch(job_id=job.id, snapshot=snapshot, fence=fence,
                operation_slug=job.operation_slug, command_script=snapshot["operation"]["command_script"],
                env_args=snapshot["resolved_args"], **{k: snapshot["execution"].get(k) for k in
                ("target_host", "run_as_user", "working_directory", "timeout_seconds", "start_delay_seconds", "max_output_bytes")})
        except ExecutorError as exc:
            # A lost Docker response can hide an accepted worker. Leave claimed
            # for reconciliation of the deterministic identity, NEVER resubmit.
            logger.warning("ops job %s dispatch uncertain: %s", job.id, exc)
            return
        self.store.mark_accepted(job.id, host_unit_name=result.host_unit_name,
            status_file_path=result.status_file_path, log_file_path=result.log_file_path)
        # terminal_state from dispatch is intentionally ignored. Only reconcile
        # of a persisted receipt can report successful completion.

    def _drive_quiesce(self, job):
        """One quiesce driver step (reconciler only); submit when it dispatches."""
        if self.quiesce_driver is None:
            return
        snapshot = json.loads(job.invocation_snapshot_json)
        executor = self._resolve_executor(snapshot["execution"]["executor_kind"])
        if job.quiesce_gate_id is None:
            try:
                executor.preflight(snapshot)
                self._check_gpu_handoff(job, snapshot)
            except QuiesceFenceUnsupported as exc:
                # The app no longer re-checks the fence at creation (TASK-1169
                # S3c): a worker that provably can't run fenced fails the job here.
                self.quiesce_driver.refuse_unopened(
                    job.id, f"quiesce_unavailable: {exc}; no hold opened, no action submitted")
                return
            except ExecutorError as exc:
                # Before any hold: nothing is held while prerequisites are
                # fixed, until the job's open deadline fails it.
                self.quiesce_driver.note_unopened(job.id, str(exc))
                return
        if self.quiesce_driver.step(job.id).dispatch:
            fresh = self.store.get_job(job.id)
            self._submit(fresh, snapshot, executor, fence=json.loads(fresh.quiesce_fence_json))

    def get_job_status(self, job_id, *, output_tail_bytes=None, reconcile_if_active=True):
        job = self.store.get_job(job_id)
        if job is None:
            return None
        include_output = output_tail_bytes is not None and output_tail_bytes > 0
        # Admission-only, every status read is a read: the ops reconciler
        # dispatches and reconciles (TASK-1169 S3b).
        if job.state not in JOB_TERMINAL_STATES and reconcile_if_active and not self.admission_only:
            if job.state == JOB_QUEUED:
                self._dispatch_queued(job)
                job = self.store.get_job(job_id)
            elif job.state == JOB_QUIESCING:
                self._drive_quiesce(job)
            elif not job.invocation_snapshot_json:
                self.store.mark_terminal(job.id, state=JOB_LOST, error_text="legacy active job has no immutable snapshot; side effects unknown")
            else:
                snapshot = self._pinned_snapshot(job, json.loads(job.invocation_snapshot_json))
                executor = self._resolve_executor(snapshot["execution"]["executor_kind"])
                # A dispatcher may be between claim and Docker create. A grace
                # interval prevents a concurrent status read declaring it lost.
                submitted = job.dispatched_at
                age = (datetime.now(timezone.utc) - submitted.replace(tzinfo=timezone.utc)).total_seconds() if submitted else 0
                if job.state != JOB_DISPATCHING or age >= 30:
                    try:
                        fence = json.loads(job.quiesce_fence_json) if job.quiesce_fence_json else None
                        rec = executor.reconcile(job_id=job.id, snapshot=snapshot, fence=fence,
                            target_host=snapshot["execution"].get("target_host", ""),
                            status_file_path=job.status_file_path or "", log_file_path=job.log_file_path or "",
                            output_tail_bytes=snapshot["execution"]["max_output_bytes"])
                        if rec.sequence is not None and rec.state not in JOB_TERMINAL_STATES:
                            self.store.mark_sequence(job.id, rec.sequence)
                        if rec.state == JOB_ACCEPTED:
                            self.store.mark_accepted(job.id)
                        elif rec.state == JOB_RUNNING:
                            self.store.mark_running(job.id, started_at=_timestamp(rec.started_at))
                            if (json.loads(job.progress_json) if job.progress_json else None) != rec.progress:
                                self.store.mark_progress(job.id, rec.progress)
                        elif rec.state in JOB_TERMINAL_STATES:
                            self.store.mark_terminal(job.id, state=rec.state, exit_code=rec.exit_code,
                                output_tail=rec.output_tail, error_text=rec.error,
                                started_at=_timestamp(rec.started_at), finished_at=_timestamp(rec.finished_at),
                                sequence=rec.sequence)
                            self._release_recreated(job.id, snapshot, rec.state)
                        self._reconcile_failing.pop(job.id, None)
                        if job.error_text and rec.state not in JOB_TERMINAL_STATES:
                            self.store.note_active_error(job.id, None)
                    except (ExecutorError, ValueError) as exc:
                        self._note_unreadable(job, snapshot, age, exc)
                    self.store.touch_reconcile(job.id)
        fresh = self.store.get_job(job_id)
        result = attach_members(self.store.engine, [fresh.to_api(include_output=include_output)])[0]
        # When this status was read (TASK-1169 S1d); last_reconcile_at is when
        # the reconciler last looked at the job.
        result["observed_at"] = datetime.now(timezone.utc).isoformat()
        if include_output and result.get("output_tail"):
            result["output_tail"] = result["output_tail"].encode()[-min(output_tail_bytes, 1048576):].decode(errors="replace")
        return result

    # How long a job past its own time limit may stay unreadable before it is lost.
    UNREADABLE_GRACE_SECONDS = 900

    def _note_unreadable(self, job, snapshot, age, exc) -> None:
        """Show a reconcile failure on the job; give up once it can't still be running.

        Lost needs both: well past the job's time limit, and unreadable the
        whole grace period in this process, so one bad read after a restart
        never ends a job.
        """
        logger.warning("ops reconcile unavailable for %s: %s", job.id, exc)
        now = time.monotonic()
        failing_for = now - self._reconcile_failing.setdefault(job.id, now)
        execution = snapshot["execution"]
        limit = int(execution.get("timeout_seconds") or 0) + int(execution.get("start_delay_seconds") or 0)
        if failing_for >= self.UNREADABLE_GRACE_SECONDS and age > limit + self.UNREADABLE_GRACE_SECONDS:
            self._reconcile_failing.pop(job.id, None)
            self.store.mark_terminal(job.id, state=JOB_LOST,
                error_text=f"no readable result long after its time limit; side effects unknown: {exc}")
            return
        error = f"its status can't be read: {exc}"
        if job.error_text != error:
            self.store.note_active_error(job.id, error)

    def cancel_quiesce_job(self, job_id: str, *, actor: str, reason: str | None = None):
        """Operator cancel of a QUIESCING job before dispatch (TASK-1233 (f)).

        Returns ``(outcome, job_api)``: outcome is cancelled | already |
        not_cancellable | missing (job_api None). The cancelled job is terminal,
        so its receipt goes out on the normal paths (approval continuation, or
        the app's receipt loop for a direct job with a callback)."""
        outcome, _state = cancel_quiesce_job(self.store.engine, job_id, actor=actor, reason=reason)
        if outcome == "missing":
            return outcome, None
        job = self.store.get_job(job_id)
        return outcome, attach_members(self.store.engine, [job.to_api(include_output=False)])[0]

    def cancel_test_run(self, job_id: str, *, bot_id: str | None, reason: str | None = None):
        """The submitting bot cancels its own test run (TASK-2905).

        Returns ``(outcome, job_api)``. Outcomes: ``cancelled`` (never
        dispatched; terminal now), ``stopping`` (its worker stops at its next
        check, removes every container and unit it holds, and its receipt ends
        the job), ``already`` (terminal), ``missing``, ``not_test_run`` and
        ``not_yours`` (another caller submitted it)."""
        from pathlib import Path

        from .test_run import CANCEL_MARKER
        from .worker import atomic_json

        job = self.store.get_job(job_id)
        if job is None:
            return "missing", None
        snapshot = json.loads(job.invocation_snapshot_json or "{}")
        if (snapshot.get("spec") or {}).get("action") != TEST_RUN_ACTION:
            return "not_test_run", None
        if not bot_id or job.caller_bot_id != bot_id:
            return "not_yours", None
        note = f"cancelled by {bot_id}" + (f": {reason}" if reason else "")
        if job.state in JOB_TERMINAL_STATES:
            outcome = "already"
        elif self.store.cancel_undispatched(job_id, error_text=f"{note}; never dispatched"):
            outcome = "cancelled"
        else:
            # Claimed or running: the worker owns its containers and ledger units.
            directory = Path(snapshot["execution"]["receipt_root"]) / job_id
            directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            atomic_json(directory / CANCEL_MARKER, {"by": bot_id, "reason": reason,
                                                    "at": datetime.now(timezone.utc).isoformat()})
            outcome = "stopping"
        return outcome, self.store.get_job(job_id).to_api(include_output=False)

    WORKER_REAP_INTERVAL = 60.0

    def _reap_finished_workers(self):
        """Remove stopped per-job worker containers of finished jobs (TASK-1991).

        At most once a minute; a failure is logged and retried next sweep. The
        backlog drains in bounded batches the same way."""
        now = time.monotonic()
        if now - getattr(self, "_last_worker_reap", float("-inf")) < self.WORKER_REAP_INTERVAL:
            return
        self._last_worker_reap = now
        def finished(job_id):
            job = self.store.get_job(job_id)
            return job is not None and job.state in JOB_TERMINAL_STATES
        for executor in getattr(self, "_executors", {}).values():
            reap = getattr(executor, "reap_finished_workers", None)
            if reap is None:
                continue
            try:
                removed = reap(finished)
                if removed:
                    logger.info("removed %d finished ops worker container(s)", removed)
            except Exception:  # noqa: BLE001 - housekeeping never fails the pump
                logger.exception("ops worker reap failed; retried next sweep")

    def _note_job_error(self, job_id: str, exc: Exception) -> None:
        """One broken job is shown as broken; the pass goes on to the rest."""
        logger.exception("ops job %s could not be processed", job_id)
        error = f"{type(exc).__name__}: {exc}"[:500]
        current = self.store.get_job(job_id)
        if current is not None and current.state == JOB_QUEUED:
            self.store.mark_terminal(job_id, state=JOB_FAILED,
                error_text=f"could not be started: {error}; no action submitted")
        else:
            self.store.note_active_error(job_id, f"could not be processed: {error}")

    def reconcile_active_jobs(self, *, limit=100, offset=0, progress=None):
        """Recovery pump for independent reconciler, safe for multiple processes.

        Snapshot IDs before transitions; caller should cycle pages (or use the
        standalone reconciler) so long-running oldest jobs cannot starve others.
        ``progress`` is called after each job, so a long pass is not mistaken
        for a stuck one.
        """
        jobs = self.store.find_active_jobs(limit=limit, offset=offset)
        for job in jobs:
            try:
                self.get_job_status(job.id)
            except Exception as exc:
                if not is_bad_input(exc):
                    raise
                self._note_job_error(job.id, exc)
            if progress is not None:
                progress()
        self._reap_finished_workers()
        if self.quiesce_driver is not None:
            self.quiesce_driver.release_terminal()
        self._settle_house_holds()
        self._settle_gpu_hold()
        return len(jobs)
