"""Durable Docker worker dispatch, no app-owned side-effect threads or SSH.

The Docker daemon owns a deterministic one-shot worker. The app submits an
immutable request on a named volume; only a persisted receipt can mean success.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import os
import re
import time
from datetime import datetime
from abc import ABC, abstractmethod
from concurrent.futures import Future
from pathlib import Path
from threading import Thread

from ..service.providers.github_deploy import GhcrPullAdapter
from ..utils.config import Config
from .app_config_reconcile import (ACTION as APP_CONFIG_ACTION, BUILT_PROFILE_LABEL, PROCESS_PROFILE_LABEL,
                                   SOURCE_GUARD_LABEL, WORKER_CAPABILITY_LABEL as APP_CONFIG_WORKER_LABEL,
                                   app_config_binding, app_profile, uses_process_profile, validate_app_spec,
                                   IMAGE_SWAP_LABEL)
from .compose_config import (GPU_PROFILE_LABEL, DEV_PROFILE, HARDENED_PROFILE, HARDENED_PROFILE_LABEL,
                             CGROUP_PARENT_PROFILE_LABEL, INIT_MEMORY_PROFILE_LABEL, PINNED_PROCESS_PROFILE,
                             DNS_PROFILE_LABEL, READ_ONLY_PROFILE_LABEL, evaluate, needs_cgroup_parent_worker,
                             needs_dns_worker, needs_read_only_worker,
                             needs_init_memory_worker,
                             selected_profile)
# TASK-1169 S4: the error/result types live in executor_types; re-exported here.
from .executor_types import (ConfigCheckError, DispatchResult, ExecutorError,  # noqa: F401
                             QuiesceFenceUnsupported, ReconcileResult, ReleaseImagePulling)
from .dev_config_reconcile import (ACTION as DEV_CONFIG_ACTION, WORKER_CAPABILITY_LABEL as DEV_CONFIG_WORKER_LABEL,
                                   dev_config_binding, validate_dev_spec)
from .compose_render import ComposeError, ComposeRenderer
from .container_remove import (ACTION as REMOVE_ACTION, WORKER_CAPABILITY_LABEL as REMOVE_WORKER_LABEL,
                               RemoveRefused, removal_binding, target_name, validate_remove_spec)
from .config_reconcile import (ACTION as CONFIG_ACTION, WORKER_CAPABILITY_LABEL as CONFIG_WORKER_LABEL,
                               config_binding, validate_compose_config, validate_config_spec)
from .health_probe import WORKER_LABEL as HEALTH_PROBE_LABEL, validate_health_probe
from .image_deploy import CUTOVER_STOP_FIRST, CUTOVERS, DEPLOY_ACTION, IMAGE_ACTIONS
from .plan_reconcile import (ACTION as PLAN_ACTION, WORKER_CAPABILITY_LABEL as PLAN_WORKER_LABEL,
                             validate_plan_spec)
from .release_spec import is_release_spec, validate_release_spec
from .freeze_spec import is_freeze_spec, validate_freeze_spec
from .restart_health import (HEALTH_KEYS as RESTART_HEALTH_KEYS, WORKER_CAPABILITY_LABEL as RESTART_HEALTH_LABEL,
                             has_health as has_restart_health, validate_health as validate_restart_health)
from .service_identity import SPEC_PATTERNS as COMPOSE_SPEC_PATTERNS
from .sealed_container import OPS_HELPER_LABEL
from .source_state import SourceChecker
from .runtime_source import (WORKER_CAPABILITY_LABEL as RUNTIME_SOURCE_LABEL, bind_runtime_source,
                             EXTENDED_CAPABILITY_LABEL as RUNTIME_SOURCE_V2_LABEL,
                             MIGRATIONS, dirty_migrations, extended_runtime_source,
                             reconciler_migration_lag, selected_runtime_spec,
                             validate_runtime_source)
from .tagged_config_reconcile import (ACTION as TAGGED_CONFIG_ACTION, TAGGED_GUARD_LABEL, needs_tagged_guard_worker,
                                      source_guarded, tagged_config_binding, validate_tagged_spec)
from .validation import canonical_json
from . import sequence
from . import wake_on_lan
from . import test_run
from . import host_key
from . import compose_secrets
from . import import_preflight
from .compose_render import COMPOSE_SECRETS_RENDER_LABEL, OVERLAY_RENDER_LABEL
from .execution_mode import EXECUTION_ISOLATED, EXECUTION_PROCESS, EXECUTOR_MODES, snapshot_execution_mode
from .process_launch import ProcessLauncher
from .self_target import (SELF_IDENTITY_UNKNOWN, SELF_TARGET_UNVERIFIABLE, ContainerIdentity, SelfTargetError,
                          is_full_container_id, self_target as classify_self_target)
from .worker_launch import ABANDONED, ContainerLauncher, Liveness, RecoveryRefused, container_worker_name
from .worker_slots import worker_concurrency
from .worker import (OPS_JOB_LABEL, QUIESCE_FENCE_LABEL, DockerAPI, atomic_json, is_ops_worker,
                     target_selector, utcnow)

logger = logging.getLogger(__name__)

HELPER_MIN_AGE_SECONDS = 3600.0
SUPPORTED_ACTIONS = frozenset({"restart", "start", "stop", "pull"})
# Ops whose target configuration is compared with its Compose service (TASK-1518),
# and the worker capability labels each needs (TASK-1474: the app reconcile and
# its source guard; an app worker without the guard would swap unpublished source;
# and the v2 built profile, whose spec shape an older worker would refuse mid-job;
# TASK-1476: the tagged-image kind lives in the v3 process profile, which an app
# target also needs once its desired configuration uses a v3 key).
CONFIG_WORKER_LABELS = {CONFIG_ACTION: (CONFIG_WORKER_LABEL,), DEPLOY_ACTION: (CONFIG_WORKER_LABEL,),
                        APP_CONFIG_ACTION: (APP_CONFIG_WORKER_LABEL, SOURCE_GUARD_LABEL, BUILT_PROFILE_LABEL),
                        TAGGED_CONFIG_ACTION: (CONFIG_WORKER_LABEL, PROCESS_PROFILE_LABEL),
                        # TASK-1649: the dev kind and its memory profile.
                        DEV_CONFIG_ACTION: (CONFIG_WORKER_LABEL, PROCESS_PROFILE_LABEL, DEV_CONFIG_WORKER_LABEL)}
# A service plan runs every kind it orders, plus its own module and probe contract.
CONFIG_WORKER_LABELS[PLAN_ACTION] = (*dict.fromkeys((*CONFIG_WORKER_LABELS[APP_CONFIG_ACTION],
                                                     *CONFIG_WORKER_LABELS[TAGGED_CONFIG_ACTION])),
                                     PLAN_WORKER_LABEL)
CONFIG_CHECKED_ACTIONS = frozenset(CONFIG_WORKER_LABELS)


def spec_capability_labels(spec: dict) -> tuple[str, ...]:
    """TASK-1801: worker capabilities a spec's optional fields need. A worker
    built before them would refuse the spec mid-job (or, for a probe, verify
    the wrong port), so every action carrying them is refused before dispatch."""
    labels = []
    if spec.get("action") == wake_on_lan.ACTION:
        labels.append(wake_on_lan.WORKER_CAPABILITY_LABEL)
    if spec.get("action") == host_key.ACTION:
        labels.append(host_key.WORKER_CAPABILITY_LABEL)
    if spec.get("action") == test_run.ACTION:
        labels.append(test_run.WORKER_CAPABILITY_LABEL)
    if spec.get("action") == compose_secrets.ACTION:
        labels.append(compose_secrets.WORKER_CAPABILITY_LABEL)
    if "compose_secrets" in (spec.get("compose_config") or {}):
        # TASK-2386: an older worker would reject the field mid-job.
        labels.append(COMPOSE_SECRETS_RENDER_LABEL)
    if "overlay_root" in (spec.get("compose_config") or {}):
        # TASK-2406: an older worker would reject the field mid-job.
        labels.append(OVERLAY_RENDER_LABEL)
    if spec.get("action") == sequence.ACTION:
        labels.append(sequence.WORKER_CAPABILITY_LABEL)
    if "runtime_source" in spec:
        labels.append(RUNTIME_SOURCE_LABEL)
        if extended_runtime_source(spec):
            labels.append(RUNTIME_SOURCE_V2_LABEL)
    if "health_probe" in spec:
        labels.append(HEALTH_PROBE_LABEL)
    if "import_preflight" in spec:
        # TASK-2403: an older worker would skip it on a restart.
        labels.append(import_preflight.WORKER_CAPABILITY_LABEL)
    config = spec.get("compose_config") or {}
    if config.get("profile") == HARDENED_PROFILE.name or "adopt_files" in config:
        labels.append(HARDENED_PROFILE_LABEL)
    if spec.get("action") == TAGGED_CONFIG_ACTION and needs_tagged_guard_worker(spec):
        # TASK-1831: a docker_health probe or the Compose source guard on the tagged kind.
        labels.append(TAGGED_GUARD_LABEL)
    return tuple(labels)


def _require_supported_mode(executor, snapshot):
    try:
        mode = snapshot_execution_mode(snapshot, executor.kind())
    except ValueError as exc:
        raise ExecutorError(str(exc)) from exc
    if mode not in executor.supported_execution_modes():
        raise ExecutorError(f"execution_mode {mode!r} is not available on the {executor.kind()} executor")


class Executor(ABC):
    @abstractmethod
    def kind(self) -> str: ...
    @abstractmethod
    def available(self) -> bool: ...
    @abstractmethod
    def dispatch(self, **kwargs) -> DispatchResult: ...
    @abstractmethod
    def reconcile(self, **kwargs) -> ReconcileResult: ...

    def execution_settings(self, spec: dict | None = None, execution_mode: str | None = None) -> dict:
        """Executor pins for a snapshot; ``execution_mode`` selects runtime pins."""
        return {}

    def readiness(self) -> str | None:
        """None when ready to dispatch, else the operator-facing reason.

        Health reporting reads this, so executors with a specific failure
        reason override it and derive ``available()`` from it.
        """
        return None if self.available() else "executor not available"

    def supported_execution_modes(self) -> frozenset[str]:
        """The ``execution_mode`` values this executor can run (TASK-1169 S4)."""
        return EXECUTOR_MODES.get(self.kind(), frozenset())

    def preflight(self, snapshot: dict) -> None:
        """Read-only prerequisite validation; no worker may be created here."""
        if not self.available():
            raise ExecutorError("executor not available")
        _require_supported_mode(self, snapshot)

    def inspect_target_image(self, spec: dict) -> str:
        """Image ID the fixed image-action target runs now (approval-time CAS)."""
        raise ExecutorError(f"{self.kind()} executor cannot inspect image deploy targets")

    def local_image(self, image_id: str) -> dict:
        """TASK-2299: a local image's attributes by ID (never pulled); read-only."""
        raise ExecutorError(f"{self.kind()} executor cannot inspect local images")

    def inspect_target_health(self, spec: dict) -> str:
        """Live health of the fixed target after a worker's verified swap."""
        raise ExecutorError(f"{self.kind()} executor cannot inspect deploy target health")

    def host_key_fingerprint(self, spec: dict) -> str:
        """Fingerprint of the bot public key a host_key job would use; read-only."""
        raise ExecutorError(f"{self.kind()} executor cannot read bot keys")

    def host_key_public_key(self, spec: dict) -> str:
        """The bot public key line a host_key job would install; read-only."""
        raise ExecutorError(f"{self.kind()} executor cannot read bot keys")

    def config_approval(self, spec: dict) -> dict:
        """Public config-reconcile binding (names, hashes, A1 values); read-only."""
        raise ExecutorError(f"{self.kind()} executor cannot reconcile Compose configuration")

    def config_bind(self, spec: dict) -> tuple[dict, dict, dict]:
        """``(binding, desired, container attrs)`` of a config target; read-only."""
        raise ExecutorError(f"{self.kind()} executor cannot reconcile Compose configuration")

    def probe(self, container_name: str, argv: list[str]) -> str:
        """Stdout of a fixed cutover probe argv in a running target; read-only."""
        raise ExecutorError(f"{self.kind()} executor cannot run cutover probes")

    def remove_approval(self, spec: dict, args: dict) -> dict:
        """Binding for removing one stopped Compose orphan (TASK-1439 T2c); read-only."""
        raise ExecutorError(f"{self.kind()} executor cannot remove containers")

    def config_check(self, spec: dict, image_ref: str | None = None) -> None:
        """Refuse (ConfigCheckError) when the target's running configuration
        differs from its Compose service; read-only (TASK-1518)."""
        raise ExecutorError(f"{self.kind()} executor cannot check Compose configuration")

    def check_quiesce_fence(self, settings: dict) -> None:
        """Read-only: the worker this executor would start enforces the quiesce
        start fence (TASK-1233). Fails closed unless an executor proves it."""
        raise QuiesceFenceUnsupported(f"{self.kind()} executor cannot enforce the quiesce start fence")

    def check_spec_capabilities(self, spec: dict) -> None:
        """Approval-time, read-only: the worker carries every capability the
        spec's optional fields need (TASK-1801). Raise ExecutorError."""
        if spec_capability_labels(spec):
            raise ExecutorError(f"{self.kind()} executor cannot run specs that need "
                                + ", ".join(spec_capability_labels(spec)))

    def check_target(self, spec: dict, args: dict) -> None:
        """Approval-time, read-only: the spec's target exists where this executor
        acts. Raise ExecutorError so nobody approves a guaranteed failure."""

    def self_target(self, snapshot: dict) -> str | None:
        """Read-only: what this job targets of the ops service's own container,
        else None; refuses a self-target the job's mode cannot survive
        (TASK-1169 S4c, :mod:`.self_target`). An executor that acts on no
        container on the ops service's own host cannot target it."""
        return None

    def target_compose_identity(self, spec: dict, args: dict) -> tuple[str | None, str | None]:
        """Read-only: the ``(project, service)`` Compose labels of the container
        the spec names. The GPU voice guard fails closed unless an executor
        can read them (TASK-1171)."""
        raise ExecutorError(f"{self.kind()} executor cannot inspect a target's Compose identity")


_IMAGE_SPEC_PATTERNS = {
    "container_name": r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}",
    **COMPOSE_SPEC_PATTERNS,
    "image_repository": r"ghcr\.io/[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._/-]*",
    "github_repository": r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*",
    "workflow_path": r"\.github/workflows/[A-Za-z0-9_.-]+\.ya?ml",
    "canonical_branch": r"[A-Za-z0-9][A-Za-z0-9_./-]{0,99}",
}


def validate_image_spec(spec: dict) -> dict:
    """Fixed digest deploy/rollback target (TASK-997). No selector arguments:
    every identity is pinned in the operator-reviewed spec, never in job args.
    ``compose_config`` (TASK-1518) is required for deploy and optional for
    rollback, which never checks it: a rollback must stay possible."""
    allowed = {"action", "stop_grace_seconds", "health_timeout_seconds", "compose_config", "health_probe",
               "binding", "cutover", "trigger_workflow_path", *_IMAGE_SPEC_PATTERNS}
    if set(spec) - allowed or set(_IMAGE_SPEC_PATTERNS) - set(spec):
        raise ValueError(f"image spec requires exactly {sorted(allowed)} "
                         "(stop_grace_seconds and binding optional, compose_config required for deploy)")
    # TASK-1811: the row's probe is the only post-swap verification.
    if "health_probe" not in spec:
        raise ValueError("image spec requires health_probe")
    # TASK-1801: what a deploy binds to: a release-run row (default) or a CI
    # publish run whose receipt names the digest.
    if spec.get("binding", BINDING_RELEASE_RUN) not in IMAGE_BINDINGS:
        raise ValueError("image spec binding must be one of " + ", ".join(sorted(IMAGE_BINDINGS)))
    # A ci_publish run is a workflow_run: its source SHA is proven on the
    # triggering CI push run, whose workflow file is pinned here too.
    if (spec.get("binding") == BINDING_CI_PUBLISH) != ("trigger_workflow_path" in spec):
        raise ValueError("trigger_workflow_path is required for, and only for, binding ci_publish")
    if "trigger_workflow_path" in spec and not (
            isinstance(spec["trigger_workflow_path"], str)
            and re.fullmatch(_IMAGE_SPEC_PATTERNS["workflow_path"], spec["trigger_workflow_path"])):
        raise ValueError("image spec trigger_workflow_path is invalid")
    validate_health_probe(spec["health_probe"])
    if spec["action"] == DEPLOY_ACTION and "compose_config" not in spec:
        raise ValueError("deploy image spec requires compose_config (TASK-1518 drift guard)")
    if "compose_config" in spec:
        validate_compose_config(spec["compose_config"])
    for key, pattern in _IMAGE_SPEC_PATTERNS.items():
        if not isinstance(spec[key], str) or not re.fullmatch(pattern, spec[key]):
            raise ValueError(f"image spec {key} is invalid")
    if spec.get("cutover", CUTOVER_STOP_FIRST) not in CUTOVERS:
        raise ValueError("image spec cutover must be one of " + ", ".join(sorted(CUTOVERS)))
    grace = spec.get("stop_grace_seconds", 10)
    if type(grace) is not int or not 0 <= grace <= 300:
        raise ValueError("stop_grace_seconds must be an integer in 0..300")
    health = spec.get("health_timeout_seconds")
    if type(health) is not int or not 10 <= health <= 900:
        raise ValueError("health_timeout_seconds must be an integer in 10..900")
    return spec


BINDING_RELEASE_RUN = "release_run"
BINDING_CI_PUBLISH = "ci_publish"
IMAGE_BINDINGS = frozenset({BINDING_RELEASE_RUN, BINDING_CI_PUBLISH})


def worker_request(job_id: str, snapshot: dict, fence: dict | None = None) -> dict:
    """The immutable worker request. ``fence`` (TASK-1233 quiesce:
    ``{generation, start_not_after}``) is present only for a quiesced job, so
    every other job's request, and its digest, is unchanged."""
    request = {"job_id": job_id, "snapshot": snapshot}
    if fence is not None:
        request["fence"] = fence
    return request


def validate_spec(command_script: str) -> dict:
    try:
        spec = json.loads(command_script)
    except (ValueError, TypeError) as exc:
        raise ValueError("command_script must be a Docker JSON spec") from exc
    if isinstance(spec, dict) and spec.get("action") == wake_on_lan.ACTION:
        return wake_on_lan.validate_spec(spec)
    if isinstance(spec, dict) and spec.get("action") == host_key.ACTION:
        return host_key.validate_spec(spec)
    if isinstance(spec, dict) and spec.get("action") == test_run.ACTION:
        return test_run.validate_spec(spec)
    if isinstance(spec, dict) and spec.get("action") == compose_secrets.ACTION:
        return compose_secrets.validate_spec(spec)
    if isinstance(spec, dict) and spec.get("action") == CONFIG_ACTION:
        return validate_config_spec(spec)
    if isinstance(spec, dict) and spec.get("action") == APP_CONFIG_ACTION:
        return validate_app_spec(spec)
    if isinstance(spec, dict) and spec.get("action") == TAGGED_CONFIG_ACTION:
        return validate_tagged_spec(spec)
    if isinstance(spec, dict) and spec.get("action") == DEV_CONFIG_ACTION:
        return validate_dev_spec(spec)
    if isinstance(spec, dict) and spec.get("action") == PLAN_ACTION:
        return validate_plan_spec(spec)
    if isinstance(spec, dict) and spec.get("action") == sequence.ACTION:
        return sequence.validate_spec(spec)
    if isinstance(spec, dict) and spec.get("action") in IMAGE_ACTIONS:
        return validate_image_spec(spec)
    if isinstance(spec, dict) and spec.get("action") == REMOVE_ACTION:
        return validate_remove_spec(spec)
    if is_release_spec(spec):
        return validate_release_spec(spec)
    if is_freeze_spec(spec):
        return validate_freeze_spec(spec)
    allowed = {"action", "container_name", "container_name_from_arg", "compose_project",
               "compose_service", "compose_service_from_arg", "stop_grace_seconds", "runtime_source",
               "import_preflight", *RESTART_HEALTH_KEYS}
    if not isinstance(spec, dict) or set(spec) - allowed:
        raise ValueError("Docker spec must be an object with supported fields only")
    if not isinstance(spec.get("action"), str) or spec["action"] not in SUPPORTED_ACTIONS:
        raise ValueError("unsupported Docker action")
    validate_restart_health(spec)  # TASK-1697: optional post-action health probe
    validate_runtime_source(spec)
    if "import_preflight" in spec:
        if spec["action"] != "restart":
            raise ValueError("import_preflight applies to restart only")
        import_preflight.validate(spec["import_preflight"])
    for k, v in spec.items():
        if k in RESTART_HEALTH_KEYS or k in ("runtime_source", "import_preflight"):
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


def _stored_pull_auth() -> dict | None:
    """ghcr.io pull credential from the encrypted CredentialStore (TASK-997),
    or, in the reconciler (no master key, TASK-2386), the app's export."""
    from . import secret_exports

    if secret_exports.read_dir() is not None:
        return secret_exports.read_pull_auth()
    return GhcrPullAdapter(Config()).pull_auth()


class DockerExecutor(Executor):
    def __init__(self, *, client_factory=None, worker_image: str | None = None,
                 receipt_volume: str | None = None, receipt_root: str | None = None,
                 pull_auth=None, render_api_factory=None):
        self._client_factory = client_factory
        self._client = None
        self._own = None  # The ops service's own container identity (S4c).
        # TASK-1518: the sealed Compose renderer speaks the worker's stdlib
        # Docker API (attach before start); injectable in tests.
        self._render_api_factory = render_api_factory or (lambda: DockerAPI(60))
        self.worker_image = worker_image or os.getenv("LLM_BAWT_OPS_WORKER_IMAGE", "")
        self.receipt_volume = receipt_volume or os.getenv("LLM_BAWT_OPS_RECEIPT_VOLUME", "")
        self.receipt_root = receipt_root or os.getenv("LLM_BAWT_OPS_RECEIPT_ROOT", "/var/lib/llm-bawt-ops")
        # TASK-997: release images are pulled HERE (deploy preflight) with the
        # DB-stored ghcr-pull credential; the worker never holds one.
        self._pull_auth = pull_auth or _stored_pull_auth
        self._pulls: dict[str, Future] = {}  # Release image downloads by ref.
        # TASK-1169 S4: the worker runtime. Isolated mode is the container
        # launcher; process mode runs the same pinned worker code as a bounded
        # child of this service. Job-level request/receipt handling stays here.
        self._launchers = {
            EXECUTION_ISOLATED: ContainerLauncher(
                client=lambda: self.client, get_worker=lambda name: self._get_worker(name)),
            EXECUTION_PROCESS: ProcessLauncher(client=lambda: self.client),
        }

    def supported_execution_modes(self):
        return frozenset(self._launchers)

    def process_health(self) -> tuple[int, int, float | None, bool]:
        """The reconciler's own live child count, slot cap and interpreter pin.

        The reconciler loop verifies its own image via Docker; the health HTTP
        handler receives only the published sample and never touches Docker.
        """
        launcher = self._launchers[EXECUTION_PROCESS]
        live, oldest = launcher.child_stats()
        return live, worker_concurrency(), oldest, launcher.interpreter_pinned()

    def _launcher_for(self, snapshot):
        try:
            mode = snapshot_execution_mode(snapshot, self.kind())
        except ValueError as exc:
            raise ExecutorError(str(exc)) from exc
        launcher = self._launchers.get(mode)
        if launcher is None:
            raise ExecutorError(f"execution_mode {mode!r} is not available on this executor")
        return launcher

    def kind(self):
        return "docker"

    @property
    def client(self):
        if self._client is None:
            if self._client_factory:
                self._client = self._client_factory()
            else:
                import docker
                self._client = docker.from_env(timeout=15)
        return self._client

    def execution_settings(self, spec=None, execution_mode=None):
        settings = {"worker_image": self.worker_image, "receipt_volume": self.receipt_volume,
                    "receipt_root": self.receipt_root}
        if execution_mode is None:
            return settings
        launcher = self._launchers.get(execution_mode)
        if launcher is None:
            raise ExecutorError(f"execution_mode {execution_mode!r} is not available on this executor")
        self._check_prerequisites(settings)
        return {**settings, **launcher.execution_settings(settings)}

    def inspect_target_image(self, spec):
        try:
            return self.client.containers.get(spec["container_name"]).attrs["Image"]
        except Exception as exc:
            raise ExecutorError(f"cannot inspect deploy target {spec['container_name']}: {exc}") from exc

    def local_image(self, image_id):
        try:
            attrs = self.client.images.get(image_id).attrs
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                raise ExecutorError("image_not_local: the requested image is not on this daemon") from exc
            raise ExecutorError(f"cannot inspect local image: {type(exc).__name__}") from exc
        if attrs.get("Id") != image_id:
            raise ExecutorError("image_not_local: the daemon resolved a different image")
        return attrs

    def inspect_target_health(self, spec):
        try:
            target = self.client.containers.get(spec["container_name"])
            target.reload()
            return ((target.attrs.get("State") or {}).get("Health") or {}).get("Status") or "unknown"
        except Exception as exc:
            raise ExecutorError(f"cannot inspect deploy target health {spec['container_name']}: {exc}") from exc

    def _require_worker_label(self, settings, label, *, missing, unverifiable, missing_error=ExecutorError):
        """The configured immutable worker image proves a capability by label."""
        try:
            worker = self.client.images.get(settings["worker_image"])
            labels = worker.attrs.get("Config", {}).get("Labels") or {}
            if labels.get(label) != "1":
                raise missing_error(missing)
        except ExecutorError:
            raise
        except Exception as exc:
            raise ExecutorError(unverifiable) from exc

    def check_quiesce_fence(self, settings):
        # The worker runs from its image, not the bind-mounted source: an image
        # built before the fence would start a quiesced job after its hold.
        self._require_worker_label(
            settings, QUIESCE_FENCE_LABEL,
            missing=("configured immutable ops worker does not enforce the quiesce start fence; "
                     "rebuild the worker image and repin LLM_BAWT_OPS_WORKER_IMAGE first"),
            unverifiable="cannot verify quiesce fence support of the ops worker",
            missing_error=QuiesceFenceUnsupported)

    def check_spec_capabilities(self, spec):
        self._check_spec_capabilities(self.execution_settings(spec), spec)

    def _check_spec_capabilities(self, settings, spec):
        for label in spec_capability_labels(spec):
            self._require_worker_label(
                settings, label,
                missing=(f"configured immutable ops worker lacks {label}; "
                         "rebuild the worker image and repin LLM_BAWT_OPS_WORKER_IMAGE first"),
                unverifiable="cannot verify the capabilities of the ops worker")

    def _check_config_worker(self, settings, action=CONFIG_ACTION, extra=()):
        """The worker image carries the renderer, the reconciler and the deploy
        drift guard. An older one would deploy without the guard."""
        try:
            for label in (*CONFIG_WORKER_LABELS[action], *extra):
                self._require_worker_label(
                    settings, label,
                    missing=(f"configured immutable ops worker lacks {label}; "
                             "rebuild the worker image and repin LLM_BAWT_OPS_WORKER_IMAGE first"),
                    unverifiable="cannot verify the config-reconcile capability of the ops worker")
        except ExecutorError as exc:
            raise ConfigCheckError("config_reconcile_unavailable", f"config_reconcile_unavailable: {exc}") from exc

    def ensure_renderer_image(self, spec):
        """The digest-pinned renderer must be on the daemon: workers never pull
        and have no network. A public image, so the pull is anonymous."""
        ref = spec["compose_config"]["renderer_image"]
        try:
            self.client.images.get(ref)
            return
        except Exception as exc:
            if getattr(exc, "status_code", None) != 404:
                raise ExecutorError(f"cannot inspect the Compose renderer image: {exc}") from exc
        try:
            self.client.images.pull(ref)
        except Exception as exc:
            raise ConfigCheckError("renderer_image_missing",
                                   f"renderer_image_missing: pinned Compose renderer pull failed: {exc}") from exc

    def require_renderer_image(self, spec):
        """Inspect-only: the renderer must already be on the daemon. A removal
        never causes an image pull (TASK-1439 T2c r1 B1); an operator or a
        deploy/config check that pulls the same digest puts it there."""
        ref = spec["compose_config"]["renderer_image"]
        try:
            self.client.images.get(ref)
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                raise ConfigCheckError("renderer_image_missing",
                                       "renderer_image_missing: the pinned Compose renderer is not on the "
                                       "daemon; removal never pulls it") from None
            raise ExecutorError(f"cannot inspect the Compose renderer image: {exc}") from exc

    def _config_inputs(self, spec):
        """(renderer, container attrs, image attrs) after every prerequisite."""
        settings = self.execution_settings(spec)
        self._check_prerequisites(settings)
        self._check_config_worker(settings, spec["action"], extra=spec_capability_labels(spec))
        self.ensure_renderer_image(spec)
        try:
            target = self.client.containers.get(spec["container_name"])
            target.reload()
            image = self.client.images.get(target.attrs["Image"])
        except Exception as exc:
            raise ExecutorError(f"cannot inspect config target {spec['container_name']}") from exc
        renderer = ComposeRenderer(self._render_api_factory(), spec, tag="app" + os.urandom(4).hex())
        return renderer, target.attrs, image.attrs

    def _image_tag_moved(self, tag, image):
        """TASK-1474: does the Compose tag still name the running image? Shown
        to the approver only; the worker swaps by image ID either way."""
        try:
            return self.client.images.get(tag).attrs["Id"] != image["Id"]
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                return True
            raise ExecutorError(f"cannot inspect the Compose image tag {tag}") from exc

    def config_approval(self, spec):
        return self.config_bind(spec)[0]

    def config_bind(self, spec):
        """``(binding, desired, container attrs)``. A service plan (TASK-1476)
        also reads the desired env names and the running Config.Env, which
        stay in this process: approval derives names from them, never values."""
        renderer, container, image = self._config_inputs(spec)
        try:
            if spec["action"] == APP_CONFIG_ACTION:
                checker = SourceChecker(self._render_api_factory(), spec["compose_config"]["renderer_image"],
                                        tag="src" + os.urandom(4).hex())
                binding, desired = app_config_binding(spec, container, image, renderer, source_checker=checker,
                                                      tag_moved=lambda tag: self._image_tag_moved(tag, image))
                if uses_process_profile(desired):
                    # TASK-1476: an older worker would refuse it mid-job; refuse first.
                    self._check_config_worker(self.execution_settings(spec), spec["action"],
                                              extra=(PROCESS_PROFILE_LABEL,))
                if "gpu" in desired:
                    # TASK-1844: an older worker would refuse the GPU keys mid-job.
                    self._check_config_worker(self.execution_settings(spec), spec["action"],
                                              extra=(GPU_PROFILE_LABEL,))
                if "image_swap" in spec:
                    # TASK-2299: an older worker would recreate on the SAME image.
                    self._check_config_worker(self.execution_settings(spec), spec["action"],
                                              extra=(IMAGE_SWAP_LABEL,))
                profile = app_profile(spec)
            elif spec["action"] == TAGGED_CONFIG_ACTION:
                checker = (SourceChecker(self._render_api_factory(), spec["compose_config"]["renderer_image"],
                                         tag="src" + os.urandom(4).hex()) if source_guarded(spec) else None)
                binding, desired = tagged_config_binding(spec, container, image, renderer, source_checker=checker,
                                                         tag_moved=lambda tag: self._image_tag_moved(tag, image))
                profile = PINNED_PROCESS_PROFILE
            elif spec["action"] == DEV_CONFIG_ACTION:
                binding, desired = dev_config_binding(spec, container, image, renderer,
                                                      tag_moved=lambda tag: self._image_tag_moved(tag, image))
                profile = DEV_PROFILE
            else:
                binding, desired = config_binding(spec, container, image, renderer)
                profile = selected_profile(spec["compose_config"])
            if needs_init_memory_worker(desired, profile, binding.get("drift") or ()):
                # TASK-2088: likewise for init and the memory cap.
                self._check_config_worker(self.execution_settings(spec), spec["action"],
                                          extra=(INIT_MEMORY_PROFILE_LABEL,))
            if needs_cgroup_parent_worker(desired, binding.get("drift") or ()):  # TASK-2076
                self._check_config_worker(self.execution_settings(spec), spec["action"],
                                          extra=(CGROUP_PARENT_PROFILE_LABEL,))
            if needs_dns_worker(desired, binding.get("drift") or ()):  # TASK-2171
                self._check_config_worker(self.execution_settings(spec), spec["action"],
                                          extra=(DNS_PROFILE_LABEL,))
            if needs_read_only_worker(desired, binding.get("drift") or ()):  # TASK-2406
                self._check_config_worker(self.execution_settings(spec), spec["action"],
                                          extra=(READ_ONLY_PROFILE_LABEL,))
            return binding, desired, container
        except ComposeError as exc:  # fixed code and names only
            raise ConfigCheckError(exc.code, f"config target cannot be bound: {exc}") from exc
        except (ValueError, KeyError) as exc:
            raise ExecutorError(f"config target cannot be bound: {exc}") from exc

    def probe(self, container_name, argv):
        """Stdout of a fixed probe argv run in a running target (TASK-1476).
        The probe line carries booleans and closed codes only; stderr is dropped."""
        try:
            result = self.client.containers.get(container_name).exec_run(argv, stdout=True, stderr=False)
        except Exception as exc:
            raise ExecutorError(f"cannot run the probe in {container_name}: {type(exc).__name__}") from exc
        if result.exit_code != 0:  # the probes always exit 0 (TASK-1476 r1 B1)
            raise ExecutorError(f"the probe in {container_name} exited {result.exit_code}")
        return (result.output or b"").decode(errors="replace")

    def config_check(self, spec, image_ref=None):
        if not spec.get("compose_config"):
            raise ConfigCheckError("config_check_unconfigured",
                                   "deploy spec declares no compose_config; the drift guard cannot run")
        renderer, container, image = self._config_inputs(spec)
        profile = selected_profile(spec["compose_config"])
        try:
            result = evaluate(spec, container, image, renderer, image_ref or container["Config"].get("Image", ""),
                              profile)
        except ComposeError as exc:
            raise ConfigCheckError(exc.code, f"compose config check failed: {exc}") from exc
        except (ValueError, KeyError) as exc:
            raise ExecutorError(f"compose config check failed: {exc}") from exc
        if needs_init_memory_worker(result["desired"], profile, result["drift"]):
            # TASK-2088: the image deploy's worker re-checks with its own parser.
            self._check_config_worker(self.execution_settings(spec), spec["action"],
                                      extra=(INIT_MEMORY_PROFILE_LABEL,))
        if needs_cgroup_parent_worker(result["desired"], result["drift"]):  # TASK-2076
            self._check_config_worker(self.execution_settings(spec), spec["action"],
                                      extra=(CGROUP_PARENT_PROFILE_LABEL,))
        if needs_dns_worker(result["desired"], result["drift"]):  # TASK-2171
            self._check_config_worker(self.execution_settings(spec), spec["action"],
                                      extra=(DNS_PROFILE_LABEL,))
        if needs_read_only_worker(result["desired"], result["drift"]):  # TASK-2406
            self._check_config_worker(self.execution_settings(spec), spec["action"],
                                      extra=(READ_ONLY_PROFILE_LABEL,))
        if result["drift"]:
            raise ConfigCheckError("config_drift", (
                "config_drift: the running target differs from its Compose service ("
                + ", ".join(result["drift"]) + "); run the config reconcile operation first"))

    def _check_remove_worker(self, settings):
        self._require_worker_label(
            settings, REMOVE_WORKER_LABEL,
            missing=(f"configured immutable ops worker lacks {REMOVE_WORKER_LABEL}; "
                     "rebuild the worker image and repin LLM_BAWT_OPS_WORKER_IMAGE first"),
            unverifiable="cannot verify the container-remove capability of the ops worker")

    def remove_approval(self, spec, args):
        """TASK-1439 T2c: every removal refusal, read-only, before an approval card."""
        settings = self.execution_settings(spec)
        self._check_prerequisites(settings)
        self._check_remove_worker(settings)
        self.require_renderer_image(spec)
        try:
            name = target_name(spec, args)
            try:
                target = self.client.containers.get(name)
                target.reload()
            except Exception as exc:
                if getattr(exc, "status_code", None) == 404:
                    raise RemoveRefused("not_found", f"container {name!r} does not exist on this "
                                                     "executor's Docker host") from None
                raise ExecutorError(f"cannot inspect removal target {name!r}") from exc
            renderer = ComposeRenderer(self._render_api_factory(), spec, tag="rm" + os.urandom(4).hex())
            return removal_binding(spec, name, target.attrs, renderer)
        except RemoveRefused as exc:
            raise ConfigCheckError(exc.code, str(exc)) from exc

    def host_key_fingerprint(self, spec):
        """SHA256 fingerprint of the key container's bot public key; read-only."""
        return host_key.fingerprint(host_key.parse_public_key(self.host_key_public_key(spec))[1])

    def host_key_public_key(self, spec):
        """The key container's validated bot public key line; read-only."""
        try:
            result = self.client.containers.get(spec["key_container"]).exec_run(
                ["cat", "--", host_key.KEY_PATH + ".pub"], stdout=True, stderr=False)
        except Exception as exc:
            raise ExecutorError("cannot read the bot public key") from exc
        if result.exit_code != 0:
            raise ExecutorError("the key container has no bot public key")
        try:
            kind, blob = host_key.parse_public_key(result.output.decode(errors="replace"))[:2]
        except ValueError as exc:
            raise ExecutorError(str(exc)) from exc
        return f"{kind} {blob}"

    def check_target(self, spec, args):
        if spec.get("action") == host_key.ACTION:
            host_key.validate_spec(spec)
            if set(args or {}) != {"host_id"}:
                raise ExecutorError("host_key takes exactly host_id")
            self.check_spec_capabilities(spec)
            return
        if spec.get("action") == wake_on_lan.ACTION:
            wake_on_lan.validate_spec(spec)
            if args:
                raise ExecutorError("wake_on_lan accepts no caller arguments")
            self.check_spec_capabilities(spec)
            return
        if spec.get("action") == test_run.ACTION:
            try:
                test_run.validate_args(test_run.validate_spec(spec), args or {})
            except ValueError as exc:
                raise ExecutorError(str(exc)) from exc
            self.check_spec_capabilities(spec)
            return
        if spec.get("action") == compose_secrets.ACTION:
            compose_secrets.validate_spec(spec)
            if args:
                raise ExecutorError("compose_secrets_write accepts no caller arguments")
            self.check_spec_capabilities(spec)
            return
        # TASK-1002: this executor only reaches its own Docker daemon. A target
        # that lives on another host (e.g. Unraid) must fail HERE, before an
        # approval card, not as a 404 after a human approved it.
        name, filters = target_selector(spec, args)
        try:
            if name is not None:
                self.client.containers.get(name)
                return
            rows = self.client.containers.list(all=True, filters=filters)
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                raise ExecutorError(
                    f"target container {name!r} does not exist on this executor's Docker host") from exc
            raise ExecutorError(f"cannot inspect target container: {exc}") from exc
        matches = [row for row in rows if not is_ops_worker(row.labels)]
        if len(matches) != 1:
            raise ExecutorError(
                f"compose selector {filters['label']} matched {len(matches)} containers on this "
                "executor's Docker host, expected one")

    def runtime_source_approval(self, spec, args):
        self._check_spec_capabilities(self.execution_settings(spec), spec)
        selected = selected_runtime_spec(spec, args)
        if selected is None:
            return None
        # TASK-3494: never change the ops tables under the pinned reconciler (the entrypoint
        # verified its image against this pin and repo).
        lag = reconciler_migration_lag(selected, args.get("expected_runtime_sha") or "",
                                       pinned=os.environ.get("LLM_BAWT_OPS_RECONCILER_SOURCE_SHA", ""),
                                       repo=os.environ.get("LLM_BAWT_OPS_GATE_REPOSITORY", ""))
        if lag:
            raise ConfigCheckError("reconciler_stale", lag)
        name, filters = target_selector(spec, args)
        try:
            if name is not None:
                target = self.client.containers.get(name)
            else:
                matches = [row for row in self.client.containers.list(all=True, filters=filters)
                           if not is_ops_worker(row.labels)]
                if len(matches) != 1:
                    raise ValueError("runtime source selector must resolve exactly one container")
                target = matches[0]
            target.reload()
            binding = bind_runtime_source(self._render_api_factory(), spec, args, target.attrs,
                                          tag="rt" + os.urandom(4).hex())
        except ComposeError as exc:
            raise ConfigCheckError(exc.code, str(exc)) from exc
        except (KeyError, ValueError) as exc:
            raise ExecutorError(f"cannot bind runtime source: {exc}") from exc
        # A break-glass (allow_dirty) restart binds uncommitted bytes. A database
        # migrated by them is newer than every commit, so no landed app starts on it.
        dirty = dirty_migrations(selected, binding)
        if dirty:
            raise ConfigCheckError("reconciler_stale", (
                f"uncommitted {MIGRATIONS}/ changes ({', '.join(dirty[:5])}) would migrate the database "
                "past every landed commit; commit and land them first"))
        return binding

    def self_target(self, snapshot):
        return classify_self_target(snapshot, own=self._own_identity, inspect=self._container_identity)

    def sequence_target(self, snapshot):
        """Resolve every arg-bearing selector to the exact approved container."""
        spec, args = snapshot["spec"], snapshot["resolved_args"]
        try:
            if spec["action"] in ("restart", "start"):
                name, filters = target_selector(spec, args)
                rows = ([self.client.containers.get(name)] if name else
                        [row for row in self.client.containers.list(all=True, filters=filters)
                         if not is_ops_worker(row.labels)])
                if len(rows) != 1:
                    raise ValueError("sequence selector must match exactly one target")
                target = rows[0]
            else:
                target = self.client.containers.get(spec["container_name"])
            target.reload()
            labels = target.labels or {}
            service = labels.get("com.docker.compose.service", "")
            if (is_ops_worker(labels) or not labels.get("com.docker.compose.project") or not service
                    or service == "redis" or service.startswith("house-")):
                raise ValueError("sequence target is protected or lacks a complete Compose identity")
            return {"id": target.id, "name": target.name.lstrip("/")}
        except Exception as exc:
            raise ExecutorError(f"cannot bind sequence target ({type(exc).__name__})") from exc

    def _own_identity(self):
        """The ops service's own container, read once: its full ID cannot
        change while this process lives. A failed read is not cached."""
        if self._own is None:
            owner = os.getenv("LLM_BAWT_OPS_APP_CONTAINER") or os.getenv("HOSTNAME", "")
            if not owner:
                raise SelfTargetError(SELF_IDENTITY_UNKNOWN, "no LLM_BAWT_OPS_APP_CONTAINER or HOSTNAME to look up")
            try:
                container = self.client.containers.get(owner)
                own = ContainerIdentity.from_labels(container.id, container.labels)
            except Exception as exc:
                raise SelfTargetError(SELF_IDENTITY_UNKNOWN, f"cannot inspect own container: {exc}") from exc
            if not is_full_container_id(own.container_id):
                raise SelfTargetError(SELF_IDENTITY_UNKNOWN, "own container reports no full ID")
            self._own = own
        return self._own

    def _container_identity(self, name):
        try:
            container = self.client.containers.get(name)
            return ContainerIdentity.from_labels(container.id, container.labels)
        except Exception as exc:
            raise SelfTargetError(SELF_TARGET_UNVERIFIABLE, f"cannot inspect target container {name!r}: {exc}") from exc

    def target_compose_identity(self, spec, args):
        try:
            name = spec.get("container_name") or target_selector(spec, args)[0]
        except (KeyError, TypeError) as exc:
            raise ExecutorError(f"cannot resolve the target container: {exc}") from exc
        if not name:
            raise ExecutorError("spec names no container to inspect")
        try:
            labels = self.client.containers.get(name).labels or {}
        except Exception as exc:
            raise ExecutorError(f"cannot inspect target container {name!r}: {exc}") from exc
        return labels.get("com.docker.compose.project"), labels.get("com.docker.compose.service")

    def available(self):
        return self.readiness() is None

    def readiness(self):
        try:
            self._check_prerequisites(self.execution_settings())
            return None
        except ExecutorError as exc:
            return str(exc)

    def preflight(self, snapshot):
        if is_release_spec(snapshot.get("spec")):
            raise ExecutorError("release orchestration specs run only on the release executor")
        launcher = self._launcher_for(snapshot)
        self._check_prerequisites(snapshot["execution"])
        launcher.preflight(snapshot["execution"])
        action = snapshot["spec"].get("action")
        if action == wake_on_lan.ACTION:
            try:
                wake_on_lan.validate_budget(snapshot["spec"], snapshot["execution"]["timeout_seconds"])
            except ValueError as exc:
                raise ExecutorError(str(exc)) from exc
        if action == host_key.ACTION:
            try:
                host_key.validate_budget(snapshot["execution"]["timeout_seconds"])
                host_key.validate_target(snapshot.get("host_key"))
            except ValueError as exc:
                raise ExecutorError(str(exc)) from exc
        if action == REMOVE_ACTION:
            self._check_remove_worker(snapshot["execution"])
        if action in CONFIG_CHECKED_ACTIONS:
            self._check_config_worker(snapshot["execution"], action)
        # TASK-1801: every action, rollback included.
        self._check_spec_capabilities(snapshot["execution"], snapshot["spec"])
        if action == sequence.ACTION:
            sequence.validate_binding(snapshot)
            for child in sequence.snapshots(snapshot):
                self.preflight(child)
        if has_restart_health(snapshot["spec"]):
            # TASK-1697: an older worker would reject the health fields mid-job
            # or, worse, skip the probe; refuse before dispatch instead.
            self._require_worker_label(
                snapshot["execution"], RESTART_HEALTH_LABEL,
                missing=(f"configured immutable ops worker lacks {RESTART_HEALTH_LABEL}; "
                         "rebuild the worker image and repin LLM_BAWT_OPS_WORKER_IMAGE first"),
                unverifiable="cannot verify the restart-health capability of the ops worker")
        if snapshot.get("quiesce"):
            self.check_quiesce_fence(snapshot["execution"])
        # TASK-1169 S4c: a self-target the mode cannot survive, after the cheap
        # capability refusals and before any image pull, slot or spawn.
        self.self_target(snapshot)
        if action == REMOVE_ACTION:
            # The worker re-renders and re-checks every refusal under the lock.
            self.require_renderer_image(snapshot["spec"])
        if action in CONFIG_CHECKED_ACTIONS:
            # Cheap prerequisites only. The worker re-renders and compares under
            # the target lock; rendering here would churn renderer containers on
            # every reconcile tick of a job queued behind a prerequisite.
            for target in (snapshot.get("plan") or {}).get("targets") or [snapshot]:
                self.ensure_renderer_image(target["spec"])
        if action == DEPLOY_ACTION:
            self.ensure_release_image(snapshot["release"]["image_ref"])

    def ensure_release_image(self, ref):
        """Have the approved ``repo@digest`` locally. Idempotent and touches no
        container, so a failure leaves the job QUEUED with a visible reason. The
        worker still re-verifies RepoDigest and release labels before any swap.

        An absent image downloads on its own thread: this runs in the only job
        loop, where a large download would hold up every other job and trip the
        silence watchdog. Each preflight raises ``ReleaseImagePulling`` until
        the download ends; a failed one is reported once, then tried again."""
        pull = self._pulls.get(ref)
        if pull is not None:
            if not pull.done():
                raise ReleaseImagePulling("downloading the release image")
            del self._pulls[ref]
            if (exc := pull.exception()) is not None:
                # Docker errors carry the registry message, never the credential.
                raise ExecutorError(f"release image pull failed: {exc}") from exc
        try:
            self.client.images.get(ref)
            return
        except Exception as exc:
            if getattr(exc, "status_code", None) != 404:
                raise ExecutorError(f"cannot inspect release image: {exc}") from exc
        try:
            auth = self._pull_auth()
        except Exception as exc:  # noqa: BLE001 - DB/key trouble is a prerequisite, not a crash
            raise ExecutorError(f"registry pull credential unavailable: {type(exc).__name__}") from exc
        if not auth:
            raise ExecutorError("connect the ghcr-pull provider credential (Providers: GitHub container registry pull)")
        self._pulls[ref] = pull = Future()
        Thread(target=self._pull_release_image, args=(ref, auth, pull), name="ops-image-pull", daemon=True).start()
        raise ReleaseImagePulling("downloading the release image")

    def _pull_release_image(self, ref, auth, pull):
        try:
            self.client.images.pull(ref, auth_config=auth)
        except Exception as exc:  # noqa: BLE001 - reported by the next preflight
            pull.set_exception(exc)
        else:
            pull.set_result(None)

    def _check_prerequisites(self, settings):
        """Settings + daemon reachability; every failure is an ExecutorError."""
        try:
            self._check_settings(settings)
            self.client.ping()
        except ExecutorError:
            raise
        except Exception as exc:
            raise ExecutorError(f"Docker worker prerequisites unavailable: {exc}") from exc

    def _check_settings(self, settings):
        image = settings.get("worker_image", "")
        if not re.fullmatch(r"(?:sha256:|[^\s]+@sha256:)[0-9a-f]{64}", image):
            raise ExecutorError("configure LLM_BAWT_OPS_WORKER_IMAGE as immutable image ID or digest")
        volume = settings.get("receipt_volume", "")
        root = settings.get("receipt_root", "")
        if not volume or not root or not Path(root).is_absolute():
            raise ExecutorError("configure a dedicated Docker receipt volume and absolute app mount path")
        # Never let Docker implicitly create a misspelled volume. Deployment must
        # mount this SAME named volume at receipt_root in the app.
        self.client.volumes.get(volume)
        self.client.images.get(image)  # No implicit pull at dispatch time.
        if not Path(root).is_dir():
            raise ExecutorError("receipt volume is not mounted at configured app path")
        owner = os.getenv("LLM_BAWT_OPS_APP_CONTAINER") or os.getenv("HOSTNAME", "")
        if not owner:
            raise ExecutorError("cannot identify submitting container to verify receipt mount")
        mounts = self.client.containers.get(owner).attrs.get("Mounts", [])
        if not any(m.get("Type") == "volume" and m.get("Name") == volume and
                   m.get("Destination") == root and m.get("RW") for m in mounts):
            raise ExecutorError("configured receipt path is not the configured writable named volume in this container")

    worker_name = staticmethod(container_worker_name)

    def _get_worker(self, name):
        try:
            return self.client.containers.get(name)
        except Exception as exc:
            if getattr(exc, "status_code", None) == 404:
                return None
            raise

    def reap_finished_workers(self, is_finished, *, limit: int = 50) -> int:
        """Remove stopped per-job worker containers whose job is finished.

        The durable receipt and the job ledger are the record; the exited
        container is not. Only a stopped container that carries a valid ops
        job label matching its deterministic name, and whose job the ledger
        reports terminal, is removed. Anything else (running, created, an
        unknown or still-active job) stays. Returns the number removed."""
        removed = 0
        workers = self.client.containers.list(
            all=True, filters={"label": OPS_JOB_LABEL, "status": ["exited", "dead"]})
        budget = max(0, limit)
        for worker in workers:
            if budget <= 0:
                break
            job_id = (worker.labels or {}).get(OPS_JOB_LABEL, "")
            try:
                if worker.name != self.worker_name(job_id):
                    continue
            except ExecutorError:
                continue
            if not is_finished(job_id):
                continue
            # Only removal attempts spend the budget, so workers that are never
            # reapable (no ledger row, active job) cannot pin it and starve others.
            budget -= 1
            try:
                worker.remove(v=False, force=False)
                removed += 1
            except Exception as exc:  # noqa: BLE001 - retried on the next sweep
                if getattr(exc, "status_code", None) != 404:
                    logger.warning("ops worker %s not removed: %s", worker.name, exc)
        return removed + self._reap_helpers(limit=limit)

    def _reap_helpers(self, *, limit: int) -> int:
        """Remove helper containers whose creator died before removing them.

        A live creator removes its helper within minutes, so one that stopped,
        or was created and never started, over an hour ago has none. The
        removal is unforced: Docker refuses one that has started since."""
        removed = 0
        helpers = self.client.containers.list(
            all=True, filters={"label": OPS_HELPER_LABEL, "status": ["created", "exited", "dead"]})
        for helper in helpers[:limit]:
            finished = (helper.attrs.get("State") or {}).get("FinishedAt") or ""
            stamp = finished if finished and not finished.startswith("0001-") else helper.attrs["Created"]
            if time.time() - datetime.fromisoformat(stamp).timestamp() < HELPER_MIN_AGE_SECONDS:
                continue
            try:
                helper.remove(v=True, force=False)
                removed += 1
            except Exception as exc:  # noqa: BLE001 - retried on the next sweep
                if getattr(exc, "status_code", None) != 404:
                    logger.warning("ops helper %s not removed: %s", helper.name, exc)
        return removed

    def dispatch(self, *, job_id: str, snapshot: dict, fence: dict | None = None, **_kwargs):
        self.worker_name(job_id)
        self.preflight(snapshot)
        directory = Path(snapshot["execution"]["receipt_root"]) / job_id
        directory.mkdir(mode=0o700, exist_ok=True)
        with (directory / "submission.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if (directory / ABANDONED).exists():
                raise ExecutorError("submission abandoned by recovery; never replay")
            if (directory / "receipt.json").exists():
                # A reaped worker leaves no container; its receipt still proves
                # the job ran. Never create a replacement worker for it.
                raise ExecutorError("worker receipt already exists; never replay")
            return self._dispatch_locked(job_id=job_id, snapshot=snapshot, fence=fence)

    def _dispatch_locked(self, *, job_id: str, snapshot: dict, fence: dict | None = None):
        settings = snapshot["execution"]
        try:
            self._check_settings(settings)
            directory = Path(settings["receipt_root"]) / job_id
            directory.mkdir(mode=0o700, exist_ok=True)
            request = worker_request(job_id, snapshot, fence)
            raw = canonical_json(request).encode()
            path = directory / "request.json"
            # Create immutable request using hard-link publication (no overwrite
            # or partially written destination), then fsync its directory.
            if not path.exists():
                temp = directory / f"request.{os.getpid()}.{os.urandom(8).hex()}.tmp"
                with temp.open("xb") as stream:
                    stream.write(raw)
                    stream.flush()
                    os.fsync(stream.fileno())
                try:
                    os.link(temp, path)
                except FileExistsError:
                    pass
                finally:
                    temp.unlink()
                fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
            if path.read_bytes() != raw:
                raise ExecutorError("immutable request conflict")
            digest = hashlib.sha256(raw).hexdigest()
            name = self._launcher_for(snapshot).launch(job_id=job_id, settings=settings, directory=directory, digest=digest)
            return DispatchResult(name, str(directory / "receipt.json"))
        except ExecutorError:
            raise
        except Exception as exc:
            raise ExecutorError(f"Docker worker submission uncertain: {exc}") from exc

    def reconcile(self, *, job_id: str, snapshot: dict, output_tail_bytes=4096,
                  fence: dict | None = None, **_kwargs):
        self.worker_name(job_id)
        root = Path(snapshot["execution"]["receipt_root"])
        if not root.is_dir():
            raise ExecutorError("receipt mount unavailable; cannot determine worker outcome")
        directory = root / job_id
        directory.mkdir(mode=0o700, exist_ok=True)
        with (directory / "submission.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return ReconcileResult(None)
            return self._reconcile_locked(job_id=job_id, snapshot=snapshot,
                                          output_tail_bytes=output_tail_bytes, fence=fence)

    @staticmethod
    def _refuse_recovery_start(path, job_id, digest, exc: RecoveryRefused):
        """A recovery start refused by the self-target check, never retried.

        With no earlier start attempt nothing ran: the job ends failed, and the
        terminal receipt makes every later reconcile read that outcome. After an
        earlier attempt that start may still run: exactly an unconfirmed start,
        the job ends lost with side effects unknown and is not replayed (the
        launcher already published the :data:`ABANDONED` fence). As on every
        lost path, a receipt that earlier start might write later is not
        imported: lost is terminal for the service."""
        error = f"recovery start refused: {exc}"
        if exc.prior_attempt:
            return ReconcileResult("lost", error=f"{error}; an earlier start may still run; "
                                                 "side effects unknown, not replayed")
        finished = utcnow()
        atomic_json(path, {"job_id": job_id, "request_hash": digest, "state": "failed", "exit_code": None,
                           "accepted_at": None, "started_at": None, "finished_at": finished,
                           "side_effect_unknown": False, "output_tail": None, "error": error})
        return ReconcileResult("failed", error=error, finished_at=finished)

    def _diagnostics(self, snapshot, directory, output_tail_bytes):
        """The launcher's own evidence for a worker with no terminal receipt, tail-capped."""
        text = self._launcher_for(snapshot).diagnostics(directory)
        return text.encode()[-max(1, output_tail_bytes):].decode(errors="replace") if text else None

    def _reconcile_locked(self, *, job_id: str, snapshot: dict, output_tail_bytes=4096,
                          fence: dict | None = None):
        directory = Path(snapshot["execution"]["receipt_root"]) / job_id
        digest = hashlib.sha256(canonical_json(worker_request(job_id, snapshot, fence)).encode()).hexdigest()
        is_sequence = snapshot.get("spec", {}).get("action") == sequence.ACTION
        try:
            receipt = None
            path = directory / "receipt.json"
            if path.exists():
                if path.stat().st_size > 4 * 1024 * 1024:
                    raise ExecutorError("oversized worker receipt")
                receipt = json.loads(path.read_text())
                if receipt.get("job_id") != job_id or receipt.get("request_hash") != digest:
                    raise ExecutorError("worker receipt identity conflict")
                state = receipt.get("state")
                if state not in {"accepted", "running", "succeeded", "failed", "lost", "timed_out"}:
                    raise ExecutorError("invalid worker receipt state")
                if state in {"succeeded", "failed", "lost", "timed_out"}:
                    if not receipt.get("finished_at"):
                        raise ExecutorError("terminal worker receipt has no finish timestamp")
                    if state == "succeeded" and receipt.get("exit_code") != 0:
                        raise ExecutorError("invalid success receipt")
                    ledger = sequence.read_ledger(
                        receipt.get("sequence"), snapshot if is_sequence else None)
                    if is_sequence:
                        if state == "succeeded" and (
                                not ledger or ledger["state"] != "succeeded"
                                or any(step["state"] != "succeeded" for step in ledger["steps"])):
                            raise ExecutorError("sequence success requires every durable step result")
                        if not ledger or ledger["state"] in ("pending", "running"):
                            ledger = sequence.interrupted(
                                ledger or sequence.initial_ledger(snapshot), receipt.get("error") or state,
                                unknown=state in ("lost", "timed_out"))
                    return ReconcileResult(state, receipt.get("exit_code"),
                        (receipt.get("output_tail") or "").encode()[-max(1, output_tail_bytes):].decode(errors="replace"),
                        receipt.get("error"), receipt.get("started_at"), receipt.get("finished_at"),
                        sequence=ledger)
            def lost(message, output=None):
                ledger = None
                if is_sequence:
                    ledger = sequence.interrupted(
                        sequence.read_ledger((receipt or {}).get("sequence"), snapshot) or sequence.initial_ledger(snapshot),
                        message)
                return ReconcileResult("lost", output_tail=output, error=message, sequence=ledger)
            try:
                # A recovery start is a dispatch: re-run the self-target check first.
                liveness = self._launcher_for(snapshot).probe(
                    job_id=job_id, directory=directory, digest=digest, settings=snapshot["execution"],
                    revalidate=lambda: self.self_target(snapshot))
            except RecoveryRefused as exc:
                result = self._refuse_recovery_start(path, job_id, digest, exc)
                if is_sequence:
                    result.sequence = sequence.interrupted(
                        sequence.read_ledger((receipt or {}).get("sequence"), snapshot) or sequence.initial_ledger(snapshot),
                        result.error, unknown=result.state == "lost")
                return result
            if liveness is Liveness.MISSING:
                atomic_json(directory / ABANDONED, {"reason": "worker missing during reconciliation"})
                return lost("worker missing; side effects unknown, not replayed")
            if liveness is Liveness.START_UNCONFIRMED:
                return lost("worker start previously attempted without confirmation; not replayed",
                            self._diagnostics(snapshot, directory, output_tail_bytes))
            if liveness is Liveness.DEFERRED:
                return ReconcileResult(None)  # No attempt/receipt: leave the ledger nonterminal.
            if liveness is Liveness.STARTED:
                return ReconcileResult("accepted")
            if liveness is Liveness.EXITED:
                # Receipt publication may have raced our first read, immediately
                # before Docker reported exit. Re-read once after that observation.
                if path.exists():
                    final = json.loads(path.read_text())
                    if final.get("job_id") != job_id or final.get("request_hash") != digest:
                        raise ExecutorError("worker receipt identity conflict")
                    if final.get("state") in {"succeeded", "failed", "lost", "timed_out"}:
                        return self._reconcile_locked(job_id=job_id, snapshot=snapshot,
                                                      output_tail_bytes=output_tail_bytes, fence=fence)
                    receipt = final  # preserve a checkpoint published after the first read
                # Fence it like a missing worker, so its leftover test
                # containers read as finished (TASK-2905).
                atomic_json(directory / ABANDONED, {"reason": "worker exited without terminal receipt"})
                return lost("worker exited without terminal receipt; side effects unknown",
                            self._diagnostics(snapshot, directory, output_tail_bytes))
            if receipt and receipt.get("state") == "running":
                progress = receipt.get("progress")
                return ReconcileResult("running", started_at=receipt.get("started_at"),
                                       progress=progress if isinstance(progress, dict) else None,
                                       sequence=sequence.read_ledger(
                                           receipt.get("sequence"), snapshot if is_sequence else None))
            return ReconcileResult("accepted")
        except ExecutorError:
            raise
        except Exception as exc:
            raise ExecutorError(f"worker reconciliation unavailable: {exc}") from exc
