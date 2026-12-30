"""Digest-bound image deploy / rollback for ONE fixed container. STANDARD LIBRARY ONLY.

Runs inside the one-shot ops worker (TASK-997) next to ``worker.py``; the app
imports only the constants and :func:`parse_deployment` from here. The worker
still has no network, no repository checkout and no shell: every effect is a
Docker Engine API call on the fixed target named by the validated spec, and it
holds no registry credential.

Deploy and rollback share ONE replace path:

  inspect target → (deploy: ``repo@digest`` must already be on the daemon —
  the app pulls it in preflight) → verify image identity →
  (deploy: the running config must equal the rendered Compose service apart
  from the image, TASK-1518, else ``config_drift`` and nothing changes) →
  create clone ``<name>-next-<job8>`` → stop old → rename old ``-prev-<job8>`` →
  rename new to canonical → start → wait for Docker health → verify release
  identity with the row's ``health_probe`` (TASK-1801: an in-container HTTP
  request, or the container's own Docker health plus its image identity) →
  remove old container.

Any failure after the old container is stopped first tries to RESTORE it. A
verified restore is a known outcome (``failed``); anything else is uncertain
(``lost``) with the phase recorded. The deployment record is the JSON
``output_tail`` of the receipt (schema :data:`DEPLOY_SCHEMA`).
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote, urlencode

if __package__:
    from .compose_config import CONFIG_HASH_LABEL, evaluate, selected_profile
    from .compose_render import ComposeError, ComposeRenderer, compose_source
    from .health_probe import DOCKER_HEALTH, HTTP_EXEC, health_facts, http_exec_argv, validate_health_probe
    from .sealed_container import demux_text
    from .service_identity import ComposeServiceRef
else:  # standalone immutable worker
    from compose_config import CONFIG_HASH_LABEL, evaluate, selected_profile
    from compose_render import ComposeError, ComposeRenderer, compose_source
    from health_probe import DOCKER_HEALTH, HTTP_EXEC, health_facts, http_exec_argv, validate_health_probe
    from sealed_container import demux_text
    from service_identity import ComposeServiceRef

DEPLOY_SCHEMA = "llm-bawt.ops.image-deploy/v1"
# TASK-1535: how the old container gives way. ``stop_first`` stops it before
# the new one starts; ``overlap`` starts the new one unrouted and hands over
# the network aliases once it is healthy (no serving gap).
CUTOVER_STOP_FIRST = "stop_first"
CUTOVER_OVERLAP = "overlap"
# TASK-4717: reattaching a network can cut the app's pooled connections, so its
# first health reply afterwards may fail while it reconnects.
REATTACH_SETTLE_SECONDS = 30
CUTOVERS = frozenset({CUTOVER_STOP_FIRST, CUTOVER_OVERLAP})
DEPLOY_ACTION = "deploy_image"
ROLLBACK_ACTION = "rollback_image"
IMAGE_ACTIONS = frozenset({DEPLOY_ACTION, ROLLBACK_ACTION})
CONFIG_FILES_LABEL = "com.docker.compose.project.config_files"
WORKING_DIR_LABEL = "com.docker.compose.project.working_dir"

# Container.Config keys a Compose service may override; when equal to the OLD
# image's value they were inherited and must come from the NEW image instead.
_INHERITABLE = ("Cmd", "Entrypoint", "WorkingDir", "User", "Healthcheck", "ExposedPorts",
                "StopSignal", "Volumes", "Shell", "OnBuild")
_COPIED = ("Domainname", "AttachStdin", "AttachStdout", "AttachStderr", "Tty", "OpenStdin",
           "StdinOnce", "StopTimeout")


def parse_deployment(output_tail: str | None) -> dict | None:
    """Return the deployment record from a receipt/job output, else None."""
    if not output_tail or not output_tail.lstrip().startswith("{"):
        return None
    try:
        value = json.loads(output_tail)
    except ValueError:
        return None
    return value if isinstance(value, dict) and value.get("schema") == DEPLOY_SCHEMA else None


class StepError(RuntimeError):
    """A deployer check whose message is built only from non-secret facts."""


class HealthNotReady(StepError):
    """The health request failed or was not healthy; it may recover. A wrong
    release identity is never this."""


def safe_error(exc: BaseException) -> str:
    """Describe a failure for receipts without echoing external text.

    Docker and transport errors can quote the request they rejected, and a
    create body carries environment values (TASK-1518 r1 B1). Keep only the
    exception type and the Docker HTTP status; StepError messages are ours.
    """
    if isinstance(exc, StepError):
        return str(exc)
    match = re.match(r"Docker HTTP (\d{3})\b", str(exc))
    return f"{type(exc).__name__}: Docker HTTP {match.group(1)}" if match else type(exc).__name__


def release_from_labels(labels: dict | None) -> dict | None:
    labels = labels or {}
    if labels.get("com.bawthub.release.schema") != "1":
        return None
    return {"version": labels.get("org.opencontainers.image.version", ""),
            "source_sha": labels.get("org.opencontainers.image.revision", ""),
            "workflow_run_id": labels.get("com.bawthub.release.workflow-run-id", "")}


class DeployFailed(RuntimeError):
    """Carries the deployment record; ``outcome_known`` means no uncertainty."""

    def __init__(self, message: str, detail: dict, *, outcome_known: bool):
        super().__init__(message)
        detail["error"] = message
        self.detail = detail
        self.outcome_known = outcome_known

    @property
    def output(self) -> str:
        return json.dumps(self.detail, sort_keys=True)


@dataclass(frozen=True)
class Swap:
    """One completed swap: the stopped previous container (renamed
    ``prev``) and the new container now under the canonical name."""

    old_id: str
    new_id: str
    prev: str


class ImageDeployer:
    def __init__(self, api, snapshot: dict, job_id: str, *, lock_root: Path,
                 sleep=time.sleep, clock=time.monotonic, renderer=None):
        self.api = api
        self.prelocked = False
        self._renderer_override = renderer
        self._config_hash = None
        self._declared = None
        # TASK-1801: the Compose source the target is rendered from (relabels
        # an adopted target) and the image ID a docker_health probe requires.
        self._source = None
        self._approved_image_id = None
        self.spec = snapshot["spec"]
        self.snapshot = snapshot
        self.job_id = job_id
        self.lock_root = lock_root
        self.sleep = sleep
        self.clock = clock
        self.name = self.spec["container_name"]
        self.detail = {"schema": DEPLOY_SCHEMA, "job_id": job_id, "target": self.name,
                       "action": "deploy" if self.spec["action"] == DEPLOY_ACTION else "rollback",
                       "phase": "init", "previous": None, "deployed": None,
                       "restored": False, "warnings": [], "error": None}

    # ── entry ────────────────────────────────────────────────────────────
    def run(self) -> str:
        self._require_probe()
        with self._target_lock():
            try:
                self._perform()
            except (DeployFailed, TimeoutError):
                raise
            except Exception as exc:  # noqa: BLE001 - never let external text reach a receipt
                self._fail(f"{self.detail['phase']} failed ({safe_error(exc)})",
                           known=not getattr(self.api, "side_effect_started", False))
        self.detail["phase"] = "done"
        return json.dumps(self.detail, sort_keys=True)

    def _require_probe(self):
        """TASK-1801: verification is the row's declared probe, never a
        built-in port/path. A spec without one refuses before anything."""
        try:
            validate_health_probe(self.spec.get("health_probe"))
        except ValueError as exc:
            self._fail(f"{exc}; nothing changed", known=True)

    @contextmanager
    def _target_lock(self):
        """Hold this target's lock, non-blocking: a busy lock fails known with
        nothing changed."""
        if getattr(self, "prelocked", False):
            yield
            return
        self.lock_root.mkdir(mode=0o700, exist_ok=True)
        with (self.lock_root / f"{self.name}.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self._fail("another deploy/rollback holds this target", known=True)
            yield

    def _perform(self):
        if self.spec["action"] == DEPLOY_ACTION:
            self._deploy()
        else:
            self._rollback()

    def _create_body(self, old, old_image, new_image, ref):
        body = clone_create_body(old, old_image, new_image, ref, self.job_id)
        if self._config_hash:
            # Matches Compose's own hash of the service at this ref, so a later
            # `compose up` sees no drift and does not recreate the target.
            body["Labels"][CONFIG_HASH_LABEL] = self._config_hash
        if self._declared:
            # r1 B2: clone_create_body drops values equal to the OLD image's
            # defaults. A Compose-declared value stays explicit, so a changed
            # NEW image default can never override it.
            env = dict(e.partition("=")[::2] for e in body["Env"])
            env.update(self._declared["env"])
            body["Env"] = [f"{k}={v}" for k, v in sorted(env.items())]
            body["Labels"].update(self._declared["labels"])
        if self._source:
            # TASK-1801: an adopted target was created from an earlier file
            # list; the new container records the files it was rendered from.
            # TASK-1995: and the checkout, when the reconcile moved it.
            body["Labels"][CONFIG_FILES_LABEL] = ",".join(self._source["compose_files"])
            body["Labels"][WORKING_DIR_LABEL] = self._source["project_dir"]
        return body

    def _renderer(self):
        """Sealed one-shot Compose renderer (TASK-1518), injectable in tests."""
        return self._renderer_override or ComposeRenderer(self.api, self.spec, tag=self.job_id[:12])

    def _check_config(self, old, old_image, ref):
        """r2 B3, authoritative and under the target lock: refuse to clone a
        running configuration that differs from the declared Compose service.
        Compares everything but the image, which the deploy swaps on purpose."""
        self._phase("config-check")
        try:
            result = evaluate(self.spec, old, old_image, self._renderer(), ref,
                              selected_profile(self.spec["compose_config"]))
        except ValueError as exc:  # ComposeError: fixed codes and names only
            self._fail(f"compose config check failed: {exc}; nothing changed", known=True)
        if result["drift"]:
            self.detail["config_drift"] = result["drift"]
            self._fail("config_drift: the running target differs from its Compose service ("
                       + ", ".join(result["drift"]) + "); run the config reconcile operation first; "
                       "nothing changed", known=True)
        self._config_hash = result["rendered_hash"]
        self._source = result["source"]
        self._declared = {"env": result["desired"]["env"], "labels": result["desired"]["labels"]}

    def _fail(self, message: str, *, known: bool):
        raise DeployFailed(message, self.detail, outcome_known=known)

    def _phase(self, phase: str):
        self.detail["phase"] = phase

    # ── deploy / rollback specifics ──────────────────────────────────────
    def _deploy(self):
        release = self.snapshot["release"]
        ref = release["image_ref"]
        self.detail.update(release={k: release[k] for k in (
            "workflow_run_id", "workflow_run_url", "source_sha", "version", "tag", "digest", "image_ref")})
        old, old_image = self._target(expected_image_id=release["expected_current_image_id"])
        if old["Config"].get("Image") == ref:
            self._fail("target already runs this release digest; nothing to deploy", known=True)
        self._phase("verify-image")
        new_image = self._image(ref)
        if new_image is None:
            self._fail("approved image is not on the daemon (deploy preflight pulls it); nothing changed", known=True)
        repo_digest = f"{self.spec['image_repository']}@{release['digest']}"
        if repo_digest not in (new_image.get("RepoDigests") or []):
            self._fail(f"image does not carry RepoDigest {repo_digest}", known=True)
        expect = {"version": release["version"], "source_sha": release["source_sha"],
                  "workflow_run_id": str(release["workflow_run_id"])}
        if release_from_labels(new_image["Config"].get("Labels")) != expect:
            self._fail("image release labels do not match the approved run/source/version", known=True)
        if not self.spec.get("compose_config"):
            # Fail closed: a silent clone of stale configuration must not be possible.
            self._fail("deploy spec declares no compose_config; nothing changed", known=True)
        self._check_config(old, old_image, ref)
        self._replace(old, old_image, new_image, ref, expect)

    def _rollback(self):
        binding = self.snapshot["rollback"]
        self.detail["rollback_of"] = binding["deploy_job_id"]
        old, old_image = self._target(expected_image_id=binding["from_image_id"])
        self._phase("verify-image")
        target = self._image(binding["to_image_id"])
        if target is None:
            self._fail("last-known-good image is no longer present locally (rollback never pulls)", known=True)
        ref = binding["to_image_id"]
        pinned = binding.get("to_image_ref") or ""
        # TASK-3292: only an immutable digest ref is reused (it becomes the
        # .env pin); a mutable tag keeps the image ID.
        if pinned and pinned != ref and "@sha256:" in pinned:
            by_ref = self._image(pinned)
            if by_ref is not None and by_ref["Id"] == target["Id"]:
                ref = pinned  # Keep a digest reference when it still resolves identically.
        self._replace(old, old_image, target, ref, binding.get("to_release"))

    # ── shared replace path ──────────────────────────────────────────────
    def _target(self, *, expected_image_id: str):
        self._phase("inspect")
        old = self.api.request("GET", f"/containers/{quote(self.name, safe='')}/json")
        if not ComposeServiceRef.from_spec(self.spec).matches(old["Config"].get("Labels")):
            self._fail("target container does not carry the expected Compose identity", known=True)
        if old["Image"] != expected_image_id:
            self._fail("target image changed since approval; refusing a stale deploy/rollback", known=True)
        old_image = self._image(old["Image"]) or {"Config": {}}
        self.detail["previous"] = {"container_id": old["Id"], "image_id": old["Image"],
                                   "image_ref": old["Config"].get("Image", ""),
                                   "release": release_from_labels(old_image["Config"].get("Labels"))}
        return old, old_image

    def _replace(self, old, old_image, new_image, ref, expect_release):
        swap = self._swap(old, old_image, new_image, ref, expect_release)
        self._commit_swap(swap)
        self._persist_pin(old, ref)

    def _persist_pin(self, old, ref):
        """TASK-3292: the deployed (or restored) image becomes the project's
        .env pin, and Compose must now resolve the service to exactly it;
        otherwise a later plain ``compose up`` would quietly roll the target
        back. The target is already live and verified, so a failure here fails
        the job loudly but never touches the running container."""
        config = self.spec.get("compose_config") or {}
        if not config.get("image_variable"):
            return
        self._phase("persist-pin")
        try:
            source = self._source or compose_source(self.spec, old)
            renderer = self._renderer()
            # Services of one project share its .env, under separate target
            # locks: serialize edit and verification per project directory.
            key = hashlib.sha256(source["project_dir"].encode()).hexdigest()[:16]
            self.lock_root.mkdir(mode=0o700, exist_ok=True)
            with (self.lock_root / f"env-pin-{key}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                renderer.write_pin(source, ref)
                declared = renderer.declared_image(source)
        except (ComposeError, ValueError) as exc:
            self._fail(f"deployed and verified, but the {config['image_variable']} pin in .env was not "
                       f"updated ({exc}); set it to {ref} before any compose recreate", known=True)
        if declared != ref:
            self._fail(f"deployed and verified, but Compose still resolves {config['image_variable']} to "
                       f"another image; set it to {ref} in .env before any compose recreate", known=True)
        self.detail["pin"] = {"variable": config["image_variable"], "image_ref": ref}

    def _swap(self, old, old_image, new_image, ref, expect_release) -> "Swap":
        """Create, stop, rename to -prev, rename, start, health and verify.
        Restores the previous container on any failure. On success the old
        container stays stopped as ``<name>-prev-<job8>`` until
        :meth:`_commit_swap` or :meth:`_revert`."""
        if self._overlap():
            return self._swap_overlap(old, old_image, new_image, ref, expect_release)
        job8 = self.job_id[:8]
        temp, prev = f"{self.name}-next-{job8}", f"{self.name}-prev-{job8}"
        self._phase("create")
        self._approved_image_id = new_image["Id"]
        body = self._create_body(old, old_image, new_image, ref)
        try:
            new_id = self._create(temp, body)
        except Exception as exc:  # noqa: BLE001 - production untouched; never echo the body
            self._fail(f"create failed ({safe_error(exc)}); nothing changed", known=True)
        try:
            self._phase("verify-created")
            self._after_create(new_id)
        except Exception as exc:  # noqa: BLE001 - production untouched; drop the unstarted container
            try:
                self.api.request("DELETE", f"/containers/{new_id}?force=1&v=0")
            except Exception:  # noqa: BLE001 - the -next name is reported, never reused
                self.detail["warnings"].append(f"unstarted container {temp} not removed")
            self._fail(f"verify-created failed ({safe_error(exc)}); nothing changed", known=True)
        self.detail["deployed"] = {"container_id": new_id, "image_id": new_image["Id"], "image_ref": ref,
                                   "release": release_from_labels(new_image["Config"].get("Labels"))}
        self._phase("stop-old")
        # From here production is affected: failures are restored or uncertain.
        self.api.side_effect_started = True
        try:
            self.api.request("POST", f"/containers/{old['Id']}/stop?t={self.spec.get('stop_grace_seconds', 10)}")
            self._phase("swap")
            self._rename(old["Id"], prev)
            self._rename(new_id, self.name)
            self._phase("start")
            self.api.request("POST", f"/containers/{new_id}/start")
            self._phase("health")
            self._wait_healthy(new_id)
            self._phase("verify-release")
            self.detail["health"] = self._verify_release(new_id, expect_release)
        except Exception as exc:  # noqa: BLE001 - every failure must attempt restore
            self._restore(Swap(old["Id"], new_id, prev), safe_error(exc))
        return Swap(old["Id"], new_id, prev)

    def _create(self, name: str, body: dict) -> str:
        """Create the container, unstarted, on every network in ``body``.

        Docker Engine before 25 (API 1.44) refuses a create that names more
        than one network, so the others are attached afterwards (TASK-4888)."""
        endpoints = body["NetworkingConfig"]["EndpointsConfig"]
        mode = body["HostConfig"].get("NetworkMode")
        first = mode if mode in endpoints else next(iter(endpoints), None)
        if first is not None:
            body = {**body, "NetworkingConfig": {"EndpointsConfig": {first: endpoints[first]}}}
        new_id = self.api.request("POST", "/containers/create?" + urlencode({"name": name}), body=body)["Id"]
        try:
            self._attach(new_id, {net: ep for net, ep in endpoints.items() if net != first})
        except Exception:
            try:
                self.api.request("DELETE", f"/containers/{new_id}?force=1&v=0")
            except Exception:  # noqa: BLE001 - reported by name; the attach failure is the one to raise
                self.detail["warnings"].append(f"unstarted container {name} not removed")
            raise
        return new_id

    def _overlap(self) -> bool:
        return self.spec.get("cutover", CUTOVER_STOP_FIRST) == CUTOVER_OVERLAP

    def _swap_overlap(self, old, old_image, new_image, ref, expect_release) -> "Swap":
        """TASK-1535 zero-gap cutover for a target reached by its network
        aliases (Docker DNS), e.g. a file-provider reverse proxy upstream.

        The new container starts with NO network aliases, so nothing routes to
        it while it starts. Once healthy and verified, it is reconnected with
        the old container's aliases (both now serve), then the old one stops.
        A failure before the alias handoff never touched the old container."""
        job8 = self.job_id[:8]
        temp, prev = f"{self.name}-next-{job8}", f"{self.name}-prev-{job8}"
        self._phase("create")
        self._approved_image_id = new_image["Id"]
        body = self._create_body(old, old_image, new_image, ref)
        unsafe = overlap_blockers(body)
        if unsafe:
            self._fail("overlap cutover impossible for this target (" + ", ".join(unsafe) + "); nothing changed",
                       known=True)
        endpoints = body["NetworkingConfig"]["EndpointsConfig"]
        handoff = {net: dict(ep) for net, ep in endpoints.items()}
        for ep in endpoints.values():
            ep["Aliases"] = []
        try:
            new_id = self._create(temp, body)
        except Exception as exc:  # noqa: BLE001 - production untouched; never echo the body
            self._fail(f"create failed ({safe_error(exc)}); nothing changed", known=True)
        self.detail["cutover"] = CUTOVER_OVERLAP
        self.detail["deployed"] = {"container_id": new_id, "image_id": new_image["Id"], "image_ref": ref,
                                   "release": release_from_labels(new_image["Config"].get("Labels"))}
        try:
            self._phase("verify-created")
            self._after_create(new_id)
            self._phase("start")
            self.api.side_effect_started = True
            self.api.request("POST", f"/containers/{new_id}/start")
            self._phase("health")
            self._wait_healthy(new_id)
            self._phase("verify-release")
            self.detail["health"] = self._verify_release(new_id, expect_release)
        except Exception as exc:  # noqa: BLE001 - the old container was never touched
            self._discard_unrouted(new_id, temp, old["Id"], safe_error(exc))
        swap = Swap(old["Id"], new_id, prev)
        try:
            self._phase("handoff")
            for net in handoff:
                self.api.request("POST", f"/networks/{quote(net, safe='')}/disconnect",
                                 body={"Container": new_id, "Force": False})
            self._attach(new_id, handoff)
            # Reconnecting must not have disturbed it: recheck before the old one goes.
            self._phase("verify-handoff")
            self._wait_healthy(new_id)
            self._verify_reattached(new_id, expect_release)
            self._phase("stop-old")
            self.api.request("POST", f"/containers/{old['Id']}/stop?t={self.spec.get('stop_grace_seconds', 10)}")
            self._phase("swap")
            self._rename(old["Id"], prev)
            self._rename(new_id, self.name)
            self._phase("health")
            self._wait_healthy(new_id)
        except Exception as exc:  # noqa: BLE001 - every failure must attempt restore
            self._restore(swap, safe_error(exc))
        return swap

    def _discard_unrouted(self, new_id, temp, old_id, reason):
        """The new container never got an alias: remove it and confirm the
        untouched old container still serves. Known either way; a leftover
        unrouted container is a warning, not a production change."""
        failed_phase = self.detail["phase"]
        self.detail["failed_phase"] = failed_phase
        self._record_discarded(new_id, ask=True)
        try:
            self.api.request("DELETE", f"/containers/{new_id}?force=1&v=0")
        except Exception:  # noqa: BLE001 - reported by name, never routed
            self.detail["warnings"].append(f"unrouted container {temp} not removed")
        state = self.api.request("GET", f"/containers/{old_id}/json").get("State") or {}
        if not state.get("Running"):
            self._fail(f"{failed_phase} failed ({reason}); previous container is not running; "
                       "production state unknown", known=False)
        self.detail["restored"] = True
        self._fail(f"{failed_phase} failed ({reason}); previous container kept serving; nothing changed",
                   known=True)

    def _revert_overlap(self, swap: "Swap"):
        """Bring the previous container back BEFORE stopping the new one, so
        a revert (including a plan's revert of a committed swap) has no gap."""
        old_id, new_id = swap.old_id, swap.new_id
        try:
            self._rename(new_id, f"{self.name}-failed-{self.job_id[:8]}")
        except Exception:  # noqa: BLE001 - best effort; verified below
            pass
        current = self.api.request("GET", f"/containers/{old_id}/json")
        if current["Name"].lstrip("/") != self.name:
            self._rename(old_id, self.name)
        if not (current.get("State") or {}).get("Running"):
            # A stopped container keeps its aliases: start it unrouted and
            # give them back only once healthy, so DNS never advertises a
            # cold backend while the new one still serves. It stays on every
            # network (outbound DB access for its readiness), just unaliased.
            endpoints = endpoint_configs(current)
            self._reattach(old_id, {net: {**ep, "Aliases": []} for net, ep in endpoints.items()})
            self.api.request("POST", f"/containers/{old_id}/start")
            self._wait_healthy(old_id)
            self._reattach(old_id, endpoints)
            self._wait_healthy(old_id)
            if self.spec["health_probe"]["type"] == HTTP_EXEC:
                # Docker's status predates the reattach: ask the app itself.
                self._verify_reattached(old_id, None)
        else:
            self._wait_healthy(old_id)
        try:
            self.api.request("POST", f"/containers/{new_id}/stop?t=5")
        except Exception:  # noqa: BLE001 - removed with force below
            pass
        self.api.request("DELETE", f"/containers/{new_id}?force=1&v=0")

    def _reattach(self, container_id, endpoints):
        """Replace each network endpoint with the given settings."""
        for net in endpoints:
            self.api.request("POST", f"/networks/{quote(net, safe='')}/disconnect",
                             body={"Container": container_id, "Force": False})
        self._attach(container_id, endpoints)

    def _attach(self, container_id, endpoints):
        for net, ep in endpoints.items():
            self.api.request("POST", f"/networks/{quote(net, safe='')}/connect",
                             body={"Container": container_id, "EndpointConfig": ep})

    def _after_create(self, new_id):
        """Read-only check of the created (unstarted) container before the
        old one stops; raising leaves production untouched. TASK-1844."""

    def _commit_swap(self, swap: "Swap"):
        """Delete the stopped previous container. Deployed and verified, so a
        failure here is only a warning."""
        self._phase("cleanup")
        try:
            self.api.request("DELETE", f"/containers/{swap.old_id}?v=0")
        except Exception as exc:  # noqa: BLE001 - deployed and verified; report only
            self.detail["warnings"].append(f"previous container {swap.prev} not removed: {safe_error(exc)}")

    def _restore(self, swap: "Swap", reason):
        failed_phase = self.detail["phase"]
        self.detail["failed_phase"] = failed_phase
        self._record_discarded(swap.new_id)
        self._phase("restore")
        try:
            self._revert(swap)
        except Exception as exc:  # noqa: BLE001
            self._fail(f"{failed_phase} failed ({reason}); RESTORE FAILED ({safe_error(exc)}); production state unknown", known=False)
        self.detail["restored"] = True
        self._fail(f"{failed_phase} failed ({reason}); previous container restored and healthy", known=True)

    def _record_discarded(self, container_id, *, ask=False):
        """TASK-4717: the container and its logs are about to be deleted, so keep
        why it failed. Facts only: logs and reply text can carry secrets.
        ``ask`` also requests its health; only while the old container serves."""
        try:
            state = self.api.request("GET", f"/containers/{container_id}/json").get("State") or {}
            health = state.get("Health") or {}
            self.detail["discarded"] = {
                "status": state.get("Status"), "exit_code": state.get("ExitCode"),
                "oom_killed": state.get("OOMKilled"), "health": health.get("Status"),
                "health_exit_codes": [entry.get("ExitCode") for entry in (health.get("Log") or [])[-5:]]}
            probe = self.spec.get("health_probe") or {}
            if ask and state.get("Running") and probe.get("type") == HTTP_EXEC and "failed_health" not in self.detail:
                self._request_health(container_id, probe)
            if "failed_health" in self.detail:  # moved, so a slow restored container cannot overwrite it
                self.detail["discarded"]["failed_health"] = self.detail.pop("failed_health")
        except Exception:  # noqa: BLE001 - evidence only; never blocks the restore
            pass

    def _revert(self, swap: "Swap"):
        """Put the previous container back: stop the new one and rename it
        ``-failed-<job8>``, rename the previous one to the canonical name,
        start it, wait for health, then delete the new one. Raises if the
        previous container is not back and healthy."""
        if self._overlap():
            self._revert_overlap(swap)
            return
        old_id, new_id = swap.old_id, swap.new_id
        for step in (lambda: self.api.request("POST", f"/containers/{new_id}/stop?t=5"),
                     lambda: self._rename(new_id, f"{self.name}-failed-{self.job_id[:8]}")):
            try:
                step()
            except Exception:  # noqa: BLE001 - best effort; verified below
                pass
        current = self.api.request("GET", f"/containers/{old_id}/json")
        if current["Name"].lstrip("/") != self.name:
            self._rename(old_id, self.name)
        self.api.request("POST", f"/containers/{old_id}/start")
        self._wait_healthy(old_id)
        self.api.request("DELETE", f"/containers/{new_id}?force=1&v=0")

    # ── Docker helpers ───────────────────────────────────────────────────
    def _image(self, ref: str):
        try:
            return self.api.request("GET", f"/images/{quote(ref, safe='')}/json")
        except RuntimeError as exc:
            if "HTTP 404" in str(exc):
                return None
            raise

    def _rename(self, container_id, name):
        self.api.request("POST", f"/containers/{container_id}/rename?" + urlencode({"name": name}))

    def _wait_healthy(self, container_id):
        deadline = self.clock() + int(self.spec["health_timeout_seconds"])
        while True:
            state = self.api.request("GET", f"/containers/{container_id}/json")["State"]
            health = (state.get("Health") or {}).get("Status")
            if not state.get("Running"):
                raise StepError(f"container not running (status {state.get('Status')})")
            if health == "healthy":
                return
            if health is None:
                raise StepError("container has no Docker healthcheck; cannot verify")
            if health == "unhealthy" or self.clock() >= deadline:
                raise StepError(f"container health {health!r} within {self.spec['health_timeout_seconds']}s")
            self.sleep(2)

    def _verify_release(self, container_id, expect):
        """Verify the running target with the row's ``health_probe``."""
        probe = self.spec["health_probe"]
        if probe["type"] == DOCKER_HEALTH:
            return self._verify_docker_health(container_id, expect)
        if probe["type"] != HTTP_EXEC:
            raise StepError("unsupported health probe")
        code, payload = self._request_health(container_id, probe)
        if code == 0 and not isinstance(payload, dict):
            raise StepError("in-container health response is not a JSON object")
        payload = payload if isinstance(payload, dict) else {}
        ready = code == 0 and payload.get("status") == "healthy"
        baked = payload.get("release")
        # Identity first: an unhealthy reply that names another release never becomes right.
        if expect is not None and (ready or isinstance(baked, dict)):
            got = None if not isinstance(baked, dict) else {
                "version": baked.get("version"), "source_sha": baked.get("sourceSha"),
                "workflow_run_id": baked.get("workflowRunId")}
            if got != expect:
                # Names only: the reply's own values never reach a receipt.
                wrong = [key for key in expect if got is None or got[key] != expect[key]]
                raise StepError(f"running release is not the expected {expect} (differs: {', '.join(wrong)})")
        if code != 0:
            raise HealthNotReady(f"in-container health request exited {code}")
        if not ready:
            raise HealthNotReady(f"health status {health_facts(payload).get('status', 'missing')}")
        return {"status": payload.get("status"), "release": baked}

    def _request_health(self, container_id, probe):
        """``(curl exit code, parsed reply or None)``. A reply that is not
        healthy leaves its facts in ``failed_health``; a healthy one clears them."""
        code, out = self._exec(container_id, http_exec_argv(probe))
        try:
            payload = json.loads(out)
        except ValueError:
            payload = None
        if code != 0 or not isinstance(payload, dict) or payload.get("status") != "healthy":
            self.detail["failed_health"] = {"exit_code": code, "reply": health_facts(payload)}
        else:
            self.detail.pop("failed_health", None)
        return code, payload

    def _verify_reattached(self, container_id, expect):
        """:meth:`_verify_release` after a network reattach, retried while the
        app reconnects. Anything but a health failure still raises at once."""
        deadline = self.clock() + REATTACH_SETTLE_SECONDS
        while True:
            try:
                return self._verify_release(container_id, expect)
            except HealthNotReady:
                if self.clock() >= deadline:
                    raise
            self.detail["health_retries"] = self.detail.get("health_retries", 0) + 1
            self.sleep(2)

    def _exec(self, container_id, cmd):
        """``(exit code, stdout)`` of a fixed argv inside the target."""
        exec_id = self.api.request("POST", f"/containers/{quote(container_id, safe='')}/exec", body={
            "AttachStdout": True, "AttachStderr": True, "Cmd": cmd})["Id"]
        raw = self.api.request("POST", f"/exec/{exec_id}/start", body={"Detach": False, "Tty": False}, raw=True)
        return self.api.request("GET", f"/exec/{exec_id}/json").get("ExitCode"), demux_text(raw)[0]

    def _verify_docker_health(self, container_id, expect):
        """TASK-1801: the target's own Docker healthcheck is the probe, so the
        identity is checked on the container: it must run the approved image
        and that image's release labels must equal the bound release."""
        if not self._approved_image_id:
            raise StepError("no approved image to verify against")
        container = self.api.request("GET", f"/containers/{quote(container_id, safe='')}/json")
        state = container.get("State") or {}
        if not state.get("Running") or (state.get("Health") or {}).get("Status") != "healthy":
            raise StepError("container is not running healthy")
        if container.get("Image") != self._approved_image_id:
            raise StepError("container does not run the approved image")
        image = self._image(self._approved_image_id) or {"Config": {}}
        baked = release_from_labels((image.get("Config") or {}).get("Labels"))
        if expect is not None and baked != expect:
            raise StepError(f"running release {baked} != expected {expect}")
        return {"status": "healthy", "probe": DOCKER_HEALTH, "image_id": self._approved_image_id,
                "release": baked}


def clone_create_body(old: dict, old_image: dict, new_image: dict, ref: str, job_id: str) -> dict:
    """Container create body: the live Compose container with the image swapped.

    Compose-set values survive; values the OLD image supplied are dropped so the
    NEW image's labels/env/healthcheck/cmd apply (watchtower semantics).
    """
    oc, ic = old["Config"], (old_image.get("Config") or {})
    body = {k: oc[k] for k in _COPIED if k in oc}
    for key in _INHERITABLE:
        if oc.get(key) is not None and oc.get(key) != ic.get(key):
            body[key] = oc[key]
    if "Entrypoint" in body and "Cmd" not in body:
        # Docker drops the image's default Cmd whenever create sets an
        # Entrypoint, so an inherited entrypoint override (a wrapper that
        # execs "$@") would start with no command and exit 0 at once.
        body["Cmd"] = (new_image.get("Config") or {}).get("Cmd")
    image_env = set(ic.get("Env") or [])
    body["Env"] = [e for e in oc.get("Env") or [] if e not in image_env]
    image_labels = ic.get("Labels") or {}
    # Compose labels are container identity, never image-supplied: a locally
    # compose-BUILT image also carries project/service/version, and dropping
    # them makes the next deploy refuse the target (TASK-1035).
    labels = {k: v for k, v in (oc.get("Labels") or {}).items()
              if k.startswith("com.docker.compose.") or image_labels.get(k) != v}
    labels["com.docker.compose.image"] = new_image["Id"]
    labels["llm-bawt.ops.deployed-by"] = job_id
    body["Labels"] = labels
    body["Image"] = ref
    body["HostConfig"] = old["HostConfig"]
    short_id = old["Id"][:12]
    body["NetworkingConfig"] = {"EndpointsConfig": {
        net: {"Aliases": [a for a in (ep.get("Aliases") or []) if a != short_id],
              "IPAMConfig": ep.get("IPAMConfig"), "Links": ep.get("Links"), "DriverOpts": ep.get("DriverOpts")}
        for net, ep in (old.get("NetworkSettings", {}).get("Networks") or {}).items()}}
    return body


def endpoint_configs(container: dict) -> dict:
    """Reconnectable endpoint settings of an inspected container, without
    its own short-ID alias (Docker re-adds it)."""
    short_id = container["Id"][:12]
    return {net: {"Aliases": [a for a in (ep.get("Aliases") or []) if a != short_id],
                  "IPAMConfig": ep.get("IPAMConfig"), "Links": ep.get("Links"), "DriverOpts": ep.get("DriverOpts")}
            for net, ep in ((container.get("NetworkSettings") or {}).get("Networks") or {}).items()}


def overlap_blockers(body: dict) -> list[str]:
    """Why two instances of this container cannot run side by side: a
    published host port, a shared network namespace, or a fixed address."""
    host = body.get("HostConfig") or {}
    blockers = []
    if any((host.get("PortBindings") or {}).values()):
        blockers.append("publishes host ports")
    mode = str(host.get("NetworkMode") or "")
    if mode == "host" or mode.startswith("container:"):
        blockers.append(f"network mode {mode.partition(':')[0]}")
    for ep in (body.get("NetworkingConfig") or {}).get("EndpointsConfig", {}).values():
        ipam = ep.get("IPAMConfig") or {}
        if ipam.get("IPv4Address") or ipam.get("IPv6Address"):
            blockers.append("fixed network address")
            break
    return blockers
