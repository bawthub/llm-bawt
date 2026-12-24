"""Same-image reconcile of a Compose-BUILT service. STANDARD LIBRARY ONLY (TASK-1474).

Targets: the llm-bawt app and the BawtHub backend, one catalog row each.
The frontend reconcile (:mod:`config_reconcile`) recreates a digest-pinned
image. These are built by Compose instead, so:

* the binding pins the running image ID and never re-resolves the Compose tag
  (the declared ``image``, else ``<project>-<service>``). A tag that now names
  another local build is shown on the approval card (``image_tag_moved``); it
  is never drift and never deployed. ``build`` and ``pull_policy`` are
  accepted and inert: a reconcile never builds or pulls;
* the per-kind :data:`BUILT_PROFILE` also models command/entrypoint, published
  ports, stdin_open/tty, container_name and security_opt (whose values the
  card shows: they can weaken confinement);
* ``depends_on`` is a precondition, not drift: right before the swap every
  dependency must be exactly one running (and, for ``service_healthy``,
  healthy) container of the same project. A dependency is only ever read;
* the compose files are the ones the target's own labels record (an install's
  overlay set is its own), validated and shown on the approval card;
* health is the target's own in-container health URL (one JSON field must
  equal the spec's value) plus Docker health.

When the target is the app that dispatched the job, recreating it cuts
in-flight chat turns and the MCP server. The worker is a separate container
and the ops-reconciler imports its receipt, so the outcome survives the app's
restart.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from urllib.parse import urlencode, urlsplit, urlunsplit

if __package__:
    from . import import_preflight
    from .compose_config import (BUILT_PROFILE, GPU_BUILT_PROFILE, ComposeError, built_image_tag, evaluate,
                                gpu_preflight, gpu_verify, port_list)
    from .compose_render import (OPS_JOB_LABEL, SAFE_PATH, label_files_valid, overlay_files_valid, overlay_paths,
                                 validate_adopt_paths, validate_compose_secrets,
                                 validate_interpolation_env)
    from .config_reconcile import (CONTAINER_NAME_PATTERN, ConfigReconciler, check_compose_identity,
                                   current_config_hash, valid_hashes, validate_renderer_image,
                                   validate_target_fields)
    from .health_probe import DOCKER_HEALTH
    from .image_deploy import ImageDeployer, StepError
    from .service_identity import PROJECT_LABEL, SERVICE_LABEL, SPEC_PATTERNS, ComposeServiceRef
    from .source_state import (SOURCE_FIELDS, SourceChecker, SourceStateError, source_commit, source_plan,
                               valid_classification, valid_source_commit, validate_source_spec)
else:  # standalone immutable worker
    import import_preflight
    from compose_config import (BUILT_PROFILE, GPU_BUILT_PROFILE, ComposeError, built_image_tag, evaluate,
                                gpu_preflight, gpu_verify, port_list)
    from compose_render import (OPS_JOB_LABEL, SAFE_PATH, label_files_valid, overlay_files_valid, overlay_paths,
                                 validate_adopt_paths, validate_compose_secrets,
                                validate_interpolation_env)
    from config_reconcile import (CONTAINER_NAME_PATTERN, ConfigReconciler, check_compose_identity,
                                  current_config_hash, valid_hashes, validate_renderer_image,
                                  validate_target_fields)
    from health_probe import DOCKER_HEALTH
    from image_deploy import ImageDeployer, StepError
    from service_identity import PROJECT_LABEL, SERVICE_LABEL, SPEC_PATTERNS, ComposeServiceRef
    from source_state import (SOURCE_FIELDS, SourceChecker, SourceStateError, source_commit, source_plan,
                              valid_classification, valid_source_commit, validate_source_spec)

ACTION = "reconcile_app_config"
SCHEMA = "llm-bawt.ops.app-config-reconcile/v1"
# Worker image labels proving it carries this module and the source guard.
# Without both the op refuses: an older worker would recreate the app over
# unpublished source.
WORKER_CAPABILITY_LABEL = "llm-bawt.ops.app-config-reconcile"
SOURCE_GUARD_LABEL = "llm-bawt.ops.app-source-guard"
# ...and the v2 built profile (image/pull_policy/security_opt, health
# field/value). An older worker would refuse the spec shape mid-job; with
# this label required, dispatch refuses first with config_reconcile_unavailable.
BUILT_PROFILE_LABEL = "llm-bawt.ops.built-profile-v2"
# TASK-1476: ...and the process profile v3 (healthcheck, tmpfs, a declared
# entrypoint; the tagged-image kind). Required whenever the bound desired
# configuration uses one, so dispatch refuses before an older worker would.
PROCESS_PROFILE_LABEL = "llm-bawt.ops.process-profile-v3"
# The in-container health check every service-config kind runs.
HEALTH_PATTERNS = {
    "health_url": r"http://127\.0\.0\.1:[1-9][0-9]{0,4}/[A-Za-z0-9._/-]{0,128}",
    "health_field": r"[a-z_]{1,32}",
}
_PATTERNS = {
    "container_name": CONTAINER_NAME_PATTERN,
    **SPEC_PATTERNS,
    **HEALTH_PATTERNS,
}
_HEALTH_VALUE = re.compile(r"[A-Za-z0-9._-]{1,32}")
_SPEC_KEYS = frozenset({"action", "compose_config", "display_values", "stat_paths", "stop_grace_seconds",
                        "health_timeout_seconds", "health_value", *SOURCE_FIELDS, *_PATTERNS})


def validate_health_value(spec: dict) -> None:
    value = spec["health_value"]
    if value is not True and not (isinstance(value, str) and _HEALTH_VALUE.fullmatch(value)):
        raise ValueError("health_value must be a short token or true")


def validate_label_compose_config(spec: dict) -> None:
    """No compose_files (the target's labels name them) and no image_variable;
    only the declared ``interpolation_env`` is interpolated (TASK-1476)."""
    config = spec["compose_config"]
    allowed = {"renderer_image", "interpolation_env", "compose_secrets",
               "overlay_root", "overlay_files", "adopt_files"}  # TASK-2406
    if not isinstance(config, dict) or not {"renderer_image"} <= set(config) <= allowed:
        raise ValueError("app compose_config requires exactly renderer_image (and optional interpolation_env,"
                         " compose_secrets, overlay_root/overlay_files, adopt_files)")
    validate_renderer_image(config)
    validate_interpolation_env(config)
    validate_compose_secrets(config)
    overlay_paths(config)
    validate_adopt_paths(config)


def uses_process_profile(desired: dict) -> bool:
    """Does this desired configuration need the v3 process profile?"""
    return "healthcheck" in desired or "tmpfs" in desired or desired.get("entrypoint") is not None


_BINDING_KEYS = frozenset({"container_id", "image_id", "image_ref", "image_tag", "image_tag_moved", "source",
                           "current_config_hash", "desired_hash", "rendered_hash", "drift", "mounts",
                           "ports", "depends_on", "security_opt", "display", "source_commit",
                           "classification"})
_CLASSES = ("source_mounts", "data_mounts", "opaque_env")

# TASK-2299: a GPU reconcile may recreate onto another LOCAL image, named by ID.
# ``deploy`` takes ``image_id``; ``rollback`` takes the ``deploy_job_id`` whose
# recorded previous image it restores. Everything else (GPU reservation, drift
# check, GPU verify, health, restore on failure) is the same-image reconcile.
IMAGE_SWAP_DEPLOY = "deploy"
IMAGE_SWAP_ROLLBACK = "rollback"
IMAGE_SWAP_MODES = frozenset({IMAGE_SWAP_DEPLOY, IMAGE_SWAP_ROLLBACK})
IMAGE_SWAP_ARGS = {IMAGE_SWAP_DEPLOY: "image_id", IMAGE_SWAP_ROLLBACK: "deploy_job_id"}
IMAGE_SWAP_LABEL = "llm-bawt.ops.gpu-image-swap"
IMAGE_ID_RE = re.compile(r"sha256:[0-9a-f]{64}")
JOB_ID_RE = re.compile(r"[0-9a-f]{32}")
_SWAP_KEYS = frozenset({"mode", "target_image_id", "from_image_id", "deploy_job_id"})
# Before an image swap commits, the new bridge must embed a fixed text: health
# only proves the model object loaded, not that encode works on the new stack.
# Fixed argv, bounded so a hung model cannot hold the GPU reservation; any
# failure takes the restore-previous-container path.
EMBED_PROBE_TIMEOUT_SECONDS = 90
EMBED_PROBE_DIM = 384
EMBED_PROBE_ARGV = ["curl", "-fsS", "--max-time", str(EMBED_PROBE_TIMEOUT_SECONDS),
                    "-H", "Content-Type: application/json",
                    "-d", '{"texts": ["llm-bawt ops image swap embedding probe"], "model": "all-MiniLM-L6-v2"}',
                    "http://127.0.0.1:8684/embed"]


def check_embed_probe(code, out) -> None:
    """Raise StepError unless the probe returned one finite 384-value vector.
    Messages name only fixed facts, never the response body."""
    if code != 0:
        raise StepError(f"embedding_probe_failed: in-container /embed request exited {code}")
    try:
        payload = json.loads(out)
    except ValueError:
        raise StepError("embedding_probe_failed: /embed response is not JSON") from None
    vectors = payload.get("embeddings") if isinstance(payload, dict) else None
    if not isinstance(vectors, list) or len(vectors) != 1 or not isinstance(vectors[0], list):
        raise StepError("embedding_probe_failed: /embed did not return one vector")
    vector = vectors[0]
    if len(vector) != EMBED_PROBE_DIM:
        raise StepError(f"embedding_probe_failed: vector dimension {len(vector)}, expected {EMBED_PROBE_DIM}")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in vector):
        raise StepError("embedding_probe_failed: vector has non-finite or non-numeric values")


def image_swap_mode(spec: dict) -> str | None:
    return spec.get("image_swap") if isinstance(spec, dict) else None


def valid_image_swap(snapshot: dict) -> bool:
    """The resolved arguments and ``image_swap`` block of a snapshot agree
    with its spec: absent and no arguments for a plain reconcile."""
    mode, args, swap = image_swap_mode(snapshot["spec"]), snapshot["resolved_args"], snapshot.get("image_swap")
    if mode is None:
        return args == {} and swap is None
    if not isinstance(swap, dict) or set(swap) != _SWAP_KEYS or swap["mode"] != mode:
        return False
    if set(args) != {IMAGE_SWAP_ARGS[mode]}:
        return False
    if not (isinstance(swap["target_image_id"], str) and IMAGE_ID_RE.fullmatch(swap["target_image_id"])
            and isinstance(swap["from_image_id"], str) and IMAGE_ID_RE.fullmatch(swap["from_image_id"])
            and swap["target_image_id"] != swap["from_image_id"]):
        return False
    if swap["from_image_id"] != (snapshot.get("config") or {}).get("image_id"):
        return False
    if mode == IMAGE_SWAP_DEPLOY:
        return swap["deploy_job_id"] is None and args["image_id"] == swap["target_image_id"]
    return (isinstance(swap["deploy_job_id"], str) and bool(JOB_ID_RE.fullmatch(swap["deploy_job_id"]))
            and args["deploy_job_id"] == swap["deploy_job_id"])


def validate_app_spec(spec: dict) -> dict:
    if not isinstance(spec, dict) or set(spec) - {"gpu", "image_swap", "import_preflight", "houses_follow"} != _SPEC_KEYS:
        raise ValueError("app config reconcile spec has missing or unsupported fields")
    if "import_preflight" in spec:  # TASK-2403
        import_preflight.validate(spec["import_preflight"])
        if spec["import_preflight"]["source_mount"] not in spec["source_mounts"]:
            raise ValueError("import_preflight source_mount must be one of source_mounts")
    if "gpu" in spec and spec["gpu"] is not True:  # TASK-1844: opt-in only
        raise ValueError("gpu must be true when present")
    if "image_swap" in spec and spec["image_swap"] not in IMAGE_SWAP_MODES:
        raise ValueError("image_swap must be deploy or rollback")
    if "houses_follow" in spec and (spec["houses_follow"] is not True or "image_swap" not in spec
                                    or "gpu" in spec):
        raise ValueError("houses_follow must be true and only on a non-GPU image swap")  # TASK-3216
    if spec["action"] != ACTION:
        raise ValueError("not an app config reconcile spec")
    validate_target_fields(spec, _PATTERNS)
    validate_health_value(spec)
    validate_label_compose_config(spec)
    validate_source_spec(spec)
    return spec


def app_profile(spec: dict):
    """TASK-1844: the GPU profile only for a spec that opts in."""
    return GPU_BUILT_PROFILE if spec.get("gpu") is True else BUILT_PROFILE


def image_tag(spec: dict, desired: dict | None = None) -> str:
    """The tag Compose gives the image it builds for this service: the
    declared ``image`` (normalised by :func:`built_image_tag`), else
    ``<project>-<service>``."""
    if desired is not None and "image" in desired:
        return desired["image"]
    return f"{spec['compose_project']}-{spec['compose_service']}"


def image_refs(tag: str) -> set:
    """The ``Config.Image`` forms Compose may have created the container with."""
    return {tag, tag.removesuffix(":latest")}


def app_config_binding(spec: dict, container: dict, image: dict, renderer, *,
                       tag_moved, source_checker) -> tuple[dict, dict]:
    """``(public approval binding, private desired config)``; raises ValueError.

    ``tag_moved(tag) -> bool`` is resolved by the caller: the app inspects the
    tag at approval; the worker carries the approved value forward and never
    resolves it. ``source_checker`` proves the source mounts are exactly one
    commit (:mod:`source_state`); whether that commit is published is the
    app's check, made against the binding's ``source_commit``."""
    validate_app_spec(spec)
    check_compose_identity(spec, container)
    ref = container["Config"].get("Image", "")
    if image["Id"] != container["Image"]:
        raise ValueError("app config target must run its own Compose-built image")
    result = evaluate(spec, container, image, renderer, ref, app_profile(spec))
    desired = result["desired"]
    tag = image_tag(spec, desired)
    if ref != image["Id"] and ref not in image_refs(tag):
        raise ValueError("app config target must run its own Compose-built image")
    plan = source_plan(spec, result["source"], container, image, desired)
    head = source_checker.check(result["source"]["project_dir"], plan)
    binding = {"container_id": container["Id"], "image_id": image["Id"], "image_ref": ref,
               "image_tag": tag, "image_tag_moved": bool(tag_moved(tag)), "source": result["source"],
               "current_config_hash": current_config_hash(container, image),
               "desired_hash": result["desired_hash"], "rendered_hash": result["rendered_hash"],
               "drift": result["drift"], "mounts": result["mounts"], "ports": port_list(desired["ports"]),
               "depends_on": [f"{name}:{cond}" for name, cond in desired["depends_on"].items()],
               "security_opt": list(desired.get("security_opt", [])),
               "display": result["display"], "source_commit": source_commit(spec, head),
               "classification": plan["classification"]}
    return binding, desired


def valid_image_tag(spec: dict, tag) -> bool:
    if tag == image_tag(spec):
        return True
    try:
        return built_image_tag(tag) == tag
    except ValueError:
        return False


def newly_trusted(classification: dict, previous) -> dict | None:
    """What this approval trusts that the last successful run did not:
    ``None`` on a first run (no earlier classification to compare)."""
    # A malformed record proves nothing was trusted before, so it reads as a
    # first run: the card then shows everything as new, never less.
    if not isinstance(previous, dict) or not all(
            isinstance(previous.get(key), list) and all(isinstance(x, str) for x in previous[key])
            for key in _CLASSES):
        return None
    return {key: sorted(set(classification[key]) - set(previous[key])) for key in _CLASSES}


def _valid_newly_trusted(value, classification: dict) -> bool:
    return value is None or (
        isinstance(value, dict) and set(value) == set(_CLASSES)
        and all(isinstance(value[k], list) and value[k] == sorted(set(value[k]))
                and set(value[k]) <= set(classification[k]) for k in _CLASSES))


def snapshot_approval_text(snapshot: dict, prefix: str | None) -> str:
    """The approval card for a prepared invocation snapshot."""
    return approval_text(snapshot["spec"], snapshot["config"], prefix, operation=snapshot["operation"],
                         newly_trusted=snapshot["newly_trusted"], image_swap=snapshot.get("image_swap"))


def valid_app_binding(snapshot: dict) -> bool:
    binding = snapshot.get("config")
    if (not isinstance(binding, dict) or set(binding) != _BINDING_KEYS
            or "newly_trusted" not in snapshot or not valid_image_swap(snapshot)):
        return False
    try:
        spec = validate_app_spec(snapshot["spec"])
        source = binding["source"]
        lists = (binding["drift"] + binding["mounts"] + binding["ports"] + binding["depends_on"]
                 + binding["security_opt"])
        return (valid_hashes(binding)
                and valid_image_tag(spec, binding["image_tag"])
                and (binding["image_ref"] == binding["image_id"]
                     or binding["image_ref"] in image_refs(binding["image_tag"]))
                and type(binding["image_tag_moved"]) is bool
                and set(source) == {"project_dir", "compose_files"}
                and bool(SAFE_PATH.fullmatch(source["project_dir"]))
                and overlay_files_valid(spec["compose_config"], source["project_dir"], source["compose_files"])
                and all(isinstance(x, str) for x in lists)
                and set(binding["display"]) == set(spec["display_values"])
                and valid_source_commit(spec, binding["source_commit"])
                and valid_classification(spec, binding["classification"])
                and _valid_newly_trusted(snapshot["newly_trusted"], binding["classification"]))
    except (TypeError, ValueError, KeyError, AttributeError):
        return False


def _names(values) -> str:
    return ", ".join(values) or "none"


def _one_line(value, limit: int = 64) -> str:
    """A self-reported catalog field as one bounded line. Catalog writes are
    unauthenticated, so a newline or other control character in, say, the
    writer's actor name must not be able to add an apparent card line."""
    text = " ".join("".join(c if c.isprintable() else " " for c in str(value)).split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def trust_text(binding: dict, operation: dict, newly) -> str:
    """The card's trust block (TASK-1474 design B2). Catalog writes are not
    authenticated, so the approver is shown, in the form the worker executes,
    every mount and environment name this run trusts, and first of all what
    the last successful run did not trust."""
    classes = binding["classification"]
    if newly is None:
        head = "FIRST RUN: every mount and environment name below is newly trusted."
    elif any(newly.values()):
        head = ("NEWLY TRUSTED since the last successful run: "
                + "; ".join(f"{label} {_names(newly[key])}" for key, label in (
                    ("data_mounts", "data mounts"), ("opaque_env", "opaque env"),
                    ("source_mounts", "source mounts")) if newly[key]))
    else:
        head = "Nothing newly trusted since the last successful run."
    who = _one_line(operation.get("updated_by") or "") or "unknown"
    return (f"{head}\n"
            f"Catalog revision: v{_one_line(operation.get('version'))}, "
            f"updated {_one_line(operation.get('updated_at'))} by {who} (self-reported)\n"
            f"Source mounts (verified against the commit): {_names(classes['source_mounts'])}\n"
            f"Data mounts (unchecked, writable): {_names(classes['data_mounts'])}\n"
            f"Opaque env ({len(classes['opaque_env'])} names, values never shown or checked): "
            f"{_names(classes['opaque_env'])}\n")


def _overlay_text(spec: dict) -> str:
    """TASK-2406: the external deployment files this run reads, paths only."""
    compose, env = overlay_paths(spec["compose_config"])
    adopt = spec["compose_config"].get("adopt_files")
    if not compose:
        # TASK-2590: a detach binding names the overlay-carrying label it drops.
        return (f"Detaches a container labelled: {', '.join(adopt)} (matched only, never read)\n"
                if adopt else "")
    return ("Deployment overlay (outside the checkout; not git-verified, bound by the fingerprints below): "
            f"{', '.join(compose + env)}\n"
            + (f"Adopts a container labelled: {', '.join(adopt)} (matched only, never read)\n" if adopt else ""))


def approval_text(spec: dict, binding: dict, prefix: str | None, *, operation: dict, newly_trusted,
                  image_swap: dict | None = None) -> str:
    """Approval card body: names, ports, mounts and A1 enum values only."""
    drift = ", ".join(binding["drift"]) or "none (recreates to load the approved source)"
    shown = ", ".join(f"{k}={v}" for k, v in sorted(binding["display"].items())) or "none"
    moved = (f"Note: tag {binding['image_tag']} now names a different local build. This keeps the RUNNING "
             "image; rebuilding and redeploying is separate.\n") if binding["image_tag_moved"] else ""
    commit = binding["source_commit"]
    return (f"{prefix or 'Authorize same-image app configuration reconcile?'}\n"
            f"{trust_text(binding, operation, newly_trusted)}"
            f"Target: {spec['container_name']} ({binding['container_id']})\n"
            + (f"Unchanged image: {binding['image_id']} (Compose tag {binding['image_tag']})\n{moved}"
               if image_swap is None else
               f"IMAGE {image_swap['mode'].upper()}: {image_swap['from_image_id']} -> {image_swap['target_image_id']}"
               + (f" (restores the image before deploy job {image_swap['deploy_job_id']})"
                  if image_swap["deploy_job_id"] else "")
               + f"\nCompose tag {binding['image_tag']} moves to it after a healthy swap; "
                 "local image only, never pulled.\n"
               + ("Then every running house (house-*) moves onto the same image, one at a time; a house "
                  "that fails keeps its previous container and is reported.\n"
                  if spec.get("houses_follow") is True else ""))
            +
            f"Source: github.com/{commit['repository']} {commit['branch']} @ {commit['head']} "
            "(published, clean)\n"
            f"Compose source: {', '.join(binding['source']['compose_files'])}\n"
            + _overlay_text(spec) +
            f"Drift (names only): {drift}\n"
            f"Ports after: {', '.join(binding['ports']) or 'none'}\n"
            f"Requires running: {', '.join(binding['depends_on']) or 'nothing'} (never restarted)\n"
            f"Mounts after: {'; '.join(binding['mounts']) or 'none'}\n"
            f"Security options after: {', '.join(binding['security_opt']) or 'none'}\n"
            f"Shown values: {shown}\n"
            f"Fingerprints: current {binding['current_config_hash'][:16]}, desired {binding['desired_hash'][:16]}\n"
            "No build or pull. Environment values other than those shown are never displayed. "
            "A config match cannot prove which bind-mounted source the process loaded; this target "
            "is recreated even when configuration already matches. "
            "Recreating this target cuts its in-flight requests and ALL sessions it hosts "
            "(including every agent session on a bridge); the outcome is recorded "
            "by the ops reconciler. Restores the previous container if health verification fails. "
            "Any change to the container or the rendered configuration cancels execution.")


class ServiceConfigReconciler(ConfigReconciler):
    """Same-image reconcile of a Compose service the frontend kind does not
    cover: pins the running image ID, checks ``depends_on`` as a precondition
    and verifies the target's own in-container health URL."""

    DETAIL_KEYS = (*ConfigReconciler.DETAIL_KEYS, "ports", "depends_on", "image_tag_moved")

    def _release(self, binding):
        return None  # a pinned local image carries no release identity

    def _require_probe(self):
        """Verified by the spec's own ``health_url``/field/value (below), or
        by a declared ``health_probe`` (TASK-1831: a tagged image with no HTTP
        endpoint), which the image-deploy machinery validates and runs."""
        if "health_probe" in self.spec:
            super()._require_probe()

    def _swap_ref(self, binding):
        return binding["image_id"]  # never the tag: it may name another image

    def _before_swap(self):
        self._check_dependencies()

    def _check_dependencies(self):
        self._phase("dependencies")
        for service, condition in self._desired["depends_on"].items():
            self._check_dependency(service, condition)

    # Container IDs a dependency lookup skips: a multi-target plan (TASK-1476)
    # sets the stopped ``-prev`` containers of the targets it already swapped.
    ignored_ids = frozenset()

    def _check_dependency(self, service, condition):
        # The rendered depends_on names already passed the Compose service grammar.
        filters = ComposeServiceRef(self.spec["compose_project"], service).label_filters()
        rows = self.api.request("GET", "/containers/json?" + urlencode({"all": "1", "filters": json.dumps(filters)}))
        rows = [row for row in rows or [] if OPS_JOB_LABEL not in (row.get("Labels") or {})
                and row.get("Id") not in self.ignored_ids]
        if len(rows) != 1:
            self._fail(f"dependency_unresolved: {service} matched {len(rows)} containers; nothing changed", known=True)
        state = self.api.request("GET", f"/containers/{rows[0]['Id']}/json").get("State") or {}
        if not state.get("Running"):
            self._fail(f"dependency_not_running: {service}; nothing changed", known=True)
        if condition == "service_healthy" and (state.get("Health") or {}).get("Status") != "healthy":
            self._fail(f"dependency_unhealthy: {service}; nothing changed", known=True)

    def _verify_release(self, container_id, expect):
        if "health_probe" in self.spec:
            return super()._verify_release(container_id, expect)
        code, out = self._exec(container_id, ["curl", "-fsS", "--max-time", "10", self.spec["health_url"]])
        if code != 0:
            raise StepError(f"in-container health request exited {code}")
        try:
            payload = json.loads(out)
        except ValueError:
            raise StepError("in-container health response is not JSON") from None
        field, value = self.spec["health_field"], self.spec["health_value"]
        found = payload.get(field) if isinstance(payload, dict) else None
        # JSON true is matched by identity: 1 and "true" are not true.
        if not (found is True if value is True else type(found) is str and found == value):
            # The response body is untrusted: name only the expected value, never what came back.
            raise StepError(f"health {field} did not match expected {value!r}")
        return {"field": field, "status": "matched", "stat": self._stats(container_id)}


class SourceGuardedReconciler(ServiceConfigReconciler):
    """A service reconcile whose rendered inputs come from the checkout: the
    sealed git source check binds them to one commit at approval and again as
    the last read before the swap (TASK-1474; TASK-1831 for Compose-only)."""

    def __init__(self, *args, source_checker=None, **kwargs):
        super().__init__(*args, **kwargs)
        self._source_checker_override = source_checker
        self._source_check = None

    def _source_checker(self):
        """Sealed git source check (TASK-1474), injectable in tests."""
        return self._source_checker_override or SourceChecker(
            self.api, self.spec["compose_config"]["renderer_image"], tag=self.job_id[:12])

    def _hold_source(self, checker, actual, plan):
        """Refuse a checkout that moved since approval; keep the check for :meth:`_recheck_source`."""
        if actual["source_commit"] != self.snapshot["config"]["source_commit"]:
            raise SourceStateError("source_moved_since_approval", detail="the checkout is not the approved commit")
        self._source_check = (checker, actual["source"]["project_dir"], plan)

    def _recheck_source(self):
        # The render and the dependency reads take seconds, so the source is
        # checked once more as the last read before the old container stops.
        # What remains is the window from here to the new container reading
        # its inputs (seconds, under the target lock): a writer to the
        # checkout in that window is not caught. Source edits that land after
        # the swap are the next reconcile's or deploy's concern, as before.
        self._phase("source")
        checker, project_dir, plan = self._source_check
        try:
            head = checker.check(project_dir, plan)
        except SourceStateError as exc:
            self._fail(f"{exc}; nothing changed", known=True)
        if head != self.snapshot["config"]["source_commit"]["head"]:
            self._fail("source_moved_since_approval; nothing changed", known=True)


class AppConfigReconciler(SourceGuardedReconciler):
    """The service reconcile for a Compose-built image, behind the source guard."""

    SCHEMA = SCHEMA
    ACTION_NAME = "reconcile-app-config"
    DETAIL_KEYS = (*ServiceConfigReconciler.DETAIL_KEYS, "source_commit", "classification")

    def _valid_binding(self) -> bool:
        return valid_app_binding(self.snapshot)

    def _bind(self, old, image, binding):
        checker = self._source_checker()
        actual, desired = app_config_binding(self.spec, old, image, self._renderer(),
                                             tag_moved=lambda _tag: binding["image_tag_moved"],
                                             source_checker=checker)
        self._hold_source(checker, actual, source_plan(self.spec, actual["source"], old, image, desired))
        return actual, desired

    def _verify_only(self, old) -> bool:
        """Every app-kind binding has source mounts, not a loaded-code proof.

        Reuse the normal source recheck, swap and health/rollback path rather
        than treating matching Compose configuration as a successful reload.
        Both standalone reconciles and cutover plans call this hook.
        """
        self.detail["source_reload_required"] = True
        return False

    def _perform(self):
        swap = self.snapshot.get("image_swap")
        if image_swap_mode(self.spec) is None:
            return super()._perform()
        old, image = self._prepare()
        self._verify_only(old)
        # TASK-2469: bind the exact target first, so the source recheck and the
        # import preflight run in the image being installed, before anything stops.
        target = self._swap_target(old, swap)
        self._approved_image_id = target["Id"]
        self._before_swap()
        self._replace(old, image, target, target["Id"], None)
        self._move_compose_tag(target["Id"])
        if self.spec.get("houses_follow") is True:
            self._follow_houses(target)

    def _follow_houses(self, target):
        """TASK-3216: houses run the bridge's own image, so after a healthy
        bridge swap each running house of this Compose project is moved onto
        the same image by ID, keeping its own configuration. The bridge swap
        already stands: a house failure restores that house's previous
        container and is reported as a warning; it never reverts the bridge.
        The deploy's quiesce already holds every agent turn, houses included."""
        self._phase("houses")
        results = {}
        self.detail["houses"] = results
        try:
            houses = house_containers(self.api, self.spec["compose_project"])
        except Exception as exc:  # noqa: BLE001 - the bridge swap stands
            self.detail["warnings"].append(f"houses not listed ({type(exc).__name__}); move them by hand")
            return
        labels = (target.get("Config") or {}).get("Labels") or {}
        if houses and labels.get(HOUSE_TESTS_LABEL) != "1":
            # e.g. a rollback to a bridge image from before houses shared it:
            # houses keep their own image rather than lose /opt/house-tests.
            self.detail["warnings"].append(
                f"houses not moved: image lacks {HOUSE_TESTS_LABEL}=1; they keep their current image")
            return
        for index, name in enumerate(houses):
            if getattr(self.api, "deadline_passed", False):
                # The signal fires once: another house would run with no limit.
                left = houses[index:]
                results.update({house: {"moved": False, "skipped": "deadline"} for house in left})
                self.detail["warnings"].append(
                    f"houses not moved: {', '.join(left)}; the job ran out of time, so move them by hand")
                return
            follower = HouseFollower(self.api, name, self.spec, self.job_id, lock_root=self.lock_root,
                                     sleep=self.sleep, clock=self.clock)
            try:
                # By ID, like the bridge swap: the tag could move between the
                # bridge and the houses, and every house must run this image.
                results[name] = follower.follow(target, target["Id"])
            except Exception as exc:  # noqa: BLE001 - per-house outcome; the bridge swap stands
                outcome = getattr(exc, "outcome_known", None)
                results[name] = {"moved": False, "previous_image_id": follower.detail["previous"] and
                                 follower.detail["previous"]["image_id"],
                                 "restored": follower.detail["restored"], "outcome_known": outcome}
                self.detail["warnings"].append(f"house {name} not moved: {str(exc)[:200]}")

    def _move_compose_tag(self, image_id):
        """TASK-2422: point the service's Compose tag at the image now running,
        so a later plain ``compose up`` neither fails on a missing tag nor
        reverts the deploy. The swap already succeeded, so a failure here is
        a warning, not a rollback."""
        tag = self.snapshot["config"]["image_tag"]
        repo, sep, name = tag.rpartition(":")
        if not sep or "/" in name:
            repo, name = tag, "latest"
        try:
            self.api.request("POST", f"/images/{image_id}/tag?" + urlencode({"repo": repo, "tag": name}))
        except Exception as exc:  # noqa: BLE001 - the container swap stands either way
            self.detail["warnings"].append(
                f"Compose tag {repo}:{name} not moved to {image_id} ({type(exc).__name__}); retag it by hand")
            return
        self.detail["compose_tag"] = {"tag": f"{repo}:{name}", "image_id": image_id}

    def _verify_release(self, container_id, expect):
        """Health first; for an image swap, then the embedding probe. Raised
        inside the swap, so a failure restores the previous container."""
        health = super()._verify_release(container_id, expect)
        if image_swap_mode(self.spec) is None:
            return health
        if self.spec.get("gpu") is True:
            self._phase("embedding-probe")
            check_embed_probe(*self._exec(container_id, EMBED_PROBE_ARGV))
            health["embedding_probe"] = {"status": "ok", "dim": EMBED_PROBE_DIM}
        else:
            self._record_versions(container_id)
        return health

    def _record_versions(self, container_id):
        """TASK-2469: best-effort record of the harness versions the new image
        runs (the bridge's GET /versions). Never fails the swap."""
        parts = urlsplit(self.spec["health_url"])
        url = urlunsplit((parts.scheme, parts.netloc, "/versions", "", ""))
        try:
            code, out = self._exec(container_id, ["curl", "-fsS", "--max-time", "10", url])
            payload = json.loads(out) if code == 0 else None
        except Exception:  # noqa: BLE001 - informational only
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("harness"), dict):
            keep = {k: payload.get(k) for k in ("schema", "harness", "claude_cli")}
            text = json.dumps(keep)
            self.detail["versions"] = keep if len(text) <= 4096 else {"truncated": True}
        else:
            self.detail["versions"] = None

    def _swap_target(self, old, swap):
        """TASK-2299: the approved local image, re-read under the target lock.
        Bound by ID; never pulled, never resolved through a tag."""
        self._phase("verify-image")
        self.detail["image_swap"] = dict(swap)
        if old["Image"] != swap["from_image_id"]:
            self._fail("target image changed since approval; nothing changed", known=True)
        target = self._image(swap["target_image_id"])
        if target is None or target.get("Id") != swap["target_image_id"]:
            self._fail("approved image is not on the daemon (this op never pulls); nothing changed", known=True)
        return target

    def _revert(self, swap):
        super()._revert(swap)
        self.detail["warnings"].append(
            "Previous container restarted; its earlier in-memory source was not restored."
        )

    def _before_swap(self):
        self._check_dependencies()
        self._check_gpu()
        self._recheck_source()
        self._import_preflight()

    def _import_preflight(self):
        """TASK-2403: the old container's restore cannot restore its bind-mounted
        source, so import the new source's entrypoints before anything stops."""
        config = self.spec.get("import_preflight")
        if config is None:
            return
        self._phase("import-preflight")
        mount = self._desired["mounts"].get(config["source_mount"]) or {}
        try:
            self.detail["import_preflight"] = import_preflight.run(
                self.api, config, image=self._approved_image_id, source_dir=mount.get("source"),
                tag="ip" + hashlib.sha256(self.job_id.encode()).hexdigest()[:20])
        except import_preflight.ImportPreflightError as exc:
            self._fail(f"{exc}\nnothing changed", known=True)

    def _check_gpu(self):
        """TASK-1844: the daemon must offer every desired CDI device and the
        runtime, read now, before anything is created or stopped."""
        if "gpu" not in self._desired:
            return
        self._phase("gpu-preflight")
        try:
            info = self.api.request("GET", "/info")
        except Exception as exc:  # noqa: BLE001 - fail closed, nothing touched
            self._fail(f"gpu_daemon_unreadable ({type(exc).__name__}); nothing changed", known=True)
        try:
            gpu_preflight(self._desired, info)
        except ComposeError as exc:
            self._fail(f"{exc}; nothing changed", known=True)

    def _after_create(self, new_id):
        """TASK-1844: the created container must carry exactly the desired GPU
        configuration before the old one stops; a dropped key is a failure."""
        if "gpu" not in self._desired:
            return
        created = self.api.request("GET", f"/containers/{new_id}/json")
        mismatch = gpu_verify(self._desired, created)
        if mismatch:
            raise StepError(f"gpu_config_mismatch ({', '.join(mismatch)})")


def house_containers(api, project: str) -> list[str]:
    """Names of this project's running house containers (``house-<id>``
    services), never an ops job's own container. Sorted for a stable order."""
    filters = {"label": [f"{PROJECT_LABEL}={project}"], "status": ["running"]}
    rows = api.request("GET", "/containers/json?" + urlencode({"filters": json.dumps(filters)})) or []
    names = []
    for row in rows:
        labels = row.get("Labels") or {}
        if OPS_JOB_LABEL in labels or not _HOUSE_SERVICE.fullmatch(labels.get(SERVICE_LABEL) or ""):
            continue
        names.append((row.get("Names") or ["/"])[0].lstrip("/"))
    return sorted(n for n in names if n)


# TASK-3216: houses run the claude-code-bridge image, and only an image built
# with the house test environment (labelled below) may be given to a house.
HOUSE_TESTS_LABEL = "llm-bawt.house-tests"

_HOUSE_SERVICE = re.compile(r"house-[a-z0-9][a-z0-9-]{0,30}")


class HouseFollower(ImageDeployer):
    """TASK-3216: one house moved onto the bridge's new image by ID. The
    container is cloned with only the image swapped (same create, stop,
    rename, health and restore path as every image deploy) and verified by
    its own Docker healthcheck running the approved image."""

    def __init__(self, api, name: str, bridge_spec: dict, job_id: str, **kwargs):
        service = name.rpartition("-house-")[2]
        spec = {"action": "house_follow", "container_name": name,
                "compose_project": bridge_spec["compose_project"], "compose_service": f"house-{service}",
                "health_probe": {"type": DOCKER_HEALTH},
                "health_timeout_seconds": bridge_spec["health_timeout_seconds"],
                "stop_grace_seconds": bridge_spec.get("stop_grace_seconds", 10)}
        super().__init__(api, {"spec": spec}, job_id, **kwargs)

    def follow(self, target: dict, ref: str) -> dict:
        with self._target_lock():
            self._phase("inspect")
            old = self.api.request("GET", f"/containers/{self.name}/json")
            if old["Image"] == target["Id"]:
                return {"moved": False, "unchanged": True, "image_id": target["Id"]}
            old, old_image = self._target(expected_image_id=old["Image"])
            self._replace(old, old_image, target, ref, None)
        return {"moved": True, "previous_image_id": self.detail["previous"]["image_id"],
                "image_id": target["Id"], "warnings": self.detail["warnings"]}


__all__ = ["HouseFollower", "house_containers", "ACTION", "BUILT_PROFILE_LABEL", "HEALTH_PATTERNS", "IMAGE_SWAP_ARGS", "IMAGE_SWAP_DEPLOY",
           "IMAGE_SWAP_LABEL", "IMAGE_SWAP_MODES", "IMAGE_SWAP_ROLLBACK", "PROCESS_PROFILE_LABEL", "SCHEMA",
           "SOURCE_GUARD_LABEL", "WORKER_CAPABILITY_LABEL",
           "AppConfigReconciler", "ServiceConfigReconciler", "SourceGuardedReconciler",
           "app_config_binding", "app_profile",
           "approval_text", "image_refs", "image_swap_mode", "image_tag", "newly_trusted", "snapshot_approval_text", "trust_text",
           "uses_process_profile", "valid_app_binding", "valid_image_tag", "validate_app_spec",
           "valid_image_swap", "validate_health_value",
           "validate_label_compose_config"]
