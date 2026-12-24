"""Same-image reconcile of a Compose-built DEV service. STANDARD LIBRARY ONLY (TASK-1649).

Target: the BawtHub hot-reload frontend (Vite/HMR + Hono under ``pnpm dev``).
It is Compose-built like the app, but the app kind does not fit it:

* its source guard (:mod:`source_state`) proves the bind-mounted source is a
  published commit. A dev server serves its LIVE working tree by design and
  the HMR watcher reloads every edit without a recreate, so the recreate does
  not change which source runs and the guard would only refuse (dependency
  volumes nested under the source mount, the Node image's ``NODE_*`` runtime
  variables, a working tree that is dirty while bots edit it);
* it declares a memory cap (``mem_limit``/``memswap_limit``), which this kind
  models (:data:`DEV_PROFILE`) and the recreate applies.

So this kind binds the RUNNING image ID (never the tag, which a later build may
move), renders the target's own Compose service with :data:`DEV_PROFILE`,
checks ``depends_on`` as a precondition, waits for the declared Docker
healthcheck and verifies the target's in-container JSON health URL
(:class:`ServiceConfigReconciler`). It has no source check, so it is confined
to dev targets (review r1 Blocker), at approval and again in the worker:

* the target's OWN rendered Compose service must declare the label
  :data:`DEV_TARGET_LABEL` (``"1"``). The marker lives in the reviewed Compose
  files, which a catalog edit cannot change; a production service never
  carries it, so repointing a row's spec at this action refuses;
* the action is approval-only (``OpsService.APPROVAL_ONLY_ACTIONS``): no
  direct dispatch, and the card says ``DEV target`` and names the marker.
"""
from __future__ import annotations

import re

if __package__:
    from .app_config_reconcile import (HEALTH_PATTERNS, ServiceConfigReconciler, image_refs, image_tag,
                                       valid_built_image, validate_health_value, validate_label_compose_config)
    from .compose_config import DEV_PROFILE, evaluate
    from .compose_render import ComposeError
    from .config_reconcile import (CONTAINER_NAME_PATTERN, approval_card, check_compose_identity,
                                   running_image_line, service_binding, valid_service_binding,
                                   validate_target_fields)
    from .service_identity import SPEC_PATTERNS
else:  # standalone immutable worker
    from app_config_reconcile import (HEALTH_PATTERNS, ServiceConfigReconciler, image_refs, image_tag,
                                      valid_built_image, validate_health_value, validate_label_compose_config)
    from compose_config import DEV_PROFILE, evaluate
    from compose_render import ComposeError
    from config_reconcile import (CONTAINER_NAME_PATTERN, approval_card, check_compose_identity,
                                  running_image_line, service_binding, valid_service_binding,
                                  validate_target_fields)
    from service_identity import SPEC_PATTERNS

ACTION = "reconcile_dev_config"
SCHEMA = "llm-bawt.ops.dev-config-reconcile/v1"
# Worker image label proving it carries this module and the memory profile.
# Without it dispatch refuses first: an older worker rejects the action.
WORKER_CAPABILITY_LABEL = "llm-bawt.ops.dev-config-reconcile"
# The Compose label a service declares to be a dev target this kind may
# recreate without a source check. A first-party contract name.
DEV_TARGET_LABEL = "llm-bawt.ops.dev-target"
_PATTERNS = {
    "container_name": CONTAINER_NAME_PATTERN,
    **SPEC_PATTERNS,
    **HEALTH_PATTERNS,
}
_SPEC_KEYS = frozenset({"action", "compose_config", "display_values", "stat_paths", "stop_grace_seconds",
                        "health_timeout_seconds", "health_value", *_PATTERNS})
_BINDING_KEYS = frozenset({"container_id", "image_id", "image_ref", "image_tag", "image_tag_moved", "source",
                           "current_config_hash", "desired_hash", "rendered_hash", "drift", "mounts", "tmpfs",
                           "ports", "depends_on", "memory", "display"})
_MEMORY_TEXT = re.compile(r"unlimited|[0-9]{1,16} bytes, swap (?:unlimited|Docker default|[0-9]{1,16} bytes)")


def validate_dev_spec(spec: dict) -> dict:
    if not isinstance(spec, dict) or set(spec) != _SPEC_KEYS:
        raise ValueError("dev config reconcile spec has missing or unsupported fields")
    if spec["action"] != ACTION:
        raise ValueError("not a dev config reconcile spec")
    validate_target_fields(spec, _PATTERNS)
    validate_health_value(spec)
    validate_label_compose_config(spec)
    return spec


def memory_text(memory: dict) -> str:
    """The cap as the card shows it; 0 is no limit, a swap of -1 unlimited swap."""
    if not memory["Memory"]:
        return "unlimited"
    swap = ("unlimited" if memory["MemorySwap"] == -1
            else "Docker default" if memory["MemorySwap"] == 0  # TASK-2088: a lone mem_limit
            else f"{memory['MemorySwap']} bytes")
    return f"{memory['Memory']} bytes, swap {swap}"


def dev_config_binding(spec: dict, container: dict, image: dict, renderer, *, tag_moved) -> tuple[dict, dict]:
    """``(public approval binding, private desired config)``; raises ValueError.

    ``tag_moved(tag) -> bool`` is resolved by the caller: the app inspects the
    tag at approval; the worker carries the approved value forward and never
    resolves it."""
    validate_dev_spec(spec)
    check_compose_identity(spec, container)
    ref = container["Config"].get("Image", "")
    if image["Id"] != container["Image"]:
        raise ValueError("dev config target must run its own Compose-built image")
    result = evaluate(spec, container, image, renderer, ref, DEV_PROFILE)
    desired = result["desired"]
    if desired["labels"].get(DEV_TARGET_LABEL) != "1":
        # The worker re-binds through here too, so execution enforces it as well.
        raise ComposeError("dev_target_unmarked", [DEV_TARGET_LABEL],
                           detail="the target's Compose service does not declare it a dev target")
    tag = image_tag(spec, desired)
    if ref != image["Id"] and ref not in image_refs(tag):
        raise ValueError("dev config target must run its own Compose-built image")
    binding = {**service_binding(container, image, ref, result, tag, tag_moved),
               "tmpfs": sorted(desired.get("tmpfs", {})), "memory": memory_text(desired["memory"])}
    return binding, desired


def valid_dev_binding(snapshot: dict) -> bool:
    def check(spec, binding):
        return (valid_built_image(spec, binding)
                and isinstance(binding["memory"], str) and bool(_MEMORY_TEXT.fullmatch(binding["memory"])))
    return (snapshot["resolved_args"] == {}
            and valid_service_binding(snapshot, _BINDING_KEYS, validate_dev_spec, check))


def approval_text(spec: dict, binding: dict, prefix: str | None) -> str:
    return approval_card(
        spec, binding, prefix or "Authorize same-image dev service configuration reconcile?",
        image=running_image_line(binding, "Compose tag", "image", "rebuilding it"),
        extra=f"Memory after: {binding['memory']}\n",
        lead=f"DEV target (its Compose service declares {DEV_TARGET_LABEL}): it serves its live bind-mounted "
             "working tree, so no source check runs. ",
        note="Recreating it drops open dev-server connections; pages reconnect once it is healthy. ")


class DevConfigReconciler(ServiceConfigReconciler):
    """The service reconcile for a Compose-built dev image, swapped by running ID."""

    SCHEMA = SCHEMA
    ACTION_NAME = "reconcile-dev-config"
    DETAIL_KEYS = (*ServiceConfigReconciler.DETAIL_KEYS, "tmpfs", "memory")

    def _valid_binding(self) -> bool:
        return valid_dev_binding(self.snapshot)

    def _bind(self, old, image, binding):
        return dev_config_binding(self.spec, old, image, self._renderer(),
                                  tag_moved=lambda _tag: binding["image_tag_moved"])


__all__ = ["ACTION", "DEV_TARGET_LABEL", "SCHEMA", "WORKER_CAPABILITY_LABEL", "DevConfigReconciler",
           "approval_text", "dev_config_binding", "memory_text", "valid_dev_binding", "validate_dev_spec"]
