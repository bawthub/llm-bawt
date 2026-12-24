"""Spec of the digest deploy and rollback operations (TASK-997).

Kept free of executor imports to avoid a cycle, like ``release_spec``.
"""
from __future__ import annotations

import re

from .config_reconcile import validate_compose_config
from .health_probe import validate_health_probe
from .image_deploy import CUTOVER_STOP_FIRST, CUTOVERS, DEPLOY_ACTION
from .service_identity import SPEC_PATTERNS

BINDING_RELEASE_RUN = "release_run"
BINDING_CI_PUBLISH = "ci_publish"
IMAGE_BINDINGS = frozenset({BINDING_RELEASE_RUN, BINDING_CI_PUBLISH})

IMAGE_SPEC_PATTERNS = {
    "container_name": r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}",
    **SPEC_PATTERNS,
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
               "binding", "cutover", "trigger_workflow_path", *IMAGE_SPEC_PATTERNS}
    if set(spec) - allowed or set(IMAGE_SPEC_PATTERNS) - set(spec):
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
            and re.fullmatch(IMAGE_SPEC_PATTERNS["workflow_path"], spec["trigger_workflow_path"])):
        raise ValueError("image spec trigger_workflow_path is invalid")
    validate_health_probe(spec["health_probe"])
    if spec["action"] == DEPLOY_ACTION and "compose_config" not in spec:
        raise ValueError("deploy image spec requires compose_config (TASK-1518 drift guard)")
    if "compose_config" in spec:
        validate_compose_config(spec["compose_config"])
    for key, pattern in IMAGE_SPEC_PATTERNS.items():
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
