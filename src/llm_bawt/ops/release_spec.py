"""Operator-pinned spec of the frontend release operation (TASK-1030).

A ``release_orchestrate`` catalog row carries no command: the repository, the
script and workflow in it, the branch, the image repository and the follow-up
deploy operation are fixed in the reviewed spec, never in job arguments. Only
``executor_kind="release"`` may carry this spec, and that executor accepts no
other. Kept free of executor imports to avoid a cycle.
"""
from __future__ import annotations

import hashlib
import re

RELEASE_ACTION = "release_orchestrate"
RELEASE_EXECUTOR_KIND = "release"

RELEASE_SPEC_PATTERNS = {
    "github_repository": r"[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*",
    "script_path": r"scripts/[A-Za-z0-9_-]+\.py",
    "workflow_path": r"\.github/workflows/[A-Za-z0-9_.-]+\.ya?ml",
    "canonical_branch": r"[A-Za-z0-9][A-Za-z0-9_./-]{0,99}",
    "image_repository": r"ghcr\.io/[a-z0-9][a-z0-9._-]*/[a-z0-9][a-z0-9._/-]*",
    "deploy_operation": r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}",
}


def validate_release_spec(spec: dict) -> dict:
    """Exactly the pinned fields; ``..`` never allowed in a branch."""
    allowed = {"action", *RELEASE_SPEC_PATTERNS}
    if set(spec) != allowed:
        raise ValueError(f"release spec requires exactly {sorted(allowed)}")
    for key, pattern in RELEASE_SPEC_PATTERNS.items():
        value = spec[key]
        if not isinstance(value, str) or not re.fullmatch(pattern, value) or ".." in value:
            raise ValueError(f"release spec {key} is invalid")
    return spec


def release_request_id(job_id: str) -> str:
    """What names a job's GitHub run and its receipt."""
    return "release-" + hashlib.sha256(f"github:{job_id}".encode()).hexdigest()[:32]


__all__ = ["RELEASE_ACTION", "RELEASE_EXECUTOR_KIND", "RELEASE_SPEC_PATTERNS", "release_request_id",
           "validate_release_spec"]
