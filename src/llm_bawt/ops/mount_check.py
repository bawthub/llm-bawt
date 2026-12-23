"""Report enabled ops jobs that don't know every mount of their container (TASK-3905).

A job that restarts or recreates a source-mounted container lists the mounts it
knows, and refuses when the container has another one. The lists live in the
catalog, so a Compose change that adds a mount leaves them behind; rows that
exist only in an install's catalog (its houses) get no help from the seeds
either. Without this check the gap shows up as a refused restart.

Read-only. ``scripts/image-pin-drift`` runs it in the app container::

    python -m llm_bawt.ops.mount_check < containers.json

``containers.json`` is a list of ``{"name", "project", "service", "mounts":
[destination, ...]}`` for the running containers. Prints a JSON list of
``{"slug", "container", "mounts": [unknown destination, ...]}``. A target that
isn't running is skipped. Holds paths only, never values.
"""
from __future__ import annotations

import json
import sys
from typing import Any, Iterable, Iterator

from .source_state import resolved_data_mounts


def _known(spec: dict) -> Iterator[tuple[str | None, set[str]]]:
    """``(argument value or None, known destinations)`` per target of a job."""
    if "data_mounts" in spec:
        yield None, {*resolved_data_mounts(spec), *spec.get("source_mounts", ())}
    guard = spec.get("runtime_source") or {}
    targets = guard.get("targets") if "arg" in guard else {None: guard or None}
    for value, target in (targets or {}).items():
        if target:  # null: a target with no source mounts, never checked
            yield value, {*target["data_mounts"], *target["mounts"]}


def _matches(spec: dict, value: str | None, container: dict) -> bool:
    name = value if "container_name_from_arg" in spec else spec.get("container_name")
    if name:
        return container["name"] == name
    service = value if "compose_service_from_arg" in spec else spec.get("compose_service")
    return bool(service) and (container["project"], container["service"]) == (spec.get("compose_project"), service)


def unknown_mounts(rows: Iterable[Any], containers: list[dict]) -> list[dict]:
    """Every (job, running container) pair where the container has mounts the job doesn't list."""
    found = []
    for row in rows:
        try:
            spec = json.loads(row.command_script)
        except (TypeError, ValueError):
            continue  # a plain shell command, not a job spec
        if not isinstance(spec, dict):
            continue
        for value, known in _known(spec):
            for container in containers:
                extra = sorted(set(container["mounts"]) - known)
                if extra and _matches(spec, value, container):
                    found.append({"slug": row.slug, "container": container["name"], "mounts": extra})
    return sorted(found, key=lambda f: (f["slug"], f["container"]))


def main() -> int:
    from ..utils.config import Config
    from .store import OpsStore

    store = OpsStore(Config())
    if store.engine is None:
        print("ops store unavailable", file=sys.stderr)
        return 2
    print(json.dumps(unknown_mounts(store.list_operations(), json.load(sys.stdin))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
