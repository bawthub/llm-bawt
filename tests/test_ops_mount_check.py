"""TASK-3905: a job whose known mounts are behind its container is reported before it refuses a restart."""
from __future__ import annotations

import json
from types import SimpleNamespace

from llm_bawt.ops.mount_check import unknown_mounts

SECRET = "/run/secrets/API_KEY"


def _row(slug, spec):
    return SimpleNamespace(slug=slug, command_script=spec if isinstance(spec, str) else json.dumps(spec))


def _container(name, service, *mounts, project="demo"):
    return {"name": name, "project": project, "service": service, "mounts": list(mounts)}


def _guard(*data):
    return {"mounts": {"/app/src": "src"}, "data_mounts": list(data)}


def _recreate(*data, home=None):
    config = {"interpolation_env": {"HOME": home}} if home else {}
    return {"action": "reconcile_app_config", "container_name": "demo-app", "compose_project": "demo",
            "compose_service": "app", "compose_config": config, "source_mounts": ["/app/src"],
            "data_mounts": list(data)}


def test_recreate_job_reports_only_the_mounts_it_does_not_list():
    live = [_container("demo-app", "app", "/app/src", "/app/.logs", SECRET)]
    assert unknown_mounts([_row("recreate", _recreate("/app/.logs"))], live) == [
        {"slug": "recreate", "container": "demo-app", "mounts": [SECRET]}]
    assert unknown_mounts([_row("recreate", _recreate("/app/.logs", SECRET))], live) == []


def test_home_mounts_resolve_like_the_job_resolves_them():
    live = [_container("demo-app", "app", "/app/src", "/home/operator/dev")]
    assert unknown_mounts([_row("recreate", _recreate("${HOME}/dev", home="/home/operator"))], live) == []


def test_restart_job_with_an_argument_checks_each_target():
    spec = {"action": "restart", "compose_project": "demo", "compose_service_from_arg": "house",
            "runtime_source": {"arg": "house", "targets": {"house-a": _guard(SECRET), "house-b": _guard(),
                                                           "house-c": None, "house-d": _guard()}}}
    live = [_container(f"demo-{h}", h, "/app/src", SECRET) for h in ("house-a", "house-b", "house-c")]
    live.append(_container("other-house-b", "house-b", "/x", project="other"))
    assert unknown_mounts([_row("restart-house", spec)], live) == [
        {"slug": "restart-house", "container": "demo-house-b", "mounts": [SECRET]}]


def test_restart_jobs_by_container_name_and_single_target():
    live = [_container("demo-app", "app", "/app/src", SECRET)]
    by_arg = {"action": "restart", "container_name_from_arg": "container",
              "runtime_source": {"arg": "container", "targets": {"demo-app": _guard(), "demo-web": None}}}
    single = {"action": "restart", "container_name": "demo-app", "runtime_source": _guard()}
    by_service = {"action": "restart", "compose_project": "demo", "compose_service": "app",
                  "runtime_source": _guard()}
    found = unknown_mounts([_row("a", by_arg), _row("b", single), _row("c", by_service)], live)
    assert [(f["slug"], f["mounts"]) for f in found] == [("a", [SECRET]), ("b", [SECRET]), ("c", [SECRET])]


def test_jobs_without_a_mount_list_are_skipped():
    live = [_container("demo-app", "app", SECRET)]
    rows = [_row("shell", "make deploy"), _row("plain", {"action": "restart", "container_name": "demo-app"})]
    assert unknown_mounts(rows, live) == []
