"""TASK-3994 (F082): one registry of operation kinds, and nothing outside it."""
from __future__ import annotations

import json

import pytest

from llm_bawt.ops import actions, sequence, worker

KINDS = set(actions.ACTIONS)


def _having(trait):
    return {kind for kind in KINDS if getattr(actions.find(kind), trait)}


def test_the_worker_runs_exactly_the_docker_kinds():
    docker = {kind for kind in KINDS if actions.find(kind).executor_kind == "docker"}
    assert worker.CONTAINER_ACTIONS | set(worker.HANDLERS) | set(worker.HELPERS) | {sequence.ACTION} == docker


def test_what_the_guards_rely_on():
    """A change here opens or closes a guard, so it must be deliberate."""
    assert KINDS - _having("touches_container") == {
        "pull", "wake_on_lan", "compose_secrets_write", "host_key", "test_run", "release_orchestrate", "operator_freeze"}
    assert _having("leaves_stopped") == {"stop", "remove"}
    assert _having("approval_only") == {"reconcile_app_config", "reconcile_dev_config", "operation_sequence"}
    assert _having("cancellable") == _having("wakes_caller") == {"test_run"}


@pytest.mark.parametrize("kind", [None, "", "reboot_host", ["restart"], 3])
def test_an_unregistered_kind_is_refused_and_stays_guarded(kind):
    action = actions.find(kind)
    assert action.starts_container and action.touches_container and not action.cancellable
    with pytest.raises(ValueError, match="unsupported Docker action"):
        actions.validate_spec(json.dumps({"action": kind, "container_name": "x"}))


@pytest.mark.parametrize("key", actions._BINDING_KEYS)
def test_a_binding_of_another_kind_is_refused(key):
    for kind in KINDS:
        if key not in actions.find(kind).bindings:
            with pytest.raises(ValueError, match=f"{key} binding on another operation"):
                actions.check_binding(None, {"spec": {"action": kind}, "resolved_args": {}, key: {}})


def test_missing_or_broken_catalog_rows_have_no_kind():
    from types import SimpleNamespace

    for row in (None, SimpleNamespace(command_script="nope"), SimpleNamespace(command_script="[]")):
        assert actions.for_operation(row).kind == ""
    row = SimpleNamespace(command_script='{"action": "operation_sequence"}')
    assert actions.for_operation(row).approval_only
