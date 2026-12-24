"""TASK-4107: ``cpu_shares`` (Docker's CPU weight) on every compose profile, so
live services can declare priority over test runs. Pure functions, no Docker."""
from __future__ import annotations

import pytest

from llm_bawt.ops.compose_config import (
    BUILT_PROFILE, DEV_PROFILE, GPU_BUILT_PROFILE, HARDENED_PROFILE, PINNED_PROCESS_PROFILE, PINNED_PROFILE,
    apply_desired, translate,
)
from llm_bawt.ops.compose_render import ComposeError
from tests.test_ops_init_memory_profile import IMAGE, NAME, SERVICE, SPEC, _container, _drift, _rendered


def _applied(rendered, container):
    return apply_desired({"Labels": {}, "HostConfig": dict(container["HostConfig"])}, container,
                         translate(rendered, SPEC, "unused", BUILT_PROFILE),
                         container_name=NAME, service=SERVICE, rendered_hash="h", image=IMAGE)["HostConfig"]


def test_a_declared_weight_is_compared_and_applied():
    rendered = _rendered(cpu_shares=4096)
    assert _drift(rendered, _container()) == ["cpu_shares:~"]
    assert _drift(rendered, _container(CpuShares=4096)) == []
    assert _applied(rendered, _container())["CpuShares"] == 4096


def test_an_undeclared_weight_keeps_the_configuration_and_carries_the_container_weight():
    assert "cpu_shares" not in translate(_rendered(), SPEC, "unused", BUILT_PROFILE)
    live = _container(CpuShares=4096)  # e.g. `docker update --cpu-shares`
    assert _drift(_rendered(), live) == []
    assert _applied(_rendered(), live)["CpuShares"] == 4096


@pytest.mark.parametrize("profile", [BUILT_PROFILE, DEV_PROFILE, GPU_BUILT_PROFILE, HARDENED_PROFILE,
                                     PINNED_PROCESS_PROFILE, PINNED_PROFILE], ids=lambda p: p.name)
def test_every_profile_accepts_it(profile):
    assert "cpu_shares" in profile.keys


@pytest.mark.parametrize("value", [0, 1, 262145, True, "4096", 1.5])
def test_a_value_docker_would_not_take_as_a_weight_refuses(value):
    with pytest.raises(ComposeError) as caught:
        translate(_rendered(cpu_shares=value), SPEC, "unused", BUILT_PROFILE)
    assert caught.value.names == ["cpu_shares"]
