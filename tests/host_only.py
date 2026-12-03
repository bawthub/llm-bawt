"""Tests that need the host checkout, not an ops test container (TASK-2699).

Some tests read the installation's untracked general-use policy (it lives in
the checkout's private ``.git``) or call host tools (Compose CLI,
ssh-keygen). Neither exists in an ops test container, and the gate forbids
skips. ``make test-offline`` sets the variable below, and conftest then
deselects tests marked ``host_only``. ``make test-all`` and the commit hook
never set it, so they still run those tests and fail on a missing input.
"""

import os

import pytest

CONTAINER_RUN_ENV = "LLM_BAWT_TEST_CONTAINER_RUN"

host_only = pytest.mark.host_only


def deselect_host_only(config, items) -> None:
    if os.environ.get(CONTAINER_RUN_ENV) != "1":
        return
    dropped = [item for item in items if item.get_closest_marker("host_only")]
    if dropped:
        config.hook.pytest_deselected(items=dropped)
        items[:] = [item for item in items if not item.get_closest_marker("host_only")]
