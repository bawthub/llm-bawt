"""Tests that read the installation's untracked general-use policy (TASK-2699).

The policy lives in the checkout's private ``.git`` and never enters an ops
test container. ``make test-offline`` sets the variable below to say so
explicitly; ``make test-all`` and the commit hook never set it, so a missing
policy still fails there instead of being skipped silently.
"""

import os

import pytest

WITHOUT_PRIVATE_POLICY_ENV = "LLM_BAWT_TEST_WITHOUT_PRIVATE_POLICY"

requires_private_policy = pytest.mark.skipif(
    os.environ.get(WITHOUT_PRIVATE_POLICY_ENV) == "1",
    reason="host-private general-use policy is not in this test container; contract-guard covers it",
)
