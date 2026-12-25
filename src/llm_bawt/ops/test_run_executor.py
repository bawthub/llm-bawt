"""Starts test-run jobs in their own image, apart from the ops worker.

The job protocol is the ops worker's (immutable request, durable receipt, one
deterministic container), so everything but the image and the test host's
socket mount is :class:`~.executor.DockerExecutor`'s.
"""
from __future__ import annotations

import os

from . import actions, test_host, test_run
from .executor import DockerExecutor


class TestRunExecutor(DockerExecutor):
    __test__ = False  # Not a pytest class.
    IMAGE_ENV = "LLM_BAWT_OPS_TEST_RUNNER_IMAGE"
    #: The Docker executor's sweep covers every finished job container.
    reap_finished_workers = None

    def kind(self):
        return actions.find(test_run.ACTION).runs_on

    @classmethod
    def configured(cls) -> bool:
        return bool(os.getenv(cls.IMAGE_ENV))

    def worker_volumes(self, spec):
        return test_host.mounts(spec)


__all__ = ["TestRunExecutor"]
