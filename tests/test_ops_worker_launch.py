"""The worker image's contents, and what a worker leaves behind without a receipt."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from llm_bawt.ops.worker_launch import ContainerLauncher

REPO = Path(__file__).resolve().parents[1]
JOB = "a" * 32


def _modules(dockerfile):
    return sorted(set(re.findall(r"src/llm_bawt/ops/([a-z_]+)\.py", (REPO / "docker" / dockerfile).read_text())))


def test_the_test_runner_image_cannot_act_on_this_installation():
    assert _modules("Dockerfile.test-runner") == ["job_protocol", "test_host", "test_run", "test_runner"]
    assert not {"test_host", "test_run", "test_runner"} & set(_modules("Dockerfile.ops-worker"))


@pytest.mark.parametrize(("dockerfile", "entry"), [
    ("Dockerfile.ops-worker", "worker"), ("Dockerfile.test-runner", "test_runner")])
def test_every_module_in_a_job_image_imports_with_only_the_others(tmp_path, dockerfile, entry):
    names = _modules(dockerfile)
    assert entry in names
    for name in names:
        shutil.copy(REPO / f"src/llm_bawt/ops/{name}.py", tmp_path)
    code = f"import sys; sys.path.insert(0, {str(tmp_path)!r}); import {', '.join(names)}"
    done = subprocess.run([sys.executable, "-I", "-S", "-B", "-c", code], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr


def _diagnostics(get_worker):
    return ContainerLauncher(client=lambda: None, get_worker=get_worker).diagnostics(JOB)


def test_a_worker_without_a_receipt_leaves_its_exit_code_and_output():
    worker = SimpleNamespace(attrs={"State": {"ExitCode": 137}}, logs=lambda tail: b"Killed\n")
    assert _diagnostics(lambda name: worker) == "worker exit code 137\nKilled"
    assert _diagnostics(lambda name: None) is None


def test_unreadable_worker_output_never_changes_the_outcome():
    def unreachable(name):
        raise ConnectionError("docker down")
    assert _diagnostics(unreachable) == "worker output unavailable: ConnectionError"
