"""The worker image's contents, and what a worker leaves behind without a receipt."""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

from llm_bawt.ops.worker_launch import ContainerLauncher

REPO = Path(__file__).resolve().parents[1]
JOB = "a" * 32


def test_every_module_in_the_worker_image_imports_with_only_the_others(tmp_path):
    dockerfile = (REPO / "docker/Dockerfile.ops-worker").read_text()
    names = sorted(set(re.findall(r"src/llm_bawt/ops/([a-z_]+)\.py", dockerfile)))
    assert "worker" in names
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
