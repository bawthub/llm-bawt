"""TASK-3994 (F080): what the ops service loads from outside its own package.

It runs from its own image, so these modules can be older there than in the app
while both write the same tables."""
from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIST = ROOT / "src/llm_bawt/ops/outside_modules.txt"
PROBE = """
import json, sys
import llm_bawt.ops.reconciler
print(json.dumps(sorted(m for m in sys.modules if m.startswith("llm_bawt.") and m.split(".")[1] != "ops")))
"""


def _drift():
    path = str(ROOT / "scripts/image-pin-drift")
    loader = importlib.machinery.SourceFileLoader("image_pin_drift", path)
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader("image_pin_drift", loader))
    loader.exec_module(module)
    return module


def _git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                          check=True, capture_output=True, text=True).stdout.strip()


def test_the_reconciler_loads_exactly_the_listed_outside_modules():
    out = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=120, check=True)
    loaded = set(json.loads(out.stdout.strip().splitlines()[-1]))
    listed = {line.split()[0] for line in LIST.read_text().splitlines() if line and not line.startswith("#")}
    assert loaded - listed == set(), f"new outside import: avoid it, or add it to {LIST.name}"
    assert listed - loaded == set(), f"no longer loaded: remove it from {LIST.name}"


def test_drift_reports_a_shared_module_newer_than_the_ops_image(tmp_path):
    drift = _drift()
    delivery = tmp_path / "src/llm_bawt/delivery"
    ops = tmp_path / "src/llm_bawt/ops"
    delivery.mkdir(parents=True)
    ops.mkdir()
    settings, termination = tmp_path / "src/llm_bawt/runtime_settings.py", tmp_path / "src/llm_bawt/service/turn_termination.py"
    termination.parent.mkdir()
    settings.write_text("A = 1\n")
    termination.write_text("A = 1\n")
    (ops / LIST.name).write_text(LIST.read_text())
    for name in ("turn_gates.py", "app_only.py"):
        (delivery / name).write_text("A = 1\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-qm", "one")
    built = _git(tmp_path, "rev-parse", "HEAD")
    assert drift.stale_shared_modules(str(tmp_path)) == []  # not an install with a pinned ops image
    (tmp_path / ".env").write_text(f"LLM_BAWT_OPS_RECONCILER_SOURCE_SHA={built}\n")
    assert drift.stale_shared_modules(str(tmp_path)) == []

    (delivery / "app_only.py").write_text("A = 2\n")  # the ops service never loads this one
    settings.write_text("A = 2\n")  # it loads this one, but shares no table through it
    _git(tmp_path, "commit", "-qam", "two")
    assert drift.stale_shared_modules(str(tmp_path)) == []

    (delivery / "turn_gates.py").write_text("A = 2\n")
    _git(tmp_path, "commit", "-qam", "three")
    [(key, message)] = drift.stale_shared_modules(str(tmp_path))
    assert built in key and "turn_gates" in message and "scripts/build-ops-images" in message

    termination.write_text("A = 2\n")
    _git(tmp_path, "commit", "-qam", "four")
    [(_, message)] = drift.stale_shared_modules(str(tmp_path))
    assert "service/turn_termination.py" in message


def test_drift_reports_either_job_image_built_from_another_commit(tmp_path, monkeypatch):
    drift = _drift()
    built = {"sha256:w": "a" * 40, "sha256:t": "b" * 40}
    monkeypatch.setattr(drift, "_run", lambda argv, **_: built[argv[-1]])
    env = f"LLM_BAWT_OPS_RECONCILER_SOURCE_SHA={'a' * 40}\nLLM_BAWT_OPS_WORKER_IMAGE=sha256:w\n"
    (tmp_path / ".env").write_text(env)
    assert drift.worker_skew(str(tmp_path)) == []  # an installation without test runs
    (tmp_path / ".env").write_text(env + "LLM_BAWT_OPS_TEST_RUNNER_IMAGE=sha256:t\n")
    [(_, message)] = drift.worker_skew(str(tmp_path))
    assert message.startswith("test runner image")
