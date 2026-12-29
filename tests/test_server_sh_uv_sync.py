"""server.sh never lets ``uv run`` sync inside a container (TASK-1476).

A start-time sync rebuilt the editable install and wrote
``src/llm_bawt.egg-info`` into the bind-mounted source tree on every app start,
which the ops source guards refuse as an untracked file under a source path.
The image owns dependencies, so a container start runs ``uv run --no-sync``;
a bare host checkout keeps syncing.

These run the real script under bash in file-log mode with a fake ``uv`` that
records its argv and exits, so ``start`` returns on its own.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SERVER_SH = REPO / "server.sh"

FAKE_UV = """#!/usr/bin/env bash
printf '%s pycache=%s retrieval-db=%s\\n' "$*" "${PYTHONPYCACHEPREFIX:-}" \\
  "${LLM_BAWT_RETRIEVAL_METRICS_DB:-}" >> "$FAKE_UV_LOG"
while (( $# )) && [[ "$1" != python ]]; do shift; done
(( $# )) || exit 0
shift
exec "$FAKE_PYTHON" "$@"
"""


@pytest.fixture
def run_start(tmp_path):
    app = tmp_path / "app"
    app.mkdir()
    shutil.copy2(SERVER_SH, app / "server.sh")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "uv").write_text(FAKE_UV)
    (bin_dir / "uv").chmod(0o755)
    log = tmp_path / "uv.log"
    absent_marker = tmp_path / "not-a-container"

    def run(*args: str, **extra_env: str) -> list[str]:
        env = {k: v for k, v in os.environ.items() if k not in {
            "UV_NO_SYNC", "LLM_BAWT_PROMETHEUS_METRICS", "LLM_BAWT_RETRIEVAL_METRICS_DB",
            "PYTHONPYCACHEPREFIX",
        }}
        env.update(
            PATH=f"{bin_dir}:{os.environ['PATH']}",
            FAKE_UV_LOG=str(log),
            FAKE_PYTHON=sys.executable,
            LLM_BAWT_CONTAINER_MARKER=str(absent_marker),
        )
        env.update(extra_env)
        subprocess.run(
            ["bash", str(app / "server.sh"), "start", *args],
            env=env, check=True, capture_output=True, text=True, timeout=60,
        )
        # File mode backgrounds both services (`nohup uv run … &`) and returns
        # without waiting, so the fake uv may not have logged yet. Wait for
        # both role lines; the deadline only guards a hang.
        deadline = time.monotonic() + 30
        while True:
            calls = log.read_text().splitlines() if log.exists() else []
            if (any("llm-mcp-server" in c for c in calls)
                    and any("llm-service" in c for c in calls)):
                return calls
            if time.monotonic() > deadline:
                pytest.fail(f"fake uv never saw both services: {calls}")
            time.sleep(0.02)

    run.marker = tmp_path / "dockerenv"  # type: ignore[attr-defined]
    run.app = app  # type: ignore[attr-defined]
    return run


def test_container_start_never_syncs(run_start):
    run_start.marker.touch()
    calls = run_start(LLM_BAWT_CONTAINER_MARKER=str(run_start.marker))
    assert calls and all("--no-sync" in c for c in calls)


def test_uv_no_sync_env_disables_sync(run_start):
    calls = run_start(UV_NO_SYNC="1")
    assert calls and all("--no-sync" in c for c in calls)


def test_dev_mode_disables_sync(run_start):
    calls = run_start("--dev")
    assert calls and all("--no-sync" in c for c in calls)


def test_host_checkout_still_syncs(run_start):
    calls = run_start()
    assert calls and not any("--no-sync" in c for c in calls)


@pytest.mark.parametrize("enabled", ["0", "1"])
def test_retrieval_store_shared_only_when_enabled(run_start, enabled):
    path = run_start.app / ".run" / "retrieval-metrics.sqlite3"
    path.parent.mkdir()
    path.write_bytes(b"previous launch")
    calls = run_start(LLM_BAWT_PROMETHEUS_METRICS=enabled)
    expected = str(path) if enabled == "1" else ""
    for command in ("llm-mcp-server", "llm-service"):
        assert any(command in call and call.endswith(f" retrieval-db={expected}") for call in calls)
    assert path.exists() == (enabled == "0")


@pytest.mark.parametrize("compiles", [True, False])
def test_saved_bytecode_never_hides_an_edit(run_start, tmp_path, compiles):
    """Python alone misses a same-size edit within one mtime second (TASK-4470)."""
    module = run_start.app / "src" / "edited.py"
    module.parent.mkdir()
    env = {**os.environ, "PYTHONPYCACHEPREFIX": str(tmp_path / "pycache"),
           "PYTHONPATH": str(module.parent)}
    env.pop("PYTHONDONTWRITEBYTECODE", None)

    def imported(value: int) -> str:
        module.write_text(f"VALUE = {value}\n")
        os.utime(module, (1_700_000_000, 1_700_000_000))
        return subprocess.run([sys.executable, "-c", "import edited; print(edited.VALUE)"],
                              env=env, check=True, capture_output=True, text=True).stdout.strip()

    assert [imported(1), imported(2)] == ["1", "1"]  # the hazard, without server.sh
    calls = run_start(PYTHONPYCACHEPREFIX=env["PYTHONPYCACHEPREFIX"],
                      FAKE_PYTHON=sys.executable if compiles else "/bin/false")
    assert "compileall" in calls[0]  # before either service
    assert imported(2) == "2"
    if compiles:  # and an edit after the start is seen too
        assert imported(3) == "3"


def test_undeletable_bytecode_is_never_loaded(run_start, tmp_path):
    """Root-owned files in the cache crash-looped the app (TASK-4781)."""
    module = run_start.app / "src" / "edited.py"
    module.parent.mkdir()
    prefix = tmp_path / "pycache"
    leftover = tmp_path / "pycache.run-old"
    leftover.mkdir()

    def imported(value: int, cache: str) -> str:
        module.write_text(f"VALUE = {value}\n")
        os.utime(module, (1_700_000_000, 1_700_000_000))
        env = {**os.environ, "PYTHONPYCACHEPREFIX": cache, "PYTHONPATH": str(module.parent)}
        env.pop("PYTHONDONTWRITEBYTECODE", None)
        return subprocess.run([sys.executable, "-c", "import edited; print(edited.VALUE)"],
                              env=env, check=True, capture_output=True, text=True).stdout.strip()

    assert imported(1, str(prefix)) == "1"
    # The tests may run as root, who can delete anything, so rm itself refuses.
    fake_rm = tmp_path / "bin" / "rm"
    fake_rm.write_text(f"""#!/usr/bin/env bash
[[ "${{@: -1}}" != "{prefix}{module.parent}" ]] || exit 1
exec "{shutil.which('rm')}" "$@"
""")
    fake_rm.chmod(0o755)
    calls = run_start(PYTHONPYCACHEPREFIX=str(prefix))
    assert imported(2, str(prefix)) == "1"  # the old file is still there
    used = {call.split(" pycache=")[1].split(" ")[0] for call in calls}
    assert len(calls) == 3 and len(used) == 1  # the compile and both services
    fresh = used.pop()
    assert fresh.startswith(f"{prefix}.run-") and list(Path(fresh).rglob("edited.*.pyc"))
    assert imported(2, fresh) == "2"
    assert not leftover.exists()  # folders don't pile up


def test_app_image_leaves_sync_policy_to_server_sh():
    # An image ENV would be merged into the ops source plan, where UV_NO_SYNC
    # is unclassified (and the UV_ prefix is reserved), refusing the bind. The
    # container marker already makes server.sh pass --no-sync.
    assert "UV_NO_SYNC" not in (REPO / "Dockerfile.app-cpu").read_text()
