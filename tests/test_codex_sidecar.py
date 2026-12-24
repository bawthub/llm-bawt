"""The mansion bridge runs the Codex harness as a supervised child (TASK-2811)."""

import asyncio
import sys

from agent_bridge.secret_scrub import MASK, scrub_log
from claude_code_bridge import codex_sidecar
from claude_code_bridge.codex_sidecar import CodexSidecar, child_env, enabled


def test_only_the_mansion_runs_codex():
    assert enabled({})
    assert enabled({"BAWT_HOUSE": " "})
    assert not enabled({"BAWT_HOUSE": "h1"})


def test_child_env_fills_defaults_without_overriding():
    env = child_env({"CODEX_BRIDGE_HEALTH_PORT": "9999", "PATH": "/bin"})
    assert env["CODEX_BRIDGE_HEALTH_PORT"] == "9999"
    assert env["CODEX_BACKEND_NAME"] == "codex"
    assert env["CODEX_HOME"] == "/home/bridge/.codex"
    assert env["PATH"] == "/bin"


def test_child_restarts_after_exit_and_stops_cleanly(monkeypatch):
    monkeypatch.setattr(codex_sidecar, "MIN_BACKOFF", 0.01)

    async def run():
        sidecar = CodexSidecar(argv=[sys.executable, "-c", "pass"], env={})
        starts = 0
        real_exec = asyncio.create_subprocess_exec

        async def counting_exec(*args, **kwargs):
            nonlocal starts
            starts += 1
            return await real_exec(*args, **kwargs)

        monkeypatch.setattr(asyncio, "create_subprocess_exec", counting_exec)
        task = asyncio.create_task(sidecar.run_forever())
        for _ in range(200):
            if starts >= 2:
                break
            await asyncio.sleep(0.02)
        await sidecar.stop()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return starts

    assert asyncio.run(run()) >= 2


def test_stop_terminates_a_running_child():
    async def run():
        sidecar = CodexSidecar(argv=[sys.executable, "-c", "import time; time.sleep(60)"], env={})
        task = asyncio.create_task(sidecar.run_forever())
        for _ in range(100):
            if sidecar.proc is not None:
                break
            await asyncio.sleep(0.02)
        await sidecar.stop(timeout=5)
        await asyncio.wait_for(task, 5)
        return sidecar.proc.returncode

    assert asyncio.run(run()) is not None


def test_stop_kills_the_childs_own_children(tmp_path):
    import os

    pidfile = tmp_path / "grandchild.pid"
    script = ("import subprocess, sys, time\n"
              "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
              f"open({str(pidfile)!r}, 'w').write(str(p.pid))\n"
              "time.sleep(60)\n")

    async def run():
        sidecar = CodexSidecar(argv=[sys.executable, "-c", script], env=dict(os.environ))
        task = asyncio.create_task(sidecar.run_forever())
        for _ in range(250):
            if pidfile.exists() and pidfile.read_text():
                break
            await asyncio.sleep(0.02)
        await sidecar.stop(timeout=5)
        await asyncio.wait_for(task, 5)
        return int(pidfile.read_text())

    grandchild = asyncio.run(run())
    for _ in range(100):
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            return
        # A killed but unreaped (zombie) process still answers kill(0).
        try:
            with open(f"/proc/{grandchild}/stat") as stat:
                if stat.read().split(") ")[1].startswith("Z"):
                    return
        except (FileNotFoundError, ProcessLookupError):
            # Reaped between kill(0) and the read: open() gives ENOENT, and a
            # read of an already-open /proc file of a gone task gives ESRCH.
            return
        import time
        time.sleep(0.02)
    raise AssertionError("grandchild survived the sidecar's stop")


def test_sessions_link_into_the_persisted_home(tmp_path):
    persisted = tmp_path / "claude"
    persisted.mkdir()
    codex_home = tmp_path / "codex"
    target = persisted / "codex-sessions"
    codex_sidecar.persist_sessions(str(codex_home), str(target))
    link = codex_home / "sessions"
    assert link.is_symlink() and link.resolve() == target.resolve()
    codex_sidecar.persist_sessions(str(codex_home), str(target))  # idempotent
    assert link.is_symlink()


def test_sessions_left_alone_without_a_persisted_home(tmp_path):
    codex_home = tmp_path / "codex"
    codex_sidecar.persist_sessions(str(codex_home), str(tmp_path / "missing" / "s"))
    assert not (codex_home / "sessions").exists()


def test_redis_url_password_is_redacted():
    assert scrub_log("redis://:secret@redis:6379/0") == f"redis://{MASK}@redis:6379/0"
    assert scrub_log("redis://user:secret@redis/0") == f"redis://{MASK}@redis/0"
    assert scrub_log("redis://redis:6379/0") == "redis://redis:6379/0"
