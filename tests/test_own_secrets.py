"""TASK-4889: a bot's shell can't read the secret that opens the token routes."""
from __future__ import annotations

import os
import subprocess
import sys

from agent_bridge.bridge_token import BROKER

SECRET = "fixture-broker-secret"

# Runs as a bridge would: protect, then act as a bot's shell in a child process.
# Root may read any process, so root first becomes an ordinary user. A root with
# no capabilities (the test runner) can't switch and has no such power anyway.
# Switching alone makes a process private; prctl(PR_SET_DUMPABLE, 1) undoes
# that, so only protect() can be what refuses the shell.
BRIDGE = """
import ctypes, os, subprocess, sys
from agent_bridge import bridge_token, own_secrets

def bot_shell():
    shell = "env; tr '\\\\0' '\\\\n' < /proc/%d/environ || echo refused" % os.getpid()
    return subprocess.run(["sh", "-c", shell], capture_output=True, text=True, cwd="/").stdout

if os.geteuid() == 0:
    try:
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
    except PermissionError:
        pass
    assert ctypes.CDLL(None).prctl(4, 1, 0, 0, 0) == 0
print("open-before", "refused" not in bot_shell())
own_secrets.protect()
print("held", bridge_token.headers().get("X-Bridge-Token"))
print("accepts", bridge_token.accepts("wrong"), bridge_token.accepts(bridge_token.held()))
out = bot_shell()
print("bot-sees-secret", bridge_token.held() in out)
print("bot-refused", "refused" in out)
"""


def _run(env: dict[str, str], stdin: str = "") -> str:
    base = {k: v for k, v in os.environ.items() if k not in (BROKER.legacy_env, BROKER.file_env)}
    return subprocess.run([sys.executable, "-c", BRIDGE], env={**base, **env}, input=stdin,
                          capture_output=True, text=True, check=True).stdout


def test_a_child_process_cannot_read_the_secret_but_the_bridge_still_sends_it():
    out = _run({BROKER.legacy_env: SECRET})
    assert "open-before True" in out
    assert f"held {SECRET}" in out
    assert "accepts False True" in out
    assert "bot-sees-secret False" in out
    assert "bot-refused True" in out


def test_the_codex_harness_gets_the_secret_on_stdin():
    from agent_bridge.own_secrets import STDIN_ENV

    out = _run({STDIN_ENV: "1"}, stdin=f"{SECRET}\n")
    assert f"held {SECRET}" in out and "bot-sees-secret False" in out


def test_the_sidecar_never_puts_the_secret_in_the_childs_environment(monkeypatch, tmp_path):
    import asyncio

    from agent_bridge import bridge_token
    from claude_code_bridge.codex_sidecar import CodexSidecar

    monkeypatch.setattr(bridge_token, "_held", SECRET)
    monkeypatch.delenv(BROKER.legacy_env, raising=False)
    seen = tmp_path / "seen"
    script = ("import os,sys,time; line=sys.stdin.readline().strip();"
              f"open({str(seen)!r},'w').write(line+' '+str(line in ' '.join(os.environ.values())));"
              "time.sleep(60)")

    async def go():
        sidecar = CodexSidecar(argv=[sys.executable, "-c", script],
                               env={**os.environ, "CODEX_HOME": str(tmp_path / "codex")})
        task = asyncio.create_task(sidecar.run_forever())
        for _ in range(200):
            if seen.exists() and seen.read_text():
                break
            await asyncio.sleep(0.05)
        await sidecar.stop()
        await asyncio.wait_for(task, 10)

    asyncio.run(go())
    assert seen.read_text() == f"{SECRET} False"
