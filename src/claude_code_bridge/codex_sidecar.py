"""Run the Codex harness inside the shared bridge container (TASK-2811).

The dedicated ``codex-bridge`` service is gone (TASK-2117), but bots may still
choose the ``codex`` harness for OpenAI models. The mansion
``claude-code-bridge`` therefore runs ``python -m codex_bridge`` as a child
process: same image, same mounts, no separate container. Houses run one
harness each, so a housed bridge (``BAWT_HOUSE`` set) does not start it.

The child is restarted with a capped backoff whenever it exits (for example a
tenant with no ChatGPT connection, where it exits at startup), and it never
takes the Claude bridge down with it.
"""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys

from agent_bridge import own_secrets

logger = logging.getLogger(__name__)

# The settings the retired codex-bridge service set in Compose; the explicit
# environment still wins.
CODEX_DEFAULTS = {
    "CODEX_HOME": "/home/bridge/.codex",
    "CODEX_BACKEND_NAME": "codex",
    "CODEX_BRIDGE_HEALTH_PORT": "8682",
    "CODEX_BRIDGE_REQUEST_TIMEOUT": "900",
    "CODEX_BRIDGE_CWD": "/home/bridge/dev",
    "CODEX_LOCAL_PLUGINS_ENABLED": "1",
    "CODEX_LOCAL_PLUGINS_SRC": "/home/bridge/dev/agent-skills/codex",
    "CODEX_DEV_ROOT": "/home/bridge/dev",
    "CODEX_BAWTHUB_MCP_URL": "http://app:8001/mcp",
    "CODEX_CRAWL4AI_MCP_URL": "http://crawl4ai:11235/mcp/sse",
}

MIN_BACKOFF = 5.0
MAX_BACKOFF = 300.0
# A child that ran this long counts as healthy, so the backoff resets.
HEALTHY_RUN = 60.0


def enabled(env: dict[str, str] | None = None) -> bool:
    """Only the mansion bridge hosts the Codex harness; houses are single-harness."""
    env = os.environ if env is None else env
    return not (env.get("BAWT_HOUSE") or "").strip()


#: Codex thread sessions live under the bridge's persisted Claude home, so a
#: resume survives a container recreate without another mount.
PERSISTED_SESSIONS = "/home/bridge/.claude/codex-sessions"


def persist_sessions(codex_home: str, target: str = PERSISTED_SESSIONS) -> None:
    """Point ``<CODEX_HOME>/sessions`` at ``target`` unless it already is a real dir."""
    link = os.path.join(codex_home, "sessions")
    try:
        if not os.path.isdir(os.path.dirname(target)):
            return  # no persisted home here (tests, odd layouts): leave Codex's default
        os.makedirs(target, exist_ok=True)
        os.makedirs(codex_home, exist_ok=True)
        if os.path.islink(link) or not os.path.exists(link):
            if os.path.islink(link):
                os.unlink(link)
            os.symlink(target, link)
        elif os.path.isdir(link) and not os.listdir(link):
            os.rmdir(link)
            os.symlink(target, link)
    except OSError:
        logger.warning("Codex sessions stay container-local", exc_info=True)


def child_env(env: dict[str, str] | None = None) -> dict[str, str]:
    merged = dict(os.environ if env is None else env)
    for key, value in CODEX_DEFAULTS.items():
        merged.setdefault(key, value)
    return merged


class CodexSidecar:
    """Supervise one ``codex_bridge`` child process."""

    def __init__(self, argv: list[str] | None = None, env: dict[str, str] | None = None):
        self.argv = argv or [sys.executable, "-m", "codex_bridge"]
        self.env = child_env(env)
        self.proc: asyncio.subprocess.Process | None = None
        self._stopping = False

    async def run_forever(self) -> None:
        loop = asyncio.get_running_loop()
        persist_sessions(self.env["CODEX_HOME"])
        backoff = MIN_BACKOFF
        while not self._stopping:
            started = loop.time()
            try:
                # Own process group, so a crash can't leave its codex runs
                # working on with nobody reading them.
                self.proc = await asyncio.create_subprocess_exec(
                    *self.argv, env={**self.env, own_secrets.STDIN_ENV: "1"},
                    stdin=asyncio.subprocess.PIPE, start_new_session=True)
                await self._hand_over_secret(self.proc)
                logger.info("Codex harness started in this bridge (pid=%s)", self.proc.pid)
                code = await self.proc.wait()
                _kill_group(self.proc.pid)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception("Codex harness failed to start")
                code = None
            if self._stopping:
                return
            if loop.time() - started >= HEALTHY_RUN:
                backoff = MIN_BACKOFF
            logger.warning("Codex harness exited (code=%s); restarting in %.0f s",
                           code, backoff)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, MAX_BACKOFF)

    @staticmethod
    async def _hand_over_secret(proc: asyncio.subprocess.Process) -> None:
        """The child reads the broker secret from stdin, not its environment."""
        assert proc.stdin is not None
        try:
            proc.stdin.write(own_secrets.payload())
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass  # it already exited; the wait below reports that
        finally:
            proc.stdin.close()

    async def stop(self, timeout: float = 10.0) -> None:
        self._stopping = True
        proc = self.proc
        if proc is None or proc.returncode is not None:
            return
        try:
            proc.terminate()
            await asyncio.wait_for(proc.wait(), timeout)
        except ProcessLookupError:
            pass  # exited before the signal landed
        except asyncio.TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
        _kill_group(proc.pid)


def _kill_group(pgid: int) -> None:
    """Kill anything the child left in its process group."""
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
